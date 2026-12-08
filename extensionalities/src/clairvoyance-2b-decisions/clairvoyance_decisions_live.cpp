#include "clairvoyance_decisions.h"

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr uint32_t kMaxImageDim        = 8192;
constexpr uint64_t kMaxImagePixels     = 16777216ULL; // 16 MP
constexpr uint32_t kMaxVideoDim        = 2048;
constexpr uint64_t kMaxVideoPixels     = 4194304ULL;  // 4 MP (~12 MiB RGB frame)
constexpr float    kMaxAudioSec        = 180.0f;
constexpr float    kMaxVideoSec        = 120.0f;
constexpr int32_t  kMaxVideoFrames     = 64;
constexpr size_t   kHttpMaxBodyBytes   = 64ULL * 1024ULL * 1024ULL;

std::atomic<bool>              g_stop_requested{false};
std::atomic<httplib::Server *> g_active_server{nullptr};

void handle_signal(int) {
    g_stop_requested.store(true);
    httplib::Server * srv = g_active_server.load();
    if (srv != nullptr) {
        srv->stop();
    }
}

void print_usage(const char * prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "Model and runtime:\n"
        << "  -m, --model <path>                Base GGUF model (Clairvoyance-2b or LFM3-VL-2B) (required)\n"
        << "  --mmproj <path>                   Optional multimodal projector GGUF (vision, audio, video)\n"
        << "  --adapter, --lora <path>          Optional detachable Q8_0 LoRA adapter GGUF\n"
        << "  --adapter-scale <float>           LoRA scale when attached (default: 1.0)\n"
        << "  --config <path>                   Optional clairvoyance_config.json\n"
        << "  --alias <name>                    Model alias for responses and /v1/models (default: clairvoyance-2b-decisions)\n"
        << "  --temperature <float>             Text calibration temperature (default: 1.4, must be > 0)\n"
        << "  --media-temperature <float>       Vision/video calibration temperature (default: 1.75, must be > 0)\n"
        << "  --audio-temperature <float>       Audio-only calibration temperature (default: 1.0, must be > 0)\n"
        << "  --ctx-size <N>                    Context size (default: 8192; 0 = model default, else >= 512)\n"
        << "  --batch-size <N>                  Logical batch size (default: 2048, must be >= 1)\n"
        << "  --ubatch-size <N>                 Physical ubatch size (default: 512, must be in [1, batch-size])\n"
        << "  -ngl, --n-gpu-layers <all|N>      GPU offload layers (default: 99)\n"
        << "  --flash-attn <on|off|auto>        Flash attention mode (default: auto)\n"
        << "  --cache-type-k <f16|q8_0|q4_0>    KV cache K type (default: f16)\n"
        << "  --cache-type-v <f16|q8_0|q4_0>    KV cache V type (default: f16)\n"
        << "  --threads <N>                     CPU thread count (default: 8, must be >= 1)\n"
        << "  --video-ffmpeg-dir <dir>          Directory with ffmpeg/ffprobe for video input\n"
        << "  --video-fps <float>               Target FPS for video input (must be > 0)\n"
        << "  --no-soundtrack                   Decode video frames without soundtrack audio\n"
        << "  --prefix-cache                    Opt-in shared-state prefix reuse for multi-question batches (default: off for hybrid lfm3)\n"
        << "  --no-prefix-cache                 Explicitly disable shared-state prefix reuse (default)\n"
        << "\nInput modes:\n"
        << "  --input <path.json>               JSON request file (native or SemIf /v1/systemone payload)\n"
        << "  --stdin                           Read JSON request payload from stdin\n"
        << "  --output <path.json>              Write JSON result to file instead of stdout\n"
        << "  --kind <choice|noul|score>        Single-shot decision kind (default: choice)\n"
        << "  --state <text>                    Single-shot state text\n"
        << "  --question <text>                 Single-shot question text\n"
        << "  --option <text>                   Single-shot option (repeatable, 2..52)\n"
        << "  --image <path>                    Attach image file (repeatable)\n"
        << "  --audio <path>                    Attach audio file (repeatable)\n"
        << "  --video <path>                    Attach video file (repeatable)\n"
        << "\nHTTP server mode (decisions-only):\n"
        << "  --serve <host:port>               Start decisions-only HTTP server (/v1/decisions, /v1/systemone, /health, /v1/models)\n"
        << "  --host <host>                     HTTP bind host (default: 127.0.0.1)\n"
        << "  --port <port>                     HTTP bind port (enables server mode)\n"
        << "  --allow-local-media-dir <dir>     Confined directory for local media paths in HTTP requests (disabled by default)\n"
        << "  --api-key <token>                 Optional Bearer token for HTTP POST endpoints (or CLAIRVOYANCE_API_KEY)\n"
        << "\nVerification modes:\n"
        << "  --vocab-only-check                Load vocab only, verify 52/52 option token IDs, and exit\n"
        << "  --verify-restoration              Compare unloaded base vs scale=0.0 and scale=1.0 option logits\n"
        << "  --verify-prefix-cache             Compare fresh decode vs shared-state prefix reuse on multi-question input\n";
}

bool parse_int_strict(const std::string & s, int & out) {
    if (s.empty()) {
        return false;
    }
    try {
        size_t pos = 0;
        const long long v = std::stoll(s, &pos, 10);
        if (pos != s.size() || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
            return false;
        }
        out = static_cast<int>(v);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_double_strict(const std::string & s, double & out) {
    if (s.empty()) {
        return false;
    }
    try {
        size_t pos = 0;
        const double v = std::stod(s, &pos);
        if (pos != s.size() || !std::isfinite(v)) {
            return false;
        }
        out = v;
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_float_strict(const std::string & s, float & out) {
    double v = 0.0;
    if (!parse_double_strict(s, v) || std::fabs(v) > static_cast<double>(std::numeric_limits<float>::max())) {
        return false;
    }
    out = static_cast<float>(v);
    return true;
}

bool parse_kv_type(const std::string & s, ggml_type & out) {
    if (s == "f16" || s == "F16") {
        out = GGML_TYPE_F16;
        return true;
    }
    if (s == "q8_0" || s == "Q8_0") {
        out = GGML_TYPE_Q8_0;
        return true;
    }
    if (s == "q4_0" || s == "Q4_0") {
        out = GGML_TYPE_Q4_0;
        return true;
    }
    return false;
}

bool parse_flash_attn(const std::string & s, llama_flash_attn_type & out) {
    if (s == "on" || s == "1" || s == "true") {
        out = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        return true;
    }
    if (s == "off" || s == "0" || s == "false") {
        out = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        return true;
    }
    if (s == "auto") {
        out = LLAMA_FLASH_ATTN_TYPE_AUTO;
        return true;
    }
    return false;
}

bool parse_host_port(const std::string & spec, std::string & host, int & port) {
    const size_t colon = spec.rfind(':');
    if (colon == std::string::npos || colon + 1 >= spec.size()) {
        return false;
    }
    host = spec.substr(0, colon);
    if (host.empty()) {
        host = "127.0.0.1";
    }
    if (!parse_int_strict(spec.substr(colon + 1), port)) {
        return false;
    }
    return port > 0 && port <= 65535;
}

bool is_loopback_host(const std::string & host) {
    return host == "127.0.0.1" || host == "localhost" || host == "::1";
}

bool is_json_content_type(const std::string & ct) {
    std::string low;
    low.reserve(ct.size());
    for (char c : ct) {
        if (c == ';') break;
        if (!std::isspace(static_cast<unsigned char>(c))) {
            low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    return low == "application/json";
}

bool constant_time_equals(const std::string & a, const std::string & b) {
    const size_t max_len = std::max(a.size(), b.size());
    uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0;
        diff |= static_cast<uint8_t>(ca ^ cb);
    }
    return diff == 0;
}

bool resolve_confined_media_path(
    const fs::path    & allowed_root,
    const std::string & candidate,
    size_t            & running_bytes,
    fs::path          & out_path,
    std::string       & err
) {
    if (allowed_root.empty()) {
        err = "local media paths are disabled";
        return false;
    }
    std::error_code ec;
    const fs::path root_canon = fs::canonical(allowed_root, ec);
    if (ec || !fs::is_directory(root_canon)) {
        err = "configured local media directory is unavailable";
        return false;
    }
    const fs::path raw = fs::path(candidate).is_absolute()
        ? fs::path(candidate)
        : (root_canon / fs::path(candidate));
    const fs::path resolved = fs::canonical(raw, ec);
    if (ec || !fs::is_regular_file(resolved)) {
        err = "local media file not found or not readable";
        return false;
    }
    const fs::path rel = fs::relative(resolved, root_canon, ec);
    if (ec || rel.empty() || *rel.begin() == "..") {
        err = "local media path is outside the allowed media directory";
        return false;
    }
    const uintmax_t fsize = fs::file_size(resolved, ec);
    if (ec || fsize == 0 || fsize > clairvoyance::kMaxMediaTotalBytes ||
        running_bytes > clairvoyance::kMaxMediaTotalBytes - static_cast<size_t>(fsize)) {
        err = "local media file exceeds 48 MiB size limit";
        return false;
    }
    running_bytes += static_cast<size_t>(fsize);
    out_path = resolved;
    return true;
}

std::vector<llama_token> tokenize_text(
    const llama_vocab * vocab,
    const std::string & text,
    bool                add_special,
    bool                parse_special
) {
    if (text.empty()) {
        return {};
    }
    const int32_t n = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        nullptr, 0, add_special, parse_special
    );
    if (n == INT32_MIN) {
        return {};
    }
    const int32_t cap = (n < 0) ? -n : n;
    std::vector<llama_token> toks(static_cast<size_t>(cap));
    const int32_t got = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        toks.data(), cap, add_special, parse_special
    );
    if (got < 0) {
        return {};
    }
    toks.resize(static_cast<size_t>(got));
    return toks;
}

// Tokenizes structured segments so untrusted spans always keep parse_special=false.
bool tokenize_text_segments(
    const llama_vocab                               & vocab,
    const std::vector<clairvoyance::prompt_segment> & segments,
    std::vector<llama_token>                        & out_tokens,
    std::string                                     & err
) {
    out_tokens.clear();
    for (const auto & seg : segments) {
        if (seg.is_media_slot) {
            err = "unexpected media slot in text-only tokenization";
            return false;
        }
        if (seg.text.empty()) {
            continue;
        }
        const auto toks = tokenize_text(&vocab, seg.text, false, seg.parse_special);
        if (toks.empty()) {
            err = "failed to tokenize prompt segment";
            return false;
        }
        out_tokens.insert(out_tokens.end(), toks.begin(), toks.end());
    }
    return !out_tokens.empty();
}

std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    char buf[128];
    const int32_t n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        const int32_t n2 = llama_token_to_piece(vocab, tok, big.data(), -n, 0, true);
        if (n2 > 0) {
            big.resize(static_cast<size_t>(n2));
            return big;
        }
        return "";
    }
    return std::string(buf, static_cast<size_t>(n));
}

struct vocab_audit_result {
    bool                     ok = false;
    bool                     all_single_and_unique = false;
    bool                     all_expected_match = false;
    std::vector<llama_token> option_tokens;
    json                     report;
};

vocab_audit_result audit_option_vocab(
    const llama_model                      * model,
    const clairvoyance::clairvoyance_config & cfg
) {
    vocab_audit_result res;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    res.option_tokens.reserve(clairvoyance::kHardOptionLimit);

    json mismatches = json::array();
    bool all_single = true;
    bool all_unique = true;
    bool all_expected = true;

    for (size_t i = 0; i < clairvoyance::kHardOptionLimit; ++i) {
        const std::string letter(1, cfg.option_letters[i]);
        const auto toks = tokenize_text(vocab, letter, false, false);
        const int32_t expected_id = cfg.option_token_ids[i];
        if (toks.size() != 1) {
            all_single = false;
            all_expected = false;
            mismatches.push_back({
                { "slot", i },
                { "letter", letter },
                { "expected_id", expected_id },
                { "observed_ids", toks },
            });
            res.option_tokens.push_back(LLAMA_TOKEN_NULL);
            continue;
        }
        const llama_token obs = toks[0];
        if (std::find(res.option_tokens.begin(), res.option_tokens.end(), obs) != res.option_tokens.end()) {
            all_unique = false;
        }
        if (obs != expected_id) {
            all_expected = false;
            mismatches.push_back({
                { "slot", i },
                { "letter", letter },
                { "expected_id", expected_id },
                { "observed_id", obs },
                { "observed_piece", token_piece(vocab, obs) },
            });
        }
        res.option_tokens.push_back(obs);
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    res.all_single_and_unique = all_single && all_unique;
    res.all_expected_match = all_expected;
    res.ok = all_single && all_unique && all_expected;
    res.report = json{
        { "architecture", std::string(arch_buf) },
        { "vocab_n_tokens", llama_vocab_n_tokens(vocab) },
        { "slots_checked", clairvoyance::kHardOptionLimit },
        { "all_single_token", all_single },
        { "all_unique", all_unique },
        { "all_expected_ids_match", all_expected },
        { "passed", res.ok },
        { "option_token_ids", res.option_tokens },
        { "mismatches", mismatches },
    };
    return res;
}

struct decoded_media_batch {
    std::vector<mtmd_bitmap *>       bitmaps;
    std::vector<mtmd_helper_video *> videos;
    clairvoyance::media_modality     modality = clairvoyance::media_modality::none;
    bool                             has_video = false;

    ~decoded_media_batch() {
        for (mtmd_bitmap * b : bitmaps) {
            if (b != nullptr) {
                mtmd_bitmap_free(b);
            }
        }
        for (mtmd_helper_video * v : videos) {
            if (v != nullptr) {
                mtmd_helper_video_free(v);
            }
        }
    }
};

struct runtime_options {
    std::string           model_path;
    std::string           mmproj_path;
    std::string           adapter_path;
    std::string           config_path;
    std::string           alias = "clairvoyance-2b-decisions";
    float                 adapter_scale = 1.0f;
    bool                  has_temp_text = false;
    bool                  has_temp_vision = false;
    bool                  has_temp_audio = false;
    double                temp_text = 0.0;
    double                temp_vision = 0.0;
    double                temp_audio = 0.0;
    int32_t               n_ctx = 8192;
    int32_t               n_batch = 2048;
    int32_t               n_ubatch = 512;
    int32_t               n_gpu_layers = 99;
    int32_t               n_threads = 8;
    llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
    ggml_type             cache_type_k = GGML_TYPE_F16;
    ggml_type             cache_type_v = GGML_TYPE_F16;
    std::string           video_ffmpeg_dir;
    float                 video_fps = -1.0f;
    bool                  no_soundtrack = false;
    bool                  prefix_cache = false;
    fs::path              allow_local_media_dir;
    std::string           api_key;
    bool                  vocab_only_check = false;
    bool                  verify_restoration = false;
    bool                  verify_prefix_cache = false;
    bool                  serve_mode = false;
    std::string           serve_host = "127.0.0.1";
    int                   serve_port = 0;

    std::string              input_path;
    bool                     read_stdin = false;
    std::string              output_path;
    std::string              cli_kind = "choice";
    std::string              cli_state;
    std::string              cli_question;
    std::vector<std::string> cli_options;
    std::vector<std::string> cli_images;
    std::vector<std::string> cli_audio;
    std::vector<std::string> cli_videos;
};

struct eval_metrics {
    size_t                        input_tokens = 0;
    double                        latency_ms = 0.0;
    clairvoyance::media_modality  modality = clairvoyance::media_modality::none;
    size_t                        media_count = 0;
    bool                          used_prefix_cache = false;
};

class decision_engine {
public:
    decision_engine(
        const runtime_options                   & opts,
        const clairvoyance::clairvoyance_config & cfg
    ) : opts_(opts), cfg_(cfg) {}

    ~decision_engine() {
        if (batch_ != nullptr) {
            llama_batch_ext_free(batch_);
        }
        if (mctx_ != nullptr) {
            mtmd_free(mctx_);
        }
        if (lctx_ != nullptr) {
            llama_free(lctx_);
        }
        if (model_ != nullptr) {
            llama_model_free(model_);
        }
        llama_backend_free();
    }

    bool init(std::string & err) {
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = opts_.vocab_only_check ? 0 : opts_.n_gpu_layers;
        mparams.vocab_only = opts_.vocab_only_check;

        model_ = llama_model_load_from_file(opts_.model_path.c_str(), mparams);
        if (model_ == nullptr) {
            err = "failed to load base model: " + opts_.model_path;
            return false;
        }
        vocab_ = llama_model_get_vocab(model_);

        vocab_audit_ = audit_option_vocab(model_, cfg_);
        if (opts_.vocab_only_check) {
            // Return true so main() emits the full JSON report even when mismatches exist.
            return true;
        }
        if (!vocab_audit_.ok) {
            err = "option letter vocab audit failed: 52 expected option token IDs did not match loaded vocab";
            return false;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(opts_.n_ctx);
        cparams.n_batch = static_cast<uint32_t>(opts_.n_batch);
        cparams.n_ubatch = static_cast<uint32_t>(opts_.n_ubatch);
        cparams.n_seq_max = 1;
        cparams.n_threads = opts_.n_threads;
        cparams.n_threads_batch = opts_.n_threads;
        cparams.flash_attn_type = opts_.flash_attn;
        cparams.type_k = opts_.cache_type_k;
        cparams.type_v = opts_.cache_type_v;

        lctx_ = llama_init_from_model(model_, cparams);
        if (lctx_ == nullptr) {
            err = "failed to initialize llama_context";
            return false;
        }
        effective_n_ctx_ = static_cast<size_t>(llama_n_ctx(lctx_));
        effective_n_batch_ = static_cast<size_t>(std::max<uint32_t>(1U, llama_n_batch(lctx_)));

        batch_ = llama_batch_ext_init(lctx_);
        if (batch_ == nullptr) {
            err = "failed to initialize llama_batch_ext";
            return false;
        }

        if (!opts_.mmproj_path.empty()) {
            mtmd_context_params mp = mtmd_context_params_default();
            mp.use_gpu = (opts_.n_gpu_layers != 0);
            mp.n_threads = opts_.n_threads;
            mp.flash_attn_type = opts_.flash_attn;
            mp.warmup = false;
            mctx_ = mtmd_init_from_file(opts_.mmproj_path.c_str(), model_, mp);
            if (mctx_ == nullptr) {
                err = "failed to initialize mtmd context from mmproj: " + opts_.mmproj_path;
                return false;
            }
            support_vision_ = mtmd_support_vision(mctx_);
            support_audio_ = mtmd_support_audio(mctx_);
            audio_sample_rate_ = mtmd_get_audio_sample_rate(mctx_);
#if defined(ALPACA_HAS_MTMD_CAP) && ALPACA_HAS_MTMD_CAP
            const mtmd_helper_cap cap = mtmd_helper_get_capabilities(model_, mctx_);
            support_video_ = cap.video;
#else
            support_video_ = support_vision_;
#endif
            media_marker_ = mtmd_get_marker(mctx_) ? mtmd_get_marker(mctx_) : mtmd_default_marker();

            mtmd_init_opt_ = mtmd_helper_init_opt_default();
            if (!opts_.video_ffmpeg_dir.empty()) {
                mtmd_init_opt_.video_params.ffmpeg_bin_dir = opts_.video_ffmpeg_dir.c_str();
            }
            if (opts_.video_fps > 0.0f) {
                mtmd_init_opt_.video_params.fps_target = opts_.video_fps;
            }
#if defined(ALPACA_HAS_MTMD_NO_SOUNDTRACK) && ALPACA_HAS_MTMD_NO_SOUNDTRACK
            mtmd_init_opt_.video_params.no_soundtrack = opts_.no_soundtrack;
#endif
        } else {
            media_marker_ = mtmd_default_marker();
        }

        if (!opts_.adapter_path.empty()) {
            adapter_ = llama_adapter_lora_init(model_, opts_.adapter_path.c_str());
            if (adapter_ == nullptr) {
                err = "failed to load LoRA adapter: " + opts_.adapter_path;
                return false;
            }
            if (!apply_adapter_scale(opts_.adapter_scale, err)) {
                return false;
            }
        }

        return true;
    }

    bool set_adapter_unloaded(std::string & err) {
        if (llama_set_adapters_lora(lctx_, nullptr, 0, nullptr) != 0) {
            err = "llama_set_adapters_lora(unload) failed";
            return false;
        }
        active_adapter_scale_ = 0.0f;
        return true;
    }

    bool apply_adapter_scale(float scale, std::string & err) {
        if (adapter_ == nullptr) {
            return set_adapter_unloaded(err);
        }
        llama_adapter_lora * ptr = adapter_;
        float s = scale;
        if (llama_set_adapters_lora(lctx_, &ptr, 1, &s) != 0) {
            err = "llama_set_adapters_lora failed";
            return false;
        }
        active_adapter_scale_ = scale;
        return true;
    }

    const vocab_audit_result & vocab_audit() const { return vocab_audit_; }
    const clairvoyance::clairvoyance_config & config() const { return cfg_; }
    bool  support_vision() const { return support_vision_; }
    bool  support_audio() const { return support_audio_; }
    bool  support_video() const { return support_video_; }
    bool  has_adapter() const { return adapter_ != nullptr; }
    float active_adapter_scale() const { return active_adapter_scale_; }

    json health_json() const {
        return json{
            { "status", "ok" },
            { "model", opts_.alias },
            { "adapter_loaded", adapter_ != nullptr },
            { "adapter_scale", active_adapter_scale_ },
            { "mmproj_loaded", mctx_ != nullptr },
            { "effective_ctx_size", effective_n_ctx_ },
            { "effective_batch_size", effective_n_batch_ },
            { "capabilities", {
                { "text", true },
                { "vision", support_vision_ },
                { "audio", support_audio_ },
                { "video", support_video_ },
                { "audio_sample_rate", audio_sample_rate_ },
            }},
            { "temperatures", {
                { "text", cfg_.temperature },
                { "vision", cfg_.temperature_vision },
                { "audio", cfg_.temperature_audio },
            }},
            { "vocab_52_ok", vocab_audit_.ok },
            { "vocab_expected_ids_match", vocab_audit_.all_expected_match },
        };
    }

    bool evaluate_requests(
        const std::vector<clairvoyance::decision_request> & reqs,
        std::vector<clairvoyance::decision_readout>       & readouts,
        std::vector<eval_metrics>                         & metrics_list,
        std::string                                       & err,
        bool                                                allow_prefix_cache,
        bool                                                sanitize_client_errors = false
    ) {
        std::lock_guard<std::mutex> lock(mu_);
        return evaluate_requests_locked(reqs, readouts, metrics_list, err, allow_prefix_cache, sanitize_client_errors);
    }

    bool verify_restoration(
        const clairvoyance::decision_request & req,
        json                                 & report,
        std::string                          & err
    ) {
        std::lock_guard<std::mutex> lock(mu_);
        if (adapter_ == nullptr) {
            err = "--verify-restoration requires --adapter";
            return false;
        }

        std::vector<float> logits_base, logits_scale0, logits_scale1;
        eval_metrics m_base, m_s0, m_s1;

        if (!set_adapter_unloaded(err)) return false;
        if (!eval_single_fresh_locked(req, logits_base, m_base, err, false)) return false;

        if (!apply_adapter_scale(0.0f, err)) return false;
        if (!eval_single_fresh_locked(req, logits_scale0, m_s0, err, false)) return false;

        if (!apply_adapter_scale(opts_.adapter_scale, err)) return false;
        if (!eval_single_fresh_locked(req, logits_scale1, m_s1, err, false)) return false;

        double max_abs_restoration_diff = 0.0;
        double max_abs_adapted_diff = 0.0;
        bool all_finite = true;
        for (size_t i = 0; i < clairvoyance::kHardOptionLimit; ++i) {
            const double b = static_cast<double>(logits_base[i]);
            const double s0 = static_cast<double>(logits_scale0[i]);
            const double s1 = static_cast<double>(logits_scale1[i]);
            if (!std::isfinite(b) || !std::isfinite(s0) || !std::isfinite(s1)) {
                all_finite = false;
                break;
            }
            max_abs_restoration_diff = std::max(max_abs_restoration_diff, std::fabs(b - s0));
            max_abs_adapted_diff = std::max(max_abs_adapted_diff, std::fabs(b - s1));
        }

        const size_t k = (req.kind == clairvoyance::decision_kind::noul && req.options.empty())
            ? 2 : req.options.size();
        const double temp = clairvoyance::select_temperature(cfg_, req.temperature, m_s1.modality);
        clairvoyance::decision_readout ro_base, ro_s0, ro_s1;
        if (!clairvoyance::compute_readout(req, std::vector<float>(logits_base.begin(), logits_base.begin() + static_cast<ptrdiff_t>(k)), temp, ro_base, &err) ||
            !clairvoyance::compute_readout(req, std::vector<float>(logits_scale0.begin(), logits_scale0.begin() + static_cast<ptrdiff_t>(k)), temp, ro_s0, &err) ||
            !clairvoyance::compute_readout(req, std::vector<float>(logits_scale1.begin(), logits_scale1.begin() + static_cast<ptrdiff_t>(k)), temp, ro_s1, &err)) {
            return false;
        }

        const bool passed = all_finite && std::isfinite(max_abs_restoration_diff) && (max_abs_restoration_diff <= 1e-5);
        report = json{
            { "mode", "verify_restoration" },
            { "passed", passed },
            { "all_logits_finite", all_finite },
            { "threshold", 1e-5 },
            { "adapter_scale_tested", opts_.adapter_scale },
            { "max_abs_logit_diff_scale0_vs_unloaded", max_abs_restoration_diff },
            { "max_abs_logit_diff_adapted_vs_unloaded", max_abs_adapted_diff },
            { "modality", clairvoyance::media_modality_name(m_s1.modality) },
            { "readout_unloaded", clairvoyance::readout_to_json(ro_base) },
            { "readout_scale0", clairvoyance::readout_to_json(ro_s0) },
            { "readout_adapted", clairvoyance::readout_to_json(ro_s1) },
        };
        return true;
    }

    bool verify_prefix_cache(
        const std::vector<clairvoyance::decision_request> & reqs,
        json                                              & report,
        std::string                                       & err
    ) {
        std::lock_guard<std::mutex> lock(mu_);
        if (reqs.size() < 2) {
            err = "--verify-prefix-cache requires at least 2 questions sharing a State";
            return false;
        }
        std::vector<clairvoyance::decision_readout> fresh_ro, cached_ro;
        std::vector<eval_metrics> fresh_m, cached_m;
        if (!evaluate_requests_locked(reqs, fresh_ro, fresh_m, err, /*allow_prefix_cache=*/false, false)) {
            return false;
        }
        std::string cache_err;
        const bool cache_ok = evaluate_requests_locked(reqs, cached_ro, cached_m, cache_err, /*allow_prefix_cache=*/true, false);
        if (!cache_ok) {
            report = json{
                { "mode", "verify_prefix_cache" },
                { "supported", false },
                { "passed", false },
                { "error", cache_err },
                { "recommendation", "keep fresh per-question decode" },
            };
            return true;
        }

        double max_logit_diff = 0.0;
        double max_prob_diff = 0.0;
        bool all_finite = true;
        for (size_t i = 0; i < fresh_ro.size(); ++i) {
            for (size_t j = 0; j < fresh_ro[i].raw_logits.size(); ++j) {
                const double ld = std::fabs(fresh_ro[i].raw_logits[j] - cached_ro[i].raw_logits[j]);
                const double pd = std::fabs(fresh_ro[i].probabilities[j] - cached_ro[i].probabilities[j]);
                if (!std::isfinite(ld) || !std::isfinite(pd)) {
                    all_finite = false;
                    break;
                }
                max_logit_diff = std::max(max_logit_diff, ld);
                max_prob_diff = std::max(max_prob_diff, pd);
            }
        }
        const bool used_cache = !cached_m.empty() && std::all_of(
            cached_m.begin(), cached_m.end(), [](const eval_metrics & m) { return m.used_prefix_cache; }
        );
        const bool passed = all_finite && used_cache && (max_logit_diff <= 1e-4);
        report = json{
            { "mode", "verify_prefix_cache" },
            { "supported", used_cache },
            { "passed", passed },
            { "all_values_finite", all_finite },
            { "threshold", 1e-4 },
            { "questions_compared", reqs.size() },
            { "max_abs_logit_diff", max_logit_diff },
            { "max_abs_prob_diff", max_prob_diff },
            { "recommendation", passed ? "prefix cache parity verified" : "keep default fresh per-question decode (conv state replay drifted or unsupported)" },
        };
        return true;
    }

private:
    bool decode_text_tokens(
        const std::vector<llama_token> & tokens,
        llama_pos                        start_pos,
        bool                             want_last_logits,
        std::string                    & err
    ) {
        if (tokens.empty()) {
            err = "cannot decode empty token sequence";
            return false;
        }
        const size_t end_pos = static_cast<size_t>(std::max<llama_pos>(0, start_pos)) + tokens.size();
        if (end_pos > effective_n_ctx_) {
            err = "prompt length (" + std::to_string(end_pos) + ") exceeds context size (" +
                  std::to_string(effective_n_ctx_) + ")";
            return false;
        }

        const size_t step = effective_n_batch_;
        for (size_t offset = 0; offset < tokens.size(); offset += step) {
            const size_t chunk_len = std::min(step, tokens.size() - offset);
            const bool is_last_chunk = (offset + chunk_len == tokens.size());

            llama_batch_ext_clear(batch_);
            for (size_t i = 0; i < chunk_len; ++i) {
                const int32_t idx = llama_batch_ext_add_token(batch_, 0, tokens[offset + i]);
                if (idx < 0) {
                    err = "llama_batch_ext_add_token failed";
                    return false;
                }
                const llama_pos pos = start_pos + static_cast<llama_pos>(offset + i);
                if (!llama_batch_ext_set_pos(batch_, idx, &pos)) {
                    err = "llama_batch_ext_set_pos failed";
                    return false;
                }
                if (want_last_logits && is_last_chunk && i + 1 == chunk_len) {
                    if (!llama_batch_ext_set_output_logits(batch_, idx, true)) {
                        err = "llama_batch_ext_set_output_logits failed";
                        return false;
                    }
                }
            }
            const int32_t rc = llama_process(lctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
            if (rc != 0) {
                err = "llama_process decode failed with code " + std::to_string(rc);
                return false;
            }
        }
        return true;
    }

    bool decode_media_list(
        const std::vector<clairvoyance::media_input> & media_list,
        decoded_media_batch                          & out,
        std::string                                  & err,
        bool                                           sanitize_client_errors
    ) {
        if (media_list.empty()) {
            out.modality = clairvoyance::media_modality::none;
            return true;
        }
        if (mctx_ == nullptr) {
            err = "media input rejected: --mmproj is not loaded";
            return false;
        }
        if (media_list.size() > clairvoyance::kMaxMediaPerRequest) {
            err = "media input rejected: exceeds maximum attachments (" +
                  std::to_string(clairvoyance::kMaxMediaPerRequest) + ")";
            return false;
        }

        bool has_image = false;
        bool has_audio = false;
        bool has_video = false;
        size_t local_file_bytes = 0;

        for (size_t idx = 0; idx < media_list.size(); ++idx) {
            const auto & item = media_list[idx];
            mtmd_helper_bitmap_wrapper wrapped{nullptr, nullptr};

            if (item.is_inline_bytes) {
#if defined(ALPACA_HAS_MTMD_MEDIA_META) && ALPACA_HAS_MTMD_MEDIA_META
                mtmd_helper_media_meta meta{};
                if (mtmd_helper_get_media_meta(item.bytes.data(), item.bytes.size(), mtmd_init_opt_, &meta) != 0) {
                    err = "media input rejected: unrecognized media container for attachment #" + std::to_string(idx);
                    return false;
                }
                if (!item.hint_kind.empty()) {
                    const bool kind_match =
                        (item.hint_kind == "image" && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE) ||
                        (item.hint_kind == "audio" && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO) ||
                        (item.hint_kind == "video" && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);
                    if (!kind_match) {
                        err = "media input rejected: attachment #" + std::to_string(idx) +
                              " bytes do not match declared " + item.hint_kind + " type";
                        return false;
                    }
                }
                if (meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO) {
                    if (!support_audio_) {
                        err = "audio input rejected: loaded mmproj does not support audio";
                        return false;
                    }
                    if (meta.duration > kMaxAudioSec) {
                        err = "audio input rejected: duration exceeds 180s limit";
                        return false;
                    }
                } else if (meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE) {
                    if (!support_vision_) {
                        err = "image input rejected: loaded mmproj does not support vision";
                        return false;
                    }
                    const uint64_t px = static_cast<uint64_t>(meta.width) * static_cast<uint64_t>(meta.height);
                    if (meta.width > kMaxImageDim || meta.height > kMaxImageDim || px > kMaxImagePixels) {
                        err = "image input rejected: dimensions exceed 8192px / 16MP limit";
                        return false;
                    }
                } else if (meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO) {
                    if (!support_vision_) {
                        err = "video input rejected: loaded mmproj does not support vision";
                        return false;
                    }
                    if (meta.duration <= 0.0f || meta.duration > kMaxVideoSec) {
                        err = "video input rejected: duration missing or exceeds 120s limit";
                        return false;
                    }
                    if (meta.n_frames <= 0 || meta.n_frames > 7200) {
                        err = "video input rejected: source frame count missing or exceeds 7200-frame limit";
                        return false;
                    }
                    const uint64_t vpx = static_cast<uint64_t>(meta.width) * static_cast<uint64_t>(meta.height);
                    if (meta.width == 0 || meta.height == 0 ||
                        meta.width > kMaxVideoDim || meta.height > kMaxVideoDim || vpx > kMaxVideoPixels) {
                        err = "video input rejected: frame dimensions invalid or exceed 2048px / 4MP limit";
                        return false;
                    }
                }
#endif
                wrapped = mtmd_helper_bitmap_init_from_buf(
                    mctx_, item.bytes.data(), item.bytes.size(), false, mtmd_init_opt_
                );
            } else {
                std::string file_to_open = item.source;
                if (sanitize_client_errors) {
                    fs::path safe_path;
                    if (!resolve_confined_media_path(opts_.allow_local_media_dir, item.source, local_file_bytes, safe_path, err)) {
                        return false;
                    }
                    file_to_open = safe_path.string();
                }
                wrapped = mtmd_helper_bitmap_init_from_file(
                    mctx_, file_to_open.c_str(), false, mtmd_init_opt_
                );
            }

            if (wrapped.bitmap == nullptr) {
                err = sanitize_client_errors
                    ? ("media input rejected: failed to decode attachment #" + std::to_string(idx))
                    : ("failed to decode media input: " + item.source);
                return false;
            }

            if (wrapped.video_ctx != nullptr) {
                const mtmd_helper_video_info vinfo = mtmd_helper_video_get_info(wrapped.video_ctx);
                const uint64_t vpx = static_cast<uint64_t>(vinfo.width) * static_cast<uint64_t>(vinfo.height);
                if (!support_vision_ || vinfo.n_frames <= 0 || vinfo.n_frames > kMaxVideoFrames ||
                    vinfo.width == 0 || vinfo.height == 0 ||
                    vinfo.width > kMaxVideoDim || vinfo.height > kMaxVideoDim || vpx > kMaxVideoPixels) {
                    mtmd_bitmap_free(wrapped.bitmap);
                    mtmd_helper_video_free(wrapped.video_ctx);
                    err = !support_vision_
                        ? "video input rejected: loaded mmproj does not support vision"
                        : "video input rejected: frame count or resolution unknown or exceeds safe bounds (1..64 frames, <= 2048px / 4MP)";
                    return false;
                }
                has_video = true;
                out.has_video = true;
                out.bitmaps.push_back(wrapped.bitmap);
                out.videos.push_back(wrapped.video_ctx);
            } else if (mtmd_bitmap_is_audio(wrapped.bitmap)) {
                const size_t n_samples = mtmd_bitmap_get_n_bytes(wrapped.bitmap) / sizeof(float);
                const size_t max_samples = static_cast<size_t>(kMaxAudioSec) *
                    static_cast<size_t>(std::max(1, audio_sample_rate_));
                if (!support_audio_ || n_samples > max_samples) {
                    mtmd_bitmap_free(wrapped.bitmap);
                    err = !support_audio_
                        ? "audio input rejected: loaded mmproj does not support audio"
                        : "audio input rejected: decoded sample length exceeds 180s limit";
                    return false;
                }
                has_audio = true;
                out.bitmaps.push_back(wrapped.bitmap);
            } else {
                const uint32_t w = mtmd_bitmap_get_nx(wrapped.bitmap);
                const uint32_t h = mtmd_bitmap_get_ny(wrapped.bitmap);
                const uint64_t px = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
                if (!support_vision_ || w > kMaxImageDim || h > kMaxImageDim || px > kMaxImagePixels) {
                    mtmd_bitmap_free(wrapped.bitmap);
                    err = !support_vision_
                        ? "image input rejected: loaded mmproj does not support vision"
                        : "image input rejected: dimensions exceed 8192px / 16MP limit";
                    return false;
                }
                has_image = true;
                out.bitmaps.push_back(wrapped.bitmap);
            }
        }

        const int kinds = static_cast<int>(has_image) + static_cast<int>(has_audio) + static_cast<int>(has_video);
        if (kinds > 1) {
            out.modality = clairvoyance::media_modality::mixed;
        } else if (has_video) {
            out.modality = clairvoyance::media_modality::video;
        } else if (has_audio) {
            out.modality = clairvoyance::media_modality::audio;
        } else {
            out.modality = clairvoyance::media_modality::image;
        }
        return true;
    }

    // Uses mtmd_tokenize_from_parts so untrusted text never parses ChatML tokens or <__media__> markers.
    bool eval_multimodal_segments(
        const std::vector<clairvoyance::prompt_segment> & segments,
        const decoded_media_batch                       & media_batch,
        bool                                              logits_last,
        llama_pos                                       & out_n_past,
        size_t                                          & out_n_tokens,
        std::string                                     & err
    ) {
        std::vector<mtmd_input_text> text_storage;
        text_storage.reserve(segments.size());
        std::vector<mtmd_input_part> part_storage;
        part_storage.reserve(segments.size());

        size_t media_idx = 0;
        for (const auto & seg : segments) {
            if (seg.is_media_slot) {
                if (media_idx >= media_batch.bitmaps.size()) {
                    err = "media slot count exceeds decoded bitmaps";
                    return false;
                }
                mtmd_input_part p{};
                p.text = nullptr;
                p.bitmap = media_batch.bitmaps[media_idx++];
                part_storage.push_back(p);
            } else if (!seg.text.empty()) {
                mtmd_input_text t{};
                t.text = seg.text.c_str();
                t.text_len = seg.text.size();
                t.add_special = false;
                t.parse_special = seg.parse_special;
                text_storage.push_back(t);
                mtmd_input_part p{};
                p.text = &text_storage.back();
                p.bitmap = nullptr;
                part_storage.push_back(p);
            }
        }
        if (media_idx != media_batch.bitmaps.size()) {
            err = "decoded bitmap count does not match prompt media slots";
            return false;
        }

        std::vector<const mtmd_input_part *> part_ptrs;
        part_ptrs.reserve(part_storage.size());
        for (const auto & p : part_storage) {
            part_ptrs.push_back(&p);
        }

        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        if (chunks == nullptr) {
            err = "mtmd_input_chunks_init failed";
            return false;
        }
        std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks_guard(
            chunks, &mtmd_input_chunks_free
        );

        const int32_t tok_rc = mtmd_tokenize_from_parts(mctx_, chunks, part_ptrs.data(), part_ptrs.size(), false);
        if (tok_rc != 0) {
            err = "media input rejected: mtmd_tokenize_from_parts failed with code " + std::to_string(tok_rc);
            return false;
        }

        out_n_tokens = mtmd_helper_get_n_tokens(chunks);
        if (out_n_tokens > effective_n_ctx_) {
            err = "multimodal prompt length (" + std::to_string(out_n_tokens) +
                  ") exceeds context size (" + std::to_string(effective_n_ctx_) + ")";
            return false;
        }

        llama_memory_clear(llama_get_memory(lctx_), true);
        out_n_past = 0;
        const int32_t eval_rc = mtmd_helper_eval_chunks(
            mctx_, lctx_, chunks, 0, 0, static_cast<int32_t>(effective_n_batch_), logits_last, &out_n_past
        );
        if (eval_rc != 0) {
            err = "mtmd_helper_eval_chunks failed with code " + std::to_string(eval_rc);
            return false;
        }
        return true;
    }

    bool collect_52_logits(std::vector<float> & out_logits, std::string & err) {
        const float * logits = llama_get_logits_ith(lctx_, -1);
        if (logits == nullptr) {
            err = "llama_get_logits_ith returned null";
            return false;
        }
        out_logits.resize(clairvoyance::kHardOptionLimit);
        for (size_t i = 0; i < clairvoyance::kHardOptionLimit; ++i) {
            out_logits[i] = logits[vocab_audit_.option_tokens[i]];
        }
        return true;
    }

    bool eval_single_fresh_locked(
        const clairvoyance::decision_request & req,
        std::vector<float>                   & all_52_logits,
        eval_metrics                         & metrics,
        std::string                          & err,
        bool                                   sanitize_client_errors,
        const decoded_media_batch            * predecoded_media = nullptr
    ) {
        const auto t0 = std::chrono::steady_clock::now();
        metrics = eval_metrics{};
        const auto & media_list = req.effective_media();
        metrics.media_count = media_list.size();

        clairvoyance::prompt_parts prompt;
        if (!clairvoyance::format_prompt(req, media_marker_, prompt, &err)) {
            return false;
        }

        if (media_list.empty()) {
            metrics.modality = clairvoyance::media_modality::none;
            std::vector<clairvoyance::prompt_segment> all_segs = prompt.prefix_segments;
            all_segs.insert(all_segs.end(), prompt.suffix_segments.begin(), prompt.suffix_segments.end());
            std::vector<llama_token> tokens;
            if (!tokenize_text_segments(*vocab_, all_segs, tokens, err)) {
                return false;
            }
            metrics.input_tokens = tokens.size();
            llama_memory_clear(llama_get_memory(lctx_), true);
            if (!decode_text_tokens(tokens, 0, true, err)) {
                return false;
            }
        } else {
            decoded_media_batch local_media;
            const decoded_media_batch * media_to_use = predecoded_media;
            if (media_to_use == nullptr) {
                if (!decode_media_list(media_list, local_media, err, sanitize_client_errors)) {
                    return false;
                }
                media_to_use = &local_media;
            }
            metrics.modality = media_to_use->modality;
            std::vector<clairvoyance::prompt_segment> all_segs = prompt.prefix_segments;
            all_segs.insert(all_segs.end(), prompt.suffix_segments.begin(), prompt.suffix_segments.end());
            llama_pos n_past = 0;
            size_t n_toks = 0;
            if (!eval_multimodal_segments(all_segs, *media_to_use, true, n_past, n_toks, err)) {
                return false;
            }
            metrics.input_tokens = n_toks;
        }

        if (!collect_52_logits(all_52_logits, err)) {
            return false;
        }
        const auto t1 = std::chrono::steady_clock::now();
        metrics.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }

    bool evaluate_requests_locked(
        const std::vector<clairvoyance::decision_request> & reqs,
        std::vector<clairvoyance::decision_readout>       & readouts,
        std::vector<eval_metrics>                         & metrics_list,
        std::string                                       & err,
        bool                                                allow_prefix_cache,
        bool                                                sanitize_client_errors
    ) {
        readouts.clear();
        metrics_list.clear();
        if (reqs.empty()) {
            err = "no decision requests to evaluate";
            return false;
        }

        // Share prefix prefill (and single-pass media decode/encode) across multi-question batches.
        bool can_share = allow_prefix_cache && reqs.size() > 1;
        clairvoyance::prompt_parts p0;
        if (can_share) {
            if (!clairvoyance::format_prompt(reqs[0], media_marker_, p0, &err)) {
                return false;
            }
            for (size_t i = 1; i < reqs.size(); ++i) {
                if (reqs[i].effective_state() != reqs[0].effective_state() ||
                    reqs[i].shared_media.get() != reqs[0].shared_media.get() ||
                    reqs[i].effective_media().size() != reqs[0].effective_media().size()) {
                    can_share = false;
                    break;
                }
            }
        }

        if (can_share) {
            const auto t_p0 = std::chrono::steady_clock::now();
            const auto & media_list = reqs[0].effective_media();
            llama_pos n_prefix_pos = 0;
            size_t n_prefix_toks = 0;
            clairvoyance::media_modality batch_modality = clairvoyance::media_modality::none;

            if (media_list.empty()) {
                std::vector<llama_token> prefix_toks;
                if (!tokenize_text_segments(*vocab_, p0.prefix_segments, prefix_toks, err)) {
                    return false;
                }
                llama_memory_clear(llama_get_memory(lctx_), true);
                if (!decode_text_tokens(prefix_toks, 0, false, err)) {
                    return false;
                }
                n_prefix_pos = static_cast<llama_pos>(prefix_toks.size());
                n_prefix_toks = prefix_toks.size();
            } else {
                decoded_media_batch batch_media;
                if (!decode_media_list(media_list, batch_media, err, sanitize_client_errors)) {
                    return false;
                }
                batch_modality = batch_media.modality;
                if (!eval_multimodal_segments(p0.prefix_segments, batch_media, false, n_prefix_pos, n_prefix_toks, err)) {
                    return false;
                }
            }
            const auto t_p1 = std::chrono::steady_clock::now();
            const double prefix_ms = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count();

            bool fell_back = false;
            for (size_t i = 0; i < reqs.size(); ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                clairvoyance::prompt_parts pi;
                if (!clairvoyance::format_prompt(reqs[i], media_marker_, pi, &err)) {
                    return false;
                }
                if (i > 0 && !fell_back) {
                    if (!llama_memory_seq_rm(llama_get_memory(lctx_), 0, n_prefix_pos, -1)) {
                        // Gracefully fall back to fresh per-question decode if memory partial rm fails.
                        fell_back = true;
                    }
                }
                if (fell_back) {
                    std::vector<float> all52;
                    eval_metrics m;
                    if (!eval_single_fresh_locked(reqs[i], all52, m, err, sanitize_client_errors)) {
                        return false;
                    }
                    const size_t k = (reqs[i].kind == clairvoyance::decision_kind::noul && reqs[i].options.empty())
                        ? 2 : reqs[i].options.size();
                    const double temp = clairvoyance::select_temperature(cfg_, reqs[i].temperature, m.modality);
                    clairvoyance::decision_readout ro;
                    if (!clairvoyance::compute_readout(reqs[i], std::vector<float>(all52.begin(), all52.begin() + static_cast<ptrdiff_t>(k)), temp, ro, &err)) {
                        return false;
                    }
                    readouts.push_back(std::move(ro));
                    metrics_list.push_back(m);
                    continue;
                }

                std::vector<llama_token> suffix_toks;
                if (!tokenize_text_segments(*vocab_, pi.suffix_segments, suffix_toks, err)) {
                    return false;
                }
                if (!decode_text_tokens(suffix_toks, n_prefix_pos, true, err)) {
                    return false;
                }
                std::vector<float> all52;
                if (!collect_52_logits(all52, err)) {
                    return false;
                }
                const size_t k = (reqs[i].kind == clairvoyance::decision_kind::noul && reqs[i].options.empty())
                    ? 2 : reqs[i].options.size();
                const double temp = clairvoyance::select_temperature(cfg_, reqs[i].temperature, batch_modality);
                clairvoyance::decision_readout ro;
                if (!clairvoyance::compute_readout(reqs[i], std::vector<float>(all52.begin(), all52.begin() + static_cast<ptrdiff_t>(k)), temp, ro, &err)) {
                    return false;
                }
                const auto t1 = std::chrono::steady_clock::now();
                eval_metrics m;
                m.input_tokens = n_prefix_toks + suffix_toks.size();
                m.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() + (i == 0 ? prefix_ms : 0.0);
                m.modality = batch_modality;
                m.media_count = media_list.size();
                m.used_prefix_cache = true;
                readouts.push_back(std::move(ro));
                metrics_list.push_back(m);
            }
            return true;
        }

        // Decode shared non-video media once per batch even when prefix caching is off.
        decoded_media_batch shared_decoded;
        const decoded_media_batch * predecoded = nullptr;
        if (reqs.size() > 1 && reqs[0].shared_media && !reqs[0].shared_media->empty()) {
            bool all_same_media = true;
            for (size_t i = 1; i < reqs.size(); ++i) {
                if (reqs[i].shared_media.get() != reqs[0].shared_media.get()) {
                    all_same_media = false;
                    break;
                }
            }
            if (all_same_media) {
                if (!decode_media_list(*reqs[0].shared_media, shared_decoded, err, sanitize_client_errors)) {
                    return false;
                }
                if (!shared_decoded.has_video) {
                    predecoded = &shared_decoded;
                }
            }
        }

        for (const auto & req : reqs) {
            std::vector<float> all52;
            eval_metrics m;
            if (!eval_single_fresh_locked(req, all52, m, err, sanitize_client_errors, predecoded)) {
                return false;
            }
            const size_t k = (req.kind == clairvoyance::decision_kind::noul && req.options.empty())
                ? 2 : req.options.size();
            const double temp = clairvoyance::select_temperature(cfg_, req.temperature, m.modality);
            clairvoyance::decision_readout ro;
            if (!clairvoyance::compute_readout(req, std::vector<float>(all52.begin(), all52.begin() + static_cast<ptrdiff_t>(k)), temp, ro, &err)) {
                return false;
            }
            readouts.push_back(std::move(ro));
            metrics_list.push_back(m);
        }
        return true;
    }

    runtime_options                    opts_;
    clairvoyance::clairvoyance_config  cfg_;
    llama_model                      * model_ = nullptr;
    const llama_vocab                * vocab_ = nullptr;
    llama_context                    * lctx_ = nullptr;
    llama_batch_ext                  * batch_ = nullptr;
    llama_adapter_lora               * adapter_ = nullptr;
    mtmd_context                     * mctx_ = nullptr;
    mtmd_helper_init_opt               mtmd_init_opt_ = mtmd_helper_init_opt_default();
    vocab_audit_result                 vocab_audit_;
    std::string                        media_marker_;
    size_t                             effective_n_ctx_ = 0;
    size_t                             effective_n_batch_ = 1;
    bool                               support_vision_ = false;
    bool                               support_audio_ = false;
    bool                               support_video_ = false;
    int                                audio_sample_rate_ = -1;
    float                              active_adapter_scale_ = 0.0f;
    std::mutex                         mu_;
};

json build_response_json(
    const runtime_options                             & opts,
    const std::vector<clairvoyance::decision_readout> & readouts,
    const std::vector<eval_metrics>                   & metrics_list,
    bool                                                is_systemone
) {
    size_t total_input_tokens = 0;
    double total_latency_ms = 0.0;
    for (const auto & m : metrics_list) {
        total_input_tokens += m.input_tokens;
        total_latency_ms += m.latency_ms;
    }

    const bool all_used_prefix = !metrics_list.empty() && std::all_of(
        metrics_list.begin(), metrics_list.end(), [](const eval_metrics & m) { return m.used_prefix_cache; }
    );
    json extra{
        { "usage", {
            { "input_tokens", total_input_tokens },
            { "output_tokens", 0 },
        }},
        { "latency_ms", total_latency_ms },
        { "adapter_scale", opts.adapter_path.empty() ? 0.0 : static_cast<double>(opts.adapter_scale) },
        { "modality", metrics_list.empty() ? "text" : clairvoyance::media_modality_name(metrics_list[0].modality) },
        { "used_prefix_cache", all_used_prefix },
    };

    if (is_systemone) {
        return clairvoyance::format_systemone_response(opts.alias, readouts, extra);
    }

    if (readouts.size() == 1) {
        json out = clairvoyance::readout_to_json(readouts[0]);
        out["model"] = opts.alias;
        out["usage"] = extra["usage"];
        out["latency_ms"] = total_latency_ms;
        out["adapter_scale"] = extra["adapter_scale"];
        out["modality"] = extra["modality"];
        out["media_count"] = metrics_list[0].media_count;
        return out;
    }

    return clairvoyance::format_systemone_response(opts.alias, readouts, extra);
}

bool parse_cli_options(int argc, char ** argv, runtime_options & opts, int & early_exit) {
    early_exit = -1;
    if (const char * env_key = std::getenv("CLAIRVOYANCE_API_KEY"); env_key != nullptr && *env_key != '\0') {
        opts.api_key = env_key;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&](const char * flag, std::string & val) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                early_exit = 2;
                return false;
            }
            val = argv[++i];
            return true;
        };

        std::string v;
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            early_exit = 0;
            return false;
        } else if (arg == "-m" || arg == "--model") {
            if (!need(arg.c_str(), opts.model_path)) return false;
        } else if (arg == "--mmproj") {
            if (!need(arg.c_str(), opts.mmproj_path)) return false;
        } else if (arg == "--adapter" || arg == "--lora") {
            if (!need(arg.c_str(), opts.adapter_path)) return false;
        } else if (arg == "--adapter-scale") {
            if (!need(arg.c_str(), v) || !parse_float_strict(v, opts.adapter_scale)) {
                std::cerr << "Invalid --adapter-scale: expected finite float\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--config") {
            if (!need(arg.c_str(), opts.config_path)) return false;
        } else if (arg == "--alias") {
            if (!need(arg.c_str(), opts.alias)) return false;
        } else if (arg == "--temperature") {
            if (!need(arg.c_str(), v) || !parse_double_strict(v, opts.temp_text) || opts.temp_text <= 0.0) {
                std::cerr << "Invalid --temperature: must be a finite number > 0\n";
                early_exit = 2;
                return false;
            }
            opts.has_temp_text = true;
        } else if (arg == "--media-temperature") {
            if (!need(arg.c_str(), v) || !parse_double_strict(v, opts.temp_vision) || opts.temp_vision <= 0.0) {
                std::cerr << "Invalid --media-temperature: must be a finite number > 0\n";
                early_exit = 2;
                return false;
            }
            opts.has_temp_vision = true;
        } else if (arg == "--audio-temperature") {
            if (!need(arg.c_str(), v) || !parse_double_strict(v, opts.temp_audio) || opts.temp_audio <= 0.0) {
                std::cerr << "Invalid --audio-temperature: must be a finite number > 0\n";
                early_exit = 2;
                return false;
            }
            opts.has_temp_audio = true;
        } else if (arg == "--ctx-size") {
            int n = 0;
            if (!need(arg.c_str(), v) || !parse_int_strict(v, n) || (n != 0 && n < 512)) {
                std::cerr << "Invalid --ctx-size: must be 0 (model default) or >= 512\n";
                early_exit = 2;
                return false;
            }
            opts.n_ctx = n;
        } else if (arg == "--batch-size") {
            int n = 0;
            if (!need(arg.c_str(), v) || !parse_int_strict(v, n) || n < 1) {
                std::cerr << "Invalid --batch-size: must be >= 1\n";
                early_exit = 2;
                return false;
            }
            opts.n_batch = n;
        } else if (arg == "--ubatch-size") {
            int n = 0;
            if (!need(arg.c_str(), v) || !parse_int_strict(v, n) || n < 1) {
                std::cerr << "Invalid --ubatch-size: must be >= 1\n";
                early_exit = 2;
                return false;
            }
            opts.n_ubatch = n;
        } else if (arg == "-ngl" || arg == "--n-gpu-layers") {
            if (!need(arg.c_str(), v)) return false;
            if (v == "all") {
                opts.n_gpu_layers = 99;
            } else {
                int n = 0;
                if (!parse_int_strict(v, n) || n < -1) {
                    std::cerr << "Invalid --n-gpu-layers: expected 'all' or integer >= -1\n";
                    early_exit = 2;
                    return false;
                }
                opts.n_gpu_layers = n;
            }
        } else if (arg == "--flash-attn") {
            if (!need(arg.c_str(), v) || !parse_flash_attn(v, opts.flash_attn)) {
                std::cerr << "Invalid --flash-attn value (expected on|off|auto)\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--cache-type-k") {
            if (!need(arg.c_str(), v) || !parse_kv_type(v, opts.cache_type_k)) {
                std::cerr << "Invalid --cache-type-k (expected f16|q8_0|q4_0)\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--cache-type-v") {
            if (!need(arg.c_str(), v) || !parse_kv_type(v, opts.cache_type_v)) {
                std::cerr << "Invalid --cache-type-v (expected f16|q8_0|q4_0)\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--threads") {
            int n = 0;
            if (!need(arg.c_str(), v) || !parse_int_strict(v, n) || n < 1) {
                std::cerr << "Invalid --threads: must be >= 1\n";
                early_exit = 2;
                return false;
            }
            opts.n_threads = n;
        } else if (arg == "--video-ffmpeg-dir") {
            if (!need(arg.c_str(), opts.video_ffmpeg_dir)) return false;
        } else if (arg == "--video-fps") {
            if (!need(arg.c_str(), v) || !parse_float_strict(v, opts.video_fps) || opts.video_fps <= 0.0f) {
                std::cerr << "Invalid --video-fps: must be a finite number > 0\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--no-soundtrack") {
            opts.no_soundtrack = true;
        } else if (arg == "--prefix-cache") {
            opts.prefix_cache = true;
        } else if (arg == "--no-prefix-cache") {
            opts.prefix_cache = false;
        } else if (arg == "--allow-local-media-dir") {
            if (!need(arg.c_str(), v)) return false;
            opts.allow_local_media_dir = fs::path(v);
        } else if (arg == "--api-key") {
            if (!need(arg.c_str(), opts.api_key)) return false;
        } else if (arg == "--input") {
            if (!need(arg.c_str(), opts.input_path)) return false;
        } else if (arg == "--stdin") {
            opts.read_stdin = true;
        } else if (arg == "--output") {
            if (!need(arg.c_str(), opts.output_path)) return false;
        } else if (arg == "--kind") {
            if (!need(arg.c_str(), opts.cli_kind)) return false;
        } else if (arg == "--state") {
            if (!need(arg.c_str(), opts.cli_state)) return false;
        } else if (arg == "--question") {
            if (!need(arg.c_str(), opts.cli_question)) return false;
        } else if (arg == "--option") {
            if (!need(arg.c_str(), v)) return false;
            opts.cli_options.push_back(std::move(v));
        } else if (arg == "--image") {
            if (!need(arg.c_str(), v)) return false;
            opts.cli_images.push_back(std::move(v));
        } else if (arg == "--audio") {
            if (!need(arg.c_str(), v)) return false;
            opts.cli_audio.push_back(std::move(v));
        } else if (arg == "--video") {
            if (!need(arg.c_str(), v)) return false;
            opts.cli_videos.push_back(std::move(v));
        } else if (arg == "--serve") {
            opts.serve_mode = true;
            if (!need(arg.c_str(), v) || !parse_host_port(v, opts.serve_host, opts.serve_port)) {
                std::cerr << "Invalid --serve host:port specification\n";
                early_exit = 2;
                return false;
            }
        } else if (arg == "--host") {
            if (!need(arg.c_str(), opts.serve_host)) return false;
        } else if (arg == "--port") {
            opts.serve_mode = true;
            int p = 0;
            if (!need(arg.c_str(), v) || !parse_int_strict(v, p) || p < 1 || p > 65535) {
                std::cerr << "Invalid --port: must be an integer in [1, 65535]\n";
                early_exit = 2;
                return false;
            }
            opts.serve_port = p;
        } else if (arg == "--vocab-only-check") {
            opts.vocab_only_check = true;
        } else if (arg == "--verify-restoration") {
            opts.verify_restoration = true;
        } else if (arg == "--verify-prefix-cache") {
            opts.verify_prefix_cache = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            early_exit = 2;
            return false;
        }
    }

    if (opts.model_path.empty()) {
        std::cerr << "Error: --model <path> is required\n";
        print_usage(argv[0]);
        early_exit = 2;
        return false;
    }
    if (opts.n_ubatch > opts.n_batch) {
        opts.n_ubatch = opts.n_batch;
    }
    if (!opts.allow_local_media_dir.empty()) {
        std::error_code ec;
        if (!fs::is_directory(opts.allow_local_media_dir, ec)) {
            std::cerr << "Invalid --allow-local-media-dir: directory does not exist\n";
            early_exit = 2;
            return false;
        }
    }
    return true;
}

int run_http_server(decision_engine & engine, const runtime_options & opts) {
    httplib::Server svr;
    svr.set_payload_max_length(kHttpMaxBodyBytes);
    g_active_server.store(&svr);

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    if (!is_loopback_host(opts.serve_host) && opts.api_key.empty()) {
        std::cerr << "[warn] binding non-loopback host " << opts.serve_host
                  << " without --api-key / CLAIRVOYANCE_API_KEY\n";
    }

    auto send_json = [](httplib::Response & res, int status, const json & body) {
        res.status = status;
        res.set_content(body.dump(), "application/json");
    };

    auto health_handler = [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, 200, engine.health_json());
    };
    svr.Get("/health", health_handler);
    svr.Get("/healthz", health_handler);

    auto models_handler = [&](const httplib::Request &, httplib::Response & res) {
        send_json(res, 200, json{
            { "object", "list" },
            { "data", json::array({
                json{
                    { "id", opts.alias },
                    { "object", "model" },
                    { "owned_by", "alpacacpp-clairvoyance-2b-decisions" },
                    { "capabilities", engine.health_json().at("capabilities") },
                }
            })}
        });
    };
    svr.Get("/v1/models", models_handler);
    svr.Get("/models", models_handler);

    const bool allow_http_local_dir = !opts.allow_local_media_dir.empty();

    auto decision_handler = [&](const httplib::Request & req, httplib::Response & res) {
        if (!opts.api_key.empty()) {
            const std::string expected = "Bearer " + opts.api_key;
            if (!req.has_header("Authorization") ||
                !constant_time_equals(req.get_header_value("Authorization"), expected)) {
                send_json(res, 401, json{{ "error", {{ "message", "unauthorized" }} }});
                return;
            }
        }

        if (!req.has_header("Content-Type") || !is_json_content_type(req.get_header_value("Content-Type"))) {
            send_json(res, 415, json{{ "error", {{ "message", "Content-Type must be application/json" }} }});
            return;
        }

        json payload;
        try {
            payload = json::parse(req.body);
        } catch (const std::exception & ex) {
            send_json(res, 400, json{{ "error", {{ "message", std::string("invalid JSON: ") + ex.what() }} }});
            return;
        }

        std::vector<clairvoyance::decision_request> reqs;
        bool is_systemone = false;
        std::string parse_err;
        if (!clairvoyance::parse_payload_requests(payload, allow_http_local_dir, reqs, &is_systemone, &parse_err)) {
            send_json(res, 400, json{{ "error", {{ "message", parse_err }} }});
            return;
        }

        std::vector<clairvoyance::decision_readout> readouts;
        std::vector<eval_metrics> metrics_list;
        std::string eval_err;
        if (!engine.evaluate_requests(reqs, readouts, metrics_list, eval_err, opts.prefix_cache, /*sanitize_client_errors=*/true)) {
            const bool is_client_err =
                eval_err.find("rejected:") != std::string::npos ||
                eval_err.find("exceeds") != std::string::npos ||
                eval_err.find("not loaded") != std::string::npos ||
                eval_err.find("local media") != std::string::npos;
            send_json(res, is_client_err ? 400 : 500, json{{ "error", {{ "message", eval_err }} }});
            return;
        }

        const bool systemone_envelope = is_systemone ||
            req.path == "/v1/systemone" || req.path == "/systemone";
        send_json(res, 200, build_response_json(opts, readouts, metrics_list, systemone_envelope));
    };

    svr.Post("/v1/decisions", decision_handler);
    svr.Post("/v1/systemone", decision_handler);
    svr.Post("/systemone", decision_handler);

    std::cerr << "clairvoyance-2b-decisions listening on http://"
              << opts.serve_host << ":" << opts.serve_port
              << " (alias=" << opts.alias
              << ", vision=" << (engine.support_vision() ? "on" : "off")
              << ", audio=" << (engine.support_audio() ? "on" : "off")
              << ", video=" << (engine.support_video() ? "on" : "off")
              << ", adapter=" << (engine.has_adapter() ? std::to_string(engine.active_adapter_scale()) : "none")
              << ")\n";

    const bool ok = svr.listen(opts.serve_host, opts.serve_port);
    g_active_server.store(nullptr);
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    return ok || g_stop_requested.load() ? 0 : 1;
}

bool build_cli_requests(
    const runtime_options                       & opts,
    std::vector<clairvoyance::decision_request> & reqs,
    bool                                        & is_systemone,
    std::string                                 & err
) {
    if (!opts.input_path.empty() || opts.read_stdin) {
        json payload;
        try {
            if (opts.read_stdin) {
                payload = json::parse(std::cin);
            } else {
                std::ifstream ifs(opts.input_path);
                if (!ifs) {
                    err = "cannot open input JSON: " + opts.input_path;
                    return false;
                }
                payload = json::parse(ifs);
            }
        } catch (const std::exception & ex) {
            err = std::string("failed to parse input JSON: ") + ex.what();
            return false;
        }
        return clairvoyance::parse_payload_requests(payload, true, reqs, &is_systemone, &err);
    }

    clairvoyance::decision_request req;
    if (!clairvoyance::parse_decision_kind(opts.cli_kind, req.kind)) {
        err = "invalid --kind: " + opts.cli_kind;
        return false;
    }
    req.state = opts.cli_state;
    req.question = opts.cli_question;
    for (size_t i = 0; i < opts.cli_options.size(); ++i) {
        const std::string id = (req.kind == clairvoyance::decision_kind::score)
            ? std::to_string(i)
            : opts.cli_options[i];
        req.options.push_back({ id, opts.cli_options[i] });
    }
    for (const auto & p : opts.cli_images) {
        clairvoyance::media_input m;
        if (!clairvoyance::parse_media_input(p, "image", true, m, &err)) return false;
        req.media.push_back(std::move(m));
    }
    for (const auto & p : opts.cli_audio) {
        clairvoyance::media_input m;
        if (!clairvoyance::parse_media_input(p, "audio", true, m, &err)) return false;
        req.media.push_back(std::move(m));
    }
    for (const auto & p : opts.cli_videos) {
        clairvoyance::media_input m;
        if (!clairvoyance::parse_media_input(p, "video", true, m, &err)) return false;
        req.media.push_back(std::move(m));
    }
    if (req.question.empty()) {
        err = "provide --input, --stdin, --serve, --vocab-only-check, or --question";
        return false;
    }
    reqs.push_back(std::move(req));
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    runtime_options opts;
    int early_exit = -1;
    if (!parse_cli_options(argc, argv, opts, early_exit)) {
        return early_exit;
    }

    clairvoyance::clairvoyance_config cfg = clairvoyance::default_config();
    std::string err;
    if (!opts.config_path.empty()) {
        if (!clairvoyance::load_config_file(opts.config_path, cfg, &err)) {
            std::cerr << "Config error: " << err << "\n";
            return 2;
        }
    }
    if (opts.has_temp_text)   cfg.temperature = opts.temp_text;
    if (opts.has_temp_vision) cfg.temperature_vision = opts.temp_vision;
    if (opts.has_temp_audio)  cfg.temperature_audio = opts.temp_audio;
    if (!clairvoyance::validate_config(cfg, &err)) {
        std::cerr << "Config validation error: " << err << "\n";
        return 2;
    }

    decision_engine engine(opts, cfg);
    if (!engine.init(err)) {
        std::cerr << "Init error: " << err << "\n";
        return 1;
    }

    auto emit_json = [&](const json & out) -> int {
        const std::string rendered = out.dump(2) + "\n";
        if (!opts.output_path.empty()) {
            std::ofstream ofs(opts.output_path);
            if (!ofs) {
                std::cerr << "Failed to write output file: " << opts.output_path << "\n";
                return 1;
            }
            ofs << rendered;
        } else {
            std::cout << rendered;
        }
        return 0;
    };

    if (opts.vocab_only_check) {
        const int rc = emit_json(engine.vocab_audit().report);
        return (rc == 0 && engine.vocab_audit().ok) ? 0 : 1;
    }

    if (opts.serve_mode) {
        if (opts.serve_port <= 0 || opts.serve_port > 65535) {
            std::cerr << "Invalid HTTP port: " << opts.serve_port << "\n";
            return 2;
        }
        return run_http_server(engine, opts);
    }

    std::vector<clairvoyance::decision_request> reqs;
    bool is_systemone = false;
    if (!build_cli_requests(opts, reqs, is_systemone, err)) {
        std::cerr << "Invalid request: " << err << "\n";
        return 2;
    }

    if (opts.verify_restoration) {
        json report;
        if (!engine.verify_restoration(reqs[0], report, err)) {
            std::cerr << "Restoration check error: " << err << "\n";
            return 1;
        }
        const int rc = emit_json(report);
        return (rc == 0 && report.value("passed", false)) ? 0 : 1;
    }

    if (opts.verify_prefix_cache) {
        json report;
        if (!engine.verify_prefix_cache(reqs, report, err)) {
            std::cerr << "Prefix cache check error: " << err << "\n";
            return 1;
        }
        const int rc = emit_json(report);
        return (rc == 0 && report.value("passed", false)) ? 0 : 1;
    }

    std::vector<clairvoyance::decision_readout> readouts;
    std::vector<eval_metrics> metrics_list;
    if (!engine.evaluate_requests(reqs, readouts, metrics_list, err, opts.prefix_cache)) {
        std::cerr << "Evaluation error: " << err << "\n";
        return 1;
    }

    return emit_json(build_response_json(opts, readouts, metrics_list, is_systemone));
}
