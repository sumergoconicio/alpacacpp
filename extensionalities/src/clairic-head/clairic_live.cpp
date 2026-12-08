/*
 * File: tools/clairic-head/clairic_live.cpp
 * Purpose: Live Q8_0 GGUF backbone + native C++ ggml Clairic Flash companion head
 *          executable (`llama-clairic-live`) for Stage 3B end-to-end verification.
 *
 * Connects the pinned `libllama` Qwen3.5 (`qwen35`) backbone directly to the
 * native `clairic-head` library on a single DGX Spark:
 *   1. Audits GGUF tokenizer parity against Cloudflare's frozen Stage 1 fixture.
 *   2. Runs a single live forward pass over `fixture.json::input_ids` with
 *      `LLAMA_POOLING_TYPE_NONE` (via either `llama_get_embeddings_ith` or
 *      `llama_get_embeddings_nextn_ith`) to extract exact post-`output_norm`
 *      FP32 hidden states `[seq_len, 4096]`.
 *   3. Executes the companion Clairic head GGUF (`f32` or `q8_0`) on CPU or CUDA
 *      using either:
 *        - Mode 1 (`safetensors`): zero-copy BF16 `lm_head.weight` from shard 1, or
 *        - Mode 2 (`backbone_gguf`): zero-copy reuse of the already-loaded
 *          backbone `output.weight` tensor via `alpaca_model_get_output_weight()`.
 *   4. Dumps exact hidden states, all 16 raw head outputs, named intermediates,
 *      and structured execution trace JSON (`trace.json` + `live_trace.json`).
 */

#include "alpaca_llama_bridge.h"
#include "clairic_head.h"
#include "llama.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

/**
 * Print command-line usage instructions to stderr.
 */
void print_usage(const char * prog) {
    std::cerr
        << "Usage: " << prog << " [options]\n"
        << "  --backbone <path>                 Live Q8_0 GGUF backbone model (required)\n"
        << "  --head <path>                     Companion Clairic head GGUF (required unless --skip-head / --vocab-only-tokenizer-check)\n"
        << "  --fixture <path>                  Stage 1 fixture.json with input_ids and parsed_layout (required)\n"
        << "  --lm-head-mode <mode>             safetensors | backbone_gguf (default: safetensors)\n"
        << "  --lm-head-safetensors <path>      Safetensors shard with BF16 lm_head.weight (required for safetensors mode)\n"
        << "  --lm-head-key <name>              Tensor key in safetensors (default: lm_head.weight)\n"
        << "  --lm-head-bf16                    Round slot_states to BF16 before vocab matmul\n"
        << "  --head-device <cpu|cuda>          ggml backend device for companion head (default: cpu)\n"
        << "  --n-gpu-layers <all|N>            Backbone GPU offload layers (default: all)\n"
        << "  --ctx-size <N>                    Backbone context size (default: 4096)\n"
        << "  --batch-size <N>                  Backbone logical batch size (default: 1024)\n"
        << "  --ubatch-size <N>                 Backbone physical ubatch size (default: 1024)\n"
        << "  --flash-attn <on|off|auto>        Flash attention mode (default: on)\n"
        << "  --threads <N>                     CPU thread count (default: 8)\n"
        << "  --extract-mode <embeddings|nextn> Hidden-state extraction API (default: embeddings)\n"
        << "  --check-tokenizer-json <path>     Write detailed tokenizer parity report JSON\n"
        << "  --vocab-only-tokenizer-check      Load vocab only (0 GPU memory), run tokenizer check, and exit\n"
        << "  --dump-hidden-states <path.bin>   Save exact [seq_len, 4096] FP32 hidden states\n"
        << "  --dump-outputs <dir>              Save raw outputs, intermediates, manifest.json, trace.json, live_trace.json\n"
        << "  --dump-intermediates              Also dump all 51 named intermediate tensors\n"
        << "  --skip-head                       Extract/dump hidden states only without running head\n";
}

/**
 * Tokenize a UTF-8 string using `llama_tokenize` with explicit `add_special` and `parse_special` flags.
 */
std::vector<int32_t> tokenize_string(
    const struct llama_vocab * vocab,
    const std::string        & text,
    bool                       add_special,
    bool                       parse_special
) {
    if (text.empty()) {
        return {};
    }
    int32_t n = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        nullptr, 0, add_special, parse_special
    );
    if (n == INT32_MIN) {
        return {};
    }
    const int32_t cap = (n < 0) ? -n : n;
    std::vector<llama_token> toks(static_cast<size_t>(cap));
    int32_t got = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        toks.data(), cap, add_special, parse_special
    );
    if (got < 0) {
        return {};
    }
    toks.resize(static_cast<size_t>(got));
    std::vector<int32_t> out(toks.begin(), toks.end());
    return out;
}

/**
 * Convert a single token ID to its rendered UTF-8 piece string (with special tokens enabled).
 */
std::string token_to_piece_str(const struct llama_vocab * vocab, int32_t token_id) {
    char buf[256];
    int32_t n = llama_token_to_piece(vocab, static_cast<llama_token>(token_id), buf, sizeof(buf), 0, true);
    if (n < 0) {
        std::string big(static_cast<size_t>(-n), '\0');
        int32_t n2 = llama_token_to_piece(vocab, static_cast<llama_token>(token_id), big.data(), -n, 0, true);
        if (n2 > 0) {
            big.resize(static_cast<size_t>(n2));
            return big;
        }
        return "";
    }
    return std::string(buf, static_cast<size_t>(n));
}

/**
 * Run comprehensive tokenizer parity checks between the loaded GGUF vocab and Stage 1 fixture.json.
 */
json run_tokenizer_parity_check(
    const struct llama_model * model,
    const json               & fixture_json,
    const std::string        & backbone_path
) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const std::vector<int32_t> ref_ids = fixture_json.at("input_ids").get<std::vector<int32_t>>();
    const std::vector<std::string> ref_tokens = fixture_json.at("decoded_tokens").get<std::vector<std::string>>();
    const std::string input_text = fixture_json.at("input_text").get<std::string>();
    const auto & pl = fixture_json.at("parsed_layout");
    const int64_t doc_start = pl.at("start").get<int64_t>();
    const int64_t doc_stop  = pl.at("stop").get<int64_t>();

    // 1. Compare raw invoice document text against fixture input_ids[start:stop]
    const std::vector<int32_t> doc_ref_ids(ref_ids.begin() + doc_start, ref_ids.begin() + doc_stop);
    const std::vector<int32_t> doc_gguf_ids = tokenize_string(vocab, input_text, false, true);
    const bool doc_exact_match = (doc_ref_ids == doc_gguf_ids);

    // 2. Compare special & control tokens
    json special_checks = json::object();
    bool all_special_match = true;
    const auto & ref_specials = fixture_json.at("tokenizer").at("special_token_ids");
    for (auto it = ref_specials.begin(); it != ref_specials.end(); ++it) {
        const std::string key = it.key();
        const int32_t expected_id = it.value().get<int32_t>();
        const std::string literal = (key == "\\n") ? std::string("\n") : key;
        const std::vector<int32_t> got = tokenize_string(vocab, literal, false, true);
        const bool match = (got.size() == 1 && got[0] == expected_id);
        if (!match) all_special_match = false;
        special_checks[key] = {
            { "expected_id", expected_id },
            { "gguf_ids", got },
            { "piece_for_expected_id", token_to_piece_str(vocab, expected_id) },
            { "exact_match", match }
        };
    }

    // 3. Compare pre-slot prompt prefix (tokens 0 .. first_slot_pos - 1, before repeated '_' slots)
    int64_t first_slot_pos = static_cast<int64_t>(ref_ids.size());
    if (pl.contains("slots") && !pl.at("slots").empty() && !pl.at("slots")[0].empty()) {
        first_slot_pos = pl.at("slots")[0][0].get<int64_t>();
    }
    std::string prefix_text;
    for (int64_t i = 0; i < first_slot_pos; ++i) {
        prefix_text += ref_tokens[static_cast<size_t>(i)];
    }
    const std::vector<int32_t> prefix_ref_ids(ref_ids.begin(), ref_ids.begin() + first_slot_pos);
    const std::vector<int32_t> prefix_gguf_ids = tokenize_string(vocab, prefix_text, false, true);
    const bool prefix_exact_match = (prefix_ref_ids == prefix_gguf_ids);

    json prefix_mismatches = json::array();
    if (!prefix_exact_match) {
        const size_t lim = std::min(prefix_ref_ids.size(), prefix_gguf_ids.size());
        for (size_t i = 0; i < lim && prefix_mismatches.size() < 20; ++i) {
            if (prefix_ref_ids[i] != prefix_gguf_ids[i]) {
                prefix_mismatches.push_back({
                    { "index", i },
                    { "ref_id", prefix_ref_ids[i] },
                    { "gguf_id", prefix_gguf_ids[i] },
                    { "ref_piece", ref_tokens[i] },
                    { "gguf_piece", token_to_piece_str(vocab, prefix_gguf_ids[i]) }
                });
            }
        }
    }

    // 4. Compare full joined string (documents BPE merging of consecutive '_' answer-slot tokens vs ID-level slot injection)
    std::string full_joined;
    for (const auto & s : ref_tokens) {
        full_joined += s;
    }
    const std::vector<int32_t> full_gguf_ids = tokenize_string(vocab, full_joined, false, true);

    // 5. Compare per-token llama_token_to_piece against fixture decoded_tokens for all 743 IDs
    int piece_matches = 0;
    json piece_mismatches = json::array();
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        const std::string p = token_to_piece_str(vocab, ref_ids[i]);
        if (p == ref_tokens[i]) {
            ++piece_matches;
        } else if (piece_mismatches.size() < 20) {
            piece_mismatches.push_back({
                { "index", i },
                { "token_id", ref_ids[i] },
                { "fixture_piece", ref_tokens[i] },
                { "gguf_piece", p }
            });
        }
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));

    return json{
        { "backbone_path", backbone_path },
        { "backbone_arch", std::string(arch_buf) },
        { "gguf_vocab_n_tokens", llama_vocab_n_tokens(vocab) },
        { "gguf_eos_token_id", llama_vocab_eos(vocab) },
        { "gguf_bos_token_id", llama_vocab_bos(vocab) },
        { "gguf_pad_token_id", llama_vocab_pad(vocab) },
        { "fixture_sequence_length", ref_ids.size() },
        { "input_text_document_span", {
            { "doc_start", doc_start },
            { "doc_stop", doc_stop },
            { "ref_len", doc_ref_ids.size() },
            { "gguf_len", doc_gguf_ids.size() },
            { "exact_match", doc_exact_match }
        }},
        { "pre_slot_prompt_prefix", {
            { "first_slot_pos", first_slot_pos },
            { "ref_len", prefix_ref_ids.size() },
            { "gguf_len", prefix_gguf_ids.size() },
            { "exact_match", prefix_exact_match },
            { "first_mismatches", prefix_mismatches }
        }},
        { "full_joined_string_note", {
            { "ref_len", ref_ids.size() },
            { "gguf_raw_tokenize_len", full_gguf_ids.size() },
            { "exact_match_raw_joined", full_gguf_ids == ref_ids },
            { "explanation", "Cloudflare encode_record injects repeated '_' answer-slot tokens directly at the token-ID level (e.g., [62]*80); raw string tokenization merges consecutive underscores into multi-underscore BPE tokens, so live execution feeds exact IDs or injects slot IDs after segment tokenization." }
        }},
        { "special_tokens", {
            { "all_exact_match", all_special_match },
            { "checks", special_checks }
        }},
        { "per_token_piece_check", {
            { "total_tokens", ref_ids.size() },
            { "exact_matches", piece_matches },
            { "all_exact_match", piece_matches == static_cast<int>(ref_ids.size()) },
            { "mismatches", piece_mismatches }
        }}
    };
}

/**
 * Compute summary statistics and SHA-256 over extracted FP32 hidden states [seq_len, n_embd].
 */
json summarize_hidden_states(const std::vector<float> & states, int64_t seq_len, int64_t n_embd) {
    int64_t nonfinite = 0;
    double sum = 0.0;
    double sum_sq = 0.0;
    float min_v = std::numeric_limits<float>::infinity();
    float max_v = -std::numeric_limits<float>::infinity();
    for (float v : states) {
        if (!std::isfinite(v)) {
            ++nonfinite;
            continue;
        }
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        sum += static_cast<double>(v);
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double n = static_cast<double>(states.size() - static_cast<size_t>(nonfinite));
    const double mean = n > 0.0 ? sum / n : 0.0;
    const double var  = n > 0.0 ? std::max(0.0, sum_sq / n - mean * mean) : 0.0;

    double norm_min = std::numeric_limits<double>::infinity();
    double norm_max = -std::numeric_limits<double>::infinity();
    double norm_sum = 0.0;
    double rms_sum  = 0.0;
    for (int64_t r = 0; r < seq_len; ++r) {
        double r_sq = 0.0;
        const float * row = states.data() + r * n_embd;
        for (int64_t c = 0; c < n_embd; ++c) {
            r_sq += static_cast<double>(row[c]) * static_cast<double>(row[c]);
        }
        const double l2 = std::sqrt(r_sq);
        const double rms = std::sqrt(r_sq / static_cast<double>(n_embd));
        if (l2 < norm_min) norm_min = l2;
        if (l2 > norm_max) norm_max = l2;
        norm_sum += l2;
        rms_sum  += rms;
    }

    return json{
        { "shape", { seq_len, n_embd } },
        { "numel", states.size() },
        { "nbytes", states.size() * sizeof(float) },
        { "nonfinite_count", nonfinite },
        { "all_finite", nonfinite == 0 },
        { "min", min_v },
        { "max", max_v },
        { "mean", mean },
        { "std", std::sqrt(var) },
        { "row_l2_norm_min", norm_min },
        { "row_l2_norm_mean", norm_sum / static_cast<double>(seq_len) },
        { "row_l2_norm_max", norm_max },
        { "row_rms_mean", rms_sum / static_cast<double>(seq_len) },
        { "sha256", clairic::clairic_sha256_bytes(states.data(), states.size() * sizeof(float)) }
    };
}

} // namespace

int main(int argc, char ** argv) {
    std::string backbone_path;
    std::string head_path;
    std::string fixture_path;
    std::string lm_head_mode = "safetensors";
    std::string lm_head_safetensors;
    std::string lm_head_key = "lm_head.weight";
    std::string head_device = "cpu";
    std::string extract_mode = "embeddings";
    std::string check_tokenizer_json;
    std::string dump_hidden_path;
    std::string dump_outputs_dir;
    std::string flash_attn_str = "on";
    int32_t n_gpu_layers = 999;
    uint32_t ctx_size = 4096;
    uint32_t batch_size = 1024;
    uint32_t ubatch_size = 1024;
    int32_t n_threads = 8;
    bool lm_head_bf16 = false;
    bool dump_intermediates = false;
    bool skip_head = false;
    bool vocab_only_tokenizer_check = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                std::exit(2);
            }
            return std::string(argv[++i]);
        };
        if (arg == "--backbone") {
            backbone_path = next_val("--backbone");
        } else if (arg == "--head") {
            head_path = next_val("--head");
        } else if (arg == "--fixture") {
            fixture_path = next_val("--fixture");
        } else if (arg == "--lm-head-mode") {
            lm_head_mode = next_val("--lm-head-mode");
        } else if (arg == "--lm-head-safetensors") {
            lm_head_safetensors = next_val("--lm-head-safetensors");
        } else if (arg == "--lm-head-key") {
            lm_head_key = next_val("--lm-head-key");
        } else if (arg == "--lm-head-bf16") {
            lm_head_bf16 = true;
        } else if (arg == "--head-device") {
            head_device = next_val("--head-device");
        } else if (arg == "--n-gpu-layers") {
            std::string v = next_val("--n-gpu-layers");
            n_gpu_layers = (v == "all" || v == "ALL") ? 999 : std::atoi(v.c_str());
        } else if (arg == "--ctx-size") {
            ctx_size = static_cast<uint32_t>(std::stoul(next_val("--ctx-size")));
        } else if (arg == "--batch-size") {
            batch_size = static_cast<uint32_t>(std::stoul(next_val("--batch-size")));
        } else if (arg == "--ubatch-size") {
            ubatch_size = static_cast<uint32_t>(std::stoul(next_val("--ubatch-size")));
        } else if (arg == "--flash-attn") {
            flash_attn_str = next_val("--flash-attn");
        } else if (arg == "--threads") {
            n_threads = std::atoi(next_val("--threads").c_str());
        } else if (arg == "--extract-mode") {
            extract_mode = next_val("--extract-mode");
        } else if (arg == "--check-tokenizer-json") {
            check_tokenizer_json = next_val("--check-tokenizer-json");
        } else if (arg == "--vocab-only-tokenizer-check") {
            vocab_only_tokenizer_check = true;
        } else if (arg == "--dump-hidden-states") {
            dump_hidden_path = next_val("--dump-hidden-states");
        } else if (arg == "--dump-outputs") {
            dump_outputs_dir = next_val("--dump-outputs");
        } else if (arg == "--dump-intermediates") {
            dump_intermediates = true;
        } else if (arg == "--skip-head") {
            skip_head = true;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (backbone_path.empty() || fixture_path.empty()) {
        std::cerr << "Error: --backbone and --fixture are required.\n";
        print_usage(argv[0]);
        return 2;
    }
    if (!vocab_only_tokenizer_check && !skip_head && (head_path.empty() || dump_outputs_dir.empty())) {
        std::cerr << "Error: --head and --dump-outputs are required unless --skip-head or --vocab-only-tokenizer-check is set.\n";
        return 2;
    }
    if (extract_mode != "embeddings" && extract_mode != "nextn") {
        std::cerr << "Error: --extract-mode must be 'embeddings' or 'nextn'\n";
        return 2;
    }
    if (lm_head_mode != "safetensors" && lm_head_mode != "backbone_gguf") {
        std::cerr << "Error: --lm-head-mode must be 'safetensors' or 'backbone_gguf'\n";
        return 2;
    }
    if (!vocab_only_tokenizer_check && !skip_head && lm_head_mode == "safetensors" && lm_head_safetensors.empty()) {
        std::cerr << "Error: --lm-head-safetensors is required for --lm-head-mode safetensors\n";
        return 2;
    }

    // Parse Stage 1 fixture.json
    json fixture_json;
    {
        std::ifstream in(fixture_path);
        if (!in) {
            std::cerr << "Failed to open fixture JSON: " << fixture_path << "\n";
            return 1;
        }
        in >> fixture_json;
    }
    std::string err;
    clairic::clairic_head_layout layout;
    int64_t fixture_seq_len = 0;
    int64_t fixture_hidden_size = 0;
    if (!clairic::clairic_load_layout_from_fixture_json(fixture_path, &layout, &fixture_seq_len, &fixture_hidden_size, &err)) {
        std::cerr << "Fixture layout error: " << err << "\n";
        return 1;
    }
    const std::vector<int32_t> input_ids = fixture_json.at("input_ids").get<std::vector<int32_t>>();
    if (static_cast<int64_t>(input_ids.size()) != fixture_seq_len) {
        std::cerr << "Fixture input_ids length mismatch\n";
        return 1;
    }

    const auto t_prog_start = std::chrono::steady_clock::now();
    llama_backend_init();

    // Load backbone model
    const auto t_model_0 = std::chrono::steady_clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = vocab_only_tokenizer_check ? 0 : n_gpu_layers;
    mparams.vocab_only   = vocab_only_tokenizer_check;
    llama_model * model = llama_model_load_from_file(backbone_path.c_str(), mparams);
    if (!model) {
        std::cerr << "Failed to load backbone model: " << backbone_path << "\n";
        llama_backend_free();
        return 1;
    }
    const double backbone_load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_model_0
    ).count();

    // Always run tokenizer parity check
    const json tok_report = run_tokenizer_parity_check(model, fixture_json, backbone_path);
    if (!check_tokenizer_json.empty()) {
        fs::path outp(check_tokenizer_json);
        if (outp.has_parent_path()) {
            fs::create_directories(outp.parent_path());
        }
        std::ofstream out(check_tokenizer_json);
        out << tok_report.dump(2) << "\n";
    }

    if (vocab_only_tokenizer_check) {
        std::cout << "llama-clairic-live tokenizer check OK\n"
                  << "  doc_span_exact_match:   " << (tok_report["input_text_document_span"]["exact_match"].get<bool>() ? "true" : "false") << "\n"
                  << "  prefix_exact_match:     " << (tok_report["pre_slot_prompt_prefix"]["exact_match"].get<bool>() ? "true" : "false") << "\n"
                  << "  special_tokens_match:   " << (tok_report["special_tokens"]["all_exact_match"].get<bool>() ? "true" : "false") << "\n"
                  << "  per_token_piece_match:  " << tok_report["per_token_piece_check"]["exact_matches"].get<int>()
                  << "/" << tok_report["per_token_piece_check"]["total_tokens"].get<int>() << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // Verify backbone dimensions and output weight tensor
    const int64_t n_embd = llama_model_n_embd_out(model);
    if (n_embd != fixture_hidden_size) {
        std::cerr << "Backbone n_embd_out (" << n_embd << ") != fixture hidden_size (" << fixture_hidden_size << ")\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    struct ggml_tensor * out_w = alpaca_model_get_output_weight(model);
    if (!out_w) {
        std::cerr << "alpaca_model_get_output_weight returned nullptr\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Initialize backbone context
    const auto t_ctx_0 = std::chrono::steady_clock::now();
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = ctx_size;
    cparams.n_batch         = std::max<uint32_t>(batch_size, static_cast<uint32_t>(fixture_seq_len));
    cparams.n_ubatch        = std::max<uint32_t>(ubatch_size, static_cast<uint32_t>(fixture_seq_len));
    cparams.n_seq_max       = 1;
    cparams.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    if (flash_attn_str == "on" || flash_attn_str == "enabled" || flash_attn_str == "1") {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    } else if (flash_attn_str == "off" || flash_attn_str == "disabled" || flash_attn_str == "0") {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    } else {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    }

    if (extract_mode == "embeddings") {
        cparams.embeddings    = true;
        cparams.n_outputs_max = static_cast<uint32_t>(fixture_seq_len);
    } else {
        cparams.embeddings    = false;
        cparams.n_outputs_max = 1;
    }

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::cerr << "Failed to create llama_context\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (extract_mode == "embeddings") {
        llama_set_embeddings(ctx, true);
    } else {
#if defined(ALPACA_HAS_EMBEDDINGS_NEXTN) && ALPACA_HAS_EMBEDDINGS_NEXTN
        llama_set_embeddings_nextn(ctx, true, /*masked=*/false);
#else
        std::cerr << "Error: --extract-mode nextn is not supported by this llama.cpp flavor; use --extract-mode embeddings\n";
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 2;
#endif
    }
    const double ctx_init_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_ctx_0
    ).count();

    // Build single-sequence batch with exact input_ids and positions 0..seq_len-1
    const auto t_decode_0 = std::chrono::steady_clock::now();
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::cerr << "llama_batch_ext_init failed\n";
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    for (int64_t i = 0; i < fixture_seq_len; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, 0, static_cast<llama_token>(input_ids[static_cast<size_t>(i)]));
        if (idx < 0) {
            std::cerr << "llama_batch_ext_add_token failed at i=" << i << " code=" << idx << "\n";
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        const llama_pos pos = static_cast<llama_pos>(i);
        llama_batch_ext_set_pos(batch, idx, &pos);
        if (extract_mode == "embeddings") {
            llama_batch_ext_set_output_embd(batch, idx, true);
        } else {
            llama_batch_ext_set_output_logits(batch, idx, (i == fixture_seq_len - 1));
        }
    }

    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        std::cerr << "llama_process(DECODE) failed with code " << rc << "\n";
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_synchronize(ctx);
    const double backbone_decode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_decode_0
    ).count();

    // Copy out exact [seq_len, n_embd] FP32 hidden states in row order 0..seq_len-1
    std::vector<float> hidden_states(static_cast<size_t>(fixture_seq_len * n_embd));
    for (int64_t i = 0; i < fixture_seq_len; ++i) {
        const float * row = nullptr;
        if (extract_mode == "embeddings") {
            row = llama_get_embeddings_ith(ctx, static_cast<int32_t>(i));
        } else {
#if defined(ALPACA_HAS_EMBEDDINGS_NEXTN) && ALPACA_HAS_EMBEDDINGS_NEXTN
            row = llama_get_embeddings_nextn_ith(ctx, static_cast<int32_t>(i));
#endif
        }
        if (!row) {
            std::cerr << "Null hidden state row at i=" << i << " (extract_mode=" << extract_mode << ")\n";
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::memcpy(
            hidden_states.data() + static_cast<size_t>(i * n_embd),
            row,
            static_cast<size_t>(n_embd) * sizeof(float)
        );
    }
    llama_batch_ext_free(batch);

    // Free backbone KV/compute context BEFORE loading head if not needed?
    // Keep model alive for Mode 2 (model->output lives on model, NOT ctx!), and free ctx right now to reclaim compute/KV VRAM!
    llama_free(ctx);
    ctx = nullptr;

    const json hidden_summary = summarize_hidden_states(hidden_states, fixture_seq_len, n_embd);
    if (!hidden_summary.at("all_finite").get<bool>()) {
        std::cerr << "ERROR: Non-finite hidden states detected (" << hidden_summary.at("nonfinite_count") << ")\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (!dump_hidden_path.empty()) {
        fs::path hp(dump_hidden_path);
        if (hp.has_parent_path()) {
            fs::create_directories(hp.parent_path());
        }
        std::ofstream hout(dump_hidden_path, std::ios::binary);
        hout.write(
            reinterpret_cast<const char *>(hidden_states.data()),
            static_cast<std::streamsize>(hidden_states.size() * sizeof(float))
        );
        if (!hout) {
            std::cerr << "Failed writing hidden states binary: " << dump_hidden_path << "\n";
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    char arch_buf[128] = {0};
    llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
    char model_name_buf[256] = {0};
    llama_model_meta_val_str(model, "general.name", model_name_buf, sizeof(model_name_buf));
    const uint64_t backbone_file_bytes = fs::file_size(backbone_path);

    json backbone_meta = {
        { "path", backbone_path },
        { "file_bytes", backbone_file_bytes },
        { "architecture", std::string(arch_buf) },
        { "general_name", std::string(model_name_buf) },
        { "n_embd_out", n_embd },
        { "n_layer", llama_model_n_layer(model) },
        { "n_vocab", llama_vocab_n_tokens(llama_model_get_vocab(model)) },
        { "n_gpu_layers", n_gpu_layers },
        { "ctx_size", ctx_size },
        { "batch_size", batch_size },
        { "ubatch_size", ubatch_size },
        { "flash_attn", flash_attn_str },
        { "extract_mode", extract_mode },
        { "output_weight_tensor", {
            { "name", out_w->name[0] ? std::string(out_w->name) : std::string("output.weight") },
            { "ne", { out_w->ne[0], out_w->ne[1] } },
            { "ggml_type", std::string(ggml_type_name(out_w->type)) },
            { "nbytes", ggml_nbytes(out_w) },
            { "buffer_name", out_w->buffer ? std::string(ggml_backend_buffer_name(out_w->buffer)) : std::string("none") },
            { "tied_to_token_embd", std::string(out_w->name) == "token_embd.weight" }
        }}
    };

    if (skip_head) {
        if (!dump_outputs_dir.empty()) {
            fs::create_directories(dump_outputs_dir);
            json lt = {
                { "schema_version", "clairic_live_trace/v1" },
                { "skip_head", true },
                { "backbone", backbone_meta },
                { "hidden_states", hidden_summary },
                { "hidden_states_path", dump_hidden_path },
                { "tokenizer_parity", tok_report },
                { "timings_ms", {
                    { "backbone_load_ms", backbone_load_ms },
                    { "ctx_init_ms", ctx_init_ms },
                    { "backbone_decode_ms", backbone_decode_ms },
                    { "total_ms", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_prog_start).count() }
                }}
            };
            std::ofstream out(fs::path(dump_outputs_dir) / "live_trace.json");
            out << lt.dump(2) << "\n";
        }
        std::cout << "llama-clairic-live (skip-head) OK\n"
                  << "  extract_mode:  " << extract_mode << "\n"
                  << "  hidden_shape:  [" << fixture_seq_len << ", " << n_embd << "]\n"
                  << "  hidden_sha256: " << hidden_summary["sha256"].get<std::string>() << "\n"
                  << "  row_l2_mean:   " << hidden_summary["row_l2_norm_mean"].get<double>() << "\n"
                  << "  decode_ms:     " << backbone_decode_ms << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    // Load companion Clairic head GGUF
    const auto t_head_load_0 = std::chrono::steady_clock::now();
    clairic::clairic_head_model head_model;
    if (!head_model.load(head_path, head_device, n_threads, &err)) {
        std::cerr << "Companion head GGUF load error: " << err << "\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    const double head_load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_head_load_0
    ).count();

    // Configure vocabulary projection source
    clairic::clairic_lm_head_view lm_view;
    if (lm_head_mode == "safetensors") {
        if (!clairic::clairic_load_lm_head_safetensors(lm_head_safetensors, lm_head_key, &lm_view, &err)) {
            std::cerr << "lm_head safetensors load error: " << err << "\n";
            head_model.unload();
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    } else {
        lm_view.path        = backbone_path;
        lm_view.tensor_key  = out_w->name[0] ? std::string(out_w->name) : std::string("output.weight");
        lm_view.vocab_size  = out_w->ne[1];
        lm_view.hidden_size = out_w->ne[0];
        lm_view.is_bf16     = false;
        lm_view.data_nbytes = ggml_nbytes(out_w);
        lm_view.ggml_weight = out_w;
    }

    // Run native Clairic head forward pass on live hidden states
    clairic::clairic_head_outputs outputs;
    if (!head_model.forward(
            hidden_states.data(), fixture_seq_len, n_embd, layout,
            &lm_view, lm_head_bf16, dump_intermediates, &outputs, &err)) {
        std::cerr << "Clairic head forward error: " << err << "\n";
        clairic::clairic_free_lm_head_view(&lm_view);
        head_model.unload();
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    if (!clairic::clairic_dump_outputs(dump_outputs_dir, outputs, dump_intermediates, &err)) {
        std::cerr << "Output dump error: " << err << "\n";
        clairic::clairic_free_lm_head_view(&lm_view);
        head_model.unload();
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const double total_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_prog_start
    ).count();

    int q8_ops = 0, f32_ops = 0;
    for (const auto & op : outputs.trace.mul_mat_ops) {
        if (op.native_q8_0) ++q8_ops; else ++f32_ops;
    }

    json live_trace = {
        { "schema_version", "clairic_live_trace/v1" },
        { "backbone", backbone_meta },
        { "companion_head", {
            { "gguf_path", outputs.trace.gguf_path },
            { "gguf_sha256", outputs.trace.gguf_sha256 },
            { "precision_profile", outputs.trace.precision_profile },
            { "device_requested", outputs.trace.device_requested },
            { "backend_name", outputs.trace.backend_name },
            { "tensor_count", outputs.trace.tensor_count },
            { "q8_tensor_count", outputs.trace.q8_tensor_count },
            { "f32_tensor_count", outputs.trace.f32_tensor_count },
            { "mul_mat_total", outputs.trace.mul_mat_ops.size() },
            { "mul_mat_native_q8_0", q8_ops },
            { "mul_mat_f32", f32_ops }
        }},
        { "lm_head_source", {
            { "cli_mode", lm_head_mode },
            { "trace_mode", outputs.trace.lm_head_mode },
            { "path", outputs.trace.lm_head_path },
            { "tensor_name", outputs.trace.lm_head_tensor_name },
            { "tensor_dtype", outputs.trace.lm_head_tensor_dtype },
            { "buffer_name", outputs.trace.lm_head_buffer_name },
            { "vocab_size", outputs.trace.lm_head_vocab_size },
            { "hidden_size", outputs.trace.lm_head_hidden_size },
            { "bf16_input_rounding", lm_head_bf16 }
        }},
        { "head_path_taken", {
            { "readout", head_model.config().readout },
            { "route_layers", head_model.config().route_layers },
            { "answer_slots_enabled", head_model.config().answer_slots },
            { "field_names", layout.field_names },
            { "field_kinds", layout.kinds },
            { "slot_fields", layout.slot_fields },
            { "raw_output_count", outputs.raw_f32.size() + outputs.raw_i64.size() },
            { "intermediates_count", outputs.intermediates_f32.size() }
        }},
        { "hidden_states", hidden_summary },
        { "hidden_states_path", dump_hidden_path },
        { "tokenizer_parity", tok_report },
        { "timings_ms", {
            { "backbone_load_ms", backbone_load_ms },
            { "ctx_init_ms", ctx_init_ms },
            { "backbone_decode_ms", backbone_decode_ms },
            { "head_load_ms", head_load_ms },
            { "head_forward_states_ms", outputs.trace.forward_states_ms },
            { "head_answer_slot_states_ms", outputs.trace.answer_slot_states_ms },
            { "head_read_slots_ms", outputs.trace.read_slots_ms },
            { "head_total_ms", outputs.trace.total_ms },
            { "end_to_end_ms", total_ms }
        }}
    };
    {
        std::ofstream lt_out(fs::path(dump_outputs_dir) / "live_trace.json");
        lt_out << live_trace.dump(2) << "\n";
    }

    clairic::clairic_free_lm_head_view(&lm_view);
    head_model.unload();
    llama_model_free(model);
    llama_backend_free();

    std::cout << "llama-clairic-live OK\n"
              << "  backbone:          " << backbone_path << " (" << arch_buf << ")\n"
              << "  extract_mode:      " << extract_mode << "\n"
              << "  hidden_sha256:     " << hidden_summary["sha256"].get<std::string>() << "\n"
              << "  head_gguf:         " << outputs.trace.gguf_path << " (" << outputs.trace.precision_profile << ")\n"
              << "  head_gguf_sha256:  " << outputs.trace.gguf_sha256 << "\n"
              << "  head_backend:      " << outputs.trace.backend_name << "\n"
              << "  lm_head_mode:      " << outputs.trace.lm_head_mode << " (" << outputs.trace.lm_head_tensor_name
              << ", " << outputs.trace.lm_head_tensor_dtype << ", buf=" << outputs.trace.lm_head_buffer_name << ")\n"
              << "  timings_ms:        backbone_decode=" << backbone_decode_ms
              << " head_total=" << outputs.trace.total_ms
              << " end_to_end=" << total_ms << "\n"
              << "  out_dir:           " << dump_outputs_dir << "\n";
    return 0;
}
