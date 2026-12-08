#include "clairvoyance_decisions.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>

namespace clairvoyance {

namespace {

void set_err(std::string * err, const std::string & msg) {
    if (err != nullptr) {
        *err = msg;
    }
}

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::char_traits<char>::length(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool is_hex_sha256_or_empty(const std::string & s) {
    if (s.empty()) {
        return true;
    }
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!std::isxdigit(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    return true;
}

std::string infer_kind_from_mime(const std::string & mime) {
    const std::string low = to_lower_ascii(mime);
    if (starts_with(low, "image/")) {
        return "image";
    }
    if (starts_with(low, "audio/")) {
        return "audio";
    }
    if (starts_with(low, "video/")) {
        return "video";
    }
    return "";
}

bool check_media_budget(
    const std::vector<media_input> & media,
    size_t                         & total_bytes,
    const media_input              & candidate,
    std::string                    * err
) {
    if (media.size() >= kMaxMediaPerRequest) {
        set_err(err, "too many media attachments (max " + std::to_string(kMaxMediaPerRequest) + ")");
        return false;
    }
    if (candidate.is_inline_bytes) {
        if (candidate.bytes.size() > kMaxMediaTotalBytes ||
            total_bytes > kMaxMediaTotalBytes - candidate.bytes.size()) {
            set_err(err, "total decoded media size exceeds 48 MiB limit");
            return false;
        }
        total_bytes += candidate.bytes.size();
    }
    return true;
}

bool append_media_from_array(
    const nlohmann::json     & arr,
    const std::string        & hint_kind,
    bool                       allow_local_paths,
    std::vector<media_input> & media,
    size_t                   & total_bytes,
    std::string              * err
) {
    if (!arr.is_array()) {
        set_err(err, "media field must be an array");
        return false;
    }
    for (const auto & item : arr) {
        std::string val;
        bool force_b64 = false;
        if (item.is_string()) {
            val = item.get<std::string>();
        } else if (item.is_object()) {
            if (item.contains("url")) {
                if (!item.at("url").is_string()) {
                    set_err(err, "media entry url must be a string");
                    return false;
                }
                val = item.at("url").get<std::string>();
            } else if (item.contains("data")) {
                if (!item.at("data").is_string()) {
                    set_err(err, "media entry data must be a string");
                    return false;
                }
                val = item.at("data").get<std::string>();
                force_b64 = !starts_with(val, "data:");
            } else if (item.contains("path")) {
                if (!item.at("path").is_string()) {
                    set_err(err, "media entry path must be a string");
                    return false;
                }
                val = item.at("path").get<std::string>();
            } else {
                set_err(err, "media entry object must provide url, data, or path");
                return false;
            }
        } else {
            set_err(err, "media entry must be a string or object");
            return false;
        }

        media_input parsed;
        if (!parse_media_input(val, hint_kind, allow_local_paths, parsed, err, force_b64)) {
            return false;
        }
        if (!check_media_budget(media, total_bytes, parsed, err)) {
            return false;
        }
        media.push_back(std::move(parsed));
    }
    return true;
}

// Single safe extractor for OpenAI image_url, input_audio, and video_url parts.
bool try_extract_openai_media_part(
    const nlohmann::json     & part,
    bool                       allow_local_paths,
    std::vector<media_input> & media,
    size_t                   & total_bytes,
    bool                     & handled,
    std::string              * err
) {
    handled = false;
    if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
        return true;
    }

    const std::string ptype = part.at("type").get<std::string>();
    std::string val;
    std::string hint;
    bool force_b64 = false;

    if (ptype == "image_url") {
        if (!part.contains("image_url")) {
            set_err(err, "image_url part requires an \"image_url\" field");
            return false;
        }
        const auto & iu = part.at("image_url");
        if (iu.is_string()) {
            val = iu.get<std::string>();
        } else if (iu.is_object() && iu.contains("url") && iu.at("url").is_string()) {
            val = iu.at("url").get<std::string>();
        } else {
            set_err(err, "image_url must be a string or an object with a string \"url\"");
            return false;
        }
        hint = "image";
    } else if (ptype == "input_audio") {
        if (!part.contains("input_audio")) {
            set_err(err, "input_audio part requires an \"input_audio\" field");
            return false;
        }
        const auto & ia = part.at("input_audio");
        if (ia.is_string()) {
            val = ia.get<std::string>();
            force_b64 = !starts_with(val, "data:");
        } else if (ia.is_object()) {
            if (ia.contains("data")) {
                if (!ia.at("data").is_string()) {
                    set_err(err, "input_audio.data must be a base64 string");
                    return false;
                }
                val = ia.at("data").get<std::string>();
                force_b64 = !starts_with(val, "data:");
            } else if (ia.contains("url")) {
                if (!ia.at("url").is_string()) {
                    set_err(err, "input_audio.url must be a string");
                    return false;
                }
                val = ia.at("url").get<std::string>();
            } else {
                set_err(err, "input_audio object requires string \"data\" or \"url\"");
                return false;
            }
        } else {
            set_err(err, "input_audio must be a string or object");
            return false;
        }
        hint = "audio";
    } else if (ptype == "video_url") {
        if (!part.contains("video_url")) {
            set_err(err, "video_url part requires a \"video_url\" field");
            return false;
        }
        const auto & vu = part.at("video_url");
        if (vu.is_string()) {
            val = vu.get<std::string>();
        } else if (vu.is_object() && vu.contains("url") && vu.at("url").is_string()) {
            val = vu.at("url").get<std::string>();
        } else {
            set_err(err, "video_url must be a string or an object with a string \"url\"");
            return false;
        }
        hint = "video";
    } else {
        return true;
    }

    media_input parsed;
    if (!parse_media_input(val, hint, allow_local_paths, parsed, err, force_b64)) {
        return false;
    }
    if (!check_media_budget(media, total_bytes, parsed, err)) {
        return false;
    }
    media.push_back(std::move(parsed));
    handled = true;
    return true;
}

bool filter_content_parts_array(
    const nlohmann::json     & parts,
    bool                       allow_local_paths,
    std::vector<media_input> & media,
    size_t                   & total_bytes,
    nlohmann::json           & cleaned_parts,
    bool                     & found_media,
    std::string              * err
) {
    cleaned_parts = nlohmann::json::array();
    for (const auto & part : parts) {
        bool handled = false;
        if (!try_extract_openai_media_part(part, allow_local_paths, media, total_bytes, handled, err)) {
            return false;
        }
        if (handled) {
            found_media = true;
            continue;
        }
        cleaned_parts.push_back(part);
    }
    return true;
}

bool extract_state_and_media(
    const nlohmann::json     & payload,
    bool                       allow_local_paths,
    std::string              & state_text,
    std::vector<media_input> & media,
    std::string              * err
) {
    size_t total_bytes = 0;

    // Top-level media aliases follow SemIf and upstream server-decision.cpp.
    const std::pair<const char *, const char *> top_fields[] = {
        { "files",  "" },
        { "images", "image" },
        { "audio",  "audio" },
        { "videos", "video" },
    };
    for (const auto & [field, hint] : top_fields) {
        if (payload.contains(field) && !payload.at(field).is_null()) {
            if (!append_media_from_array(payload.at(field), hint, allow_local_paths, media, total_bytes, err)) {
                return false;
            }
        }
    }

    if (!payload.contains("state") || payload.at("state").is_null()) {
        state_text.clear();
        return true;
    }

    const nlohmann::json & state = payload.at("state");
    if (state.is_string()) {
        state_text = state.get<std::string>();
        return true;
    }

    if (state.is_object()) {
        nlohmann::json cleaned = nlohmann::json::object();
        bool found_inline_media = false;
        for (const auto & [k, v] : state.items()) {
            if ((k == "images" || k == "audio" || k == "videos" || k == "files") && v.is_array()) {
                const std::string hint =
                    (k == "images") ? "image" :
                    (k == "audio")  ? "audio" :
                    (k == "videos") ? "video" : "";
                if (!append_media_from_array(v, hint, allow_local_paths, media, total_bytes, err)) {
                    return false;
                }
                found_inline_media = true;
            } else {
                cleaned[k] = v;
            }
        }

        if (cleaned.contains("messages") && cleaned.at("messages").is_array()) {
            nlohmann::json cleaned_msgs = nlohmann::json::array();
            for (const auto & msg : cleaned.at("messages")) {
                if (msg.is_object() && msg.contains("content") && msg.at("content").is_array()) {
                    nlohmann::json out_parts;
                    if (!filter_content_parts_array(
                            msg.at("content"), allow_local_paths, media, total_bytes, out_parts, found_inline_media, err)) {
                        return false;
                    }
                    nlohmann::json out_msg = msg;
                    out_msg["content"] = std::move(out_parts);
                    cleaned_msgs.push_back(std::move(out_msg));
                } else {
                    cleaned_msgs.push_back(msg);
                }
            }
            cleaned["messages"] = std::move(cleaned_msgs);
        }

        if (cleaned.empty() && found_inline_media) {
            state_text.clear();
        } else if (cleaned.size() == 1 && cleaned.contains("text") && cleaned.at("text").is_string() && found_inline_media) {
            state_text = cleaned.at("text").get<std::string>();
        } else {
            state_text = render_json_text(cleaned);
        }
        return true;
    }

    if (state.is_array()) {
        nlohmann::json cleaned = nlohmann::json::array();
        bool found_inline_media = false;
        for (const auto & elem : state) {
            bool handled = false;
            if (!try_extract_openai_media_part(elem, allow_local_paths, media, total_bytes, handled, err)) {
                return false;
            }
            if (handled) {
                found_inline_media = true;
                continue;
            }
            if (elem.is_object() && elem.contains("type") && elem.at("type").is_string() &&
                elem.at("type").get<std::string>() == "text" && elem.contains("text") && elem.at("text").is_string()) {
                cleaned.push_back(elem.at("text"));
                continue;
            }
            if (elem.is_object() && elem.contains("content") && elem.at("content").is_array()) {
                nlohmann::json out_parts;
                if (!filter_content_parts_array(
                        elem.at("content"), allow_local_paths, media, total_bytes, out_parts, found_inline_media, err)) {
                    return false;
                }
                nlohmann::json out_msg = elem;
                out_msg["content"] = std::move(out_parts);
                cleaned.push_back(std::move(out_msg));
                continue;
            }
            cleaned.push_back(elem);
        }
        if (cleaned.empty() && found_inline_media) {
            state_text.clear();
        } else if (cleaned.size() == 1 && cleaned[0].is_string() && found_inline_media) {
            state_text = cleaned[0].get<std::string>();
        } else {
            state_text = render_json_text(cleaned);
        }
        return true;
    }

    state_text = render_json_text(state);
    return true;
}

bool parse_optional_temperature(const nlohmann::json & obj, double & out_temp, std::string * err) {
    if (!obj.contains("temperature") || obj.at("temperature").is_null()) {
        return true;
    }
    if (!obj.at("temperature").is_number()) {
        set_err(err, "temperature must be a finite number > 0");
        return false;
    }
    const double t = obj.at("temperature").get<double>();
    if (!std::isfinite(t) || t <= 0.0) {
        set_err(err, "temperature must be a finite number > 0");
        return false;
    }
    out_temp = t;
    return true;
}

std::string canonical_noul_id(const std::string & label, size_t idx) {
    const std::string low = to_lower_ascii(trim_ascii(label));
    if (low == "true" || low == "yes") {
        return "true";
    }
    if (low == "false" || low == "no") {
        return "false";
    }
    return idx == 0 ? "true" : "false";
}

size_t resolve_noul_true_index(const std::vector<decision_option> & opts) {
    for (size_t i = 0; i < opts.size(); ++i) {
        const std::string id_low = to_lower_ascii(trim_ascii(opts[i].id));
        if (id_low == "true" || id_low == "yes") {
            return i;
        }
    }
    for (size_t i = 0; i < opts.size(); ++i) {
        const std::string txt_low = to_lower_ascii(trim_ascii(opts[i].text));
        if (txt_low == "true" || txt_low == "yes" || starts_with(txt_low, "yes - ")) {
            return i;
        }
    }
    return 0;
}

bool parse_systemone_question(
    const std::string      & qid,
    const nlohmann::json   & q,
    const shared_state_text & shared_state,
    const shared_media_list & shared_media,
    double                   top_temp,
    decision_request       & req,
    std::string            * err
) {
    if (!q.is_object()) {
        set_err(err, "questions." + qid + " must be an object");
        return false;
    }
    if (!q.contains("instructions") || q.at("instructions").is_null()) {
        set_err(err, "questions." + qid + " requires \"instructions\"");
        return false;
    }
    const std::string instr = render_json_text(q.at("instructions"));
    if (instr.empty()) {
        set_err(err, "questions." + qid + " \"instructions\" must not be empty");
        return false;
    }

    decision_kind kind = decision_kind::choice;
    if (!q.contains("type") || !q.at("type").is_string() ||
        !parse_decision_kind(q.at("type").get<std::string>(), kind)) {
        set_err(err, "questions." + qid + " \"type\" must be choice, score, or noul");
        return false;
    }

    req = decision_request{};
    req.id = qid;
    req.kind = kind;
    req.shared_state = shared_state;
    req.shared_media = shared_media;
    req.question = instr;
    req.temperature = top_temp;
    if (!parse_optional_temperature(q, req.temperature, err)) {
        return false;
    }

    const nlohmann::json criteria = q.contains("criteria") ? q.at("criteria") : nlohmann::json();
    if (kind == decision_kind::noul) {
        if (!criteria.is_null() && !criteria.is_object()) {
            set_err(err, "questions." + qid + " noul criteria must be an object or null");
            return false;
        }
        std::string yes_text = "yes";
        std::string no_text = "no";
        if (criteria.is_object()) {
            if (criteria.contains("true") && !criteria.at("true").is_null()) {
                const std::string d = render_json_text(criteria.at("true"));
                if (!d.empty()) yes_text = "yes - " + d;
            } else if (criteria.contains("yes") && !criteria.at("yes").is_null()) {
                const std::string d = render_json_text(criteria.at("yes"));
                if (!d.empty()) yes_text = "yes - " + d;
            }
            if (criteria.contains("false") && !criteria.at("false").is_null()) {
                const std::string d = render_json_text(criteria.at("false"));
                if (!d.empty()) no_text = "no - " + d;
            } else if (criteria.contains("no") && !criteria.at("no").is_null()) {
                const std::string d = render_json_text(criteria.at("no"));
                if (!d.empty()) no_text = "no - " + d;
            }
        }
        req.options = {
            { "true",  yes_text },
            { "false", no_text },
        };
    } else if (kind == decision_kind::choice) {
        if (!criteria.is_object() || criteria.size() < kMinOptions) {
            set_err(err, "questions." + qid + " choice criteria must be an object with >= 2 options");
            return false;
        }
        if (criteria.size() > kHardOptionLimit) {
            set_err(err, "questions." + qid + " exceeds 52-option hard ceiling");
            return false;
        }
        for (const auto & [opt_key, opt_desc] : criteria.items()) {
            const std::string desc = opt_desc.is_null() ? opt_key : render_json_text(opt_desc);
            req.options.push_back({ opt_key, desc.empty() ? opt_key : desc });
        }
    } else {
        if (!criteria.is_array() || criteria.size() < kMinOptions) {
            set_err(err, "questions." + qid + " score criteria must be an array of >= 2 levels");
            return false;
        }
        if (criteria.size() > kHardOptionLimit) {
            set_err(err, "questions." + qid + " exceeds 52-option hard ceiling");
            return false;
        }
        for (size_t i = 0; i < criteria.size(); ++i) {
            const std::string desc = render_json_text(criteria.at(i));
            req.options.push_back({ std::to_string(i), desc.empty() ? std::to_string(i) : desc });
        }
    }
    return true;
}

bool parse_native_request(
    const nlohmann::json    & payload,
    const shared_state_text & shared_state,
    const shared_media_list & shared_media,
    double                    top_temp,
    decision_request        & req,
    std::string             * err
) {
    req = decision_request{};
    req.id = payload.contains("id") && payload.at("id").is_string()
        ? payload.at("id").get<std::string>()
        : "decision";
    req.shared_state = shared_state;
    req.shared_media = shared_media;
    req.temperature = top_temp;

    const std::string kind_str = payload.contains("kind") && payload.at("kind").is_string()
        ? payload.at("kind").get<std::string>()
        : (payload.contains("type") && payload.at("type").is_string()
            ? payload.at("type").get<std::string>()
            : "choice");
    if (!parse_decision_kind(kind_str, req.kind)) {
        set_err(err, "kind/type must be choice, score, or noul");
        return false;
    }

    if (payload.contains("question") && !payload.at("question").is_null()) {
        req.question = render_json_text(payload.at("question"));
    } else if (payload.contains("instructions") && !payload.at("instructions").is_null()) {
        req.question = render_json_text(payload.at("instructions"));
    }
    if (req.question.empty()) {
        set_err(err, "request requires non-empty \"question\" (or \"instructions\")");
        return false;
    }

    if (req.kind == decision_kind::noul && (!payload.contains("options") || payload.at("options").is_null())) {
        req.options = {
            { "true",  "yes" },
            { "false", "no" },
        };
        return true;
    }

    if (!payload.contains("options") || !payload.at("options").is_array()) {
        set_err(err, "request requires \"options\" array");
        return false;
    }
    const auto & opts = payload.at("options");
    if (opts.size() < kMinOptions || opts.size() > kHardOptionLimit) {
        set_err(err, "options count must be in [2, 52]");
        return false;
    }
    if (req.kind == decision_kind::noul && opts.size() != 2) {
        set_err(err, "noul decision must have exactly 2 options");
        return false;
    }

    for (size_t i = 0; i < opts.size(); ++i) {
        const auto & item = opts.at(i);
        if (item.is_string()) {
            const std::string s = item.get<std::string>();
            const std::string id = (req.kind == decision_kind::score)
                ? std::to_string(i)
                : (req.kind == decision_kind::noul ? canonical_noul_id(s, i) : s);
            req.options.push_back({ id, s });
        } else if (item.is_object()) {
            std::string id;
            if (item.contains("id")) {
                if (!item.at("id").is_string()) {
                    set_err(err, "option id must be a string");
                    return false;
                }
                id = item.at("id").get<std::string>();
            } else {
                id = std::to_string(i);
            }
            std::string text;
            if (item.contains("description") && !item.at("description").is_null()) {
                text = render_json_text(item.at("description"));
            } else if (item.contains("label") && !item.at("label").is_null()) {
                text = render_json_text(item.at("label"));
            } else if (item.contains("text") && !item.at("text").is_null()) {
                text = render_json_text(item.at("text"));
            } else {
                text = id;
            }
            req.options.push_back({ id, text });
        } else {
            set_err(err, "each option must be a string or object");
            return false;
        }
    }
    return true;
}

} // namespace

std::vector<int32_t> default_option_token_ids() {
    std::vector<int32_t> ids;
    ids.reserve(kHardOptionLimit);
    for (int32_t id = 41; id <= 66; ++id) {
        ids.push_back(id);
    }
    for (int32_t id = 73; id <= 98; ++id) {
        ids.push_back(id);
    }
    return ids;
}

clairvoyance_config default_config() {
    clairvoyance_config cfg;
    cfg.option_token_ids = default_option_token_ids();
    return cfg;
}

const char * decision_kind_name(decision_kind kind) {
    switch (kind) {
        case decision_kind::choice: return "choice";
        case decision_kind::noul:   return "noul";
        case decision_kind::score:  return "score";
    }
    return "choice";
}

bool parse_decision_kind(const std::string & text, decision_kind & out) {
    const std::string low = to_lower_ascii(trim_ascii(text));
    if (low == "choice") {
        out = decision_kind::choice;
        return true;
    }
    if (low == "noul") {
        out = decision_kind::noul;
        return true;
    }
    if (low == "score") {
        out = decision_kind::score;
        return true;
    }
    return false;
}

const char * media_modality_name(media_modality modality) {
    switch (modality) {
        case media_modality::none:  return "text";
        case media_modality::image: return "image";
        case media_modality::audio: return "audio";
        case media_modality::video: return "video";
        case media_modality::mixed: return "mixed";
    }
    return "text";
}

bool validate_config(const clairvoyance_config & cfg, std::string * err) {
    if (cfg.schema != kConfigSchema) {
        set_err(err, "unsupported config schema: " + cfg.schema);
        return false;
    }
    if (cfg.option_letters != kOptionLetters) {
        set_err(err, "option_letters must match exact 52-letter A-Z a-z sequence");
        return false;
    }
    if (cfg.hard_option_limit != kHardOptionLimit) {
        set_err(err, "hard_option_limit must be 52");
        return false;
    }
    if (cfg.advised_option_limit < kMinOptions || cfg.advised_option_limit > cfg.hard_option_limit) {
        set_err(err, "advised_option_limit must be in [2, 52]");
        return false;
    }
    if (cfg.option_token_ids.size() != kHardOptionLimit) {
        set_err(err, "option_token_ids must contain exactly 52 token IDs");
        return false;
    }
    for (size_t i = 0; i < cfg.option_token_ids.size(); ++i) {
        if (cfg.option_token_ids[i] < 0) {
            set_err(err, "option_token_ids contains a negative token ID");
            return false;
        }
        for (size_t j = i + 1; j < cfg.option_token_ids.size(); ++j) {
            if (cfg.option_token_ids[i] == cfg.option_token_ids[j]) {
                set_err(err, "option_token_ids contains duplicate token IDs");
                return false;
            }
        }
    }
    if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0) {
        set_err(err, "temperature must be finite and > 0");
        return false;
    }
    if (!std::isfinite(cfg.temperature_vision) || cfg.temperature_vision <= 0.0) {
        set_err(err, "temperature_vision must be finite and > 0");
        return false;
    }
    if (!std::isfinite(cfg.temperature_audio) || cfg.temperature_audio <= 0.0) {
        set_err(err, "temperature_audio must be finite and > 0");
        return false;
    }
    if (!is_hex_sha256_or_empty(cfg.base_gguf_sha256)) {
        set_err(err, "base_gguf_sha256 must be empty or 64 hex characters");
        return false;
    }
    if (!is_hex_sha256_or_empty(cfg.adapter_gguf_sha256)) {
        set_err(err, "adapter_gguf_sha256 must be empty or 64 hex characters");
        return false;
    }
    if (cfg.prompt_template_version != kPromptTemplateVersion) {
        set_err(err, "unsupported prompt_template_version: " + cfg.prompt_template_version);
        return false;
    }
    return true;
}

bool load_config_json(const nlohmann::json & j, clairvoyance_config & out, std::string * err) {
    if (!j.is_object()) {
        set_err(err, "config JSON must be an object");
        return false;
    }
    clairvoyance_config cfg = default_config();
    try {
        if (j.contains("schema"))                  cfg.schema                  = j.at("schema").get<std::string>();
        if (j.contains("model_id"))                cfg.model_id                = j.at("model_id").get<std::string>();
        if (j.contains("base_gguf_sha256"))        cfg.base_gguf_sha256        = j.at("base_gguf_sha256").get<std::string>();
        if (j.contains("adapter_gguf_sha256"))     cfg.adapter_gguf_sha256     = j.at("adapter_gguf_sha256").get<std::string>();
        if (j.contains("option_letters"))          cfg.option_letters          = j.at("option_letters").get<std::string>();
        if (j.contains("hard_option_limit"))       cfg.hard_option_limit       = j.at("hard_option_limit").get<size_t>();
        if (j.contains("advised_option_limit"))    cfg.advised_option_limit    = j.at("advised_option_limit").get<size_t>();
        if (j.contains("option_token_ids"))        cfg.option_token_ids        = j.at("option_token_ids").get<std::vector<int32_t>>();
        if (j.contains("temperature"))             cfg.temperature             = j.at("temperature").get<double>();
        if (j.contains("temperature_vision"))      cfg.temperature_vision      = j.at("temperature_vision").get<double>();
        if (j.contains("temperature_audio"))       cfg.temperature_audio       = j.at("temperature_audio").get<double>();
        if (j.contains("prompt_template_version")) cfg.prompt_template_version = j.at("prompt_template_version").get<std::string>();
    } catch (const std::exception & ex) {
        set_err(err, std::string("invalid config field type: ") + ex.what());
        return false;
    }
    if (!validate_config(cfg, err)) {
        return false;
    }
    out = std::move(cfg);
    return true;
}

bool load_config_file(const std::string & path, clairvoyance_config & out, std::string * err) {
    std::ifstream ifs(path);
    if (!ifs) {
        set_err(err, "cannot open config file: " + path);
        return false;
    }
    try {
        nlohmann::json j = nlohmann::json::parse(ifs);
        return load_config_json(j, out, err);
    } catch (const std::exception & ex) {
        set_err(err, std::string("failed to parse config JSON: ") + ex.what());
        return false;
    }
}

nlohmann::json config_to_json(const clairvoyance_config & cfg) {
    return nlohmann::json{
        { "schema",                  cfg.schema },
        { "model_id",                cfg.model_id },
        { "base_gguf_sha256",        cfg.base_gguf_sha256 },
        { "adapter_gguf_sha256",     cfg.adapter_gguf_sha256 },
        { "option_letters",          cfg.option_letters },
        { "hard_option_limit",       cfg.hard_option_limit },
        { "advised_option_limit",    cfg.advised_option_limit },
        { "option_token_ids",        cfg.option_token_ids },
        { "temperature",             cfg.temperature },
        { "temperature_vision",      cfg.temperature_vision },
        { "temperature_audio",       cfg.temperature_audio },
        { "prompt_template_version", cfg.prompt_template_version },
    };
}

bool decode_base64(const std::string & encoded, std::vector<uint8_t> & out, std::string * err) {
    static const int8_t kTable[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };

    out.clear();
    std::string compact;
    compact.reserve(encoded.size());
    for (char c : encoded) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            compact.push_back(c);
        }
    }
    if (compact.empty() || (compact.size() % 4) != 0) {
        set_err(err, "base64 payload is empty or has invalid length");
        return false;
    }

    out.reserve((compact.size() / 4) * 3);
    for (size_t i = 0; i < compact.size(); i += 4) {
        const int8_t v0 = kTable[static_cast<unsigned char>(compact[i])];
        const int8_t v1 = kTable[static_cast<unsigned char>(compact[i + 1])];
        const int8_t v2 = kTable[static_cast<unsigned char>(compact[i + 2])];
        const int8_t v3 = kTable[static_cast<unsigned char>(compact[i + 3])];
        if (v0 < 0 || v1 < 0 || v2 == -1 || v3 == -1) {
            set_err(err, "base64 payload contains invalid characters");
            return false;
        }
        if (v2 == -2 && v3 != -2) {
            set_err(err, "base64 payload has invalid padding");
            return false;
        }
        if ((v2 == -2 || v3 == -2) && (i + 4) != compact.size()) {
            set_err(err, "base64 padding appears before end of payload");
            return false;
        }
        out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
        if (v2 >= 0) {
            out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
        }
        if (v3 >= 0) {
            out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
        }
    }
    if (out.empty()) {
        set_err(err, "decoded base64 payload is empty");
        return false;
    }
    return true;
}

bool parse_media_input(
    const std::string & value,
    const std::string & hint_kind,
    bool                allow_local_paths,
    media_input       & out,
    std::string       * err,
    bool                force_inline_base64
) {
    if (value.empty()) {
        set_err(err, "media input must not be empty");
        return false;
    }
    if (starts_with(value, "http://") || starts_with(value, "https://") || starts_with(value, "file://")) {
        set_err(err, "remote URLs and file:// URIs are not allowed; use data:...;base64,... or local CLI paths");
        return false;
    }

    out = media_input{};
    out.hint_kind = hint_kind;

    if (starts_with(value, "data:")) {
        const size_t marker = value.find(";base64,");
        if (marker == std::string::npos) {
            set_err(err, "data URI must contain ;base64,");
            return false;
        }
        out.mime_type = value.substr(5, marker - 5);
        const std::string mime_kind = infer_kind_from_mime(out.mime_type);
        if (!hint_kind.empty() && !mime_kind.empty() && hint_kind != mime_kind) {
            set_err(err, "data URI MIME type does not match media field kind");
            return false;
        }
        if (out.hint_kind.empty()) {
            out.hint_kind = mime_kind;
        }
        const std::string b64 = value.substr(marker + 8);
        if (!decode_base64(b64, out.bytes, err)) {
            return false;
        }
        out.is_inline_bytes = true;
        out.source = "data:" + out.mime_type;
        return true;
    }

    if (force_inline_base64) {
        if (!decode_base64(value, out.bytes, err)) {
            return false;
        }
        out.is_inline_bytes = true;
        out.mime_type = (hint_kind == "audio") ? "audio/octet-stream" : "application/octet-stream";
        out.source = "inline:" + (hint_kind.empty() ? std::string("media") : hint_kind);
        return true;
    }

    if (!allow_local_paths) {
        if (hint_kind == "audio") {
            if (!decode_base64(value, out.bytes, err)) {
                return false;
            }
            out.is_inline_bytes = true;
            out.mime_type = "audio/octet-stream";
            out.source = "inline:audio";
            return true;
        }
        set_err(err, "local file paths are disabled; pass data:<mime>;base64,... URIs");
        return false;
    }

    out.is_inline_bytes = false;
    out.source = value;
    return true;
}

std::string render_json_text(const nlohmann::json & val) {
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_null()) {
        return "";
    }
    return val.dump();
}

bool format_prompt(
    const decision_request & req,
    const std::string      & media_marker,
    prompt_parts           & out,
    std::string            * err
) {
    out = prompt_parts{};

    if (req.question.empty()) {
        set_err(err, "question must not be empty");
        return false;
    }

    std::vector<decision_option> opts = req.options;
    if (req.kind == decision_kind::noul && opts.empty()) {
        opts = {
            { "true",  "yes" },
            { "false", "no" },
        };
    }

    if (opts.size() < kMinOptions) {
        set_err(err, "decision requires at least 2 options");
        return false;
    }
    if (opts.size() > kHardOptionLimit) {
        set_err(err, "decision exceeds hard option limit of 52 (got " + std::to_string(opts.size()) + ")");
        return false;
    }
    if (req.kind == decision_kind::noul && opts.size() != 2) {
        set_err(err, "noul decision must have exactly 2 options");
        return false;
    }
    if (opts.size() > kAdvisedOptionLimit) {
        out.advised_limit_exceeded = true;
        out.warnings.push_back(
            "option count (" + std::to_string(opts.size()) +
            ") exceeds advised operating limit of 32 (hard ceiling is 52)"
        );
    }

    const std::string & state_str = req.effective_state();
    const auto & media_list = req.effective_media();
    const std::string marker = media_marker.empty() ? "<__media__>" : media_marker;

    // Trusted ChatML delimiters use parse_special=true; untrusted user fields stay parse_special=false.
    out.prefix_segments.push_back({ "<|startoftext|><|im_start|>system\n", true, false });
    out.prefix_segments.push_back({ kSystemPrompt, false, false });
    out.prefix_segments.push_back({ "<|im_end|>\n<|im_start|>user\nState:\n", true, false });

    std::ostringstream prefix;
    prefix << "<|startoftext|><|im_start|>system\n"
           << kSystemPrompt
           << "<|im_end|>\n<|im_start|>user\nState:\n";

    if (!media_list.empty()) {
        for (size_t i = 0; i < media_list.size(); ++i) {
            out.prefix_segments.push_back({ "", false, true });
            prefix << marker;
        }
        if (!state_str.empty()) {
            out.prefix_segments.push_back({ "\n", false, false });
            prefix << "\n";
        }
    }
    if (!state_str.empty()) {
        out.prefix_segments.push_back({ state_str, false, false });
        prefix << state_str;
    }
    out.prefix_segments.push_back({ "\n\n", false, false });
    prefix << "\n\n";

    out.suffix_segments.push_back({ "Question:\n", false, false });
    out.suffix_segments.push_back({ req.question, false, false });
    out.suffix_segments.push_back({ "\n\nOptions:\n", false, false });

    std::ostringstream suffix;
    suffix << "Question:\n" << req.question << "\n\nOptions:\n";
    for (size_t i = 0; i < opts.size(); ++i) {
        std::string lead;
        lead.push_back(kOptionLetters[i]);
        lead += ") ";
        out.suffix_segments.push_back({ lead, false, false });
        out.suffix_segments.push_back({ opts[i].text, false, false });
        out.suffix_segments.push_back({ "\n", false, false });
        suffix << lead << opts[i].text << "\n";
    }
    out.suffix_segments.push_back({ "\nReply with the single option letter.", false, false });
    out.suffix_segments.push_back({ "<|im_end|>\n<|im_start|>assistant\n<think></think>", true, false });
    suffix << "\nReply with the single option letter.<|im_end|>\n"
           << "<|im_start|>assistant\n<think></think>";

    out.prefix = prefix.str();
    out.suffix = suffix.str();
    out.full   = out.prefix + out.suffix;
    return true;
}

double select_temperature(
    const clairvoyance_config & cfg,
    double                      request_temperature,
    media_modality              modality
) {
    if (std::isfinite(request_temperature) && request_temperature > 0.0) {
        return request_temperature;
    }
    switch (modality) {
        case media_modality::none:  return cfg.temperature;
        case media_modality::audio: return cfg.temperature_audio;
        case media_modality::image:
        case media_modality::video:
        case media_modality::mixed: return cfg.temperature_vision;
    }
    return cfg.temperature;
}

bool compute_readout(
    const decision_request   & req,
    const std::vector<float> & option_logits,
    double                     temperature,
    decision_readout         & out,
    std::string              * err
) {
    std::vector<decision_option> opts = req.options;
    if (req.kind == decision_kind::noul && opts.empty()) {
        opts = {
            { "true",  "yes" },
            { "false", "no" },
        };
    }

    if (opts.size() < kMinOptions || opts.size() > kHardOptionLimit) {
        set_err(err, "option count must be in [2, 52]");
        return false;
    }
    if (req.kind == decision_kind::noul && opts.size() != 2) {
        set_err(err, "noul decision must have exactly 2 options");
        return false;
    }
    if (option_logits.size() != opts.size()) {
        set_err(err, "option_logits length does not match option count");
        return false;
    }
    if (!std::isfinite(temperature) || temperature <= 0.0) {
        set_err(err, "temperature must be finite and > 0");
        return false;
    }

    const size_t k = opts.size();
    std::vector<double> raw(k, 0.0);
    std::vector<double> scaled(k, 0.0);
    double max_scaled = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < k; ++i) {
        const double z = static_cast<double>(option_logits[i]);
        if (!std::isfinite(z)) {
            set_err(err, "option logit is non-finite");
            return false;
        }
        raw[i] = z;
        scaled[i] = z / temperature;
        if (scaled[i] > max_scaled) {
            max_scaled = scaled[i];
        }
    }

    std::vector<double> probs(k, 0.0);
    double sum_exp = 0.0;
    for (size_t i = 0; i < k; ++i) {
        probs[i] = std::exp(scaled[i] - max_scaled);
        sum_exp += probs[i];
    }
    if (!std::isfinite(sum_exp) || sum_exp <= 0.0) {
        set_err(err, "softmax normalization failed");
        return false;
    }

    size_t best_idx = 0;
    double best_p = -1.0;
    double entropy = 0.0;
    for (size_t i = 0; i < k; ++i) {
        probs[i] /= sum_exp;
        if (probs[i] > best_p) {
            best_p = probs[i];
            best_idx = i;
        }
        if (probs[i] > 0.0) {
            entropy -= probs[i] * std::log(probs[i]);
        }
    }

    out = decision_readout{};
    out.id = req.id;
    out.kind = req.kind;
    out.choice_index = best_idx;
    out.choice_id = opts[best_idx].id;
    out.choice_label = opts[best_idx].text;
    out.option_letter = kOptionLetters[best_idx];
    out.probabilities = std::move(probs);
    out.raw_logits = std::move(raw);
    out.confidence = best_p;
    out.normalized_confidence = std::max(0.0, std::min(1.0, (static_cast<double>(k) * best_p - 1.0) / static_cast<double>(k - 1)));
    out.entropy = std::max(0.0, entropy);
    out.temperature = temperature;
    out.options = std::move(opts);
    if (k > kAdvisedOptionLimit) {
        out.advised_limit_exceeded = true;
        out.warnings.push_back(
            "option count (" + std::to_string(k) +
            ") exceeds advised operating limit of 32 (hard ceiling is 52)"
        );
    }

    if (req.kind == decision_kind::noul) {
        const size_t true_idx = resolve_noul_true_index(out.options);
        out.noul_p_true = out.probabilities[true_idx];
    } else if (req.kind == decision_kind::score) {
        double expected = 0.0;
        double cdf = 0.0;
        size_t median_idx = k - 1;
        bool median_found = false;
        for (size_t i = 0; i < k; ++i) {
            expected += static_cast<double>(i) * out.probabilities[i];
            cdf += out.probabilities[i];
            if (!median_found && cdf >= 0.5) {
                median_idx = i;
                median_found = true;
            }
        }
        out.expected_score = expected;
        out.median_score_level = median_idx;
    }

    return true;
}

bool parse_payload_requests(
    const nlohmann::json          & payload,
    bool                            allow_local_paths,
    std::vector<decision_request> & out,
    bool                          * is_systemone,
    std::string                   * err
) {
    out.clear();
    try {
        if (!payload.is_object()) {
            set_err(err, "request payload must be a JSON object");
            return false;
        }

        auto shared_state = std::make_shared<std::string>();
        auto shared_media = std::make_shared<std::vector<media_input>>();
        if (!extract_state_and_media(payload, allow_local_paths, *shared_state, *shared_media, err)) {
            return false;
        }

        double top_temp = 0.0;
        if (!parse_optional_temperature(payload, top_temp, err)) {
            return false;
        }

        if (payload.contains("questions")) {
            if (is_systemone != nullptr) {
                *is_systemone = true;
            }
            const nlohmann::json & questions = payload.at("questions");
            if (!questions.is_object() || questions.empty()) {
                set_err(err, "\"questions\" must be a non-empty JSON object");
                return false;
            }
            if (questions.size() > kMaxQuestionsPerRequest) {
                set_err(err, "too many questions (max " + std::to_string(kMaxQuestionsPerRequest) + ")");
                return false;
            }
            out.reserve(questions.size());
            for (const auto & [qid, q] : questions.items()) {
                decision_request req;
                if (!parse_systemone_question(qid, q, shared_state, shared_media, top_temp, req, err)) {
                    out.clear();
                    return false;
                }
                out.push_back(std::move(req));
            }
            return true;
        }

        if (is_systemone != nullptr) {
            *is_systemone = false;
        }
        decision_request req;
        if (!parse_native_request(payload, shared_state, shared_media, top_temp, req, err)) {
            return false;
        }
        out.push_back(std::move(req));
        return true;
    } catch (const std::exception & ex) {
        out.clear();
        set_err(err, std::string("malformed JSON payload: ") + ex.what());
        return false;
    }
}

nlohmann::json readout_to_json(const decision_readout & r) {
    nlohmann::json prob_map = nlohmann::json::object();
    nlohmann::json logit_map = nlohmann::json::object();
    nlohmann::json option_ids = nlohmann::json::array();
    for (size_t i = 0; i < r.options.size(); ++i) {
        option_ids.push_back(r.options[i].id);
        prob_map[r.options[i].id] = r.probabilities[i];
        logit_map[r.options[i].id] = r.raw_logits[i];
    }

    nlohmann::json j{
        { "id",                     r.id },
        { "kind",                   decision_kind_name(r.kind) },
        { "choice_index",           r.choice_index },
        { "choice_id",              r.choice_id },
        { "choice_label",           r.choice_label },
        { "option_letter",          std::string(1, r.option_letter) },
        { "option_ids",             option_ids },
        { "probabilities",          r.probabilities },
        { "probabilities_by_id",    prob_map },
        { "raw_logits",             r.raw_logits },
        { "raw_logits_by_id",       logit_map },
        { "confidence",             r.confidence },
        { "normalized_confidence",  r.normalized_confidence },
        { "entropy",                r.entropy },
        { "temperature",            r.temperature },
        { "advised_limit_exceeded", r.advised_limit_exceeded },
        { "warnings",               r.warnings },
    };
    if (r.kind == decision_kind::noul) {
        j["noul_p_true"] = r.noul_p_true;
    } else if (r.kind == decision_kind::score) {
        j["expected_score"] = r.expected_score;
        j["median_score_level"] = r.median_score_level;
    }
    return j;
}

nlohmann::json readout_to_systemone_answer(const decision_readout & r) {
    nlohmann::json ans{
        { "type", decision_kind_name(r.kind) },
    };
    if (r.kind == decision_kind::noul) {
        ans["noul"] = r.noul_p_true;
        return ans;
    }

    nlohmann::json prob_map = nlohmann::json::object();
    for (size_t i = 0; i < r.options.size(); ++i) {
        prob_map[r.options[i].id] = r.probabilities[i];
    }
    ans["probabilities"] = std::move(prob_map);
    ans["confidence"] = r.confidence;

    if (r.kind == decision_kind::choice) {
        ans["choice"] = r.choice_id;
    } else {
        nlohmann::json legend = nlohmann::json::object();
        for (size_t i = 0; i < r.options.size(); ++i) {
            legend[r.options[i].id] = r.options[i].text;
        }
        ans["score"] = r.expected_score;
        ans["median_level"] = r.median_score_level;
        ans["legend"] = std::move(legend);
    }
    return ans;
}

nlohmann::json format_systemone_response(
    const std::string                   & model_alias,
    const std::vector<decision_readout> & readouts,
    const nlohmann::json                & extra_meta
) {
    nlohmann::json answers = nlohmann::json::object();
    nlohmann::json details = nlohmann::json::object();
    for (const auto & r : readouts) {
        answers[r.id] = readout_to_systemone_answer(r);
        details[r.id] = readout_to_json(r);
    }
    nlohmann::json resp{
        { "model",    model_alias },
        { "answers",  std::move(answers) },
        { "readouts", std::move(details) },
    };
    if (extra_meta.is_object()) {
        for (const auto & [k, v] : extra_meta.items()) {
            resp[k] = v;
        }
    }
    return resp;
}

} // namespace clairvoyance
