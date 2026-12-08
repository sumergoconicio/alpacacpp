#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace clairvoyance {

inline constexpr const char * kConfigSchema          = "alpacacpp.clairvoyance-2b/v1";
inline constexpr const char * kPromptTemplateVersion = "lfm3-vl-a1-v1";
inline constexpr const char * kSystemPrompt          =
    "You are a calibrated decision classifier. Read State, Question, and Options carefully. "
    "Select the single best option letter.";
inline constexpr const char * kOptionLetters         =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

inline constexpr size_t kMinOptions             = 2;
inline constexpr size_t kAdvisedOptionLimit     = 32;
inline constexpr size_t kHardOptionLimit        = 52;
inline constexpr size_t kMaxQuestionsPerRequest = 64;
inline constexpr size_t kMaxMediaPerRequest     = 8;
inline constexpr size_t kMaxMediaTotalBytes     = 48ULL * 1024ULL * 1024ULL;

inline constexpr double kDefaultTemperatureText   = 1.4;
inline constexpr double kDefaultTemperatureVision = 1.75;
inline constexpr double kDefaultTemperatureAudio  = 1.0;

enum class decision_kind {
    choice,
    noul,
    score,
};

enum class media_modality {
    none,
    image,
    audio,
    video,
    mixed,
};

struct decision_option {
    std::string id;
    std::string text;
};

struct media_input {
    std::string          source;
    std::string          mime_type;
    std::string          hint_kind; // "image", "audio", "video", or ""
    std::vector<uint8_t> bytes;
    bool                 is_inline_bytes = false;
};

using shared_media_list = std::shared_ptr<const std::vector<media_input>>;
using shared_state_text = std::shared_ptr<const std::string>;

struct decision_request {
    std::string                  id = "decision";
    decision_kind                kind = decision_kind::choice;
    std::string                  state;
    shared_state_text            shared_state; // non-null when SystemOne questions share one state
    std::string                  question;
    std::vector<decision_option> options;
    std::vector<media_input>     media;
    shared_media_list            shared_media; // non-null when SystemOne questions share decoded media
    double                       temperature = 0.0; // <= 0 selects calibrated default by modality

    const std::string & effective_state() const {
        return shared_state ? *shared_state : state;
    }
    const std::vector<media_input> & effective_media() const {
        return shared_media ? *shared_media : media;
    }
};

struct clairvoyance_config {
    std::string          schema                  = kConfigSchema;
    std::string          model_id                = "sumergoconicio/Clairvoyance-2b";
    std::string          base_gguf_sha256;
    std::string          adapter_gguf_sha256;
    std::string          option_letters          = kOptionLetters;
    size_t               hard_option_limit       = kHardOptionLimit;
    size_t               advised_option_limit    = kAdvisedOptionLimit;
    std::vector<int32_t> option_token_ids;
    double               temperature             = kDefaultTemperatureText;
    double               temperature_vision      = kDefaultTemperatureVision;
    double               temperature_audio       = kDefaultTemperatureAudio;
    std::string          prompt_template_version = kPromptTemplateVersion;
};

// Keeps trusted ChatML structural framing separated from untrusted user text.
struct prompt_segment {
    std::string text;
    bool        parse_special = false;
    bool        is_media_slot = false;
};

struct prompt_parts {
    std::string                 prefix;
    std::string                 suffix;
    std::string                 full;
    std::vector<prompt_segment> prefix_segments;
    std::vector<prompt_segment> suffix_segments;
    bool                        advised_limit_exceeded = false;
    std::vector<std::string>    warnings;
};

struct decision_readout {
    std::string                  id;
    decision_kind                kind                   = decision_kind::choice;
    size_t                       choice_index           = 0;
    std::string                  choice_id;
    std::string                  choice_label;
    char                         option_letter          = 'A';
    std::vector<double>          probabilities;
    std::vector<double>          raw_logits;
    double                       confidence             = 0.0;
    double                       normalized_confidence  = 0.0;
    double                       entropy                = 0.0;
    double                       temperature            = kDefaultTemperatureText;
    double                       noul_p_true            = 0.0;
    double                       expected_score         = 0.0;
    size_t                       median_score_level     = 0;
    bool                         advised_limit_exceeded = false;
    std::vector<std::string>     warnings;
    std::vector<decision_option> options;
};

std::vector<int32_t> default_option_token_ids();
clairvoyance_config  default_config();

const char * decision_kind_name(decision_kind kind);
bool         parse_decision_kind(const std::string & text, decision_kind & out);
const char * media_modality_name(media_modality modality);

bool validate_config(const clairvoyance_config & cfg, std::string * err = nullptr);
bool load_config_json(const nlohmann::json & j, clairvoyance_config & out, std::string * err = nullptr);
bool load_config_file(const std::string & path, clairvoyance_config & out, std::string * err = nullptr);
nlohmann::json config_to_json(const clairvoyance_config & cfg);

bool decode_base64(const std::string & encoded, std::vector<uint8_t> & out, std::string * err = nullptr);
bool parse_media_input(
    const std::string & value,
    const std::string & hint_kind,
    bool                allow_local_paths,
    media_input       & out,
    std::string       * err = nullptr,
    bool                force_inline_base64 = false
);

std::string render_json_text(const nlohmann::json & val);

bool format_prompt(
    const decision_request & req,
    const std::string      & media_marker,
    prompt_parts           & out,
    std::string            * err = nullptr
);

double select_temperature(
    const clairvoyance_config & cfg,
    double                      request_temperature,
    media_modality              modality
);

bool compute_readout(
    const decision_request   & req,
    const std::vector<float> & option_logits,
    double                     temperature,
    decision_readout         & out,
    std::string              * err = nullptr
);

bool parse_payload_requests(
    const nlohmann::json          & payload,
    bool                            allow_local_paths,
    std::vector<decision_request> & out,
    bool                          * is_systemone = nullptr,
    std::string                   * err = nullptr
);

nlohmann::json readout_to_json(const decision_readout & r);
nlohmann::json readout_to_systemone_answer(const decision_readout & r);
nlohmann::json format_systemone_response(
    const std::string                   & model_alias,
    const std::vector<decision_readout> & readouts,
    const nlohmann::json                & extra_meta = nlohmann::json::object()
);

} // namespace clairvoyance
