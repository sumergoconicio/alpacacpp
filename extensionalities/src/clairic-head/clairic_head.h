/*
 * File: tools/clairic-head/clairic_head.h
 * Purpose: Native C++ ggml loader and forward execution module for the
 *          Cloudflare Clairic Flash typed extraction head (companion GGUF).
 *
 * Supports both FP32 (clairic-flash-head-f32.gguf) and mixed-precision Q8_0
 * (clairic-flash-head-q8_0.gguf) companion GGUFs on CPU and CUDA ggml backends,
 * keeping quantized weights in native GGML_TYPE_Q8_0 for direct ggml_mul_mat
 * execution without upfront dequantization.
 *
 * Ports Cloudflare clairic_runtime/{model.py,readout.py}:
 *   - ClairicHead.route
 *   - ClairicHead.forward_lexical / forward_states
 *   - ClairicHead.typed_logits / typed_outputs
 *   - ClairicHead.answer_slot_states
 *   - readout.py::read_slots (zero-copy safetensors BF16 lm_head.weight reader
 *     with vocab-tiled FP32 or BF16 matmul and full-vocabulary log-sum-exp)
 */

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_context;
struct ggml_tensor;
struct gguf_context;

namespace clairic {

/**
 * Configuration parameters parsed from GGUF KV `clairic_head.config_json`.
 */
struct clairic_head_config {
    int64_t     hidden_size          = 4096;
    int64_t     bins                 = 256;
    int64_t     pointer_width        = 256;
    std::string readout              = "lexical";
    int64_t     route_width          = 1024;
    int64_t     route_layers         = 2;
    int64_t     route_heads          = 8;
    int64_t     slot_rank            = 32;
    bool        estimate_lexical     = true;
    bool        span_trim            = true;
    bool        answer_slots         = true;
    bool        answer_slot_routing  = true;
    bool        number_groups        = true;
    bool        number_pointer       = true;
};

/**
 * Encoded prediction layout matching `clairic_runtime/model.py::parse_prediction_layout`.
 */
struct clairic_head_layout {
    int64_t                           start        = 0;  // inclusive document start token index
    int64_t                           length       = 0;  // document token count
    int64_t                           stop         = 0;  // exclusive document stop token index (start + length)
    std::vector<std::string>          kinds;             // field kind per query ("text", "number", "estimate", "text_list", "date", "time", "datetime", "number_list", "date_list")
    std::vector<std::string>          field_names;       // optional field names for diagnostics
    std::vector<int64_t>              queries;           // query token index per field
    std::vector<std::vector<int64_t>> items;             // item cue token indices per field (non-empty for number_list / date_list)
    std::vector<int64_t>              slot_fields;       // indices into `queries`/`kinds` that have answer slots
    std::vector<std::vector<int64_t>> slots;             // unpadded answer-slot token indices per slotted field
    std::vector<int64_t>              slot_lengths;      // unpadded slot length per slotted field
};

/**
 * Named FP32 tensor stored in logical PyTorch row-major order [d0, d1, ...].
 */
struct clairic_tensor_f32 {
    std::string          name;
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

/**
 * Named INT64 tensor stored in logical PyTorch row-major order [d0, d1, ...].
 */
struct clairic_tensor_i64 {
    std::string          name;
    std::vector<int64_t> shape;
    std::vector<int64_t> data;
};

/**
 * Execution audit record for every `ggml_mul_mat` operation executed on head weights.
 */
struct clairic_mul_mat_op_record {
    std::string          op_name;
    std::string          weight_tensor;
    std::string          weight_dtype;
    std::vector<int64_t> weight_ne;
    std::vector<int64_t> input_ne;
    bool                 native_q8_0 = false;
    bool                 widened     = false;
};

/**
 * Full execution trace emitted by `clairic_head_model::forward`.
 */
struct clairic_head_trace {
    std::string                              gguf_path;
    std::string                              gguf_sha256;
    std::string                              precision_profile;
    std::string                              source_repo;
    std::string                              source_revision;
    std::string                              device_requested;
    std::string                              backend_name;
    int                                      n_threads                  = 0;
    int                                      tensor_count               = 0;
    int                                      q8_tensor_count            = 0;
    int                                      f32_tensor_count           = 0;
    size_t                                   weights_buffer_bytes       = 0;
    size_t                                   peak_compute_buffer_bytes  = 0;
    double                                   forward_states_ms          = 0.0;
    double                                   answer_slot_states_ms      = 0.0;
    double                                   read_slots_ms              = 0.0;
    double                                   total_ms                   = 0.0;
    std::string                              lm_head_path;
    std::string                              lm_head_mode; // "none", "f32_widened", "bf16_rounded"
    int64_t                                  lm_head_vocab_size         = 0;
    int64_t                                  lm_head_hidden_size        = 0;
    uint64_t                                 lm_head_data_offset        = 0;
    std::string                              lm_head_tensor_name;
    std::string                              lm_head_tensor_dtype;
    std::string                              lm_head_buffer_name;
    std::vector<clairic_mul_mat_op_record>   mul_mat_ops;
};

/**
 * Complete output bundle returned by `clairic_head_model::forward`.
 */
struct clairic_head_outputs {
    std::map<std::string, clairic_tensor_f32> raw_f32;
    std::map<std::string, clairic_tensor_i64> raw_i64;
    std::map<std::string, clairic_tensor_f32> intermediates_f32;
    clairic_head_trace                        trace;
};

/**
 * Zero-copy mmap view of BF16 `lm_head.weight` directly inside a `.safetensors` file
 * (or externally owned BF16/FP32 host buffer for Stage 3B backbone integration).
 */
struct clairic_lm_head_view {
    std::string     path;
    std::string     tensor_key;
    int64_t         vocab_size   = 0;
    int64_t         hidden_size  = 0;
    bool            is_bf16      = true;
    uint64_t        data_offset  = 0;
    uint64_t        data_nbytes  = 0;
    const uint16_t * bf16_ptr    = nullptr; // points inside mmap_base when loaded from safetensors
    const float    * f32_ptr     = nullptr; // optional external FP32 buffer
    void           * mmap_base   = nullptr;
    size_t           mmap_size   = 0;
    int                  fd          = -1;
    struct ggml_tensor * ggml_weight = nullptr; // optional non-owning backbone output.weight tensor (Mode 2)
};

/**
 * Native ggml runtime for a loaded Clairic Flash companion head GGUF.
 */
class clairic_head_model {
public:
    clairic_head_model();
    ~clairic_head_model();

    clairic_head_model(const clairic_head_model &) = delete;
    clairic_head_model & operator=(const clairic_head_model &) = delete;

    /**
     * Load companion GGUF weights and metadata into the selected ggml backend ("cpu" or "cuda").
     * Preserves native tensor types (GGML_TYPE_Q8_0 / GGML_TYPE_F32) without upfront dequantization.
     */
    bool load(
        const std::string & gguf_path,
        const std::string & device,
        int                 n_threads,
        std::string       * err = nullptr
    );

    /**
     * Release all ggml contexts, backend buffers, and backend handles.
     */
    void unload();

    /**
     * Execute full Clairic head readout (`forward_states`, `answer_slot_states`, and optional `read_slots`)
     * on `hidden_states` [seq_len, hidden_size] (row-major FP32).
     */
    bool forward(
        const float                 * hidden_states,
        int64_t                       seq_len,
        int64_t                       hidden_size,
        const clairic_head_layout   & layout,
        const clairic_lm_head_view  * lm_head,
        bool                          lm_head_bf16_mode,
        bool                          dump_intermediates,
        clairic_head_outputs        * out,
        std::string                 * err = nullptr
    );

    const clairic_head_config & config() const { return cfg_; }
    const std::string         & gguf_sha256() const { return gguf_sha256_; }
    const std::string         & backend_name() const { return backend_name_; }
    bool                        is_loaded() const { return loaded_; }

private:
    struct ggml_tensor * get_weight(const std::string & orig_name, std::string * err = nullptr) const;
    bool read_weight_f32(const std::string & orig_name, std::vector<float> & dst, std::string * err = nullptr) const;

    bool                         loaded_               = false;
    clairic_head_config          cfg_;
    std::string                  gguf_path_;
    std::string                  gguf_sha256_;
    std::string                  precision_profile_;
    std::string                  source_repo_;
    std::string                  source_revision_;
    std::string                  tensor_prefix_        = "clairic_head.";
    std::string                  device_requested_;
    std::string                  backend_name_;
    int                          n_threads_            = 8;
    int                          tensor_count_         = 0;
    int                          q8_tensor_count_      = 0;
    int                          f32_tensor_count_     = 0;
    size_t                       weights_buffer_bytes_ = 0;

    struct gguf_context        * gguf_ctx_             = nullptr;
    struct ggml_context        * weights_ctx_          = nullptr;
    struct ggml_backend        * backend_              = nullptr;
    struct ggml_backend_buffer * weights_buf_          = nullptr;

    // Small scalar / vector host caches read directly from F32 GGUF tensors on load
    float                        route_gate_val_       = 0.0f;
    float                        residual_gate_val_    = 0.0f;
    std::vector<float>           lexical_scale_vals_;
    std::vector<float>           length_bias_vals_;
    std::vector<float>           tag_bias_vals_;
    std::vector<float>           slot_route_scale_vals_;
};

/**
 * Compute lowercase hexadecimal SHA-256 digest of a file on disk.
 */
std::string clairic_sha256_file(const std::string & path, std::string * err = nullptr);

/**
 * Compute lowercase hexadecimal SHA-256 digest of an in-memory byte buffer.
 */
std::string clairic_sha256_bytes(const void * data, size_t nbytes);

/**
 * Memory-map a BF16 tensor (e.g. `lm_head.weight`) directly from a safetensors file without copying.
 */
bool clairic_load_lm_head_safetensors(
    const std::string    & safetensors_path,
    const std::string    & tensor_key,
    clairic_lm_head_view * view,
    std::string          * err = nullptr
);

/**
 * Unmap and close a `clairic_lm_head_view` created by `clairic_load_lm_head_safetensors`.
 */
void clairic_free_lm_head_view(clairic_lm_head_view * view);

/**
 * Parse Stage 1 `fixture.json` (`parsed_layout`, `sequence_length`, `hidden_size`) into `clairic_head_layout`.
 */
bool clairic_load_layout_from_fixture_json(
    const std::string   & fixture_json_path,
    clairic_head_layout * layout,
    int64_t             * out_seq_len,
    int64_t             * out_hidden_size,
    std::string         * err = nullptr
);

/**
 * Serialize raw outputs, optional intermediates, `manifest.json`, and `trace.json` into `out_dir`.
 */
bool clairic_dump_outputs(
    const std::string          & out_dir,
    const clairic_head_outputs & outputs,
    bool                         include_intermediates,
    std::string                * err = nullptr
);

} // namespace clairic
