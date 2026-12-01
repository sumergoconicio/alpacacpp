/*
 * File: tools/clairic-head/clairic_head.cpp
 * Purpose: Implementation of the native C++ ggml Clairic Flash head runtime.
 *
 * Implements GGUF companion loading, native GGML_TYPE_Q8_0 / GGML_TYPE_F32
 * graph execution on CPU and CUDA backends, full ClairicHead lexical routing,
 * span pointers, BIO tagging, typed lexical readout, number groups, estimate
 * lexical tempering, answer-slot routing, and zero-copy BF16 safetensors
 * vocabulary projection (read_slots) with exact full-vocab log-sum-exp.
 */

#include "clairic_head.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace clairic {

namespace {

// Constants matching clairic_runtime/model.py
constexpr int64_t MAX_SPAN              = 64;
constexpr int64_t TRIM_CLASSES          = 8;
constexpr int64_t NUMBER_DIGITS         = 12;
constexpr int64_t YEAR_DIGITS           = 4;
constexpr int64_t DIGIT_SLOTS           = NUMBER_DIGITS + YEAR_DIGITS + 2 + 2 + 2 + 2; // 24
constexpr int64_t YEAR_SLOT             = NUMBER_DIGITS;                                // 12
constexpr int64_t DAY_SLOT              = NUMBER_DIGITS + YEAR_DIGITS;                  // 16
constexpr int64_t HOUR_SLOT             = NUMBER_DIGITS + YEAR_DIGITS + 2;              // 18
constexpr int64_t MINUTE_SLOT           = NUMBER_DIGITS + YEAR_DIGITS + 4;              // 20
constexpr int64_t SECOND_SLOT           = NUMBER_DIGITS + YEAR_DIGITS + 6;              // 22
constexpr int64_t EXPONENT_CLASSES      = 29;
constexpr int64_t LEXICAL_DIGITS        = 4;
constexpr float   ESTIMATE_SPREAD_LIMIT = 2.0f;
constexpr int64_t NUMBER_GROUPS         = 10;
constexpr int64_t GROUP_CLASSES         = 1000;
constexpr float   LAYERNORM_EPS         = 1e-5f;
constexpr float   L2NORM_EPS            = 1e-12f;
constexpr int64_t ANSWER_SLOT_CHUNK     = 256;
constexpr int64_t LM_HEAD_VOCAB_TILE    = 8192;

// ROUTE_KINDS = ("text", "tags", "number", "date", "time", "estimate", "number_list", "date_list")
int route_kind_index(const std::string & group) {
    if (group == "text")        return 0;
    if (group == "tags")        return 1;
    if (group == "text_list")   return 1;
    if (group == "number")      return 2;
    if (group == "date")        return 3;
    if (group == "time")        return 4;
    if (group == "estimate")    return 5;
    if (group == "number_list") return 6;
    if (group == "date_list")   return 7;
    return -1;
}

int list_kind_embedding_index(const std::string & kind) {
    if (kind == "number_list") return 8;
    if (kind == "date_list")   return 9;
    return -1;
}

float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// IEEE-754 BF16 <-> FP32 conversion helpers
inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN -> quiet NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// Minimal self-contained FIPS 180-4 SHA-256 implementation
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_ = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        total_bits_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t * data, size_t len) {
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len_ > 0) {
            size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, data, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (i + 64 <= len) {
            compress(data + i);
            i += 64;
        }
        if (i < len) {
            buf_len_ = len - i;
            std::memcpy(buf_.data(), data + i, buf_len_);
        }
    }

    std::string final_hex() {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56) {
            std::memset(buf_.data() + buf_len_, 0, 64 - buf_len_);
            compress(buf_.data());
            buf_len_ = 0;
        }
        std::memset(buf_.data() + buf_len_, 0, 56 - buf_len_);
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((total_bits_ >> (56 - 8 * i)) & 0xFFu);
        }
        compress(buf_.data());
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t w : state_) {
            oss << std::setw(8) << w;
        }
        return oss.str();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24)
                 | (static_cast<uint32_t>(block[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(block[4 * i + 2]) << 8)
                 | (static_cast<uint32_t>(block[4 * i + 3]));
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buf_{};
    uint64_t total_bits_ = 0;
    size_t   buf_len_    = 0;
};

void set_err(std::string * err, const std::string & msg) {
    if (err) {
        *err = msg;
    }
}

std::string get_gguf_str(struct gguf_context * ctx, const char * key, const std::string & def = "") {
    int64_t id = gguf_find_key(ctx, key);
    if (id < 0) return def;
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_STRING) return def;
    return std::string(gguf_get_val_str(ctx, id));
}

struct tracked_output {
    std::string          name;
    std::vector<int64_t> pt_shape;
    struct ggml_tensor * tensor = nullptr;
    bool                 is_intermediate = false;
};

/**
 * Helper: apply PyTorch nn.LayerNorm (eps=1e-5) with affine weight and bias along ne[0].
 */
struct ggml_tensor * build_layer_norm(
    struct ggml_context * ctx,
    struct ggml_tensor  * x,
    struct ggml_tensor  * weight,
    struct ggml_tensor  * bias
) {
    struct ggml_tensor * n = ggml_norm(ctx, x, LAYERNORM_EPS);
    struct ggml_tensor * m = ggml_mul(ctx, n, weight);
    return ggml_add(ctx, m, bias);
}

/**
 * Helper: ggml_mul_mat with explicit FP32 accumulator precision (matching PyTorch
 * autocast(enabled=False) on CUDA where ggml-cuda otherwise defaults F32 GEMMs to FP16/BF16).
 * Preserves native Q8_0 execution whenever `a->type == GGML_TYPE_Q8_0`.
 */
struct ggml_tensor * build_mul_mat_fp32_acc(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    struct ggml_tensor  * b
) {
    struct ggml_tensor * y = ggml_mul_mat(ctx, a, b);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    if (a->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32) {
        ggml_prec_set_src(y, GGML_PREC_F32, 0);
        ggml_prec_set_src(y, GGML_PREC_F32, 1);
    }
    return y;
}

/**
 * Helper: execute ggml_mul_mat(weight, x) + optional bias and record native Q8_0 audit metadata.
 */
struct ggml_tensor * build_linear(
    struct ggml_context * ctx,
    struct ggml_tensor  * weight,
    struct ggml_tensor  * x,
    struct ggml_tensor  * bias,
    const std::string   & op_name,
    const std::string   & weight_orig_name,
    clairic_head_trace  & trace
) {
    clairic_mul_mat_op_record rec;
    rec.op_name       = op_name;
    rec.weight_tensor = weight_orig_name;
    rec.weight_dtype  = ggml_type_name(weight->type);
    rec.weight_ne     = { weight->ne[0], weight->ne[1], weight->ne[2], weight->ne[3] };
    rec.input_ne      = { x->ne[0], x->ne[1], x->ne[2], x->ne[3] };
    rec.native_q8_0   = (weight->type == GGML_TYPE_Q8_0);
    rec.widened       = false;
    trace.mul_mat_ops.push_back(std::move(rec));

    struct ggml_tensor * y = build_mul_mat_fp32_acc(ctx, weight, x);
    if (bias != nullptr) {
        y = ggml_add(ctx, y, bias);
    }
    return y;
}

/**
 * Helper: build one PyTorch nn.TransformerDecoderLayer(norm_first=True, activation="gelu", batch_first=True).
 * queries: [d_model, L_q, B]
 * memory:  [d_model, L_m, 1]
 * padding_mask (optional): [L_q, L_q, 1, B] F32 additive mask (0.0 or -inf)
 */
struct ggml_tensor * build_decoder_layer(
    struct ggml_context * ctx,
    struct ggml_tensor  * queries,
    struct ggml_tensor  * memory,
    struct ggml_tensor  * padding_mask,
    int                   layer_idx,
    int64_t               d_model,
    int64_t               n_heads,
    const std::string   & phase_prefix,
    clairic_head_trace  & trace,
    const std::function<struct ggml_tensor *(const std::string &)> & W
) {
    const std::string lp = "route_layers." + std::to_string(layer_idx) + ".";
    const int64_t head_dim = d_model / n_heads;
    const int64_t L_q = queries->ne[1];
    const int64_t B   = queries->ne[2];
    const int64_t L_m = memory->ne[1];
    const float   attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // 1. Pre-LN Multi-Head Self-Attention
    struct ggml_tensor * u1 = build_layer_norm(ctx, queries, W(lp + "norm1.weight"), W(lp + "norm1.bias"));
    struct ggml_tensor * sa_in_w = W(lp + "self_attn.in_proj_weight");
    struct ggml_tensor * sa_in_b = W(lp + "self_attn.in_proj_bias");
    struct ggml_tensor * qkv = build_linear(
        ctx, sa_in_w, u1, sa_in_b,
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".self_attn.in_proj",
        lp + "self_attn.in_proj_weight", trace
    );

    struct ggml_tensor * sq = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_model, L_q, B, qkv->nb[1], qkv->nb[2], 0));
    struct ggml_tensor * sk = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_model, L_q, B, qkv->nb[1], qkv->nb[2], static_cast<size_t>(d_model) * sizeof(float)));
    struct ggml_tensor * sv = ggml_cont(ctx, ggml_view_3d(ctx, qkv, d_model, L_q, B, qkv->nb[1], qkv->nb[2], static_cast<size_t>(2 * d_model) * sizeof(float)));

    struct ggml_tensor * sq_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, sq, head_dim, n_heads, L_q, B), 0, 2, 1, 3));
    struct ggml_tensor * sk_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, sk, head_dim, n_heads, L_q, B), 0, 2, 1, 3));
    struct ggml_tensor * sv_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, sv, head_dim, n_heads, L_q, B), 1, 2, 0, 3));

    struct ggml_tensor * sa_scores = build_mul_mat_fp32_acc(ctx, sk_h, sq_h); // [L_q(k), L_q(q), n_heads, B]
    struct ggml_tensor * sa_probs  = ggml_soft_max_ext(ctx, sa_scores, padding_mask, attn_scale, 0.0f);
    struct ggml_tensor * sa_ctx    = build_mul_mat_fp32_acc(ctx, sv_h, sa_probs); // [head_dim, L_q, n_heads, B]
    struct ggml_tensor * sa_merged = ggml_reshape_3d(
        ctx,
        ggml_cont(ctx, ggml_permute(ctx, sa_ctx, 0, 2, 1, 3)),
        d_model, L_q, B
    );
    struct ggml_tensor * sa_out = build_linear(
        ctx, W(lp + "self_attn.out_proj.weight"), sa_merged, W(lp + "self_attn.out_proj.bias"),
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".self_attn.out_proj",
        lp + "self_attn.out_proj.weight", trace
    );
    queries = ggml_add(ctx, queries, sa_out);

    // 2. Pre-LN Multi-Head Cross-Attention (views into Q8_0/F32 in_proj_weight remain native without widening)
    struct ggml_tensor * u2 = build_layer_norm(ctx, queries, W(lp + "norm2.weight"), W(lp + "norm2.bias"));
    struct ggml_tensor * mha_in_w = W(lp + "multihead_attn.in_proj_weight");
    struct ggml_tensor * mha_in_b = W(lp + "multihead_attn.in_proj_bias");

    struct ggml_tensor * wq = ggml_view_2d(ctx, mha_in_w, d_model, d_model, mha_in_w->nb[1], 0);
    struct ggml_tensor * wk = ggml_view_2d(ctx, mha_in_w, d_model, d_model, mha_in_w->nb[1], static_cast<size_t>(d_model) * mha_in_w->nb[1]);
    struct ggml_tensor * wv = ggml_view_2d(ctx, mha_in_w, d_model, d_model, mha_in_w->nb[1], static_cast<size_t>(2 * d_model) * mha_in_w->nb[1]);

    struct ggml_tensor * bq = ggml_view_1d(ctx, mha_in_b, d_model, 0);
    struct ggml_tensor * bk = ggml_view_1d(ctx, mha_in_b, d_model, static_cast<size_t>(d_model) * sizeof(float));
    struct ggml_tensor * bv = ggml_view_1d(ctx, mha_in_b, d_model, static_cast<size_t>(2 * d_model) * sizeof(float));

    struct ggml_tensor * cq = build_linear(
        ctx, wq, u2, bq,
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".multihead_attn.q_proj",
        lp + "multihead_attn.in_proj_weight[0:1024]", trace
    );
    struct ggml_tensor * ck = build_linear(
        ctx, wk, memory, bk,
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".multihead_attn.k_proj",
        lp + "multihead_attn.in_proj_weight[1024:2048]", trace
    );
    struct ggml_tensor * cv = build_linear(
        ctx, wv, memory, bv,
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".multihead_attn.v_proj",
        lp + "multihead_attn.in_proj_weight[2048:3072]", trace
    );

    struct ggml_tensor * cq_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, cq, head_dim, n_heads, L_q, B), 0, 2, 1, 3));
    struct ggml_tensor * ck_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, ck, head_dim, n_heads, L_m, 1), 0, 2, 1, 3));
    struct ggml_tensor * cv_h = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, cv, head_dim, n_heads, L_m, 1), 1, 2, 0, 3));

    struct ggml_tensor * ca_scores = build_mul_mat_fp32_acc(ctx, ck_h, cq_h); // [L_m, L_q, n_heads, B]
    struct ggml_tensor * ca_probs  = ggml_soft_max_ext(ctx, ca_scores, nullptr, attn_scale, 0.0f);
    struct ggml_tensor * ca_ctx    = build_mul_mat_fp32_acc(ctx, cv_h, ca_probs); // [head_dim, L_q, n_heads, B]
    struct ggml_tensor * ca_merged = ggml_reshape_3d(
        ctx,
        ggml_cont(ctx, ggml_permute(ctx, ca_ctx, 0, 2, 1, 3)),
        d_model, L_q, B
    );
    struct ggml_tensor * ca_out = build_linear(
        ctx, W(lp + "multihead_attn.out_proj.weight"), ca_merged, W(lp + "multihead_attn.out_proj.bias"),
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".multihead_attn.out_proj",
        lp + "multihead_attn.out_proj.weight", trace
    );
    queries = ggml_add(ctx, queries, ca_out);

    // 3. Pre-LN Feed-Forward Network (exact ERF GELU)
    struct ggml_tensor * u3  = build_layer_norm(ctx, queries, W(lp + "norm3.weight"), W(lp + "norm3.bias"));
    struct ggml_tensor * ff1 = build_linear(
        ctx, W(lp + "linear1.weight"), u3, W(lp + "linear1.bias"),
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".linear1",
        lp + "linear1.weight", trace
    );
    struct ggml_tensor * ff_act = ggml_gelu_erf(ctx, ff1);
    struct ggml_tensor * ff2 = build_linear(
        ctx, W(lp + "linear2.weight"), ff_act, W(lp + "linear2.bias"),
        phase_prefix + ".layer" + std::to_string(layer_idx) + ".linear2",
        lp + "linear2.weight", trace
    );
    return ggml_add(ctx, queries, ff2);
}

struct typed_bundle {
    struct ggml_tensor * digits;     // [10, 24, N]
    struct ggml_tensor * months;     // [12, N]
    struct ggml_tensor * signs;      // [2, N]
    struct ggml_tensor * exponent;   // [29, N]
    struct ggml_tensor * number;     // [151, N]
    struct ggml_tensor * slot_down;  // [832, N]
    struct ggml_tensor * slot_res;   // [254, N] (pre-sigmoid-gate linear output, matching PyTorch module hook)
};

/**
 * Helper: build ClairicHead.typed_logits + number output [151, N] in ggml.
 */
typed_bundle build_typed_logits(
    struct ggml_context        * ctx,
    struct ggml_tensor         * raw,         // [4096, N]
    struct ggml_tensor         * states,      // [4096, N]
    struct ggml_tensor         * routed,      // [1024, N]
    int64_t                      slot_rank,
    const std::vector<float>   & lex_scale,
    float                        sig_res_gate,
    const std::string          & op_tag,
    clairic_head_trace         & trace,
    const std::function<struct ggml_tensor *(const std::string &)> & W
) {
    const int64_t N = raw->ne[1];
    const float s0 = std::exp(std::min(lex_scale[0], std::log(100.0f)));
    const float s1 = std::exp(std::min(lex_scale[1], std::log(100.0f)));
    const float s2 = std::exp(std::min(lex_scale[2], std::log(100.0f)));

    struct ggml_tensor * unit        = ggml_l2_norm(ctx, raw, L2NORM_EPS);
    struct ggml_tensor * digit_unit  = ggml_l2_norm(ctx, W("digit_rows"), L2NORM_EPS);
    struct ggml_tensor * month_unit  = ggml_l2_norm(ctx, W("month_rows"), L2NORM_EPS);
    struct ggml_tensor * sign_unit   = ggml_l2_norm(ctx, W("sign_rows"), L2NORM_EPS);

    struct ggml_tensor * digit_prior = build_mul_mat_fp32_acc(ctx, digit_unit, unit); // [10, N]
    struct ggml_tensor * month_prior = build_mul_mat_fp32_acc(ctx, month_unit, unit); // [12, N]
    struct ggml_tensor * sign_prior  = build_mul_mat_fp32_acc(ctx, sign_unit, unit);  // [2, N]

    struct ggml_tensor * down_flat = build_linear(
        ctx, W("slot_down.weight"), raw, nullptr,
        op_tag + ".slot_down", "slot_down.weight", trace
    ); // [832, N]
    struct ggml_tensor * down = ggml_reshape_3d(ctx, down_flat, slot_rank, DIGIT_SLOTS + 2, N); // [32, 26, N]

    // einsum("nsr,srd->nsd", down[:, :24], slot_up)
    struct ggml_tensor * down_digits   = ggml_view_3d(ctx, down, slot_rank, DIGIT_SLOTS, N, down->nb[1], down->nb[2], 0);
    struct ggml_tensor * down_digits_p = ggml_cont(ctx, ggml_permute(ctx, down_digits, 0, 2, 1, 3)); // [32, N, 24]
    struct ggml_tensor * slot_up_t     = ggml_cont(ctx, ggml_transpose(ctx, W("slot_up")));          // [32, 10, 24]
    struct ggml_tensor * einsum_out    = build_mul_mat_fp32_acc(ctx, slot_up_t, down_digits_p);                // [10, N, 24]
    struct ggml_tensor * einsum_nsd    = ggml_cont(ctx, ggml_permute(ctx, einsum_out, 0, 2, 1, 3));  // [10, 24, N]

    struct ggml_tensor * down_month    = ggml_cont(ctx, ggml_view_2d(ctx, down, slot_rank, N, down->nb[2], static_cast<size_t>(DIGIT_SLOTS) * down->nb[1]));
    struct ggml_tensor * down_sign     = ggml_cont(ctx, ggml_view_2d(ctx, down, slot_rank, N, down->nb[2], static_cast<size_t>(DIGIT_SLOTS + 1) * down->nb[1]));
    struct ggml_tensor * month_up_t    = ggml_cont(ctx, ggml_transpose(ctx, W("month_up"))); // [32, 12]
    struct ggml_tensor * sign_up_t     = ggml_cont(ctx, ggml_transpose(ctx, W("sign_up")));  // [32, 2]
    struct ggml_tensor * month_adj     = build_mul_mat_fp32_acc(ctx, month_up_t, down_month);          // [12, N]
    struct ggml_tensor * sign_adj      = build_mul_mat_fp32_acc(ctx, sign_up_t, down_sign);            // [2, N]

    struct ggml_tensor * res_raw = build_linear(
        ctx, W("slot_residual.weight"), routed, W("slot_residual.bias"),
        op_tag + ".slot_residual", "slot_residual.weight", trace
    ); // [254, N]
    struct ggml_tensor * res = ggml_scale(ctx, res_raw, sig_res_gate);

    struct ggml_tensor * digit_res = ggml_reshape_3d(
        ctx,
        ggml_cont(ctx, ggml_view_2d(ctx, res, DIGIT_SLOTS * 10, N, res->nb[1], 0)),
        10, DIGIT_SLOTS, N
    );
    struct ggml_tensor * month_res = ggml_cont(ctx, ggml_view_2d(ctx, res, 12, N, res->nb[1], static_cast<size_t>(DIGIT_SLOTS * 10) * sizeof(float)));
    struct ggml_tensor * sign_res  = ggml_cont(ctx, ggml_view_2d(ctx, res, 2,  N, res->nb[1], static_cast<size_t>(DIGIT_SLOTS * 10 + 12) * sizeof(float)));

    // Put non-broadcast [10, 24, N] as first arg to ggml_add so [10, 1, N] broadcasts cleanly
    struct ggml_tensor * dp_scaled = ggml_scale(ctx, ggml_reshape_3d(ctx, digit_prior, 10, 1, N), s0);
    struct ggml_tensor * digits    = ggml_add(ctx, ggml_add(ctx, einsum_nsd, dp_scaled), digit_res); // [10, 24, N]
    struct ggml_tensor * months    = ggml_add(ctx, ggml_add(ctx, ggml_scale(ctx, month_prior, s1), month_adj), month_res); // [12, N]
    struct ggml_tensor * signs     = ggml_add(ctx, ggml_add(ctx, ggml_scale(ctx, sign_prior, s2), sign_adj), sign_res);    // [2, N]

    struct ggml_tensor * exp_logits = build_linear(
        ctx, W("exponent.weight"), states, W("exponent.bias"),
        op_tag + ".exponent", "exponent.weight", trace
    ); // [29, N]

    struct ggml_tensor * digits_12 = ggml_reshape_2d(
        ctx,
        ggml_cont(ctx, ggml_view_3d(ctx, digits, 10, NUMBER_DIGITS, N, digits->nb[1], digits->nb[2], 0)),
        NUMBER_DIGITS * 10, N
    );
    struct ggml_tensor * num_se     = ggml_concat(ctx, signs, exp_logits, 0);    // [31, N]
    struct ggml_tensor * num_logits = ggml_concat(ctx, num_se, digits_12, 0);    // [151, N]

    return { digits, months, signs, exp_logits, num_logits, down_flat, res_raw };
}

/**
 * Helper: compute span_scores(start, end, length_bias) with exact -inf padding for i + w >= L.
 */
clairic_tensor_f32 compute_span_scores_host(
    const std::string        & name,
    const std::vector<float> & start_scores, // [R, L]
    const std::vector<float> & end_scores,   // [R, L]
    const std::vector<float> & length_bias,  // [64]
    int64_t                    R,
    int64_t                    L
) {
    const int64_t W = static_cast<int64_t>(length_bias.size());
    clairic_tensor_f32 out;
    out.name  = name;
    out.shape = { R, L, W };
    out.data.resize(static_cast<size_t>(R * L * W));
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int64_t r = 0; r < R; ++r) {
        const float * s_row = start_scores.data() + r * L;
        const float * e_row = end_scores.data() + r * L;
        float       * o_row = out.data.data() + r * L * W;
        for (int64_t i = 0; i < L; ++i) {
            const float sv = s_row[i];
            float * o_cell = o_row + i * W;
            for (int64_t w = 0; w < W; ++w) {
                if (i + w < L) {
                    o_cell[w] = sv + e_row[i + w] + length_bias[static_cast<size_t>(w)];
                } else {
                    o_cell[w] = neg_inf;
                }
            }
        }
    }
    return out;
}

/**
 * Helper: compute temper_number(logits [R, 151], spread [R, 5]) matching model.py:1897-1910.
 */
clairic_tensor_f32 compute_temper_number_host(
    const std::string        & name,
    const std::vector<float> & logits, // [R, 151]
    const std::vector<float> & spread, // [R, 5]
    int64_t                    R
) {
    clairic_tensor_f32 out;
    out.name  = name;
    out.shape = { R, 151 };
    out.data  = logits;
    for (int64_t r = 0; r < R; ++r) {
        float temp[5];
        for (int j = 0; j < 5; ++j) {
            float sp = spread[static_cast<size_t>(r * 5 + j)];
            temp[j] = std::exp(ESTIMATE_SPREAD_LIMIT * std::tanh(sp / ESTIMATE_SPREAD_LIMIT));
        }
        float * row = out.data.data() + r * 151;
        // sign [0..1] untouched
        // exponent [2..30] divided by temp[0]
        for (int k = 0; k < EXPONENT_CLASSES; ++k) {
            row[2 + k] /= temp[0];
        }
        // first LEXICAL_DIGITS (4) digit slots divided by temp[1..4]
        for (int d = 0; d < LEXICAL_DIGITS; ++d) {
            for (int c = 0; c < 10; ++c) {
                row[2 + EXPONENT_CLASSES + d * 10 + c] /= temp[1 + d];
            }
        }
    }
    return out;
}

/**
 * Helper: compose date logits from digits [N, 24, 10] and months [N, 12] (model.py:861-880, 1285-1295).
 */
std::vector<float> compose_date_row(const float * digits_24x10, const float * months_12) {
    // year_slots: digits[12..15, 0..9] (40 floats)
    // compose_years: 400 inside years (1800..2199) + 1 outside = 401 floats
    // months: 12 floats
    // compose_two_digits(day: 1..31): 31 floats
    // total = 40 + 401 + 12 + 31 = 484 floats
    std::vector<float> out;
    out.reserve(484);
    const float * yr = digits_24x10 + YEAR_SLOT * 10;
    for (int i = 0; i < 40; ++i) out.push_back(yr[i]);

    std::vector<float> inside(400);
    double max_in = -std::numeric_limits<double>::infinity();
    for (int y = 0; y < 400; ++y) {
        int val = 1800 + y;
        int d0 = (val / 1000) % 10;
        int d1 = (val / 100)  % 10;
        int d2 = (val / 10)   % 10;
        int d3 = val % 10;
        float s = yr[0 * 10 + d0] + yr[1 * 10 + d1] + yr[2 * 10 + d2] + yr[3 * 10 + d3];
        inside[static_cast<size_t>(y)] = s;
        if (s > max_in) max_in = s;
    }
    double sum_in = 0.0;
    for (float v : inside) sum_in += std::exp(static_cast<double>(v) - max_in);
    double lse_in = max_in + std::log(sum_in);

    double total = 0.0;
    for (int p = 0; p < 4; ++p) {
        double m = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < 10; ++c) m = std::max(m, static_cast<double>(yr[p * 10 + c]));
        double s = 0.0;
        for (int c = 0; c < 10; ++c) s += std::exp(static_cast<double>(yr[p * 10 + c]) - m);
        total += (m + std::log(s));
    }
    double gap = std::min(lse_in - total, -1e-6);
    float outside = static_cast<float>(total + std::log(-std::expm1(gap)));

    for (float v : inside) out.push_back(v);
    out.push_back(outside);
    for (int i = 0; i < 12; ++i) out.push_back(months_12[i]);

    const float * day = digits_24x10 + DAY_SLOT * 10;
    for (int v = 1; v <= 31; ++v) {
        out.push_back(day[0 * 10 + (v / 10)] + day[1 * 10 + (v % 10)]);
    }
    return out;
}

/**
 * Helper: compose time logits from digits [N, 24, 10] (model.py:1296-1309).
 */
std::vector<float> compose_time_row(const float * digits_24x10) {
    // 24 hours + 60 minutes + 60 seconds = 144 floats
    std::vector<float> out;
    out.reserve(144);
    const float * hr = digits_24x10 + HOUR_SLOT * 10;
    const float * mn = digits_24x10 + MINUTE_SLOT * 10;
    const float * sc = digits_24x10 + SECOND_SLOT * 10;
    for (int v = 0; v < 24; ++v) out.push_back(hr[0 * 10 + (v / 10)] + hr[1 * 10 + (v % 10)]);
    for (int v = 0; v < 60; ++v) out.push_back(mn[0 * 10 + (v / 10)] + mn[1 * 10 + (v % 10)]);
    for (int v = 0; v < 60; ++v) out.push_back(sc[0 * 10 + (v / 10)] + sc[1 * 10 + (v % 10)]);
    return out;
}

/**
 * Helper: gather rows from row-major FP32 matrix [seq_len, hidden_size].
 */
void gather_rows_f32(
    const float                * hidden,
    int64_t                      hidden_size,
    const std::vector<int64_t> & indices,
    std::vector<float>         & dst
) {
    dst.resize(indices.size() * static_cast<size_t>(hidden_size));
    for (size_t i = 0; i < indices.size(); ++i) {
        std::memcpy(
            dst.data() + i * static_cast<size_t>(hidden_size),
            hidden + indices[i] * hidden_size,
            static_cast<size_t>(hidden_size) * sizeof(float)
        );
    }
}

/**
 * Helper: read ggml tensor into clairic_tensor_f32.
 */
clairic_tensor_f32 readback_tensor_f32(
    const std::string          & name,
    const std::vector<int64_t> & pt_shape,
    const struct ggml_tensor   * t
) {
    clairic_tensor_f32 out;
    out.name  = name;
    out.shape = pt_shape;
    int64_t numel = ggml_nelements(t);
    out.data.resize(static_cast<size_t>(numel));
    ggml_backend_tensor_get(t, out.data.data(), 0, static_cast<size_t>(numel) * sizeof(float));
    return out;
}

/**
 * Helper: compute basic tensor statistics for manifest.json.
 */
json tensor_stats_f32(const clairic_tensor_f32 & t) {
    int64_t finite_cnt = 0, nan_cnt = 0, pinf_cnt = 0, ninf_cnt = 0;
    double sum = 0.0, sum_sq = 0.0;
    float mn = std::numeric_limits<float>::infinity();
    float mx = -std::numeric_limits<float>::infinity();
    for (float v : t.data) {
        if (std::isnan(v)) {
            ++nan_cnt;
        } else if (std::isinf(v)) {
            if (v > 0) ++pinf_cnt; else ++ninf_cnt;
        } else {
            ++finite_cnt;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            sum += static_cast<double>(v);
            sum_sq += static_cast<double>(v) * static_cast<double>(v);
        }
    }
    json j;
    j["shape"] = t.shape;
    j["dtype"] = "float32";
    j["numel"] = t.data.size();
    j["nbytes"] = t.data.size() * sizeof(float);
    j["sha256"] = clairic_sha256_bytes(t.data.data(), t.data.size() * sizeof(float));
    j["all_finite"] = (nan_cnt == 0 && pinf_cnt == 0 && ninf_cnt == 0);
    j["finite_count"] = finite_cnt;
    j["nan_count"] = nan_cnt;
    j["pos_inf_count"] = pinf_cnt;
    j["neg_inf_count"] = ninf_cnt;
    if (finite_cnt > 0) {
        j["min"] = mn;
        j["max"] = mx;
        j["mean"] = sum / static_cast<double>(finite_cnt);
        j["l2_norm"] = std::sqrt(sum_sq);
    }
    return j;
}

json tensor_stats_i64(const clairic_tensor_i64 & t) {
    int64_t mn = std::numeric_limits<int64_t>::max();
    int64_t mx = std::numeric_limits<int64_t>::min();
    double sum = 0.0;
    for (int64_t v : t.data) {
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        sum += static_cast<double>(v);
    }
    json j;
    j["shape"] = t.shape;
    j["dtype"] = "int64";
    j["numel"] = t.data.size();
    j["nbytes"] = t.data.size() * sizeof(int64_t);
    j["sha256"] = clairic_sha256_bytes(t.data.data(), t.data.size() * sizeof(int64_t));
    j["all_finite"] = true;
    j["finite_count"] = t.data.size();
    if (!t.data.empty()) {
        j["min"] = mn;
        j["max"] = mx;
        j["mean"] = sum / static_cast<double>(t.data.size());
    }
    return j;
}

} // anonymous namespace

// ============================================================================
// Public utility functions
// ============================================================================

std::string clairic_sha256_bytes(const void * data, size_t nbytes) {
    Sha256 h;
    if (nbytes > 0 && data != nullptr) {
        h.update(reinterpret_cast<const uint8_t *>(data), nbytes);
    }
    return h.final_hex();
}

std::string clairic_sha256_file(const std::string & path, std::string * err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        set_err(err, "Failed to open file for SHA-256: " + path);
        return "";
    }
    Sha256 h;
    std::vector<uint8_t> buf(1024 * 1024);
    while (in) {
        in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize got = in.gcount();
        if (got > 0) {
            h.update(buf.data(), static_cast<size_t>(got));
        }
    }
    return h.final_hex();
}

bool clairic_load_lm_head_safetensors(
    const std::string    & safetensors_path,
    const std::string    & tensor_key,
    clairic_lm_head_view * view,
    std::string          * err
) {
    if (!view) {
        set_err(err, "Null clairic_lm_head_view pointer");
        return false;
    }
    *view = clairic_lm_head_view{};
    int fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (fd < 0) {
        set_err(err, "Failed to open safetensors file: " + safetensors_path);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        set_err(err, "Invalid safetensors file size: " + safetensors_path);
        return false;
    }
    uint64_t header_len = 0;
    if (::pread(fd, &header_len, sizeof(uint64_t), 0) != sizeof(uint64_t)) {
        ::close(fd);
        set_err(err, "Failed to read safetensors header length");
        return false;
    }
    if (header_len == 0 || header_len + 8 > static_cast<uint64_t>(st.st_size)) {
        ::close(fd);
        set_err(err, "Corrupt safetensors header length");
        return false;
    }
    std::string header_str(static_cast<size_t>(header_len), '\0');
    if (::pread(fd, header_str.data(), static_cast<size_t>(header_len), 8) != static_cast<ssize_t>(header_len)) {
        ::close(fd);
        set_err(err, "Failed to read safetensors JSON header");
        return false;
    }
    json hdr;
    try {
        hdr = json::parse(header_str);
    } catch (const std::exception & e) {
        ::close(fd);
        set_err(err, std::string("Failed to parse safetensors JSON header: ") + e.what());
        return false;
    }
    if (!hdr.contains(tensor_key)) {
        ::close(fd);
        set_err(err, "Key  + tensor_key +  not found in safetensors header");
        return false;
    }
    const json & meta = hdr.at(tensor_key);
    const std::string dtype = meta.at("dtype").get<std::string>();
    const auto shape = meta.at("shape").get<std::vector<int64_t>>();
    const auto offsets = meta.at("data_offsets").get<std::vector<uint64_t>>();
    if (shape.size() != 2 || offsets.size() != 2 || offsets[1] < offsets[0]) {
        ::close(fd);
        set_err(err, "Invalid shape/offsets for key  + tensor_key + ");
        return false;
    }
    if (dtype != "BF16" && dtype != "F32") {
        ::close(fd);
        set_err(err, "Unsupported lm_head dtype  + dtype +  (expected BF16 or F32)");
        return false;
    }
    const uint64_t data_base   = 8ULL + header_len;
    const uint64_t abs_start   = data_base + offsets[0];
    const uint64_t data_nbytes = offsets[1] - offsets[0];
    const uint64_t elem_size   = (dtype == "BF16") ? 2ULL : 4ULL;
    if (data_nbytes != static_cast<uint64_t>(shape[0]) * static_cast<uint64_t>(shape[1]) * elem_size) {
        ::close(fd);
        set_err(err, "Byte size mismatch for lm_head tensor");
        return false;
    }
    if (abs_start + data_nbytes > static_cast<uint64_t>(st.st_size)) {
        ::close(fd);
        set_err(err, "Tensor data_offsets exceed safetensors file size");
        return false;
    }

    void * mapped = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        ::close(fd);
        set_err(err, "mmap failed on safetensors file: " + safetensors_path);
        return false;
    }

    view->path        = safetensors_path;
    view->tensor_key  = tensor_key;
    view->vocab_size  = shape[0];
    view->hidden_size = shape[1];
    view->is_bf16     = (dtype == "BF16");
    view->data_offset = abs_start;
    view->data_nbytes = data_nbytes;
    view->mmap_base   = mapped;
    view->mmap_size   = static_cast<size_t>(st.st_size);
    view->fd          = fd;
    if (view->is_bf16) {
        view->bf16_ptr = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(mapped) + abs_start);
    } else {
        view->f32_ptr  = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(mapped) + abs_start);
    }
    return true;
}

void clairic_free_lm_head_view(clairic_lm_head_view * view) {
    if (!view) return;
    if (view->mmap_base != nullptr && view->mmap_base != MAP_FAILED) {
        ::munmap(view->mmap_base, view->mmap_size);
    }
    if (view->fd >= 0) {
        ::close(view->fd);
    }
    *view = clairic_lm_head_view{};
}

bool clairic_load_layout_from_fixture_json(
    const std::string   & fixture_json_path,
    clairic_head_layout * layout,
    int64_t             * out_seq_len,
    int64_t             * out_hidden_size,
    std::string         * err
) {
    std::ifstream in(fixture_json_path);
    if (!in) {
        set_err(err, "Failed to open fixture JSON: " + fixture_json_path);
        return false;
    }
    json j;
    try {
        in >> j;
    } catch (const std::exception & e) {
        set_err(err, std::string("Failed to parse fixture JSON: ") + e.what());
        return false;
    }
    if (out_seq_len && j.contains("sequence_length")) {
        *out_seq_len = j.at("sequence_length").get<int64_t>();
    }
    if (out_hidden_size && j.contains("hidden_size")) {
        *out_hidden_size = j.at("hidden_size").get<int64_t>();
    }
    const json & pl = j.contains("parsed_layout") ? j.at("parsed_layout") : j;
    clairic_head_layout L;
    L.start  = pl.at("start").get<int64_t>();
    L.length = pl.at("length").get<int64_t>();
    L.stop   = pl.contains("stop") ? pl.at("stop").get<int64_t>() : (L.start + L.length);
    L.kinds  = pl.at("kinds").get<std::vector<std::string>>();
    if (pl.contains("field_names")) {
        L.field_names = pl.at("field_names").get<std::vector<std::string>>();
    }
    L.queries = pl.at("queries").get<std::vector<int64_t>>();
    if (pl.contains("items")) {
        L.items = pl.at("items").get<std::vector<std::vector<int64_t>>>();
    } else {
        L.items.resize(L.queries.size());
    }
    if (pl.contains("slot_fields")) {
        L.slot_fields = pl.at("slot_fields").get<std::vector<int64_t>>();
    }
    if (pl.contains("slots")) {
        L.slots = pl.at("slots").get<std::vector<std::vector<int64_t>>>();
    }
    if (pl.contains("slot_lengths")) {
        L.slot_lengths = pl.at("slot_lengths").get<std::vector<int64_t>>();
    } else {
        for (const auto & row : L.slots) {
            L.slot_lengths.push_back(static_cast<int64_t>(row.size()));
        }
    }
    *layout = std::move(L);
    return true;
}

bool clairic_dump_outputs(
    const std::string          & out_dir,
    const clairic_head_outputs & outputs,
    bool                         include_intermediates,
    std::string                * err
) {
    std::error_code ec;
    fs::path root(out_dir);
    fs::create_directories(root / "outputs", ec);
    if (ec) {
        set_err(err, "Failed to create outputs directory: " + ec.message());
        return false;
    }
    if (include_intermediates) {
        fs::create_directories(root / "intermediates", ec);
        if (ec) {
            set_err(err, "Failed to create intermediates directory: " + ec.message());
            return false;
        }
    }

    json manifest;
    manifest["schema_version"] = "clairic_native_head_outputs/v1";
    manifest["gguf_path"] = outputs.trace.gguf_path;
    manifest["gguf_sha256"] = outputs.trace.gguf_sha256;
    manifest["precision_profile"] = outputs.trace.precision_profile;
    manifest["backend_name"] = outputs.trace.backend_name;
    manifest["raw_outputs"] = json::object();
    manifest["named_intermediates"] = json::object();

    for (const auto & [name, t] : outputs.raw_f32) {
        fs::path p = root / "outputs" / (name + ".bin");
        std::ofstream f(p, std::ios::binary);
        if (!f) {
            set_err(err, "Failed to write output binary: " + p.string());
            return false;
        }
        f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size() * sizeof(float)));
        json entry = tensor_stats_f32(t);
        entry["bin_path"] = p.string();
        manifest["raw_outputs"][name] = std::move(entry);
    }
    for (const auto & [name, t] : outputs.raw_i64) {
        fs::path p = root / "outputs" / (name + ".bin");
        std::ofstream f(p, std::ios::binary);
        if (!f) {
            set_err(err, "Failed to write output binary: " + p.string());
            return false;
        }
        f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size() * sizeof(int64_t)));
        json entry = tensor_stats_i64(t);
        entry["bin_path"] = p.string();
        manifest["raw_outputs"][name] = std::move(entry);
    }

    if (include_intermediates) {
        for (const auto & [name, t] : outputs.intermediates_f32) {
            fs::path p = root / "intermediates" / (name + ".bin");
            std::ofstream f(p, std::ios::binary);
            if (!f) {
                set_err(err, "Failed to write intermediate binary: " + p.string());
                return false;
            }
            f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size() * sizeof(float)));
            json entry = tensor_stats_f32(t);
            entry["bin_path"] = p.string();
            manifest["named_intermediates"][name] = std::move(entry);
        }
    }

    {
        std::ofstream mf(root / "manifest.json");
        if (!mf) {
            set_err(err, "Failed to write manifest.json");
            return false;
        }
        mf << manifest.dump(2) << "\n";
    }

    // Write trace.json
    const auto & tr = outputs.trace;
    json tj;
    tj["schema_version"]            = "clairic_native_head_trace/v1";
    tj["gguf_path"]                 = tr.gguf_path;
    tj["gguf_sha256"]               = tr.gguf_sha256;
    tj["precision_profile"]         = tr.precision_profile;
    tj["source_repo"]               = tr.source_repo;
    tj["source_revision"]           = tr.source_revision;
    tj["device_requested"]          = tr.device_requested;
    tj["backend_name"]              = tr.backend_name;
    tj["n_threads"]                 = tr.n_threads;
    tj["tensor_count"]              = tr.tensor_count;
    tj["q8_tensor_count"]           = tr.q8_tensor_count;
    tj["f32_tensor_count"]          = tr.f32_tensor_count;
    tj["weights_buffer_bytes"]      = tr.weights_buffer_bytes;
    tj["peak_compute_buffer_bytes"] = tr.peak_compute_buffer_bytes;
    tj["timings_ms"] = {
        { "forward_states_ms",     tr.forward_states_ms },
        { "answer_slot_states_ms", tr.answer_slot_states_ms },
        { "read_slots_ms",         tr.read_slots_ms },
        { "total_ms",              tr.total_ms }
    };
    tj["lm_head"] = {
        { "path",         tr.lm_head_path },
        { "mode",         tr.lm_head_mode },
        { "tensor_name",  tr.lm_head_tensor_name },
        { "tensor_dtype", tr.lm_head_tensor_dtype },
        { "buffer_name",  tr.lm_head_buffer_name },
        { "vocab_size",   tr.lm_head_vocab_size },
        { "hidden_size",  tr.lm_head_hidden_size },
        { "data_offset",  tr.lm_head_data_offset }
    };

    int total_mm = 0, q8_mm = 0, f32_mm = 0, widened_mm = 0;
    json ops_arr = json::array();
    for (const auto & op : tr.mul_mat_ops) {
        ++total_mm;
        if (op.native_q8_0) ++q8_mm; else ++f32_mm;
        if (op.widened) ++widened_mm;
        ops_arr.push_back({
            { "op_name",       op.op_name },
            { "weight_tensor", op.weight_tensor },
            { "weight_dtype",  op.weight_dtype },
            { "weight_ne",     op.weight_ne },
            { "input_ne",      op.input_ne },
            { "native_q8_0",   op.native_q8_0 },
            { "widened",       op.widened }
        });
    }
    tj["mul_mat_summary"] = {
        { "total_ops",      total_mm },
        { "native_q8_0_ops", q8_mm },
        { "f32_ops",         f32_mm },
        { "widened_ops",     widened_mm }
    };
    tj["mul_mat_ops"] = std::move(ops_arr);

    {
        std::ofstream tf(root / "trace.json");
        if (!tf) {
            set_err(err, "Failed to write trace.json");
            return false;
        }
        tf << tj.dump(2) << "\n";
    }
    return true;
}

// ============================================================================
// clairic_head_model implementation
// ============================================================================

clairic_head_model::clairic_head_model() = default;

clairic_head_model::~clairic_head_model() {
    unload();
}

void clairic_head_model::unload() {
    if (weights_buf_) {
        ggml_backend_buffer_free(weights_buf_);
        weights_buf_ = nullptr;
    }
    if (weights_ctx_) {
        ggml_free(weights_ctx_);
        weights_ctx_ = nullptr;
    }
    if (gguf_ctx_) {
        gguf_free(gguf_ctx_);
        gguf_ctx_ = nullptr;
    }
    if (backend_) {
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
    loaded_ = false;
}

struct ggml_tensor * clairic_head_model::get_weight(const std::string & orig_name, std::string * err) const {
    if (!weights_ctx_) {
        set_err(err, "Model not loaded");
        return nullptr;
    }
    const std::string full = tensor_prefix_ + orig_name;
    struct ggml_tensor * t = ggml_get_tensor(weights_ctx_, full.c_str());
    if (!t) {
        set_err(err, "Missing weight tensor in GGUF: " + full);
    }
    return t;
}

bool clairic_head_model::read_weight_f32(const std::string & orig_name, std::vector<float> & dst, std::string * err) const {
    struct ggml_tensor * t = get_weight(orig_name, err);
    if (!t) return false;
    if (t->type != GGML_TYPE_F32) {
        set_err(err, "Expected F32 weight for host scalar/vector read: " + orig_name);
        return false;
    }
    int64_t n = ggml_nelements(t);
    dst.resize(static_cast<size_t>(n));
    ggml_backend_tensor_get(t, dst.data(), 0, static_cast<size_t>(n) * sizeof(float));
    return true;
}

bool clairic_head_model::load(
    const std::string & gguf_path,
    const std::string & device,
    int                 n_threads,
    std::string       * err
) {
    unload();

    gguf_path_        = gguf_path;
    device_requested_ = device;
    n_threads_        = std::max(1, n_threads);

    // 1. Compute SHA-256 of companion GGUF
    gguf_sha256_ = clairic_sha256_file(gguf_path, err);
    if (gguf_sha256_.empty()) {
        return false;
    }

    // 2. Initialize selected ggml backend
    if (device == "cuda" || device == "gpu") {
        backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!backend_) {
            backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
        }
        if (!backend_) {
            set_err(err, "Failed to initialize CUDA/GPU ggml backend");
            return false;
        }
    } else if (device == "cpu") {
        backend_ = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend_) {
            set_err(err, "Failed to initialize CPU ggml backend");
            return false;
        }
        ggml_backend_cpu_set_n_threads(backend_, n_threads_);
    } else {
        set_err(err, "Unsupported device  + device +  (expected cpu or cuda)");
        return false;
    }
    backend_name_ = ggml_backend_name(backend_);

    // 3. Parse GGUF metadata & tensor descriptors (no_alloc = true)
    struct gguf_init_params gparams = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &weights_ctx_,
    };
    gguf_ctx_ = gguf_init_from_file(gguf_path.c_str(), gparams);
    if (!gguf_ctx_ || !weights_ctx_) {
        set_err(err, "gguf_init_from_file failed for: " + gguf_path);
        unload();
        return false;
    }

    precision_profile_ = get_gguf_str(gguf_ctx_, "clairic_head.precision_profile", "unknown");
    source_repo_       = get_gguf_str(gguf_ctx_, "clairic_head.source_repo", "");
    source_revision_   = get_gguf_str(gguf_ctx_, "clairic_head.source_revision", "");
    tensor_prefix_     = get_gguf_str(gguf_ctx_, "clairic_head.tensor_prefix", "clairic_head.");

    // Parse clairic_head.config_json
    const std::string cfg_str = get_gguf_str(gguf_ctx_, "clairic_head.config_json");
    if (cfg_str.empty()) {
        set_err(err, "Missing GGUF KV metadata: clairic_head.config_json");
        unload();
        return false;
    }
    try {
        json cj = json::parse(cfg_str);
        cfg_.hidden_size         = cj.value("hidden_size", 4096);
        cfg_.bins                = cj.value("bins", 256);
        cfg_.pointer_width       = cj.value("pointer_width", 256);
        cfg_.readout             = cj.value("readout", std::string("lexical"));
        cfg_.route_width         = cj.value("route_width", 1024);
        cfg_.route_layers        = cj.value("route_layers", 2);
        cfg_.route_heads         = cj.value("route_heads", 8);
        cfg_.slot_rank           = cj.value("slot_rank", 32);
        cfg_.estimate_lexical    = cj.value("estimate_lexical", true);
        cfg_.span_trim           = cj.value("span_trim", true);
        cfg_.answer_slots        = cj.value("answer_slots", true);
        cfg_.answer_slot_routing = cj.value("answer_slot_routing", true);
        cfg_.number_groups       = cj.value("number_groups", true);
        cfg_.number_pointer      = cj.value("number_pointer", true);
    } catch (const std::exception & e) {
        set_err(err, std::string("Failed to parse clairic_head.config_json: ") + e.what());
        unload();
        return false;
    }

    // Parse & verify clairic_head.tensor_map_json
    const std::string tmap_str = get_gguf_str(gguf_ctx_, "clairic_head.tensor_map_json");
    if (tmap_str.empty()) {
        set_err(err, "Missing GGUF KV metadata: clairic_head.tensor_map_json");
        unload();
        return false;
    }
    const int64_t n_tensors = gguf_get_n_tensors(gguf_ctx_);
    try {
        json tm = json::parse(tmap_str);
        if (static_cast<int64_t>(tm.size()) != n_tensors) {
            set_err(err, "tensor_map_json count (" + std::to_string(tm.size()) +
                         ") != GGUF tensor count (" + std::to_string(n_tensors) + ")");
            unload();
            return false;
        }
    } catch (const std::exception & e) {
        set_err(err, std::string("Failed to parse clairic_head.tensor_map_json: ") + e.what());
        unload();
        return false;
    }

    if (n_tensors != 96) {
        set_err(err, "Expected 96 Clairic head tensors in GGUF, got " + std::to_string(n_tensors));
        unload();
        return false;
    }

    // 4. Allocate backend weight buffer preserving exact native GGML types (Q8_0 / F32)
    weights_buf_ = ggml_backend_alloc_ctx_tensors(weights_ctx_, backend_);
    if (!weights_buf_) {
        set_err(err, "ggml_backend_alloc_ctx_tensors failed on backend " + backend_name_);
        unload();
        return false;
    }
    weights_buffer_bytes_ = ggml_backend_buffer_get_size(weights_buf_);

    // 5. Stream raw tensor payloads from GGUF file directly into backend buffer
    std::ifstream file(gguf_path, std::ios::binary);
    if (!file) {
        set_err(err, "Failed to reopen GGUF for tensor data loading: " + gguf_path);
        unload();
        return false;
    }
    const size_t data_offset = gguf_get_data_offset(gguf_ctx_);
    std::vector<uint8_t> staging;
    tensor_count_ = static_cast<int>(n_tensors);
    q8_tensor_count_ = 0;
    f32_tensor_count_ = 0;

    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf_ctx_, i);
        struct ggml_tensor * t = ggml_get_tensor(weights_ctx_, name);
        if (!t) {
            set_err(err, std::string("Internal error: tensor missing from weights_ctx: ") + name);
            unload();
            return false;
        }
        if (t->type == GGML_TYPE_Q8_0) {
            ++q8_tensor_count_;
        } else if (t->type == GGML_TYPE_F32) {
            ++f32_tensor_count_;
        }
        const size_t t_off    = data_offset + gguf_get_tensor_offset(gguf_ctx_, i);
        const size_t t_nbytes = ggml_nbytes(t);
        staging.resize(t_nbytes);
        file.seekg(static_cast<std::streamoff>(t_off), std::ios::beg);
        file.read(reinterpret_cast<char *>(staging.data()), static_cast<std::streamsize>(t_nbytes));
        if (!file) {
            set_err(err, std::string("Failed reading tensor payload from GGUF: ") + name);
            unload();
            return false;
        }
        ggml_backend_tensor_set(t, staging.data(), 0, t_nbytes);
    }

    // 6. Cache small F32 scalar/vector parameters needed for host post-ops & scaling
    std::vector<float> tmp;
    if (!read_weight_f32("route_gate", tmp, err) || tmp.size() != 1) { unload(); return false; }
    route_gate_val_ = tmp[0];

    if (!read_weight_f32("residual_gate", tmp, err) || tmp.size() != 1) { unload(); return false; }
    residual_gate_val_ = tmp[0];

    if (!read_weight_f32("lexical_scale", lexical_scale_vals_, err) || lexical_scale_vals_.size() != 3) { unload(); return false; }
    if (!read_weight_f32("length_bias", length_bias_vals_, err) || length_bias_vals_.size() != MAX_SPAN) { unload(); return false; }
    if (!read_weight_f32("tag_bias", tag_bias_vals_, err) || tag_bias_vals_.size() != 2) { unload(); return false; }
    if (cfg_.answer_slot_routing) {
        if (!read_weight_f32("slot_route_scale", slot_route_scale_vals_, err) || slot_route_scale_vals_.size() != 8) {
            unload();
            return false;
        }
    }

    loaded_ = true;
    return true;
}

bool clairic_head_model::forward(
    const float                 * hidden_states,
    int64_t                       seq_len,
    int64_t                       hidden_size,
    const clairic_head_layout   & layout,
    const clairic_lm_head_view  * lm_head,
    bool                          lm_head_bf16_mode,
    bool                          dump_intermediates,
    clairic_head_outputs        * out,
    std::string                 * err
) {
    if (!loaded_) {
        set_err(err, "clairic_head_model::forward called before load()");
        return false;
    }
    if (!hidden_states || !out) {
        set_err(err, "Null hidden_states or output pointer");
        return false;
    }
    if (hidden_size != cfg_.hidden_size) {
        set_err(err, "hidden_size mismatch: got " + std::to_string(hidden_size) +
                     ", expected " + std::to_string(cfg_.hidden_size));
        return false;
    }
    if (cfg_.readout != "lexical") {
        set_err(err, "Unsupported readout mode  + cfg_.readout +  (expected lexical)");
        return false;
    }
    const int64_t start = layout.start;
    const int64_t stop  = layout.stop;
    const int64_t doc_L = stop - start;
    if (start < 0 || doc_L <= 0 || stop > seq_len) {
        set_err(err, "Invalid layout start/stop bounds");
        return false;
    }

    const auto t_total_start = std::chrono::steady_clock::now();

    *out = clairic_head_outputs{};
    auto & trace = out->trace;
    trace.gguf_path            = gguf_path_;
    trace.gguf_sha256          = gguf_sha256_;
    trace.precision_profile    = precision_profile_;
    trace.source_repo          = source_repo_;
    trace.source_revision      = source_revision_;
    trace.device_requested     = device_requested_;
    trace.backend_name         = backend_name_;
    trace.n_threads            = n_threads_;
    trace.tensor_count         = tensor_count_;
    trace.q8_tensor_count      = q8_tensor_count_;
    trace.f32_tensor_count     = f32_tensor_count_;
    trace.weights_buffer_bytes = weights_buffer_bytes_;
    trace.lm_head_mode         = "none";

    // Weight accessor lambda
    std::string weight_err;
    auto W = [&](const std::string & name) -> struct ggml_tensor * {
        struct ggml_tensor * t = get_weight(name, &weight_err);
        return t;
    };

    // Build prediction views matching model.py::prediction_views
    const int64_t count = static_cast<int64_t>(layout.queries.size());
    if (static_cast<int64_t>(layout.kinds.size()) != count) {
        set_err(err, "layout.kinds.size() != layout.queries.size()");
        return false;
    }

    std::vector<int64_t> text_rows, tags_rows, number_rows, date_rows, time_rows, estimate_rows;
    std::vector<int64_t> number_list_rows, date_list_rows;
    for (int64_t i = 0; i < count; ++i) {
        const std::string & k = layout.kinds[static_cast<size_t>(i)];
        if (k == "text")        text_rows.push_back(i);
        else if (k == "text_list") tags_rows.push_back(i);
        else if (k == "number") number_rows.push_back(i);
        else if (k == "date")   date_rows.push_back(i);
        else if (k == "time")   time_rows.push_back(i);
        else if (k == "datetime") { date_rows.push_back(i); time_rows.push_back(i); }
        else if (k == "estimate") estimate_rows.push_back(i);
        else if (k == "number_list") number_list_rows.push_back(i);
        else if (k == "date_list")   date_list_rows.push_back(i);
        else {
            set_err(err, "Unknown field kind: " + k);
            return false;
        }
    }

    // Assemble positions and kinds for route()
    std::vector<int64_t> positions = layout.queries;
    std::vector<int32_t> kinds_vec(static_cast<size_t>(count), 0);
    for (int64_t i : text_rows)        kinds_vec[static_cast<size_t>(i)] = route_kind_index("text");
    for (int64_t i : tags_rows)        kinds_vec[static_cast<size_t>(i)] = route_kind_index("tags");
    for (int64_t i : number_rows)      kinds_vec[static_cast<size_t>(i)] = route_kind_index("number");
    for (int64_t i : date_rows)        kinds_vec[static_cast<size_t>(i)] = route_kind_index("date");
    for (int64_t i : time_rows)        kinds_vec[static_cast<size_t>(i)] = route_kind_index("time");
    for (int64_t i : estimate_rows)    kinds_vec[static_cast<size_t>(i)] = route_kind_index("estimate");
    for (int64_t i : number_list_rows) kinds_vec[static_cast<size_t>(i)] = route_kind_index("number_list");
    for (int64_t i : date_list_rows)   kinds_vec[static_cast<size_t>(i)] = route_kind_index("date_list");

    struct list_span_info {
        std::string kind;
        int64_t     n_fields = 0;
        int64_t     n_items  = 0;
        int64_t     offset   = 0;
    };
    std::vector<list_span_info> active_lists;
    for (const std::string & lk : { std::string("number_list"), std::string("date_list") }) {
        const auto & rows = (lk == "number_list") ? number_list_rows : date_list_rows;
        if (!rows.empty()) {
            list_span_info info;
            info.kind     = lk;
            info.n_fields = static_cast<int64_t>(rows.size());
            info.n_items  = static_cast<int64_t>(layout.items[static_cast<size_t>(rows[0])].size());
            info.offset   = static_cast<int64_t>(positions.size());
            int k_id = list_kind_embedding_index(lk);
            for (int64_t r : rows) {
                for (int64_t pos : layout.items[static_cast<size_t>(r)]) {
                    positions.push_back(pos);
                    kinds_vec.push_back(k_id);
                }
            }
            active_lists.push_back(info);
        }
    }

    const int64_t P = static_cast<int64_t>(positions.size());
    const float sig_route_gate    = sigmoid_f32(route_gate_val_);
    const float sig_residual_gate = sigmoid_f32(residual_gate_val_);
    const float ptr_scale         = 1.0f / std::sqrt(static_cast<float>(cfg_.pointer_width));

    // ========================================================================
    // PHASE 1: forward_states (forward_lexical)
    // ========================================================================
    {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t max_nodes = 4096;
        const size_t ctx_mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 2ULL * 1024ULL * 1024ULL;
        struct ggml_init_params params = { ctx_mem, nullptr, true };
        struct ggml_context * ctx = ggml_init(params);
        if (!ctx) {
            set_err(err, "ggml_init failed for forward_states");
            return false;
        }
        struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

        std::vector<tracked_output> outputs_to_read;
        auto mark_out = [&](const std::string & name, const std::vector<int64_t> & shape, struct ggml_tensor * t, bool is_inter) {
            if (is_inter && !dump_intermediates) return;
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
            outputs_to_read.push_back({ name, shape, t, is_inter });
        };

        // Graph inputs
        struct ggml_tensor * raw_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, P);
        ggml_set_input(raw_in);
        struct ggml_tensor * mem_hidden_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, stop);
        ggml_set_input(mem_hidden_in);
        struct ggml_tensor * kinds_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, P);
        ggml_set_input(kinds_in);

        const bool pointed = cfg_.number_pointer && !number_rows.empty();
        const bool need_tokens = !text_rows.empty() || !tags_rows.empty() || pointed;
        struct ggml_tensor * doc_hidden_in = nullptr;
        if (need_tokens) {
            doc_hidden_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, doc_L);
            ggml_set_input(doc_hidden_in);
        }

        // Helper to gather rows along ne[1] from a [D, count] tensor using an i32 index input
        struct row_gather_input {
            struct ggml_tensor * idx_tensor;
            std::vector<int32_t> idx_values;
        };
        std::vector<row_gather_input> row_gathers;
        auto select_rows = [&](struct ggml_tensor * src, const std::vector<int64_t> & rows) -> struct ggml_tensor * {
            struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(rows.size()));
            ggml_set_input(idx);
            std::vector<int32_t> vals;
            vals.reserve(rows.size());
            for (int64_t r : rows) vals.push_back(static_cast<int32_t>(r));
            row_gathers.push_back({ idx, std::move(vals) });
            return ggml_get_rows(ctx, src, idx);
        };

        // 1. route(hidden, positions, kinds, stop)
        struct ggml_tensor * q_norm = build_layer_norm(ctx, raw_in, W("norm.weight"), W("norm.bias")); // [4096, P]
        mark_out("forward_states__norm", { P, hidden_size }, q_norm, true);

        struct ggml_tensor * q_proj = build_linear(
            ctx, W("route_in.weight"), q_norm, nullptr,
            "forward_states.route_in", "route_in.weight", trace
        ); // [1024, P]
        mark_out("forward_states__route_in", { P, cfg_.route_width }, q_proj, true);

        struct ggml_tensor * k_emb = ggml_get_rows(ctx, W("kind_embedding.weight"), kinds_in); // [1024, P]
        mark_out("forward_states__kind_embedding", { P, cfg_.route_width }, k_emb, true);

        struct ggml_tensor * queries = ggml_reshape_3d(ctx, ggml_add(ctx, q_proj, k_emb), cfg_.route_width, P, 1);

        struct ggml_tensor * m_norm = build_layer_norm(ctx, mem_hidden_in, W("token_norm.weight"), W("token_norm.bias")); // [4096, stop]
        mark_out("forward_states__token_norm", { stop, hidden_size }, m_norm, true);

        struct ggml_tensor * m_proj = build_linear(
            ctx, W("memory_in.weight"), m_norm, nullptr,
            "forward_states.memory_in", "memory_in.weight", trace
        ); // [1024, stop]
        mark_out("forward_states__memory_in", { stop, cfg_.route_width }, m_proj, true);
        struct ggml_tensor * memory = ggml_reshape_3d(ctx, m_proj, cfg_.route_width, stop, 1);

        for (int l = 0; l < cfg_.route_layers; ++l) {
            queries = build_decoder_layer(
                ctx, queries, memory, nullptr, l,
                cfg_.route_width, cfg_.route_heads,
                "forward_states.route", trace, W
            );
            mark_out("forward_states__route_layers_" + std::to_string(l), { 1, P, cfg_.route_width }, queries, true);
        }

        struct ggml_tensor * q_2d = ggml_reshape_2d(ctx, queries, cfg_.route_width, P);
        struct ggml_tensor * routed = build_layer_norm(ctx, q_2d, W("route_norm.weight"), W("route_norm.bias")); // [1024, P]
        mark_out("forward_states__route_norm", { P, cfg_.route_width }, routed, true);

        struct ggml_tensor * route_out_raw = build_linear(
            ctx, W("route_out.weight"), routed, W("route_out.bias"),
            "forward_states.route_out", "route_out.weight", trace
        ); // [4096, P]
        mark_out("forward_states__route_out", { P, hidden_size }, route_out_raw, true);

        struct ggml_tensor * gated = ggml_scale(ctx, route_out_raw, sig_route_gate);

        // states = norm(raw) + gated
        struct ggml_tensor * raw_norm = build_layer_norm(ctx, raw_in, W("norm.weight"), W("norm.bias"));
        mark_out("forward_states__norm_call1", { P, hidden_size }, raw_norm, true);
        struct ggml_tensor * states = ggml_add(ctx, raw_norm, gated); // [4096, P]
        mark_out("forward_states__combined_states", { P, hidden_size }, states, true);

        // Field slices [:count]
        struct ggml_tensor * field_states = (P == count) ? states : ggml_cont(ctx, ggml_view_2d(ctx, states, hidden_size, count, states->nb[1], 0));
        struct ggml_tensor * field_raw    = (P == count) ? raw_in : ggml_cont(ctx, ggml_view_2d(ctx, raw_in, hidden_size, count, raw_in->nb[1], 0));
        struct ggml_tensor * field_routed = (P == count) ? routed : ggml_cont(ctx, ggml_view_2d(ctx, routed, cfg_.route_width, count, routed->nb[1], 0));

        // 2. Null logits
        struct ggml_tensor * null_raw = build_linear(
            ctx, W("null.weight"), field_states, W("null.bias"),
            "forward_states.null", "null.weight", trace
        ); // [1, count]
        mark_out("forward_states__null", { count, 1 }, null_raw, true);
        mark_out("null", { count }, null_raw, false);

        // 3. Document tokens & trim
        struct ggml_tensor * tokens = nullptr;
        if (need_tokens) {
            tokens = build_layer_norm(ctx, doc_hidden_in, W("token_norm.weight"), W("token_norm.bias")); // [4096, doc_L]
            mark_out("forward_states__token_norm_call1", { doc_L, hidden_size }, tokens, true);
            if (cfg_.span_trim && (!text_rows.empty() || !tags_rows.empty())) {
                struct ggml_tensor * trim_out = build_linear(
                    ctx, W("trim.weight"), tokens, W("trim.bias"),
                    "forward_states.trim", "trim.weight", trace
                ); // [16, doc_L]
                mark_out("forward_states__trim", { doc_L, 2 * TRIM_CLASSES }, trim_out, true);
                mark_out("trim", { doc_L, 2, TRIM_CLASSES }, trim_out, false);
            }
        }

        // Track temporary outputs for host post-ops (span_scores, tags, temper_number, date/time)
        struct ggml_tensor * num_copy_s_t = nullptr, * num_copy_e_t = nullptr;
        struct ggml_tensor * text_s_t = nullptr, * text_e_t = nullptr;
        struct ggml_tensor * tags_b_t = nullptr, * tags_i_t = nullptr;
        struct ggml_tensor * est_num_raw_t = nullptr, * est_spread_t = nullptr;
        struct ggml_tensor * typed_digits_t = nullptr, * typed_months_t = nullptr, * typed_number_t = nullptr;

        // 4. Number copy pointer
        struct ggml_tensor * span_key_t = nullptr;
        if (pointed) {
            struct ggml_tensor * num_s = select_rows(field_states, number_rows);
            struct ggml_tensor * cq = build_linear(
                ctx, W("copy_query.weight"), num_s, W("copy_query.bias"),
                "forward_states.copy_query", "copy_query.weight", trace
            ); // [512, R_num]
            mark_out("forward_states__copy_query", { static_cast<int64_t>(number_rows.size()), 2 * cfg_.pointer_width }, cq, true);

            span_key_t = build_linear(
                ctx, W("span_key.weight"), tokens, W("span_key.bias"),
                "forward_states.span_key.number_copy", "span_key.weight", trace
            ); // [512, doc_L]
            mark_out("forward_states__span_key", { doc_L, 2 * cfg_.pointer_width }, span_key_t, true);

            struct ggml_tensor * qs = ggml_cont(ctx, ggml_view_2d(ctx, cq, cfg_.pointer_width, number_rows.size(), cq->nb[1], 0));
            struct ggml_tensor * qe = ggml_cont(ctx, ggml_view_2d(ctx, cq, cfg_.pointer_width, number_rows.size(), cq->nb[1], static_cast<size_t>(cfg_.pointer_width) * sizeof(float)));
            struct ggml_tensor * ks = ggml_cont(ctx, ggml_view_2d(ctx, span_key_t, cfg_.pointer_width, doc_L, span_key_t->nb[1], 0));
            struct ggml_tensor * ke = ggml_cont(ctx, ggml_view_2d(ctx, span_key_t, cfg_.pointer_width, doc_L, span_key_t->nb[1], static_cast<size_t>(cfg_.pointer_width) * sizeof(float)));

            num_copy_s_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, ks, qs), ptr_scale); // [doc_L, R_num]
            num_copy_e_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, ke, qe), ptr_scale); // [doc_L, R_num]
            ggml_set_output(num_copy_s_t); ggml_build_forward_expand(gf, num_copy_s_t);
            ggml_set_output(num_copy_e_t); ggml_build_forward_expand(gf, num_copy_e_t);

            struct ggml_tensor * cg = build_linear(
                ctx, W("copy_gate.weight"), num_s, W("copy_gate.bias"),
                "forward_states.copy_gate", "copy_gate.weight", trace
            ); // [1, R_num]
            mark_out("forward_states__copy_gate", { static_cast<int64_t>(number_rows.size()), 1 }, cg, true);
            mark_out("number_copy_gate", { static_cast<int64_t>(number_rows.size()) }, cg, false);
        }

        // 5. Text span pointer
        if (!text_rows.empty()) {
            struct ggml_tensor * txt_s = select_rows(field_states, text_rows);
            struct ggml_tensor * sq = build_linear(
                ctx, W("span_query.weight"), txt_s, W("span_query.bias"),
                "forward_states.span_query", "span_query.weight", trace
            ); // [512, R_text]
            mark_out("forward_states__span_query", { static_cast<int64_t>(text_rows.size()), 2 * cfg_.pointer_width }, sq, true);

            struct ggml_tensor * sk = build_linear(
                ctx, W("span_key.weight"), tokens, W("span_key.bias"),
                "forward_states.span_key.text", "span_key.weight", trace
            ); // [512, doc_L]
            mark_out(pointed ? "forward_states__span_key_call1" : "forward_states__span_key", { doc_L, 2 * cfg_.pointer_width }, sk, true);

            struct ggml_tensor * qs = ggml_cont(ctx, ggml_view_2d(ctx, sq, cfg_.pointer_width, text_rows.size(), sq->nb[1], 0));
            struct ggml_tensor * qe = ggml_cont(ctx, ggml_view_2d(ctx, sq, cfg_.pointer_width, text_rows.size(), sq->nb[1], static_cast<size_t>(cfg_.pointer_width) * sizeof(float)));
            struct ggml_tensor * ks = ggml_cont(ctx, ggml_view_2d(ctx, sk, cfg_.pointer_width, doc_L, sk->nb[1], 0));
            struct ggml_tensor * ke = ggml_cont(ctx, ggml_view_2d(ctx, sk, cfg_.pointer_width, doc_L, sk->nb[1], static_cast<size_t>(cfg_.pointer_width) * sizeof(float)));

            text_s_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, ks, qs), ptr_scale); // [doc_L, R_text]
            text_e_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, ke, qe), ptr_scale); // [doc_L, R_text]
            ggml_set_output(text_s_t); ggml_build_forward_expand(gf, text_s_t);
            ggml_set_output(text_e_t); ggml_build_forward_expand(gf, text_e_t);
        }

        // 6. BIO tags (text_list)
        if (!tags_rows.empty()) {
            struct ggml_tensor * tag_s = select_rows(field_states, tags_rows);
            struct ggml_tensor * tq = build_linear(
                ctx, W("tag_query.weight"), tag_s, W("tag_query.bias"),
                "forward_states.tag_query", "tag_query.weight", trace
            ); // [512, R_tags]
            mark_out("forward_states__tag_query", { static_cast<int64_t>(tags_rows.size()), 2 * cfg_.pointer_width }, tq, true);

            struct ggml_tensor * tk = build_linear(
                ctx, W("tag_key.weight"), tokens, W("tag_key.bias"),
                "forward_states.tag_key", "tag_key.weight", trace
            ); // [256, doc_L]
            mark_out("forward_states__tag_key", { doc_L, cfg_.pointer_width }, tk, true);

            struct ggml_tensor * qb = ggml_cont(ctx, ggml_view_2d(ctx, tq, cfg_.pointer_width, tags_rows.size(), tq->nb[1], 0));
            struct ggml_tensor * qi = ggml_cont(ctx, ggml_view_2d(ctx, tq, cfg_.pointer_width, tags_rows.size(), tq->nb[1], static_cast<size_t>(cfg_.pointer_width) * sizeof(float)));

            tags_b_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, tk, qb), ptr_scale); // [doc_L, R_tags]
            tags_i_t = ggml_scale(ctx, build_mul_mat_fp32_acc(ctx, tk, qi), ptr_scale); // [doc_L, R_tags]
            ggml_set_output(tags_b_t); ggml_build_forward_expand(gf, tags_b_t);
            ggml_set_output(tags_i_t); ggml_build_forward_expand(gf, tags_i_t);
        }

        // 7. Lexical typed readout (number, date, time) + number_groups
        std::vector<int64_t> typed_selected;
        typed_selected.insert(typed_selected.end(), number_rows.begin(), number_rows.end());
        typed_selected.insert(typed_selected.end(), date_rows.begin(), date_rows.end());
        typed_selected.insert(typed_selected.end(), time_rows.begin(), time_rows.end());
        int typed_call_idx = 0;

        if (!typed_selected.empty()) {
            struct ggml_tensor * t_raw    = select_rows(field_raw, typed_selected);
            struct ggml_tensor * t_states = select_rows(field_states, typed_selected);
            struct ggml_tensor * t_routed = select_rows(field_routed, typed_selected);
            auto tb = build_typed_logits(
                ctx, t_raw, t_states, t_routed,
                cfg_.slot_rank, lexical_scale_vals_, sig_residual_gate,
                "forward_states.typed", trace, W
            );
            const int64_t R_typed = static_cast<int64_t>(typed_selected.size());
            mark_out("forward_states__slot_down", { R_typed, (DIGIT_SLOTS + 2) * cfg_.slot_rank }, tb.slot_down, true);
            mark_out("forward_states__slot_residual", { R_typed, DIGIT_SLOTS * 10 + 12 + 2 }, tb.slot_res, true);
            mark_out("forward_states__exponent", { R_typed, EXPONENT_CLASSES }, tb.exponent, true);
            ++typed_call_idx;

            typed_number_t = tb.number;
            ggml_set_output(typed_number_t); ggml_build_forward_expand(gf, typed_number_t);
            if (!date_rows.empty() || !time_rows.empty()) {
                typed_digits_t = tb.digits;
                typed_months_t = tb.months;
                ggml_set_output(typed_digits_t); ggml_build_forward_expand(gf, typed_digits_t);
                ggml_set_output(typed_months_t); ggml_build_forward_expand(gf, typed_months_t);
            }

            if (!number_rows.empty() && cfg_.number_groups) {
                struct ggml_tensor * num_s = select_rows(field_states, number_rows);
                struct ggml_tensor * ng_down = build_linear(
                    ctx, W("number_group_down.weight"), num_s, W("number_group_down.bias"),
                    "forward_states.number_group_down", "number_group_down.weight", trace
                ); // [256, R_num]
                mark_out("forward_states__number_group_down", { static_cast<int64_t>(number_rows.size()), 256 }, ng_down, true);

                struct ggml_tensor * ng_act = ggml_gelu_erf(ctx, ng_down);
                struct ggml_tensor * ng_up = build_linear(
                    ctx, W("number_group_up.weight"), ng_act, W("number_group_up.bias"),
                    "forward_states.number_group_up", "number_group_up.weight", trace
                ); // [10000, R_num]
                mark_out("forward_states__number_group_up", { static_cast<int64_t>(number_rows.size()), NUMBER_GROUPS * GROUP_CLASSES }, ng_up, true);
                mark_out("number_groups", { static_cast<int64_t>(number_rows.size()), NUMBER_GROUPS, GROUP_CLASSES }, ng_up, false);
            }
        }

        // 8. Estimate & Estimate Lexical
        if (!estimate_rows.empty()) {
            const int64_t R_est = static_cast<int64_t>(estimate_rows.size());
            struct ggml_tensor * est_s = select_rows(field_states, estimate_rows);

            struct ggml_tensor * est_bins = build_linear(
                ctx, W("bins.weight"), est_s, W("bins.bias"),
                "forward_states.bins", "bins.weight", trace
            );
            mark_out("forward_states__bins", { R_est, cfg_.bins }, est_bins, true);
            mark_out("estimate", { R_est, cfg_.bins }, est_bins, false);

            struct ggml_tensor * est_off = build_linear(
                ctx, W("offset.weight"), est_s, W("offset.bias"),
                "forward_states.offset", "offset.weight", trace
            );
            mark_out("forward_states__offset", { R_est, cfg_.bins }, est_off, true);
            mark_out("estimate_offset", { R_est, cfg_.bins }, est_off, false);

            struct ggml_tensor * est_ovf = build_linear(
                ctx, W("overflow.weight"), est_s, W("overflow.bias"),
                "forward_states.overflow", "overflow.weight", trace
            );
            mark_out("forward_states__overflow", { R_est, 2 }, est_ovf, true);
            mark_out("estimate_overflow", { R_est, 2 }, est_ovf, false);

            if (cfg_.estimate_lexical) {
                struct ggml_tensor * est_raw    = select_rows(field_raw, estimate_rows);
                struct ggml_tensor * est_routed = select_rows(field_routed, estimate_rows);
                auto eb = build_typed_logits(
                    ctx, est_raw, est_s, est_routed,
                    cfg_.slot_rank, lexical_scale_vals_, sig_residual_gate,
                    "forward_states.estimate_lexical", trace, W
                );
                const std::string sfx = (typed_call_idx > 0) ? ("_call" + std::to_string(typed_call_idx)) : "";
                mark_out("forward_states__slot_down" + sfx, { R_est, (DIGIT_SLOTS + 2) * cfg_.slot_rank }, eb.slot_down, true);
                mark_out("forward_states__slot_residual" + sfx, { R_est, DIGIT_SLOTS * 10 + 12 + 2 }, eb.slot_res, true);
                mark_out("forward_states__exponent" + sfx, { R_est, EXPONENT_CLASSES }, eb.exponent, true);

                est_num_raw_t = eb.number;
                mark_out("estimate_number_raw", { R_est, 151 }, est_num_raw_t, false);

                est_spread_t = build_linear(
                    ctx, W("estimate_spread.weight"), est_s, W("estimate_spread.bias"),
                    "forward_states.estimate_spread", "estimate_spread.weight", trace
                );
                mark_out("forward_states__estimate_spread", { R_est, 1 + LEXICAL_DIGITS }, est_spread_t, true);
                ggml_set_output(est_spread_t); ggml_build_forward_expand(gf, est_spread_t);

                struct ggml_tensor * eg = build_linear(
                    ctx, W("estimate_gate.weight"), est_s, W("estimate_gate.bias"),
                    "forward_states.estimate_gate", "estimate_gate.weight", trace
                );
                mark_out("forward_states__estimate_gate", { R_est, 1 }, eg, true);
                mark_out("estimate_gate", { R_est }, eg, false);
            }
        }

        // 9. List items (number_list, date_list) if present
        struct list_graph_outputs {
            list_span_info       info;
            struct ggml_tensor * end_t    = nullptr;
            struct ggml_tensor * number_t = nullptr;
            struct ggml_tensor * digits_t = nullptr;
            struct ggml_tensor * months_t = nullptr;
            struct ggml_tensor * groups_t = nullptr;
        };
        std::vector<list_graph_outputs> list_outs;
        for (const auto & info : active_lists) {
            const int64_t total_items = info.n_fields * info.n_items;
            std::vector<int64_t> item_rows(static_cast<size_t>(total_items));
            for (int64_t i = 0; i < total_items; ++i) item_rows[static_cast<size_t>(i)] = info.offset + i;

            struct ggml_tensor * i_states = select_rows(states, item_rows);
            struct ggml_tensor * i_raw    = select_rows(raw_in, item_rows);
            struct ggml_tensor * i_routed = select_rows(routed, item_rows);

            list_graph_outputs lo;
            lo.info  = info;
            lo.end_t = build_linear(
                ctx, W("item_end.weight"), i_states, W("item_end.bias"),
                "forward_states." + info.kind + ".item_end", "item_end.weight", trace
            );
            mark_out(info.kind + "_end", { info.n_fields, info.n_items }, lo.end_t, false);

            auto lb = build_typed_logits(
                ctx, i_raw, i_states, i_routed,
                cfg_.slot_rank, lexical_scale_vals_, sig_residual_gate,
                "forward_states." + info.kind, trace, W
            );
            if (info.kind == "number_list") {
                lo.number_t = lb.number;
                mark_out("number_list", { info.n_fields, info.n_items, 151 }, lo.number_t, false);
                if (cfg_.number_groups) {
                    struct ggml_tensor * ng_d = build_linear(
                        ctx, W("number_group_down.weight"), i_states, W("number_group_down.bias"),
                        "forward_states.number_list.group_down", "number_group_down.weight", trace
                    );
                    lo.groups_t = build_linear(
                        ctx, W("number_group_up.weight"), ggml_gelu_erf(ctx, ng_d), W("number_group_up.bias"),
                        "forward_states.number_list.group_up", "number_group_up.weight", trace
                    );
                    mark_out("number_list_groups", { info.n_fields, info.n_items, NUMBER_GROUPS, GROUP_CLASSES }, lo.groups_t, false);
                }
            } else {
                lo.digits_t = lb.digits;
                lo.months_t = lb.months;
                ggml_set_output(lo.digits_t); ggml_build_forward_expand(gf, lo.digits_t);
                ggml_set_output(lo.months_t); ggml_build_forward_expand(gf, lo.months_t);
            }
            list_outs.push_back(lo);
        }

        if (!weight_err.empty()) {
            set_err(err, weight_err);
            ggml_free(ctx);
            return false;
        }

        // Allocate & execute Phase 1 graph
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            set_err(err, "ggml_gallocr_alloc_graph failed for forward_states");
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            return false;
        }
        trace.peak_compute_buffer_bytes = std::max(
            trace.peak_compute_buffer_bytes,
            ggml_gallocr_get_buffer_size(galloc, 0)
        );

        // Populate graph inputs
        std::vector<float> raw_host;
        gather_rows_f32(hidden_states, hidden_size, positions, raw_host);
        ggml_backend_tensor_set(raw_in, raw_host.data(), 0, raw_host.size() * sizeof(float));
        ggml_backend_tensor_set(mem_hidden_in, hidden_states, 0, static_cast<size_t>(stop * hidden_size) * sizeof(float));
        ggml_backend_tensor_set(kinds_in, kinds_vec.data(), 0, kinds_vec.size() * sizeof(int32_t));
        if (doc_hidden_in) {
            ggml_backend_tensor_set(
                doc_hidden_in,
                hidden_states + start * hidden_size,
                0,
                static_cast<size_t>(doc_L * hidden_size) * sizeof(float)
            );
        }
        for (const auto & rg : row_gathers) {
            ggml_backend_tensor_set(rg.idx_tensor, rg.idx_values.data(), 0, rg.idx_values.size() * sizeof(int32_t));
        }

        if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
            set_err(err, "ggml_backend_graph_compute failed for forward_states");
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
            return false;
        }

        // Read back marked raw outputs & intermediates
        for (const auto & item : outputs_to_read) {
            auto t = readback_tensor_f32(item.name, item.pt_shape, item.tensor);
            if (item.is_intermediate) {
                out->intermediates_f32[item.name] = std::move(t);
            } else {
                out->raw_f32[item.name] = std::move(t);
            }
        }

        // Host post-ops (exact -inf masks, zero BIO column, temper_number, date/time composition)
        if (pointed) {
            auto s_vec = readback_tensor_f32("nc_s", { static_cast<int64_t>(number_rows.size()), doc_L }, num_copy_s_t).data;
            auto e_vec = readback_tensor_f32("nc_e", { static_cast<int64_t>(number_rows.size()), doc_L }, num_copy_e_t).data;
            out->raw_f32["number_copy"] = compute_span_scores_host(
                "number_copy", s_vec, e_vec, length_bias_vals_, static_cast<int64_t>(number_rows.size()), doc_L
            );
        }
        if (!text_rows.empty()) {
            auto s_vec = readback_tensor_f32("tx_s", { static_cast<int64_t>(text_rows.size()), doc_L }, text_s_t).data;
            auto e_vec = readback_tensor_f32("tx_e", { static_cast<int64_t>(text_rows.size()), doc_L }, text_e_t).data;
            out->raw_f32["text"] = compute_span_scores_host(
                "text", s_vec, e_vec, length_bias_vals_, static_cast<int64_t>(text_rows.size()), doc_L
            );
        }
        if (!tags_rows.empty()) {
            const int64_t R_tags = static_cast<int64_t>(tags_rows.size());
            auto b_vec = readback_tensor_f32("tg_b", { R_tags, doc_L }, tags_b_t).data;
            auto i_vec = readback_tensor_f32("tg_i", { R_tags, doc_L }, tags_i_t).data;
            clairic_tensor_f32 tags_out;
            tags_out.name  = "tags";
            tags_out.shape = { R_tags, doc_L, 3 };
            tags_out.data.resize(static_cast<size_t>(R_tags * doc_L * 3));
            for (int64_t idx = 0; idx < R_tags * doc_L; ++idx) {
                tags_out.data[static_cast<size_t>(idx * 3 + 0)] = 0.0f;
                tags_out.data[static_cast<size_t>(idx * 3 + 1)] = b_vec[static_cast<size_t>(idx)] + tag_bias_vals_[0];
                tags_out.data[static_cast<size_t>(idx * 3 + 2)] = i_vec[static_cast<size_t>(idx)] + tag_bias_vals_[1];
            }
            out->raw_f32["tags"] = std::move(tags_out);
        }
        if (!typed_selected.empty()) {
            const int64_t R_num  = static_cast<int64_t>(number_rows.size());
            const int64_t R_date = static_cast<int64_t>(date_rows.size());
            const int64_t R_time = static_cast<int64_t>(time_rows.size());
            if (R_num > 0) {
                auto num_all = readback_tensor_f32("num_all", { static_cast<int64_t>(typed_selected.size()), 151 }, typed_number_t).data;
                clairic_tensor_f32 num_out;
                num_out.name  = "number";
                num_out.shape = { R_num, 151 };
                num_out.data.assign(num_all.begin(), num_all.begin() + R_num * 151);
                out->raw_f32["number"] = std::move(num_out);
            }
            if (R_date > 0 || R_time > 0) {
                auto dig_all = readback_tensor_f32("dig_all", { static_cast<int64_t>(typed_selected.size()), DIGIT_SLOTS, 10 }, typed_digits_t).data;
                auto mon_all = readback_tensor_f32("mon_all", { static_cast<int64_t>(typed_selected.size()), 12 }, typed_months_t).data;
                if (R_date > 0) {
                    clairic_tensor_f32 date_out;
                    date_out.name = "date";
                    date_out.shape = { R_date, 484 };
                    for (int64_t r = 0; r < R_date; ++r) {
                        int64_t idx = R_num + r;
                        auto row = compose_date_row(dig_all.data() + idx * 240, mon_all.data() + idx * 12);
                        date_out.data.insert(date_out.data.end(), row.begin(), row.end());
                    }
                    out->raw_f32["date"] = std::move(date_out);
                }
                if (R_time > 0) {
                    clairic_tensor_f32 time_out;
                    time_out.name = "time";
                    time_out.shape = { R_time, 144 };
                    for (int64_t r = 0; r < R_time; ++r) {
                        int64_t idx = R_num + R_date + r;
                        auto row = compose_time_row(dig_all.data() + idx * 240);
                        time_out.data.insert(time_out.data.end(), row.begin(), row.end());
                    }
                    out->raw_f32["time"] = std::move(time_out);
                }
            }
        }
        if (!estimate_rows.empty() && cfg_.estimate_lexical) {
            const int64_t R_est = static_cast<int64_t>(estimate_rows.size());
            auto sp_vec = readback_tensor_f32("est_sp", { R_est, 5 }, est_spread_t).data;
            out->raw_f32["estimate_number"] = compute_temper_number_host(
                "estimate_number", out->raw_f32["estimate_number_raw"].data, sp_vec, R_est
            );
        }
        for (const auto & lo : list_outs) {
            if (lo.info.kind == "date_list") {
                const int64_t N_items = lo.info.n_fields * lo.info.n_items;
                auto dig_all = readback_tensor_f32("dl_dig", { N_items, DIGIT_SLOTS, 10 }, lo.digits_t).data;
                auto mon_all = readback_tensor_f32("dl_mon", { N_items, 12 }, lo.months_t).data;
                clairic_tensor_f32 dl_out;
                dl_out.name = "date_list";
                dl_out.shape = { lo.info.n_fields, lo.info.n_items, 484 };
                for (int64_t i = 0; i < N_items; ++i) {
                    auto row = compose_date_row(dig_all.data() + i * 240, mon_all.data() + i * 12);
                    dl_out.data.insert(dl_out.data.end(), row.begin(), row.end());
                }
                out->raw_f32["date_list"] = std::move(dl_out);
            }
        }

        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        const auto t1 = std::chrono::steady_clock::now();
        trace.forward_states_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // ========================================================================
    // PHASE 2: answer_slot_states (if layout.slots is non-empty)
    // ========================================================================
    clairic_tensor_f32 slot_states_f32;
    const int64_t S = static_cast<int64_t>(layout.slots.size());
    int64_t slot_width = 0;
    if (S > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (const auto & row : layout.slots) {
            slot_width = std::max(slot_width, static_cast<int64_t>(row.size()));
        }
        if (slot_width <= 0 || static_cast<int64_t>(layout.slot_fields.size()) != S) {
            set_err(err, "Invalid answer-slot layout dimensions");
            return false;
        }

        // Right-pad slot positions with last valid token index
        std::vector<std::vector<int64_t>> padded_pos(static_cast<size_t>(S), std::vector<int64_t>(static_cast<size_t>(slot_width)));
        std::vector<int64_t> slot_lens(static_cast<size_t>(S));
        std::vector<int64_t> field_queries(static_cast<size_t>(S));
        std::vector<int32_t> slot_kinds(static_cast<size_t>(S));
        for (int64_t s = 0; s < S; ++s) {
            const auto & row = layout.slots[static_cast<size_t>(s)];
            slot_lens[static_cast<size_t>(s)] = static_cast<int64_t>(row.size());
            for (int64_t c = 0; c < slot_width; ++c) {
                padded_pos[static_cast<size_t>(s)][static_cast<size_t>(c)] =
                    (c < static_cast<int64_t>(row.size())) ? row[static_cast<size_t>(c)] : row.back();
            }
            int64_t fidx = layout.slot_fields[static_cast<size_t>(s)];
            field_queries[static_cast<size_t>(s)] = layout.queries[static_cast<size_t>(fidx)];
            slot_kinds[static_cast<size_t>(s)] = route_kind_index(layout.kinds[static_cast<size_t>(fidx)]);
        }

        slot_states_f32.name  = "answer_slot_states__output";
        slot_states_f32.shape = { S, slot_width, hidden_size };
        slot_states_f32.data.resize(static_cast<size_t>(S * slot_width * hidden_size));

        if (!cfg_.answer_slot_routing) {
            for (int64_t s = 0; s < S; ++s) {
                for (int64_t c = 0; c < slot_width; ++c) {
                    std::memcpy(
                        slot_states_f32.data.data() + (s * slot_width + c) * hidden_size,
                        hidden_states + padded_pos[static_cast<size_t>(s)][static_cast<size_t>(c)] * hidden_size,
                        static_cast<size_t>(hidden_size) * sizeof(float)
                    );
                }
            }
        } else {
            // Compute memory = memory_in(token_norm(hidden[:stop])) once
            std::vector<float> memory_host(static_cast<size_t>(stop * cfg_.route_width));
            {
                const size_t max_nodes = 256;
                const size_t ctx_mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 512ULL * 1024ULL;
                struct ggml_init_params params = { ctx_mem, nullptr, true };
                struct ggml_context * ctx = ggml_init(params);
                struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

                struct ggml_tensor * mh_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, stop);
                ggml_set_input(mh_in);
                struct ggml_tensor * tn = build_layer_norm(ctx, mh_in, W("token_norm.weight"), W("token_norm.bias"));
                if (dump_intermediates) { ggml_set_output(tn); ggml_build_forward_expand(gf, tn); }
                struct ggml_tensor * mem = build_linear(
                    ctx, W("memory_in.weight"), tn, nullptr,
                    "answer_slot_states.memory_in", "memory_in.weight", trace
                );
                ggml_set_output(mem);
                ggml_build_forward_expand(gf, mem);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
                if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                    set_err(err, "ggml_gallocr_alloc_graph failed for answer_slot_states memory");
                    ggml_gallocr_free(galloc);
                    ggml_free(ctx);
                    return false;
                }
                trace.peak_compute_buffer_bytes = std::max(trace.peak_compute_buffer_bytes, ggml_gallocr_get_buffer_size(galloc, 0));
                ggml_backend_tensor_set(mh_in, hidden_states, 0, static_cast<size_t>(stop * hidden_size) * sizeof(float));
                if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
                    set_err(err, "ggml_backend_graph_compute failed for answer_slot_states memory");
                    ggml_gallocr_free(galloc);
                    ggml_free(ctx);
                    return false;
                }
                if (dump_intermediates) {
                    out->intermediates_f32["answer_slot_states__token_norm"] = readback_tensor_f32(
                        "answer_slot_states__token_norm", { stop, hidden_size }, tn
                    );
                }
                ggml_backend_tensor_get(mem, memory_host.data(), 0, memory_host.size() * sizeof(float));
                if (dump_intermediates) {
                    clairic_tensor_f32 mi;
                    mi.name = "answer_slot_states__memory_in";
                    mi.shape = { stop, cfg_.route_width };
                    mi.data = memory_host;
                    out->intermediates_f32[mi.name] = std::move(mi);
                }
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
            }

            // Process field chunks exactly matching model.py:1219-1245
            const int64_t field_batch = std::max<int64_t>(
                1, std::min<int64_t>(ANSWER_SLOT_CHUNK / (slot_width + 1), 262144 / stop)
            );
            int call_idx = 0;
            for (int64_t first = 0; first < S; first += field_batch, ++call_idx) {
                const int64_t last = std::min<int64_t>(S, first + field_batch);
                const int64_t B    = last - first;
                const int64_t L_q  = slot_width + 1;
                const std::string sfx = (call_idx > 0) ? ("_call" + std::to_string(call_idx)) : "";

                const size_t max_nodes = 1024;
                const size_t ctx_mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 1024ULL * 1024ULL;
                struct ggml_init_params params = { ctx_mem, nullptr, true };
                struct ggml_context * ctx = ggml_init(params);
                struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

                std::vector<tracked_output> chunk_inters;
                auto mark_inter = [&](const std::string & name, const std::vector<int64_t> & shape, struct ggml_tensor * t) {
                    if (!dump_intermediates) return;
                    ggml_set_output(t);
                    ggml_build_forward_expand(gf, t);
                    chunk_inters.push_back({ name, shape, t, true });
                };

                struct ggml_tensor * q_hid_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, L_q, B);
                ggml_set_input(q_hid_in);
                struct ggml_tensor * mem_in   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cfg_.route_width, stop, 1);
                ggml_set_input(mem_in);
                struct ggml_tensor * k_in     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, B);
                ggml_set_input(k_in);
                struct ggml_tensor * mask_in  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, L_q, L_q, 1, B);
                ggml_set_input(mask_in);

                struct ggml_tensor * q_norm = build_layer_norm(ctx, q_hid_in, W("norm.weight"), W("norm.bias")); // [4096, L_q, B]
                mark_inter("answer_slot_states__norm" + sfx, { B, L_q, hidden_size }, q_norm);

                struct ggml_tensor * q_proj = build_linear(
                    ctx, W("route_in.weight"), q_norm, nullptr,
                    "answer_slot_states.chunk" + std::to_string(call_idx) + ".route_in",
                    "route_in.weight", trace
                ); // [1024, L_q, B]
                mark_inter("answer_slot_states__route_in" + sfx, { B, L_q, cfg_.route_width }, q_proj);

                struct ggml_tensor * k_emb = ggml_get_rows(ctx, W("kind_embedding.weight"), k_in); // [1024, B]
                mark_inter("answer_slot_states__kind_embedding" + sfx, { B, cfg_.route_width }, k_emb);

                struct ggml_tensor * k_emb_3d = ggml_reshape_3d(ctx, k_emb, cfg_.route_width, 1, B);
                struct ggml_tensor * queries  = ggml_add(ctx, q_proj, k_emb_3d); // [1024, L_q, B]

                for (int l = 0; l < cfg_.route_layers; ++l) {
                    queries = build_decoder_layer(
                        ctx, queries, mem_in, mask_in, l,
                        cfg_.route_width, cfg_.route_heads,
                        "answer_slot_states.chunk" + std::to_string(call_idx), trace, W
                    );
                    mark_inter("answer_slot_states__route_layers_" + std::to_string(l) + sfx, { B, L_q, cfg_.route_width }, queries);
                }

                // Drop prepended field-query column 0: queries[:, 1:] -> [1024, slot_width, B]
                struct ggml_tensor * q_slots = ggml_cont(
                    ctx,
                    ggml_view_3d(ctx, queries, cfg_.route_width, slot_width, B, queries->nb[1], queries->nb[2], queries->nb[1])
                );
                struct ggml_tensor * q_rn = build_layer_norm(ctx, q_slots, W("route_norm.weight"), W("route_norm.bias"));
                mark_inter("answer_slot_states__route_norm" + sfx, { B, slot_width, cfg_.route_width }, q_rn);

                struct ggml_tensor * evidence = build_linear(
                    ctx, W("route_out.weight"), q_rn, W("route_out.bias"),
                    "answer_slot_states.chunk" + std::to_string(call_idx) + ".route_out",
                    "route_out.weight", trace
                ); // [4096, slot_width, B]
                mark_inter("answer_slot_states__route_out" + sfx, { B, slot_width, hidden_size }, evidence);
                ggml_set_output(evidence);
                ggml_build_forward_expand(gf, evidence);

                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
                if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                    set_err(err, "ggml_gallocr_alloc_graph failed for answer_slot_states chunk");
                    ggml_gallocr_free(galloc);
                    ggml_free(ctx);
                    return false;
                }
                trace.peak_compute_buffer_bytes = std::max(trace.peak_compute_buffer_bytes, ggml_gallocr_get_buffer_size(galloc, 0));

                // Assemble inputs for this chunk
                std::vector<float> q_hid_host(static_cast<size_t>(B * L_q * hidden_size));
                std::vector<int32_t> k_host(static_cast<size_t>(B));
                std::vector<float> mask_host(static_cast<size_t>(B * L_q * L_q), 0.0f);
                const float neg_inf = -std::numeric_limits<float>::infinity();

                for (int64_t b = 0; b < B; ++b) {
                    const int64_t s = first + b;
                    k_host[static_cast<size_t>(b)] = slot_kinds[static_cast<size_t>(s)];
                    // col 0 = field_query
                    std::memcpy(
                        q_hid_host.data() + (b * L_q + 0) * hidden_size,
                        hidden_states + field_queries[static_cast<size_t>(s)] * hidden_size,
                        static_cast<size_t>(hidden_size) * sizeof(float)
                    );
                    // cols 1..slot_width = padded_pos[s]
                    for (int64_t c = 0; c < slot_width; ++c) {
                        std::memcpy(
                            q_hid_host.data() + (b * L_q + (c + 1)) * hidden_size,
                            hidden_states + padded_pos[static_cast<size_t>(s)][static_cast<size_t>(c)] * hidden_size,
                            static_cast<size_t>(hidden_size) * sizeof(float)
                        );
                    }
                    // mask[k, q, 0, b]: key k > lengths[s] -> -inf
                    const int64_t slen = slot_lens[static_cast<size_t>(s)];
                    for (int64_t q = 0; q < L_q; ++q) {
                        for (int64_t k = slen + 1; k < L_q; ++k) {
                            mask_host[static_cast<size_t>((b * L_q + q) * L_q + k)] = neg_inf;
                        }
                    }
                }

                ggml_backend_tensor_set(q_hid_in, q_hid_host.data(), 0, q_hid_host.size() * sizeof(float));
                ggml_backend_tensor_set(mem_in, memory_host.data(), 0, memory_host.size() * sizeof(float));
                ggml_backend_tensor_set(k_in, k_host.data(), 0, k_host.size() * sizeof(int32_t));
                ggml_backend_tensor_set(mask_in, mask_host.data(), 0, mask_host.size() * sizeof(float));

                if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
                    set_err(err, "ggml_backend_graph_compute failed for answer_slot_states chunk");
                    ggml_gallocr_free(galloc);
                    ggml_free(ctx);
                    return false;
                }

                for (const auto & item : chunk_inters) {
                    out->intermediates_f32[item.name] = readback_tensor_f32(item.name, item.pt_shape, item.tensor);
                }

                std::vector<float> ev_host(static_cast<size_t>(B * slot_width * hidden_size));
                ggml_backend_tensor_get(evidence, ev_host.data(), 0, ev_host.size() * sizeof(float));

                // Residual update + clamp padded tail columns to lengths[s] - 1
                for (int64_t b = 0; b < B; ++b) {
                    const int64_t s     = first + b;
                    const int64_t slen  = slot_lens[static_cast<size_t>(s)];
                    const float   scale = std::tanh(slot_route_scale_vals_[static_cast<size_t>(slot_kinds[static_cast<size_t>(s)])]) * sig_route_gate;

                    for (int64_t c = 0; c < slen; ++c) {
                        const float * raw_ptr = hidden_states + padded_pos[static_cast<size_t>(s)][static_cast<size_t>(c)] * hidden_size;
                        const float * ev_ptr  = ev_host.data() + (b * slot_width + c) * hidden_size;
                        float       * dst_ptr = slot_states_f32.data.data() + (s * slot_width + c) * hidden_size;
                        for (int64_t d = 0; d < hidden_size; ++d) {
                            dst_ptr[d] = raw_ptr[d] + scale * ev_ptr[d];
                        }
                    }
                    // Duplicate last valid slot state for padded columns c >= slen
                    const float * last_valid = slot_states_f32.data.data() + (s * slot_width + (slen - 1)) * hidden_size;
                    for (int64_t c = slen; c < slot_width; ++c) {
                        float * dst_ptr = slot_states_f32.data.data() + (s * slot_width + c) * hidden_size;
                        std::memcpy(dst_ptr, last_valid, static_cast<size_t>(hidden_size) * sizeof(float));
                    }
                }

                ggml_gallocr_free(galloc);
                ggml_free(ctx);
            }
        }

        if (dump_intermediates) {
            out->intermediates_f32["answer_slot_states__output"] = slot_states_f32;
        }
        const auto t1 = std::chrono::steady_clock::now();
        trace.answer_slot_states_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // ========================================================================
    // PHASE 3: read_slots (safetensors BF16/F32 OR zero-copy backbone ggml_weight)
    // ========================================================================
    if (S > 0 && lm_head != nullptr && lm_head->ggml_weight != nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        struct ggml_tensor * w = lm_head->ggml_weight;
        if (w->ne[0] != hidden_size) {
            set_err(err, "backbone output weight ne[0] != hidden_size");
            return false;
        }
        const int64_t N_slots = S * slot_width;
        const int64_t V       = w->ne[1];
        const std::string w_name = w->name[0] ? std::string(w->name) : std::string("output.weight");
        const std::string w_dtype = ggml_type_name(w->type);
        const std::string w_buf_name = w->buffer ? std::string(ggml_backend_buffer_name(w->buffer)) : std::string("none");

        trace.lm_head_path         = lm_head->path;
        trace.lm_head_mode         = std::string("backbone_gguf_") + w_dtype + (lm_head_bf16_mode ? "_bf16_in" : "");
        trace.lm_head_tensor_name  = w_name;
        trace.lm_head_tensor_dtype = w_dtype;
        trace.lm_head_buffer_name  = w_buf_name;
        trace.lm_head_vocab_size   = V;
        trace.lm_head_hidden_size  = hidden_size;
        trace.lm_head_data_offset  = 0;

        trace.mul_mat_ops.push_back(clairic_mul_mat_op_record{
            "read_slots.backbone_output",
            w_name,
            w_dtype,
            { w->ne[0], w->ne[1] },
            { hidden_size, N_slots },
            w->type == GGML_TYPE_Q8_0,
            false
        });

        // Resolve backend matching w->buffer without copying the 1+ GB output table
        ggml_backend_dev_t w_dev = nullptr;
        if (w->buffer != nullptr) {
            ggml_backend_buffer_type_t w_buft = ggml_backend_buffer_get_type(w->buffer);
            if (w_buft != nullptr) {
                w_dev = ggml_backend_buft_get_device(w_buft);
            }
        }
        ggml_backend_t proj_backend = nullptr;
        bool owns_proj_backend = false;
        if (w_dev != nullptr && w_dev == ggml_backend_get_device(backend_)) {
            proj_backend = backend_;
        } else if (w_dev != nullptr) {
            proj_backend = ggml_backend_dev_init(w_dev, nullptr);
            if (!proj_backend) {
                set_err(err, "Failed to initialize backend for backbone output weight device");
                return false;
            }
            if (ggml_backend_dev_type(w_dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                ggml_backend_cpu_set_n_threads(proj_backend, n_threads_);
            }
            owns_proj_backend = true;
        } else {
            if (ggml_backend_dev_type(ggml_backend_get_device(backend_)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                proj_backend = backend_;
            } else {
                proj_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
                if (!proj_backend) {
                    set_err(err, "Failed to initialize CPU backend for backbone output weight");
                    return false;
                }
                ggml_backend_cpu_set_n_threads(proj_backend, n_threads_);
                owns_proj_backend = true;
            }
        }

        std::vector<float> slot_in = slot_states_f32.data;
        if (lm_head_bf16_mode) {
            for (float & v : slot_in) {
                v = bf16_to_f32(f32_to_bf16_rne(v));
            }
        }

        std::vector<int64_t> best_ids(static_cast<size_t>(N_slots), 0);
        std::vector<float>   slot_log_probs(static_cast<size_t>(N_slots), 0.0f);
        std::vector<float>   chunk_logits;

        constexpr int64_t SLOT_CHUNK = 32;
        for (int64_t s0 = 0; s0 < N_slots; s0 += SLOT_CHUNK) {
            const int64_t s_len = std::min<int64_t>(SLOT_CHUNK, N_slots - s0);
            const size_t max_nodes = 32;
            const size_t ctx_mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 64ULL * 1024ULL;
            struct ggml_init_params params = { ctx_mem, nullptr, true };
            struct ggml_context * ctx = ggml_init(params);
            struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

            struct ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, s_len);
            ggml_set_input(x_t);
            struct ggml_tensor * y_t = build_mul_mat_fp32_acc(ctx, w, x_t); // [V, s_len]
            ggml_set_output(y_t);
            ggml_build_forward_expand(gf, y_t);

            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(proj_backend));
            if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                set_err(err, "ggml_gallocr_alloc_graph failed for backbone output projection chunk");
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                if (owns_proj_backend) ggml_backend_free(proj_backend);
                return false;
            }
            trace.peak_compute_buffer_bytes = std::max(trace.peak_compute_buffer_bytes, ggml_gallocr_get_buffer_size(galloc, 0));

            ggml_backend_tensor_set(
                x_t,
                slot_in.data() + s0 * hidden_size,
                0,
                static_cast<size_t>(s_len * hidden_size) * sizeof(float)
            );
            if (ggml_backend_graph_compute(proj_backend, gf) != GGML_STATUS_SUCCESS) {
                set_err(err, "ggml_backend_graph_compute failed for backbone output projection chunk");
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                if (owns_proj_backend) ggml_backend_free(proj_backend);
                return false;
            }

            chunk_logits.resize(static_cast<size_t>(s_len * V));
            ggml_backend_tensor_get(y_t, chunk_logits.data(), 0, chunk_logits.size() * sizeof(float));

            ggml_gallocr_free(galloc);
            ggml_free(ctx);

            for (int64_t r = 0; r < s_len; ++r) {
                const float * row = chunk_logits.data() + r * V;
                float best_val = -std::numeric_limits<float>::infinity();
                int64_t best_id = 0;
                for (int64_t j = 0; j < V; ++j) {
                    if (row[j] > best_val) {
                        best_val = row[j];
                        best_id  = j;
                    }
                }
                double sum_exp = 0.0;
                const double bv = static_cast<double>(best_val);
                for (int64_t j = 0; j < V; ++j) {
                    sum_exp += std::exp(static_cast<double>(row[j]) - bv);
                }
                best_ids[static_cast<size_t>(s0 + r)]       = best_id;
                slot_log_probs[static_cast<size_t>(s0 + r)] = static_cast<float>(-std::log(sum_exp));
            }
        }

        if (owns_proj_backend) {
            ggml_backend_free(proj_backend);
        }

        clairic_tensor_i64 ids_out;
        ids_out.name  = "slot_ids";
        ids_out.shape = { S, slot_width };
        ids_out.data  = std::move(best_ids);

        clairic_tensor_f32 lp_out;
        lp_out.name  = "slot_log_probs";
        lp_out.shape = { S, slot_width };
        lp_out.data  = std::move(slot_log_probs);

        out->raw_i64["slot_ids"]       = std::move(ids_out);
        out->raw_f32["slot_log_probs"] = std::move(lp_out);

        const auto t1 = std::chrono::steady_clock::now();
        trace.read_slots_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else if (S > 0 && lm_head != nullptr && (lm_head->bf16_ptr != nullptr || lm_head->f32_ptr != nullptr)) {
        const auto t0 = std::chrono::steady_clock::now();
        if (lm_head->hidden_size != hidden_size) {
            set_err(err, "lm_head hidden_size mismatch");
            return false;
        }
        trace.lm_head_path         = lm_head->path;
        trace.lm_head_mode         = lm_head_bf16_mode ? "bf16_rounded" : "f32_widened";
        trace.lm_head_tensor_name  = lm_head->tensor_key.empty() ? "lm_head.weight" : lm_head->tensor_key;
        trace.lm_head_tensor_dtype = lm_head->is_bf16 ? "BF16" : "F32";
        trace.lm_head_buffer_name  = "safetensors_mmap";
        trace.lm_head_vocab_size   = lm_head->vocab_size;
        trace.lm_head_hidden_size  = lm_head->hidden_size;
        trace.lm_head_data_offset  = lm_head->data_offset;

        const int64_t N_slots = S * slot_width;
        const int64_t V       = lm_head->vocab_size;

        // Prepare slot_states input (optionally rounded to BF16 -> FP32 to match Baseline B)
        std::vector<float> slot_in = slot_states_f32.data;
        if (lm_head_bf16_mode) {
            for (float & v : slot_in) {
                v = bf16_to_f32(f32_to_bf16_rne(v));
            }
        }

        std::vector<int64_t> best_ids(static_cast<size_t>(N_slots), 0);
        std::vector<double>  best_vals(static_cast<size_t>(N_slots), -std::numeric_limits<double>::infinity());
        std::vector<double>  sum_exps(static_cast<size_t>(N_slots), 0.0);

        std::vector<float> tile_w_f32;
        std::vector<float> tile_logits;

        for (int64_t v0 = 0; v0 < V; v0 += LM_HEAD_VOCAB_TILE) {
            const int64_t v_len = std::min<int64_t>(LM_HEAD_VOCAB_TILE, V - v0);
            tile_w_f32.resize(static_cast<size_t>(v_len * hidden_size));
            if (lm_head->is_bf16) {
                const uint16_t * src = lm_head->bf16_ptr + v0 * hidden_size;
                const size_t total = static_cast<size_t>(v_len * hidden_size);
                for (size_t i = 0; i < total; ++i) {
                    tile_w_f32[i] = bf16_to_f32(src[i]);
                }
            } else {
                std::memcpy(
                    tile_w_f32.data(),
                    lm_head->f32_ptr + v0 * hidden_size,
                    static_cast<size_t>(v_len * hidden_size) * sizeof(float)
                );
            }

            // Execute tile matmul in ggml on selected backend: [hidden_size, v_len] x [hidden_size, N_slots] -> [v_len, N_slots]
            const size_t max_nodes = 32;
            const size_t ctx_mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 64ULL * 1024ULL;
            struct ggml_init_params params = { ctx_mem, nullptr, true };
            struct ggml_context * ctx = ggml_init(params);
            struct ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);

            struct ggml_tensor * w_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, v_len);
            struct ggml_tensor * x_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, N_slots);
            ggml_set_input(w_t);
            ggml_set_input(x_t);
            struct ggml_tensor * y_t = build_mul_mat_fp32_acc(ctx, w_t, x_t); // [v_len, N_slots]
            ggml_set_output(y_t);
            ggml_build_forward_expand(gf, y_t);

            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
            if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                set_err(err, "ggml_gallocr_alloc_graph failed for read_slots tile");
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                return false;
            }
            trace.peak_compute_buffer_bytes = std::max(trace.peak_compute_buffer_bytes, ggml_gallocr_get_buffer_size(galloc, 0));

            ggml_backend_tensor_set(w_t, tile_w_f32.data(), 0, tile_w_f32.size() * sizeof(float));
            ggml_backend_tensor_set(x_t, slot_in.data(), 0, slot_in.size() * sizeof(float));
            if (ggml_backend_graph_compute(backend_, gf) != GGML_STATUS_SUCCESS) {
                set_err(err, "ggml_backend_graph_compute failed for read_slots tile");
                ggml_gallocr_free(galloc);
                ggml_free(ctx);
                return false;
            }

            tile_logits.resize(static_cast<size_t>(N_slots * v_len));
            ggml_backend_tensor_get(y_t, tile_logits.data(), 0, tile_logits.size() * sizeof(float));

            ggml_gallocr_free(galloc);
            ggml_free(ctx);

            // Exact numerically stable online argmax + logsumexp update per slot
            for (int64_t s = 0; s < N_slots; ++s) {
                const float * row = tile_logits.data() + s * v_len;
                float tile_max = -std::numeric_limits<float>::infinity();
                int64_t tile_arg = v0;
                for (int64_t j = 0; j < v_len; ++j) {
                    if (row[j] > tile_max) {
                        tile_max = row[j];
                        tile_arg = v0 + j;
                    }
                }
                double tile_sum = 0.0;
                for (int64_t j = 0; j < v_len; ++j) {
                    tile_sum += std::exp(static_cast<double>(row[j]) - static_cast<double>(tile_max));
                }
                const double tm = static_cast<double>(tile_max);
                const size_t si = static_cast<size_t>(s);
                if (tm > best_vals[si]) {
                    if (sum_exps[si] > 0.0) {
                        sum_exps[si] = sum_exps[si] * std::exp(best_vals[si] - tm) + tile_sum;
                    } else {
                        sum_exps[si] = tile_sum;
                    }
                    best_vals[si] = tm;
                    best_ids[si]  = tile_arg;
                } else {
                    sum_exps[si] += tile_sum * std::exp(tm - best_vals[si]);
                }
            }
        }

        clairic_tensor_i64 ids_out;
        ids_out.name  = "slot_ids";
        ids_out.shape = { S, slot_width };
        ids_out.data  = std::move(best_ids);

        clairic_tensor_f32 lp_out;
        lp_out.name  = "slot_log_probs";
        lp_out.shape = { S, slot_width };
        lp_out.data.resize(static_cast<size_t>(N_slots));
        for (int64_t s = 0; s < N_slots; ++s) {
            lp_out.data[static_cast<size_t>(s)] = static_cast<float>(-std::log(sum_exps[static_cast<size_t>(s)]));
        }

        out->raw_i64["slot_ids"]       = std::move(ids_out);
        out->raw_f32["slot_log_probs"] = std::move(lp_out);

        const auto t1 = std::chrono::steady_clock::now();
        trace.read_slots_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    const auto t_total_end = std::chrono::steady_clock::now();
    trace.total_ms = std::chrono::duration<double, std::milli>(t_total_end - t_total_start).count();
    return true;
}

} // namespace clairic
