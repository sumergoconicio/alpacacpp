/*
 * Module: Alpaca.cpp downstream verification suite.
 * File: extensionalities/tests/alpaca_smoke_test.cpp
 * Responsibility: Fast, self-contained CPU smoke test (<1 s, zero external model
 *                 files) verifying upstream llama.cpp APIs, alpaca_llama_bridge
 *                 model member invariants, ggml CPU matmul orientation, and
 *                 clairic::clairic_head_model runtime helpers.
 */

#include "alpaca_llama_bridge.h"
#include "clairic_head.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

namespace {

static_assert(
    std::is_same_v<decltype(llama_model::output), struct ggml_tensor *>,
    "llama_model::output member type mismatch"
);
static_assert(
    std::is_same_v<decltype(llama_model::tok_embd), struct ggml_tensor *>,
    "llama_model::tok_embd member type mismatch"
);

/**
 * Exercise upstream llama.cpp public API symbols, batch_ext lifecycle, and
 * downstream alpaca_llama_bridge null-safety without external GGUF weights.
 *
 * Accepts no arguments.
 * Returns bool: true when all upstream llama.cpp API checks pass; false otherwise.
 */
bool test_upstream_llama_api() {
    // Compile-time & link-time signature verification for APIs used by clairic_live.cpp.
    auto * fn_batch_init = &llama_batch_ext_init;
    auto * fn_batch_add  = &llama_batch_ext_add_token;
    auto * fn_batch_embd = &llama_batch_ext_set_output_embd;
    auto * fn_batch_pos  = &llama_batch_ext_set_pos;
    auto * fn_batch_free = &llama_batch_ext_free;
    auto * fn_process    = &llama_process;
    auto * fn_set_embd   = &llama_set_embeddings;
    auto * fn_get_embd   = &llama_get_embeddings_ith;
#if !defined(ALPACA_HAS_EMBEDDINGS_NEXTN) || ALPACA_HAS_EMBEDDINGS_NEXTN
    auto * fn_set_nextn  = &llama_set_embeddings_nextn;
    auto * fn_get_nextn  = &llama_get_embeddings_nextn_ith;
    const bool nextn_ok  = (fn_set_nextn != nullptr && fn_get_nextn != nullptr);
#else
    const bool nextn_ok  = true;
#endif

    if (!fn_batch_init || !fn_batch_add || !fn_batch_embd || !fn_batch_pos ||
        !fn_batch_free || !fn_process || !fn_set_embd || !fn_get_embd ||
        !nextn_ok) {
        std::cerr << "FAIL: missing upstream llama.cpp API symbol\n";
        return false;
    }

    llama_backend_init();

    const llama_model_params mparams = llama_model_default_params();
    const llama_context_params cparams = llama_context_default_params();
    if (cparams.n_batch == 0 || mparams.n_gpu_layers < -1) {
        std::cerr << "FAIL: unexpected default llama params\n";
        llama_backend_free();
        return false;
    }

    if (alpaca_model_get_output_weight(nullptr) != nullptr) {
        std::cerr << "FAIL: alpaca_model_get_output_weight(nullptr) != nullptr\n";
        llama_backend_free();
        return false;
    }

    // Exercise llama_batch_ext APIs using a dependent template lambda so C++17
    // `if constexpr` instantiates only the matching 7-arg (upstream) or 8-arg (Bonsai) constructor.
    auto make_batch = [](auto ptr) {
        using Batch = std::remove_pointer_t<decltype(ptr)>;
        if constexpr (std::is_constructible_v<
                Batch,
                size_t, size_t, size_t, llama_seq_id, llama_memory_i *, llama_token, size_t>) {
            return new Batch(
                /*n_tokens_max=*/8,
                /*n_embd_inp=*/32,
                /*n_embd_inp_enc=*/0,
                /*n_seq_max=*/1,
                /*mem=*/nullptr,
                /*n_vocab=*/128,
                /*n_pos_per_embd=*/1
            );
        } else {
            return new Batch(
                /*n_tokens_max=*/8,
                /*n_embd_inp=*/32,
                /*n_embd_inp_enc=*/0,
                /*n_embd_state=*/0,
                /*n_seq_max=*/1,
                /*mem=*/nullptr,
                /*n_vocab=*/128,
                /*n_pos_per_embd=*/1
            );
        }
    };
    llama_batch_ext * batch = make_batch(static_cast<llama_batch_ext *>(nullptr));
    const int32_t idx = llama_batch_ext_add_token(batch, 0, 42);
    const llama_pos pos = 7;
    const bool pos_ok = llama_batch_ext_set_pos(batch, idx, &pos);
    const bool out_ok = llama_batch_ext_set_output_embd(batch, idx, true);
    const bool batch_ok = (
        idx == 0 &&
        pos_ok &&
        out_ok &&
        batch->tokens.size() == 1 &&
        batch->tokens[0].id == 42 &&
        batch->tokens[0].output &&
        batch->tokens[0].pos[0] == 7
    );
    llama_batch_ext_free(batch);
    llama_backend_free();

    if (!batch_ok) {
        std::cerr << "FAIL: llama_batch_ext token/pos/output_embd check failed\n";
        return false;
    }
    return true;
}

/**
 * Verify upstream ggml CPU backend `ggml_mul_mat` orientation on a non-square
 * weight matrix with `ne = [4, 32]` (32 output rows, 4 input features) and an
 * input vector with `ne = [4, 1]`.
 *
 * Accepts no arguments.
 * Returns bool: true when output shape is `[32, 1]` and max absolute error is < 1e-5.
 */
bool test_ggml_cpu_mul_mat() {
    constexpr int64_t kIn  = 4;
    constexpr int64_t kOut = 32;

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) {
        std::cerr << "FAIL: ggml_backend_cpu_init returned nullptr\n";
        return false;
    }
    ggml_backend_cpu_set_n_threads(backend, 1);

    const size_t ctx_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ggml_init_params init_params = {
        /*mem_size=*/ctx_size,
        /*mem_buffer=*/nullptr,
        /*no_alloc=*/true,
    };
    ggml_context * ctx = ggml_init(init_params);
    if (!ctx) {
        std::cerr << "FAIL: ggml_init returned nullptr\n";
        ggml_backend_free(backend);
        return false;
    }

    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIn, kOut);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kIn, 1);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        std::cerr << "FAIL: ggml_backend_alloc_ctx_tensors returned nullptr\n";
        ggml_free(ctx);
        ggml_backend_free(backend);
        return false;
    }

    std::vector<float> a_host(static_cast<size_t>(kIn * kOut));
    for (int64_t row = 0; row < kOut; ++row) {
        for (int64_t col = 0; col < kIn; ++col) {
            a_host[static_cast<size_t>(row * kIn + col)] =
                static_cast<float>(row + 1) * 0.25f + static_cast<float>(col + 1) * 0.5f;
        }
    }
    const std::vector<float> b_host = { 1.0f, -2.0f, 3.0f, -4.0f };

    ggml_backend_tensor_set(a, a_host.data(), 0, a_host.size() * sizeof(float));
    ggml_backend_tensor_set(b, b_host.data(), 0, b_host.size() * sizeof(float));

    const ggml_status status = ggml_backend_graph_compute(backend, gf);
    std::vector<float> c_host(static_cast<size_t>(kOut), 0.0f);
    if (status == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(c, c_host.data(), 0, c_host.size() * sizeof(float));
    }

    const bool shape_ok = (c->ne[0] == kOut && c->ne[1] == 1);
    float max_abs_err = 0.0f;
    for (int64_t row = 0; row < kOut; ++row) {
        float expected = 0.0f;
        for (int64_t col = 0; col < kIn; ++col) {
            expected += a_host[static_cast<size_t>(row * kIn + col)] * b_host[static_cast<size_t>(col)];
        }
        const float err = std::fabs(c_host[static_cast<size_t>(row)] - expected);
        if (err > max_abs_err) {
            max_abs_err = err;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (status != GGML_STATUS_SUCCESS || !shape_ok || max_abs_err > 1e-5f) {
        std::cerr << "FAIL: ggml_mul_mat check failed (status=" << status
                  << ", shape_ok=" << shape_ok << ", max_abs_err=" << max_abs_err << ")\n";
        return false;
    }
    return true;
}

/**
 * Exercise `clairic::clairic_head_model` error handling, config/layout struct
 * defaults, and SHA-256 helper without requiring external companion GGUF files.
 *
 * Accepts no arguments.
 * Returns bool: true when all Clairic head API checks pass; false otherwise.
 */
bool test_clairic_head_api() {
    clairic::clairic_head_config cfg;
    if (cfg.hidden_size != 4096 || cfg.bins != 256 || cfg.readout != "lexical" ||
        cfg.route_width != 1024 || cfg.route_layers != 2 || cfg.slot_rank != 32) {
        std::cerr << "FAIL: unexpected clairic_head_config defaults\n";
        return false;
    }

    clairic::clairic_head_layout layout;
    layout.start = 4;
    layout.length = 12;
    layout.stop = layout.start + layout.length;
    layout.kinds = { "text", "number" };
    layout.queries = { 20, 24 };
    if (layout.stop != 16 || layout.kinds.size() != 2 || layout.queries.size() != 2) {
        std::cerr << "FAIL: clairic_head_layout initialization failed\n";
        return false;
    }

    const std::string digest = clairic::clairic_sha256_bytes("abc", 3);
    const std::string expected_digest =
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    if (digest != expected_digest) {
        std::cerr << "FAIL: clairic_sha256_bytes mismatch: got " << digest << "\n";
        return false;
    }

    clairic::clairic_head_model head;
    if (head.is_loaded()) {
        std::cerr << "FAIL: newly constructed clairic_head_model reports loaded\n";
        return false;
    }

    std::string err;
    const bool loaded = head.load("/nonexistent/alpaca-missing-head.gguf", "cpu", 1, &err);
    if (loaded || err.empty() || head.is_loaded()) {
        std::cerr << "FAIL: missing GGUF load did not fail cleanly\n";
        return false;
    }

    return true;
}

#if defined(ALPACA_FLAVOR_BONSAI) && ALPACA_FLAVOR_BONSAI
/**
 * Verify PrismML Bonsai specialized ternary/2-bit ggml quantization enums and
 * type trait registration (`GGML_TYPE_PQ2_0`, `GGML_TYPE_PTQ1_0`) when compiled
 * with `-DALPACA_FLAVOR=bonsai`.
 */
bool test_bonsai_quant_types() {
    const char * pq2_name  = ggml_type_name(GGML_TYPE_PQ2_0);
    const char * ptq1_name = ggml_type_name(GGML_TYPE_PTQ1_0);
    const size_t pq2_blck  = ggml_blck_size(GGML_TYPE_PQ2_0);
    const size_t ptq1_blck = ggml_blck_size(GGML_TYPE_PTQ1_0);
    if (!pq2_name || std::string(pq2_name).empty() ||
        !ptq1_name || std::string(ptq1_name).empty() ||
        pq2_blck == 0 || ptq1_blck == 0) {
        std::cerr << "FAIL: Bonsai PQ2_0 / PTQ1_0 type traits missing\n";
        return false;
    }
    return true;
}
#endif

} // namespace

/**
 * Run all Alpaca.cpp CPU smoke checks and report PASS/FAIL status.
 *
 * Accepts standard CLI arguments (unused).
 * Returns int: 0 when all checks pass, 1 on any failure.
 */
int main() {
    if (!test_upstream_llama_api()) {
        return 1;
    }
    if (!test_ggml_cpu_mul_mat()) {
        return 1;
    }
    if (!test_clairic_head_api()) {
        return 1;
    }
#if defined(ALPACA_FLAVOR_BONSAI) && ALPACA_FLAVOR_BONSAI
    if (!test_bonsai_quant_types()) {
        return 1;
    }
    std::cout << "PASS: alpaca-smoke-test [flavor=bonsai] (PrismML PQ2_0/PTQ1_0, llama API, alpaca_llama_bridge, ggml_mul_mat [4,32], clairic_head API)\n";
#else
    std::cout << "PASS: alpaca-smoke-test [flavor=upstream] (upstream llama API, alpaca_llama_bridge, ggml_mul_mat [4,32], clairic_head API)\n";
#endif
    return 0;
}
