/*
 * Module: Alpaca.cpp downstream llama.cpp bridge.
 * File: extensionalities/src/clairic-head/alpaca_llama_bridge.h
 * Responsibility: Expose downstream-owned helper accessors over upstream
 *                 `llama_model` internals without modifying upstream headers.
 */

#pragma once

struct ggml_tensor;
struct llama_model;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Return the backbone output projection weight tensor (`output.weight`) or
 * tied token-embedding fallback (`tok_embd`) for a loaded `llama_model`.
 *
 * Accepts `model` (const struct llama_model *): loaded upstream model pointer,
 * or `nullptr`.
 * Returns `struct ggml_tensor *`: non-owning pointer to `model->output` when
 * present, otherwise `model->tok_embd`, or `nullptr` when `model` is null or
 * neither tensor is populated.
 */
struct ggml_tensor * alpaca_model_get_output_weight(const struct llama_model * model);

#ifdef __cplusplus
}
#endif
