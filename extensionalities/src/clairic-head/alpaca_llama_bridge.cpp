/*
 * Module: Alpaca.cpp downstream llama.cpp bridge.
 * File: extensionalities/src/clairic-head/alpaca_llama_bridge.cpp
 * Responsibility: Implement `alpaca_model_get_output_weight` against upstream
 *                 `src/llama-model.h` while keeping upstream sources untouched.
 */

#include "alpaca_llama_bridge.h"
#include "llama-model.h"

#include <type_traits>

static_assert(
    std::is_same_v<decltype(llama_model::output), struct ggml_tensor *>,
    "Upstream llama_model::output must be struct ggml_tensor *"
);
static_assert(
    std::is_same_v<decltype(llama_model::tok_embd), struct ggml_tensor *>,
    "Upstream llama_model::tok_embd must be struct ggml_tensor *"
);

/**
 * Resolve the non-owning backbone output weight tensor for a loaded model.
 *
 * Accepts `model` (const struct llama_model *): upstream model handle or null.
 * Returns `struct ggml_tensor *`: `model->output` if non-null, else
 * `model->tok_embd`, or `nullptr` if `model` is null.
 */
extern "C" struct ggml_tensor * alpaca_model_get_output_weight(const struct llama_model * model) {
    if (!model) {
        return nullptr;
    }
    return model->output ? model->output : model->tok_embd;
}
