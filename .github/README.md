# Alpaca.cpp

**Alpaca.cpp** (`sumergoconicio/alpacacpp`) is a standalone private extensionality fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) hosting native ggml extensions—starting with the Clairic Flash typed extraction head—without editing upstream `llama.cpp` core files.

## Start in `extensionalities/`

All Alpaca.cpp source code, CMake projects, tests, automation scripts, and documentation live under [`extensionalities/`](../extensionalities/README.md).
That isolation keeps weekly upstream `llama.cpp` syncs deterministic and leaves upstream root, `include/`, `src/`, `ggml/`, and `tools/` files untouched.

Read the [Alpaca.cpp workspace overview and quickstart](../extensionalities/README.md) to configure, build, and run the C++ smoke test and Python sync tests.

## Targets

| Target | Purpose |
| --- | --- |
| `alpaca-smoke-test` | Self-contained CPU smoke test verifying upstream `llama.cpp` APIs, `alpaca_llama_bridge`, `ggml_mul_mat` orientation, and `clairic::clairic_head_model` contracts without external model weights. |
| `alpaca-clairic-head` | Standalone Clairic Flash companion head GGUF verification executable. |
| `alpaca-clairic-live` | Live `llama.cpp` backbone + Clairic Flash companion head inference executable. |

## Navigation

- [Alpaca.cpp workspace overview and quickstart](../extensionalities/README.md) — ownership boundaries, fresh-clone setup, CPU/CUDA build commands, and weekly sync activation checklist.
- [Downstream documentation index](../extensionalities/docs/README.md) — component architecture, tests, and automation details.
- [Upstream llama.cpp documentation](../README.md) — untouched upstream repository README.
- [License](../LICENSE) — MIT License (upstream `llama.cpp`).
