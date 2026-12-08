# Alpaca.cpp

**Alpaca.cpp** (`sumergoconicio/alpacacpp`) is a standalone private extensionality fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp). It hosts native ggml extensions—starting with the Clairic Flash typed extraction head and the PrismML 1-bit/2-bit Bonsai engine flavor—without editing upstream `llama.cpp` root files.

## Start in `extensionalities/`

All Alpaca.cpp source code, Bonsai overlay deltas, CMake projects, tests, scripts, and docs live under [`extensionalities/`](../extensionalities/README.md). That boundary keeps both weekly upstream syncs deterministic (`ggml-org/llama.cpp@master` on Monday `03:17 UTC` and `PrismML-Eng/llama.cpp@prism` on Monday `04:17 UTC`) while leaving root `llama.cpp` files untouched.

Read the [Alpaca.cpp quickstart](../extensionalities/README.md) to build `-DALPACA_FLAVOR=upstream` or `-DALPACA_FLAVOR=bonsai` and run the verification suite.

## Flavors and targets

| Selection / Target | Purpose |
| --- | --- |
| `-DALPACA_FLAVOR=upstream` | Default CMake flavor building against root `ggml-org/llama.cpp@master`. |
| `-DALPACA_FLAVOR=bonsai` | Offline CMake flavor materializing `extensionalities/bonsai/` (`PrismML-Eng/llama.cpp@prism`) with `PTQ1_0` and `PQ2_0` Ternary Bonsai kernels. |
| `alpaca-smoke-test` | Self-contained CPU smoke test verifying `llama.cpp` APIs, `alpaca_llama_bridge`, `ggml_mul_mat`, `clairic_head_model`, and Bonsai quant types without external weights. |
| `alpaca-clairic-head` | Standalone Clairic Flash companion head GGUF verification executable. |
| `alpaca-clairic-live` | Live `llama.cpp` backbone plus Clairic Flash companion head executable. |

## Navigation

- [Alpaca.cpp workspace overview and quickstart](../extensionalities/README.md) — ownership boundaries, CPU/CUDA build commands, and GitHub activation checklist.
- [Dual-upstream sync architecture and runbook](../extensionalities/docs/upstream-sync.md) — how weekly `ggml-org/llama.cpp` and `PrismML-Eng/llama.cpp` merges interlock and recover.
- [Downstream documentation index](../extensionalities/docs/README.md) — component map, test suites, and GGUF head export details.
- [Upstream llama.cpp documentation](../README.md) — untouched upstream repository README.
- [License](../LICENSE) — MIT License (upstream `llama.cpp`).
