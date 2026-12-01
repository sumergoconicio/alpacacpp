# Alpaca.cpp documentation

This folder holds tracked downstream documentation for `sumergoconicio/alpacacpp`.

## Repository map

- **Upstream**: `ggml-org/llama.cpp` (`master`), seeded at `94be107ac2f2069d8751950487fa7c117242111f`.
- **Downstream**: `sumergoconicio/alpacacpp` (`main`), standalone private repository.
- **Extension root**: `extensionalities/` — all custom C++ code, CMake build definitions, tests, scripts, and ignore rules.
- **Downstream-owned root exceptions**: `.github/workflows/` (`alpaca-ci.yml`, `alpaca-upstream-sync.yml`) and `.github/README.md` only. Zero edits exist in upstream `llama.cpp` root files, `include/`, `src/`, `ggml/`, or `tools/`.

## Components

### Clairic Flash head (`extensionalities/src/clairic-head/`)

- `clairic_head.h`, `clairic_head.cpp` — native ggml loader and forward runtime for the Clairic Flash companion head (FP32 and native Q8_0 weights on CPU and CUDA backends).
- `alpaca_llama_bridge.h`, `alpaca_llama_bridge.cpp` — isolated bridge exposing `alpaca_model_get_output_weight(const struct llama_model *)` against upstream `src/llama-model.h` (`model->output ? model->output : model->tok_embd`) so upstream `include/llama.h` and `src/llama-model.cpp` remain untouched.
- `clairic_head_test.cpp` (`alpaca-clairic-head`) — standalone companion head verification binary.
- `clairic_live.cpp` (`alpaca-clairic-live`) — end-to-end live backbone + companion head verification binary using upstream `llama_batch_ext_*`, `llama_process`, `llama_set_embeddings_nextn`, and `alpaca_model_get_output_weight`.

### Tests (`extensionalities/tests/`)

- `alpaca_smoke_test.cpp` (`alpaca-smoke-test`) — self-contained CPU smoke test (<1 s, no external model weights required) exercising upstream `llama.cpp` batch/context APIs, the `alpaca_llama_bridge` output-weight accessors, `ggml` CPU `ggml_mul_mat` orientation, and `clairic::clairic_head_model` error handling and struct initialization.
- `test_upstream_sync.py` — isolated Git-repository and mocked-API test suite verifying candidate tree overlay, upstream addition/deletion/rename parity, unchanged reruns, reserved-path collision detection, upstream non-ancestor rewrite detection, upstream workflow diff reporting, upstream API breaking-change detection via CMake/C++ compile failure, and distinct-identity auto-approval/merge fallback logic.

### Automation (`extensionalities/scripts/` and `.github/workflows/`)

- `extensionalities/scripts/ci.py` — change detection (`changes`), pinned `actionlint` validation (`workflows`), Python unittest runner (`python-tests`), CPU C++ build + smoke runner (`cpp-smoke`), and combined check command (`check`).
- `extensionalities/scripts/upstream_sync.py` — deterministic weekly sync planner (`plan`) and GitHub Actions automation runner (`automate`) scheduled for Monday `03:17 UTC` (`cron: '17 3 * * 1'`).

## Local setup and GitHub activation

See [the workspace README](../README.md) for:

- Recreating local-only untracked directories (`dev/PRDs`, `dev/spikes`, `dev/documentary`, `notes`, `sandbox/{spikes,tests,fixtures}`) on a fresh clone.
- CPU and GB10 CUDA CMake configure, build, and smoke-test commands.
- One-time GitHub Actions, `main` branch protection (`Alpaca downstream gate`, strict status checks, enforce admins, 1 approving review), and distinct `UPSTREAM_SYNC_TOKEN` / `UPSTREAM_SYNC_APPROVER_TOKEN` secret setup.
