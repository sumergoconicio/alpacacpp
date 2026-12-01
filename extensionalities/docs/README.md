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
- `test_export_clairic_head_gguf.py` — unit and synthetic round-trip test suite verifying Clairic head Q8_0 quantization policy, reversible `pytorch_shape <-> ggml_ne` mapping (0-D through 3-D), CLI flags, KV metadata contract, and (when `numpy` and `safetensors` are available) end-to-end FP32 and mixed Q8_0 GGUF export reopened through repository `gguf-py`.

### Automation (`extensionalities/scripts/` and `.github/workflows/`)

- `extensionalities/scripts/ci.py` — change detection (`changes`), pinned `actionlint` validation (`workflows`), Python unittest runner (`python-tests`), CPU C++ build + smoke runner (`cpp-smoke`), and combined check command (`check`).
- `extensionalities/scripts/export_clairic_head_gguf.py` — standalone Clairic Flash head GGUF exporter (FP32 and mixed Q8_0/FP32) using repository `gguf-py`, `numpy`, and `safetensors` with SHA-256 manifests and optional pre-write Q8_0 digests.
- `extensionalities/scripts/upstream_sync.py` — deterministic weekly sync planner (`plan`) and GitHub Actions automation runner (`automate`) scheduled for Monday `03:17 UTC` (`cron: '17 3 * * 1'`).

## Exporting the Clairic Flash head GGUF

Run from the repository root (requires `numpy` and `safetensors`; PyTorch is not required):

```bash
python3 extensionalities/scripts/export_clairic_head_gguf.py \
  --source-dir /path/to/Cloudflare/clairic-flash \
  --output-dir /path/to/output \
  --quant both
```

The exporter reads `clair_head.safetensors` and `clair_head_config.json` (plus `revision` from `MODEL-SOURCE.json` when `--source-revision` is omitted), excludes `lm_head.weight` if present, quantizes eligible 2-D linear/MHA weights to `Q8_0` while keeping biases, norms, 0-D scalars, 1-D/3-D/non-mod-32 tensors, embeddings, and lexical prototype buffers in `F32`, and writes companion `.manifest.json` files (plus optional `prewrite_q8_digests.json` with `--write-prewrite-digests`).

## Local setup and GitHub activation

See [the workspace README](../README.md) for:

- Recreating local-only untracked directories (`dev/PRDs`, `dev/spikes`, `dev/documentary`, `notes`, `sandbox/{spikes,tests,fixtures}`) on a fresh clone.
- CPU and GB10 CUDA CMake configure, build, and smoke-test commands.
- One-time GitHub Actions, `main` branch protection (`Alpaca downstream gate`, strict status checks, enforce admins, 1 approving review), and distinct `UPSTREAM_SYNC_TOKEN` / `UPSTREAM_SYNC_APPROVER_TOKEN` secret setup.
