# Alpaca.cpp documentation

This folder holds tracked downstream documentation for `sumergoconicio/alpacacpp`.

## Start here

- [Clairvoyance-2b decisions guide](clairvoyance-2b-decisions.md) — detachable `A1` `r=4` `Q8_0` LoRA typed-decision readout library, multimodal (`image`/`audio`/`video`) CLI and `--serve` HTTP endpoint, calibration defaults, and packaging helper.
- [Dual-upstream sync architecture and runbook](upstream-sync.md) — weekly `ggml-org/llama.cpp` and `PrismML-Eng/llama.cpp` sync rules, GB10 CUDA Bonsai flags, verified `Ternary-Bonsai-2.5-27B` parity results, `libmtmd` ASR equivalents, and recovery steps.
- [Workspace quickstart](../README.md) — fresh-clone setup, CPU and GB10 CUDA commands, and one-time GitHub activation steps.
- [Workspace agent instructions](../AGENTS.md) — isolation rules, protected paths, and verified commands.

## Repository map

- **Primary root upstream**: `ggml-org/llama.cpp` (`master`), seeded at `94be107ac2f2069d8751950487fa7c117242111f`.
- **Bonsai overlay upstream**: `PrismML-Eng/llama.cpp` (`prism`), seeded at `43f31f400c66dd44ce52a044119db77c271fed06` (`ggml_merge_base` `d854d98bae598388ecea1ed84396587e5edc326d`).
- **Downstream repository**: `sumergoconicio/alpacacpp` (`main`), standalone private repository.
- **Extension root**: `extensionalities/` — all custom C++ code, CMake definitions, Bonsai overlay files, tests, scripts, and ignore rules.
- **Downstream-owned root exceptions**: `.github/workflows/` (`alpaca-ci.yml`, `alpaca-upstream-sync.yml`, `alpaca-bonsai-sync.yml`) and `.github/README.md` only. Upstream root files, `include/`, `src/`, `ggml/`, `common/`, and `tools/` remain untouched.

## Components

### Clairvoyance-2b decisions (`extensionalities/src/clairvoyance-2b-decisions/`)

- `clairvoyance_decisions.h`, `clairvoyance_decisions.cpp` — pure C++17 readout core (`lfm3-vl-a1-v1` prompt formatting, `2..52` option guard with `>32` warning, modality-aware calibrated softmax `T_text=1.4`, `T_vision=1.75`, `T_audio=1.0`, and native + SemIf `/v1/systemone` JSON parsing/formatting).
- `clairvoyance_decisions_live.cpp` (`clairvoyance-2b-decisions`) — live `libllama` + `libmtmd` multimodal (`text`, `image`, `audio`, `video`) CLI/JSON runner and decisions-only `--serve` HTTP endpoint (`/v1/decisions`, `/v1/systemone`, `/health`, `/v1/models`) with `52/52` vocab audit, `scale=0.0` restoration verification, and hybrid `lfm3` prefix-cache check.
- `clairvoyance_decisions_test.cpp` (`clairvoyance-2b-decisions-test`) — deterministic CPU unit test suite requiring no model weights.

### Clairic Flash head (`extensionalities/src/clairic-head/`)

- `clairic_head.h`, `clairic_head.cpp` — native ggml loader and forward runtime for the Clairic Flash head (`F32` and `Q8_0` on CPU and CUDA).
- `alpaca_llama_bridge.h`, `alpaca_llama_bridge.cpp` — isolated bridge reading `model->output ? model->output : model->tok_embd` without editing upstream `llama.h` or `llama-model.cpp`.
- `clairic_head_test.cpp` (`alpaca-clairic-head`) — standalone companion head verification executable.
- `clairic_live.cpp` (`alpaca-clairic-live`) — live backbone plus companion head executable compatible with both `upstream` and `bonsai` flavors.

### Bonsai overlay (`extensionalities/bonsai/`)

- `manifest.json` (`alpaca.bonsai-overlay/v1`) — pins `prism_commit`, `prism_tree`, `ggml_merge_base`, `deleted_paths`, and per-file modes and Git blob OIDs.
- `overlay/` — holds only the files added or modified by `PrismML-Eng/llama.cpp@prism` relative to `ggml_merge_base`.
- `.gitignore` — forces Git to track every file beneath `overlay/`, overriding unanchored root `.gitignore` patterns.

### Tests (`extensionalities/tests/`)

- `alpaca_smoke_test.cpp` (`alpaca-smoke-test`) — self-contained CPU smoke test verifying `llama.cpp` APIs, `alpaca_llama_bridge`, `ggml_mul_mat`, `clairic_head_model`, and (`bonsai` flavor) `PQ2_0` / `PTQ1_0` types.
- `test_upstream_sync.py` — unit and mocked-API tests covering `ggml-org/llama.cpp` candidate tree assembly, ancestor checks, workflow diff reports, and mutual PR locks.
- `test_bonsai_sync.py` — unit and synthetic Git tests covering PrismML delta encoding, dot-git basename escaping, offline `prism_tree` materialization, and coexistence with `upstream_sync.py`.
- `test_export_clairic_head_gguf.py` — unit and round-trip tests covering Clairic head `F32` and mixed `Q8_0` GGUF export via `gguf-py`.
- `test_clairvoyance_2b_decisions.py` — unit tests covering `export_clairvoyance_2b_gguf.py` synthetic GGUF header audit, config validation, and golden softmax parity.

### Automation (`extensionalities/scripts/` and `.github/workflows/`)

- `extensionalities/scripts/ci.py` — runs `changes`, `workflows` (`actionlint`), `python-tests`, `cpp-smoke` (`upstream`), `bonsai-smoke` (`bonsai`), and combined `check`.
- `extensionalities/scripts/upstream_sync.py` — plans and automates weekly `ggml-org/llama.cpp@master` root syncs on Monday at `03:17 UTC`.
- `extensionalities/scripts/bonsai_sync.py` — plans, materializes, and automates weekly `PrismML-Eng/llama.cpp@prism` overlay syncs on Monday at `04:17 UTC`.
- `extensionalities/scripts/export_clairic_head_gguf.py` — exports `clair_head.safetensors` and `clair_head_config.json` into standalone `F32` and mixed `Q8_0` GGUFs without PyTorch.
- `extensionalities/scripts/export_clairvoyance_2b_gguf.py` — audits `adapter_q8_0.gguf` (`153 Q8_0 + 153 F16` tensors, `general.architecture == lfm3`) with Python stdlib only (`--audit-only`) or wraps upstream `convert_lora_to_gguf.py`, and writes `clairvoyance_config.json` + SHA-256 manifest.

## Exporting the Clairic Flash head GGUF

Run this command from the repository root (requires `numpy` and `safetensors`; PyTorch is not required):

```bash
python3 extensionalities/scripts/export_clairic_head_gguf.py \
  --source-dir /path/to/Cloudflare/clairic-flash \
  --output-dir /path/to/output \
  --quant both
```

The exporter writes standalone GGUF files and SHA-256 `.manifest.json` files while excluding `lm_head.weight` when present. Pass `--quant f32` or `--quant q8_0` for a single profile, or `--write-prewrite-digests` to emit `prewrite_q8_digests.json`.
