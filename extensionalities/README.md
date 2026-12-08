# Alpaca.cpp (`extensionalities/`)

**Alpaca.cpp** (`sumergoconicio/alpacacpp`) is a private extensionality fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) and [`PrismML-Eng/llama.cpp`](https://github.com/PrismML-Eng/llama.cpp). It hosts native C++ and ggml extensions inside `extensionalities/` while syncing both upstream engines weekly without modifying root `llama.cpp` files.

## Ownership and boundaries

| Property | Value |
| --- | --- |
| Primary root upstream (`-DALPACA_FLAVOR=upstream`) | `ggml-org/llama.cpp` (`master`, seeded at `94be107ac2f2`) |
| Bonsai overlay upstream (`-DALPACA_FLAVOR=bonsai`) | `PrismML-Eng/llama.cpp` (`prism`, seeded at `43f31f400c66` under `extensionalities/bonsai/`) |
| Downstream repository | `sumergoconicio/alpacacpp` (`main`) |
| Extension root | `extensionalities/` |
| Protected files outside `extensionalities/` | `.github/workflows/` and `.github/README.md` only |
| Upstream root and core edits | None (`CMakeLists.txt`, `include/`, `src/`, `ggml/`, `common/`, `tools/`, `README.md`, and `AGENTS.md` stay untouched) |

All custom source code (`src/clairic-head/`, `src/clairvoyance-2b-decisions/`), Bonsai overlay deltas (`bonsai/`), CMake rules (`CMakeLists.txt`), tests (`tests/`), scripts (`scripts/`), and docs (`docs/`) stay inside `extensionalities/`.

## Quickstart

Run all commands from the repository root with a full Git clone (`fetch-depth: 0` when cloning in CI).

### 1. Create local-only private directories

`extensionalities/.gitignore` keeps planning, notes, and scratch directories untracked. Recreate them after cloning:

```bash
mkdir -p extensionalities/dev/PRDs \
         extensionalities/dev/spikes \
         extensionalities/dev/documentary \
         extensionalities/notes \
         extensionalities/sandbox/spikes \
         extensionalities/sandbox/tests \
         extensionalities/sandbox/fixtures
```

### 2. Build and test the default `upstream` flavor (CPU)

```bash
cmake -S extensionalities -B extensionalities/build-smoke -G Ninja \
  -DALPACA_FLAVOR=upstream \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-smoke \
  --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live clairvoyance-2b-decisions-test clairvoyance-2b-decisions \
  -j "$(nproc)"

./extensionalities/build-smoke/bin/alpaca-smoke-test
./extensionalities/build-smoke/bin/clairvoyance-2b-decisions-test
```

Expected output: `PASS: alpaca-smoke-test [flavor=upstream] (upstream llama API, alpaca_llama_bridge, ggml_mul_mat [4,32], clairic_head API)`.

### 3. Build and test the `bonsai` flavor (`PQ2_0` / `PTQ1_0` kernels, CPU)

Passing `-DALPACA_FLAVOR=bonsai` materializes and verifies the PrismML source tree offline inside `extensionalities/build-bonsai-smoke/bonsai-upstream-src`:

```bash
cmake -S extensionalities -B extensionalities/build-bonsai-smoke -G Ninja \
  -DALPACA_FLAVOR=bonsai \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-bonsai-smoke \
  --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live clairvoyance-2b-decisions-test clairvoyance-2b-decisions \
  -j "$(nproc)"

./extensionalities/build-bonsai-smoke/bin/alpaca-smoke-test
./extensionalities/build-bonsai-smoke/bin/clairvoyance-2b-decisions-test
```

Expected output: `PASS: alpaca-smoke-test [flavor=bonsai] (PrismML PQ2_0/PTQ1_0, llama API, alpaca_llama_bridge, ggml_mul_mat [4,32], clairic_head API)`.

## Usage

### NVIDIA GB10 / CUDA builds (such as `glytchbot-1` and `glytchbot-2`)

Add `-DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=121a`. Pass `-DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON` to build `llama-cli`, `llama-mtmd-cli`, and `llama-server` alongside the Clairic binaries:

```bash
cmake -S extensionalities -B extensionalities/build-bonsai-cuda -G Ninja \
  -DALPACA_FLAVOR=bonsai \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_NO_VMM=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121a \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_SERVER=ON

cmake --build extensionalities/build-bonsai-cuda \
  --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live llama-cli llama-server llama-mtmd-cli \
  -j 12
```

When serving `Ternary-Bonsai` with `--spec-type draft-mtp` on GB10, export `GGML_CUDA_GB10_VIRTUAL_RMS_Q8=0 GGML_CUDA_GB10_SHARED_Q8=0 GGML_CUDA_GRAPH_OPT=1` before launching `llama-server` (verified at `49.1`–`70.8 tok/s` with `100%` token parity across text, thinking, and vision; see [docs/upstream-sync.md](docs/upstream-sync.md)).

For `whisper-large-v3-turbo`-class speech recognition on the `upstream` flavor, `libmtmd` natively runs `ggml-org/Qwen3-ASR-0.6B-GGUF`, `ggml-org/Qwen3-ASR-1.7B-GGUF`, `ggml-org/Voxtral-Mini-3B-2507-GGUF`, and `Nemotron-3.5-Transcribe` without a separate `whisper.cpp` fork.

### Automation and full CI check

```bash
python3 -B -m unittest discover -s extensionalities/tests -v
python3 -B extensionalities/scripts/ci.py workflows
python3 -B extensionalities/scripts/ci.py cpp-smoke
python3 -B extensionalities/scripts/ci.py bonsai-smoke
# Or run all four checks in sequence:
python3 -B extensionalities/scripts/ci.py check
```

### Exporting the Clairic Flash head GGUF

Export `clair_head.safetensors` and `clair_head_config.json` into standalone `F32` and mixed `Q8_0` GGUFs without PyTorch:

```bash
python3 extensionalities/scripts/export_clairic_head_gguf.py \
  --source-dir /path/to/Cloudflare/clairic-flash \
  --output-dir /path/to/output \
  --quant both
```

### Exporting and auditing the Clairvoyance-2b decision LoRA

Audit an exported `adapter_q8_0.gguf` with Python stdlib only (`--audit-only`), or wrap upstream `convert_lora_to_gguf.py` for PEFT conversion, and write `clairvoyance_config.json` (see [docs/clairvoyance-2b-decisions.md](docs/clairvoyance-2b-decisions.md)):

```bash
python3 -B extensionalities/scripts/export_clairvoyance_2b_gguf.py \
  --audit-only \
  --adapter-gguf /path/to/adapter_q8_0.gguf \
  --output-dir /path/to/output
```

## Dual weekly upstream syncs

`alpacacpp` runs two non-overlapping weekly sync workflows in the `alpaca-auto-sync` concurrency group. Read the [dual-upstream sync architecture and runbook](docs/upstream-sync.md) for commit ancestry invariants, dry-run commands, and recovery steps.

| Workflow | Schedule | Upstream branch | Commit shape and scope |
| --- | --- | --- | --- |
| `.github/workflows/alpaca-upstream-sync.yml` | Monday `03:17 UTC` | `ggml-org/llama.cpp@master` | Two-parent merge commit `[main, ggml]`; updates root `llama.cpp` while preserving `extensionalities/` (including `bonsai/`), `.github/workflows/`, and `.github/README.md`. |
| `.github/workflows/alpaca-bonsai-sync.yml` | Monday `04:17 UTC` | `PrismML-Eng/llama.cpp@prism` | Single-parent commit `[main]`; updates `extensionalities/bonsai/` only against the shared `ggml_merge_base` commit in `.git`. |

### One-time GitHub activation checklist

Configure these settings once in `sumergoconicio/alpacacpp`:

1. **Enable GitHub Actions** and confirm merge commits remain enabled (`allow_merge_commit: true`).
2. **Protect `main`** with:
   - Pull request required before merging with **1 approving review**.
   - Strict status checks requiring **`Alpaca downstream gate`** (`workflows`, `python-tests`, `cpp-smoke`, and `bonsai-smoke`).
   - **Enforce for administrators** (`enforce_admins: true`).
3. **Add repository Actions secrets** from two distinct GitHub accounts:
   - `UPSTREAM_SYNC_TOKEN`: publisher account (`Contents: read/write`, `Pull requests: read/write`) that pushes sync branches, opens PRs, and merges.
   - `UPSTREAM_SYNC_APPROVER_TOKEN`: separate reviewer account (`Pull requests: read/write`) that approves verified sync PRs after `Alpaca downstream gate` passes.
4. **Verify activation** by triggering manual `workflow_dispatch` runs on `Alpaca upstream sync` and `Alpaca Bonsai sync`.

## Docs and support

- [Clairvoyance-2b decisions guide](docs/clairvoyance-2b-decisions.md) — detachable `A1` `r=4` `Q8_0` LoRA readout contract, multimodal (`image`/`audio`/`video`) CLI and `--serve` HTTP usage, calibration defaults, and parity checks.
- [Dual-upstream sync architecture and runbook](docs/upstream-sync.md) — interlock invariants, offline Bonsai materialization, and recovery guide.
- [Documentation index](docs/README.md) — component architecture, test suite map, and Clairic head export details.
- [Workspace agent instructions](AGENTS.md) — ChAI routing, isolation boundaries, and verified commands.
- [Upstream llama.cpp README](../README.md) — untouched upstream documentation.

## License

MIT License — see [`../LICENSE`](../LICENSE).
