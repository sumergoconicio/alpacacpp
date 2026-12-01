# Alpaca.cpp (`extensionalities/`)

**Alpaca.cpp** is a standalone private extensionality fork of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) that keeps downstream native C++/ggml extensions isolated under `extensionalities/` while tracking upstream `llama.cpp` weekly with zero edits to upstream core files.

## Ownership and boundaries

| Property | Value |
| --- | --- |
| Upstream repository | `ggml-org/llama.cpp` |
| Upstream branch | `master` |
| Initial upstream commit | `94be107ac2f2069d8751950487fa7c117242111f` |
| Downstream repository | `sumergoconicio/alpacacpp` (standalone private repository) |
| Downstream default branch | `main` |
| Extension root | `extensionalities/` |
| Downstream-owned exceptions outside `extensionalities/` | `.github/workflows/` and `.github/README.md` only |
| Upstream root/core edits | None (root `.gitignore`, root `CMakeLists.txt`, `include/`, `src/`, `ggml/`, `tools/`, `README.md`, and `AGENTS.md` remain untouched) |

All custom source code (`src/clairic-head/`), CMake definitions (`CMakeLists.txt`), C++ and Python tests (`tests/`), automation helpers (`scripts/`), documentation (`docs/`), and local ignore rules (`.gitignore`) live inside `extensionalities/`.

## Fresh clone setup (local-only private directories)

Private planning, notes, and scratch directories are ignored by `extensionalities/.gitignore` and are not tracked in Git. Recreate them after cloning:

```bash
mkdir -p extensionalities/dev/PRDs \
         extensionalities/dev/spikes \
         extensionalities/dev/documentary \
         extensionalities/notes \
         extensionalities/sandbox/spikes \
         extensionalities/sandbox/tests \
         extensionalities/sandbox/fixtures
```

## Build and test

Run commands from the repository root.

### CPU build and smoke test

```bash
cmake -S extensionalities -B extensionalities/build-smoke -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-smoke \
  --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live \
  -j "$(nproc)"

./extensionalities/build-smoke/bin/alpaca-smoke-test
```

### NVIDIA GB10 / CUDA build (e.g., `glytchbot-2`)

```bash
cmake -S extensionalities -B extensionalities/build-cuda -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=121a \
  -DBUILD_SHARED_LIBS=OFF

cmake --build extensionalities/build-cuda \
  --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live \
  -j "$(nproc)"

./extensionalities/build-cuda/bin/alpaca-smoke-test
```

### Automation and workflow checks

```bash
python3 -B -m unittest discover -s extensionalities/tests -v
python3 -B extensionalities/scripts/ci.py workflows
python3 -B extensionalities/scripts/ci.py cpp-smoke
```

### Exporting the Clairic Flash head GGUF

Export `clair_head.safetensors` and `clair_head_config.json` into standalone FP32 and mixed Q8_0/FP32 companion GGUFs plus SHA-256 manifests using the repository's own `gguf-py` (requires `numpy` and `safetensors`, no PyTorch):

```bash
python3 extensionalities/scripts/export_clairic_head_gguf.py \
  --source-dir /path/to/Cloudflare/clairic-flash \
  --output-dir /path/to/output \
  --quant both
```

Pass `--quant f32` or `--quant q8_0` to emit one profile, `--source-revision <sha>` to override `MODEL-SOURCE.json`, or `--write-prewrite-digests` to also write `prewrite_q8_digests.json`.

## Weekly upstream sync

- **Workflow**: `.github/workflows/alpaca-upstream-sync.yml`
- **Schedule**: Weekly on Monday at `03:17 UTC` (`cron: '17 3 * * 1'`), plus manual `workflow_dispatch`.
- **Planner**: `extensionalities/scripts/upstream_sync.py` builds a candidate tree directly from upstream `ggml-org/llama.cpp@master`, overlays exact `extensionalities/`, `.github/workflows/`, and `.github/README.md` objects from `main`, verifies non-protected upstream parity and ancestor continuity, reports any upstream `.github/workflows/` changes in the PR body, pushes a merge commit (`parents=[main, upstream]`), opens one PR, waits for `Alpaca downstream gate` and all checks to succeed, approves with a distinct reviewer identity, and merges under branch protection.

### One-time GitHub activation checklist

Complete these settings once in `sumergoconicio/alpacacpp` repository settings:

1. **Enable GitHub Actions** for the private repository and confirm merge commits are allowed (`allow_merge_commit: true`).
2. **Protect `main`** with:
   - Require a pull request before merging with **1 approving review**.
   - Require status checks to pass before merging with **strict** up-to-date branches required and **`Alpaca downstream gate`** as a required check.
   - **Enforce for administrators** (`enforce_admins: true`).
3. **Add repository Actions secrets** using two distinct GitHub identities:
   - `UPSTREAM_SYNC_TOKEN`: publisher identity (Contents read/write, Pull requests read/write) allowed to push sync branches, open PRs, trigger required checks, and merge.
   - `UPSTREAM_SYNC_APPROVER_TOKEN`: distinct reviewer identity (Pull requests read/write) used solely to submit the approving review on verified sync PRs after `Alpaca downstream gate` passes. If missing or identical to the publisher, the sync script leaves the PR open safely and reports why.
4. **Verify activation** by running an authorized manual `workflow_dispatch` on `Alpaca upstream sync` from `main`.

## Navigation

- [Documentation index](docs/README.md) — architecture, Clairic Flash head integration, and sync details.
- [Workspace agent instructions](AGENTS.md) — ChAI routes, extensionality isolation rules, and commands.
- [Upstream llama.cpp README](../README.md) — untouched upstream documentation.
