---
schema: "chai.metadata/v2"
id: "01M8V5KDK280D0W4DGQSM24W14"
title: "Dual-upstream sync architecture and runbook"
type: "documentation"
content_type: "Runbook"
tags: ["alpacacpp", "llama-cpp", "bonsai", "prismml", "upstream-sync", "github-actions", "cmake"]
---

# Dual-upstream sync architecture and runbook

This guide explains how `sumergoconicio/alpacacpp` tracks two upstream `llama.cpp` repositories every week without merge conflicts. Use it to inspect, build, dry-run, or recover either upstream sync.

## Quick reference

| Property | Primary root sync (`upstream`) | Bonsai overlay sync (`bonsai`) |
| --- | --- | --- |
| Upstream source | `ggml-org/llama.cpp` (`master`) | `PrismML-Eng/llama.cpp` (`prism`) |
| Workflow file | `.github/workflows/alpaca-upstream-sync.yml` | `.github/workflows/alpaca-bonsai-sync.yml` |
| Planner script | `extensionalities/scripts/upstream_sync.py` | `extensionalities/scripts/bonsai_sync.py` |
| Schedule | Monday `03:17 UTC` (`17 3 * * 1`) | Monday `04:17 UTC` (`17 4 * * 1`) |
| Concurrency group | `alpaca-auto-sync` (`cancel-in-progress: false`) | `alpaca-auto-sync` (`cancel-in-progress: false`) |
| PR branch prefix | `automation/upstream-sync/<ggml12>-<base12>` | `automation/bonsai-sync/<prism12>-<base12>` |
| Candidate commit parents | Two parents: `[main_sha, ggml_sha]` | One parent: `[main_sha]` |
| Tracked paths updated | All paths outside protected downstream exceptions | `extensionalities/bonsai/` only |
| CMake build flag | `-DALPACA_FLAVOR=upstream` (default) | `-DALPACA_FLAVOR=bonsai` |

## Ownership boundaries

`alpacacpp` never modifies upstream `ggml-org/llama.cpp` files in place.

- Root files, `include/`, `src/`, `ggml/`, `common/`, `tools/`, and `vendor/` match `ggml-org/llama.cpp@master` byte for byte.
- Downstream code, CMake files, tests, docs, scripts, and the Bonsai overlay live inside `extensionalities/`.
- Only `.github/workflows/` and `.github/README.md` sit outside `extensionalities/` as protected downstream files.
- Do not edit files inside `extensionalities/bonsai/overlay/` or `extensionalities/bonsai/manifest.json` by hand. `bonsai_sync.py` owns that directory and verifies every file hash against `prism_tree`.

## How the two weekly syncs interlock

Four invariants keep the two sync pipelines independent and deterministic.

### 1. First-parent ancestry stays intact

`upstream_sync.py` walks `--first-parent` history on `main` to find the last accepted `ggml-org/llama.cpp` commit. It recognizes an upstream sync commit as a two-parent commit whose second parent lacks `extensionalities/`.

`bonsai_sync.py` writes a single-parent commit (`parents = [main_sha]`) that touches `extensionalities/bonsai/` only. When GitHub merges that PR into `main`, both parents of the merge commit contain `extensionalities/`. `upstream_sync.py` therefore skips past Bonsai merges and always finds the true `ggml-org/llama.cpp` ancestor.

### 2. Root syncs preserve the Bonsai subtree

During Monday's `03:17 UTC` run, `upstream_sync.py` starts from the `ggml-org/llama.cpp@master` tree. It then overlays the exact `extensionalities/` tree object, `.github/workflows/`, and `.github/README.md` from `main`. That step carries `extensionalities/bonsai/` forward unchanged across every root `llama.cpp` update.

### 3. Bonsai stores a verified merge-base delta

`PrismML-Eng/llama.cpp@prism` is a fork of `ggml-org/llama.cpp` adding 1-bit `PTQ1_0` and 2-bit `PQ2_0` kernels. Because `03:17 UTC` runs an hour before `04:17 UTC`, their shared `ggml_merge_base` already exists in `.git`.

`bonsai_sync.py` diffs `ggml_merge_base` against `prism` and stores only the delta inside `extensionalities/bonsai/`:

- `manifest.json` (`alpaca.bonsai-overlay/v1`) records `prism_commit`, `prism_tree`, `ggml_merge_base`, `ggml_merge_base_tree`, `deleted_paths`, and per-file `mode` and `oid`.
- `overlay/` stores only files added or modified by PrismML (`~360` files rather than duplicating the full repository).
- Dot-git basenames (`.gitignore`, `.gitattributes`, `.gitmodules`) use the `.alpaca_dotgit_` prefix inside `overlay/`. This prevents Git from treating overlay payload files as live ignore or LFS rules.
- `extensionalities/bonsai/.gitignore` (`!overlay/`, `!overlay/**`) overrides unanchored root `.gitignore` globs such as `*.bat` and `*.gguf`.

### 4. Shared concurrency and mutual PR locks prevent races

Both workflows share the `alpaca-auto-sync` GitHub Actions concurrency group with `cancel-in-progress: false`. If the `03:17 UTC` sync runs long, the `04:17 UTC` Bonsai job waits in the queue.

Both scripts also check open pull requests matching `automation/upstream-sync/` and `automation/bonsai-sync/`. If either pipeline has an unresolved PR open, the other stops cleanly until a maintainer resolves it.

## Offline CMake materialization for Bonsai builds

Passing `-DALPACA_FLAVOR=bonsai` makes `extensionalities/CMakeLists.txt` run `bonsai_sync.py materialize` during configuration.

1. The script reads `extensionalities/bonsai/manifest.json` and verifies that `ggml_merge_base` exists in local `.git` history.
2. It combines `ggml_merge_base` + `extensionalities/bonsai/overlay/` minus `deleted_paths` in a temporary Git index.
3. It checks that the resulting Git tree SHA matches `manifest.json["prism_tree"]` bit for bit.
4. It extracts that verified tree into `<build-dir>/bonsai-upstream-src` and writes `.alpaca-bonsai-stamp.json` to skip unchanged reruns.
5. CMake then builds `llama`, `clairic-head`, `alpaca-clairic-live`, and any enabled `llama.cpp` tools against `<build-dir>/bonsai-upstream-src`.

## NVIDIA GB10 (`sm_121a`) CUDA + MTP serving requirements

On NVIDIA DGX Spark (`GB10`, `CUDA 13.0`), `PrismML-Eng/llama.cpp@43f31f400c66` requires two explicit settings when serving `Ternary-Bonsai` with `--spec-type draft-mtp`:

1. **Compile with `-DGGML_CUDA_NO_VMM=ON`**: Disables the LIFO `ggml_cuda_pool_vmm` stack allocator when main and MTP draft graphs free buffers out of strict reverse order.
2. **Launch with `GGML_CUDA_GB10_VIRTUAL_RMS_Q8=0 GGML_CUDA_GB10_SHARED_Q8=0 GGML_CUDA_GRAPH_OPT=1`**: Disables PrismML's experimental `gb10_pool_allocations` scratch pass (which interleaves function-local pool releases with context-owned `fwht_q8` buffers) while keeping full CUDA graphs and MTP speed active.

### Verified parity against standalone PrismML `llama.cpp` (2026-12-02)

Tested head to head on `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` + `Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf` (`--spec-type draft-mtp --spec-draft-n-max 2 --cache-type-k q4_0 --cache-type-v q4_0 --flash-attn on`, greedy `temperature=0, top_k=1, seed=42`):

| Workload | `PrismML llama.cpp` (`glytchbot-2:1234`) | `alpacacpp` Bonsai (`glytchbot-1:45912`) | Exact token match |
| --- | --- | --- | --- |
| Text instruct (`49` prompt -> `180` completion) | `49.46 tok/s` decode (`92/174` MTP accepted) | `49.13 tok/s` decode (`91/176` MTP accepted) | `true` (`100%` identical) |
| Thinking mode (`41` prompt -> `256` completion) | `67.03 tok/s` decode (`164/180` MTP accepted) | `67.14 tok/s` decode (`163/182` MTP accepted) | `true` (`100%` identical `reasoning_content` + `content`) |
| Multimodal vision OCR (`215` prompt -> `63` completion) | `69.99 tok/s` decode (`42/42` MTP accepted) | `70.80 tok/s` decode (`42/42` MTP accepted) | `true` (`100%` identical JSON) |

## Built-in `libmtmd` speech and ASR models (`upstream` flavor)

`alpacacpp`'s default `upstream` flavor (`-DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON`) already includes native speech encoders inside `tools/mtmd/models/`, making a separate `whisper.cpp` subtree unnecessary for modern GGUF ASR:

| ASR class | Native `mtmd` source | Representative GGUF / Hugging Face repo |
| --- | --- | --- |
| `whisper-large-v3-turbo` drop-in (`0.6B` / `1.7B`, 30+ languages) | `tools/mtmd/models/qwen3a.cpp` | `ggml-org/Qwen3-ASR-0.6B-GGUF`, `ggml-org/Qwen3-ASR-1.7B-GGUF` |
| Streaming / instruction speech | `tools/mtmd/models/voxtral-rt.cpp` | `ggml-org/Voxtral-Mini-3B-2507-GGUF`, `mistralai/Voxtral-Mini-4B-Realtime-2602` |
| Whisper encoder + compact LLM | `tools/mtmd/models/whisper-enc.cpp` | `ggml-org/ultravox-v0_5-llama-3_2-1b-GGUF` |
| Diarized / transducer enterprise ASR | `nemotron-transcribe.cpp`, `parakeet.cpp` | `nvidia/Nemotron-3.5-Transcribe`, NVIDIA Parakeet |

## Required GitHub checks and approval tokens

Both automated PRs obey the same branch-protection rules on `main`:

- Required check: `Alpaca downstream gate` (`.github/workflows/alpaca-ci.yml`).
- The gate runs `workflows` (`actionlint`), `python-tests`, `cpp-smoke` (`upstream`), and `bonsai-smoke` (`bonsai`, using `fetch-depth: 0`).
- `UPSTREAM_SYNC_TOKEN` pushes the sync branch, opens the PR, and merges it after review.
- `UPSTREAM_SYNC_APPROVER_TOKEN` belongs to a second GitHub account and submits the approving review after checks pass.
- If `UPSTREAM_SYNC_APPROVER_TOKEN` is absent or matches the publisher account, the script leaves the PR open safely.

## Local dry-run and manual update commands

Run all commands from the repository root with a clean working tree and full Git history.

### Dry-run `ggml-org/llama.cpp` sync planning

```bash
git fetch --no-tags https://github.com/ggml-org/llama.cpp.git master
python3 -B extensionalities/scripts/upstream_sync.py plan --base HEAD --upstream FETCH_HEAD
```

Expected result: JSON summary showing `changed`, `base`, `upstream`, `last_upstream`, and `tree` without modifying your checkout.

### Dry-run `PrismML-Eng/llama.cpp` Bonsai planning

```bash
git fetch --no-tags https://github.com/PrismML-Eng/llama.cpp.git prism
python3 -B extensionalities/scripts/bonsai_sync.py plan --base HEAD --prism FETCH_HEAD
```

Expected result: JSON summary verifying `prism_tree`, `ggml_merge_base`, `overlay_file_count`, and candidate commit tree parity.

### Refresh `extensionalities/bonsai/` on a local feature branch

```bash
git fetch --no-tags https://github.com/PrismML-Eng/llama.cpp.git prism
python3 -B extensionalities/scripts/bonsai_sync.py sync-worktree --base HEAD --prism FETCH_HEAD
python3 -B extensionalities/scripts/ci.py check
```

Expected result: Updated `extensionalities/bonsai/` files on disk plus passing workflow, Python, `upstream`, and `bonsai` checks.

## Recovery procedures

| Failure symptom | Cause | Recovery action |
| --- | --- | --- |
| `materialize` fails with `missing ggml_merge_base` | The local clone or CI checkout used shallow history (`--depth`). | Run `git fetch --unshallow` locally, or keep `fetch-depth: 0` in GitHub Actions checkouts. |
| `bonsai_sync.py` fails with `does not yet contain ggml-org/llama.cpp merge-base` | PrismML merged newer `ggml-org/llama.cpp` commits than `alpacacpp@main` currently holds. | Run `Alpaca upstream sync` first so `main` advances on `ggml-org/llama.cpp`, then rerun `Alpaca Bonsai sync`. |
| Either planner stops on `non-ancestor rewrite` | Upstream `ggml-org/llama.cpp` or `PrismML-Eng/llama.cpp` force-pushed its branch. | Inspect the upstream commit log. If legitimate, run the planner on a manual branch with `--allow-rewrite`. |
| `Alpaca downstream gate` fails C++ compilation on a sync PR | Upstream or PrismML changed an internal or public `llama` / `ggml` signature. | Fetch the open `automation/*` PR branch, update the adapter inside `extensionalities/` only, and rerun `ci.py check`. |
| Another automated sync PR is already open | A prior sync PR stayed open due to failed checks or missing approver credentials. | Merge or close the open `automation/*` PR and delete its branch before rerunning sync workflows. |

## Related documentation

- [Documentation index](README.md) — component map, test suites, and Clairic GGUF export commands.
- [Workspace quickstart](../README.md) — fresh-clone setup, CPU and GB10 CUDA builds, and GitHub secret checklist.
- [Agent instructions](../AGENTS.md) — repository rules and verified local commands.
