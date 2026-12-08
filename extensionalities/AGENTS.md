# Project instructions

Read the ChAI charter at `~/chai/CHARTER.md` on this host. Resolve shared paths from `~/chai`. The skills catalog is `~/chai/skills/ATLAS.md`, and the agent catalog is `~/chai/agents/ATLAS.md`. Open the selected definition and use its scripts and references from their owning directories. If ChAI is unavailable, report the missing dependency when the task needs it.

## Project workspace

Paths below are relative to this instruction file. Keep published guidance in `docs/`, private project notes in `notes/`, requirements in `dev/PRDs/`, and development history in `dev/documentary/`. Use `sandbox/spikes/` for experiments and `sandbox/tests/` and `sandbox/fixtures/` for disposable test material.

## Automatic adjacencies

Select the matching workflow when the task arises. Pass the project root and the relevant record or decision.

- Find, register, organize, or link notes through Manage Notes at `~/chai/skills/officework/manage-notes/SKILL.md`. Use the index for the owning collection.
- Create or revise maintained guides, architecture references, and runbooks through Maintain Documentation at `~/chai/skills/coding/maintain-documentation/SKILL.md`. Use Manage Notes to locate existing records.
- Create, advance, or validate PRDs through Manage Projects at `~/chai/skills/officework/manage-projects/SKILL.md` and its `references/prd-interface.md`. Supply the project's PRD directory and governing record.
- For coding work, resolve the matching master through the agent catalog and adopt it in the main conversation. Use `master-explore` for discovery, `master-shape` for user experience, `master-plan` for implementation planning, `master-refine` for PRD review, `master-spike` for experiments, `master-drive` for approved execution, and `master-audit` for verification. Honor explicit role selections and existing approval boundaries.

## Alpaca.cpp extensionality and dual-upstream rules

`alpacacpp` (`sumergoconicio/alpacacpp`, branch `main`) is a standalone private extensionality fork tracking two upstream engines weekly:

1. **Primary root upstream (`-DALPACA_FLAVOR=upstream`, default)**: `ggml-org/llama.cpp` (`master`), synced Mondays at `03:17 UTC` via `.github/workflows/alpaca-upstream-sync.yml` and `extensionalities/scripts/upstream_sync.py` as a two-parent merge commit `[main, ggml]`.
2. **Bonsai overlay upstream (`-DALPACA_FLAVOR=bonsai`)**: `PrismML-Eng/llama.cpp` (`prism`), synced Mondays at `04:17 UTC` via `.github/workflows/alpaca-bonsai-sync.yml` and `extensionalities/scripts/bonsai_sync.py` as a single-parent commit `[main]` updating `extensionalities/bonsai/` only.

Follow these strict boundaries (full architecture and recovery guide in `docs/upstream-sync.md`):

- Keep all custom source code, CMake projects, Bonsai overlay files, tests, documentation, scripts, and ignore rules inside `extensionalities/`.
- Never edit upstream `llama.cpp` files at the repository root or under `src/`, `include/`, `ggml/`, `tools/`, `common/`, root `CMakeLists.txt`, root `README.md`, root `AGENTS.md`, or root `.gitignore`.
- Never hand-edit files inside `extensionalities/bonsai/overlay/` or `extensionalities/bonsai/manifest.json`; update them only via `extensionalities/scripts/bonsai_sync.py`.
- The only downstream-owned exceptions outside `extensionalities/` are `.github/workflows/` and `.github/README.md`.
- Preserve `extensionalities/` private development areas (`dev/`, `notes/`, `sandbox/`) as local-only untracked paths via `extensionalities/.gitignore`.

## Repository and QA seam (`alpacacpp` vs. `model-playground`)

Keep engine integration separate from model training and experimentation:

- **`alpacacpp` owns runtime integration only**: maintaining the dual-upstream sync (`ggml-org/llama.cpp` + `extensionalities/bonsai/`), build/CI plumbing, and custom C++ inference extensions (such as `clairic-head`) that do not exist upstream.
- **`~/chai/projects/model-playground` owns training and model PRDs**: LoRA training recipes and sweeps, decision-head fitting, model-specific experiments (`LFM3`, Bonsai tuning, quantization benchmarks), and their PRDs belong in `model-playground`, not in `alpacacpp`.
- **Do not duplicate upstream features**: standard GGUF `--lora` / `--lora-scaled` loading and `draft-mtp` speculative decoding live upstream; add custom C++ code under `extensionalities/` only when an explicit runtime gap requires it.
- **Automated upstream merges, scoped manual QA**: GitHub Actions handles upstream `ggml-org/llama.cpp` and `PrismML-Eng/llama.cpp` sync PRs end-to-end (ephemeral `automation/*` branch -> `Alpaca downstream CI` -> distinct-identity approval -> auto-merge to `main`). Do not manually QA upstream `llama.cpp` or PrismML code; scope manual review and QA strictly to downstream code under `extensionalities/` (and `.github/workflows/` / `.github/README.md`).

## Verified build and test commands

Run all commands from the repository root (`/home/sumergoconicio/Documents/Code/GitHub/alpacacpp` on `glytchbot-1`) with full Git history (`fetch-depth: 0`).

- Build and smoke-test the default `upstream` CPU flavor:
  `python3 -B extensionalities/scripts/ci.py cpp-smoke`
- Materialize `extensionalities/bonsai/` offline, build `-DALPACA_FLAVOR=bonsai`, and run the Bonsai smoke test:
  `python3 -B extensionalities/scripts/ci.py bonsai-smoke`
- Run Python unit tests (`test_upstream_sync.py`, `test_bonsai_sync.py`, `test_export_clairic_head_gguf.py`):
  `python3 -B -m unittest discover -s extensionalities/tests -v`
- Validate GitHub Actions workflows with pinned `actionlint`:
  `python3 -B extensionalities/scripts/ci.py workflows`
- Run the complete downstream verification gate (`workflows` + `python-tests` + `cpp-smoke` + `bonsai-smoke`):
  `python3 -B extensionalities/scripts/ci.py check`
- Dry-run weekly sync planners locally after fetching:
  `python3 -B extensionalities/scripts/upstream_sync.py plan --base HEAD --upstream <ggml_ref>`
  `python3 -B extensionalities/scripts/bonsai_sync.py plan --base HEAD --prism <prism_ref>`
- Build and serve Bonsai on NVIDIA GB10 (`sm_121a`) with MTP speculative decoding:
  Compile with `-DALPACA_FLAVOR=bonsai -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=121a -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON`, and run `llama-server` with `GGML_CUDA_GB10_VIRTUAL_RMS_Q8=0 GGML_CUDA_GB10_SHARED_Q8=0 GGML_CUDA_GRAPH_OPT=1` (details in `docs/upstream-sync.md`).
