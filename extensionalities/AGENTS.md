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

## Alpaca.cpp extensionality rules

`alpacacpp` (`sumergoconicio/alpacacpp`, branch `main`) is a standalone private extensionality fork tracking `ggml-org/llama.cpp` (`master`). It hosts downstream C++ extensions—starting with the native ggml Clairic Flash typed extraction head—without modifying upstream `llama.cpp` core files.

- Keep all custom source code, CMake projects, tests, documentation, scripts, and ignore rules inside `extensionalities/`.
- Never edit upstream `llama.cpp` files at the repository root or under `src/`, `include/`, `ggml/`, `tools/`, `common/`, root `CMakeLists.txt`, root `README.md`, root `AGENTS.md`, or root `.gitignore`.
- The only downstream-owned exceptions outside `extensionalities/` are `.github/workflows/` and `.github/README.md`.
- Preserve `extensionalities/` private development areas (`dev/`, `notes/`, `sandbox/`) as local-only untracked paths via `extensionalities/.gitignore`.

## Verified build and test commands

Run all commands from the repository root (`/home/sumergoconicio/Documents/Code/GitHub/alpacacpp` on `glytchbot-1`).

- Configure and build CPU targets with Ninja:
  `cmake -S extensionalities -B extensionalities/build-smoke -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=OFF && cmake --build extensionalities/build-smoke --target alpaca-smoke-test alpaca-clairic-head alpaca-clairic-live -j "$(nproc)"`
- Run the C++ smoke test:
  `./extensionalities/build-smoke/bin/alpaca-smoke-test`
- Run Python upstream-sync and CI unit tests:
  `python3 -B -m unittest discover -s extensionalities/tests -v`
- Validate GitHub Actions workflows with pinned `actionlint`:
  `python3 -B extensionalities/scripts/ci.py workflows`
- Run the full local C++ smoke helper:
  `python3 -B extensionalities/scripts/ci.py cpp-smoke`
