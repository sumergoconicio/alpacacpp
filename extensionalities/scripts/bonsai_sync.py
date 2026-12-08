#!/usr/bin/env python3
"""Module: Alpaca.cpp Bonsai (PrismML llama.cpp) overlay planner, materializer, and sync runner.
File: extensionalities/scripts/bonsai_sync.py
Responsibility: Maintain `extensionalities/bonsai/` as a compact, bit-exact delta overlay
tracking `PrismML-Eng/llama.cpp` (`prism` branch) relative to its `ggml-org/llama.cpp`
merge-base already present in `alpacacpp`'s Git history, materialize that exact tree offline
for `-DALPACA_FLAVOR=bonsai` builds, and run weekly GitHub Actions PR automation with
distinct-identity approval and merge under strict branch protection.

All tracked files remain strictly inside `extensionalities/bonsai/` so upstream
`ggml-org/llama.cpp` root files stay untouched and `upstream_sync.py` preserves
the Bonsai overlay automatically across weekly `ggml-org/llama.cpp` syncs.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
from urllib.parse import urlencode

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import upstream_sync as core  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = core.REPOSITORY
BASE_BRANCH = core.BASE_BRANCH
BONSAI_UPSTREAM_REPO = "PrismML-Eng/llama.cpp"
BONSAI_UPSTREAM_BRANCH = "prism"
BONSAI_REL = "extensionalities/bonsai"
MANIFEST_REL = f"{BONSAI_REL}/manifest.json"
GITIGNORE_REL = f"{BONSAI_REL}/.gitignore"
OVERLAY_REL = f"{BONSAI_REL}/overlay"
MANIFEST_SCHEMA = "alpaca.bonsai-overlay/v1"
SYNC_BRANCH_PREFIX = "automation/bonsai-sync/"
COMPETING_SYNC_PREFIXES = (core.SYNC_BRANCH_PREFIX, SYNC_BRANCH_PREFIX)
ESCAPED_BASENAMES = frozenset({".gitignore", ".gitattributes", ".gitmodules"})
ESCAPE_PREFIX = ".alpaca_dotgit_"
ALLOWED_MODES = frozenset({"100644", "100755", "120000"})
BONSAI_GITIGNORE_TEXT = (
    "# Track every file inside the deterministic PrismML overlay verbatim,\n"
    "# overriding upstream root extension globs (such as *.bat or vocab *.gguf).\n"
    "!overlay/\n"
    "!overlay/**\n"
)


def _encode_overlay_rel(source_rel):
    """Map a PrismML repo-relative POSIX path to its safe path beneath `overlay/`.

    Escapes `.gitignore`, `.gitattributes`, `.gitmodules`, and any already-escaped
    basename so Git working-tree ignore/attribute scanners never reinterpret overlay
    payload files. All standard C/C++/CMake/Python paths map 1-to-1.
    """
    parts = source_rel.split("/")
    if not parts or any(part in ("", ".", "..", ".git") for part in parts):
        raise core.SyncError(f"Unsafe path in Bonsai upstream tree: {source_rel!r}")
    leaf = parts[-1]
    if leaf in ESCAPED_BASENAMES or leaf.startswith(ESCAPE_PREFIX):
        parts[-1] = ESCAPE_PREFIX + leaf.lstrip(".")
    return "/".join(parts)


def _parse_tree(root, ref):
    """Return dict[str, tuple[str, str, str]] mapping POSIX path -> (mode, obj_type, sha)."""
    entries = {}
    for raw_path, raw_meta in core.tree_entries(root, ref).items():
        path = os.fsdecode(raw_path)
        meta_parts = raw_meta.decode("ascii").split()
        if len(meta_parts) != 3:
            raise core.SyncError(f"Malformed git ls-tree metadata for {path}")
        mode, obj_type, sha = meta_parts
        if mode not in ALLOWED_MODES or obj_type != "blob":
            raise core.SyncError(
                f"Unsupported Git tree entry in {ref} at {path}: mode={mode} type={obj_type}"
            )
        entries[path] = (mode, obj_type, sha)
    return entries


def _read_existing_manifest(root, base_sha):
    """Read `extensionalities/bonsai/manifest.json` from `base_sha` if present, else None."""
    probe = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{base_sha}:{MANIFEST_REL}"],
        capture_output=True,
        timeout=30,
    )
    if probe.returncode != 0:
        return None
    raw = core.git(root, "cat-file", "-p", f"{base_sha}:{MANIFEST_REL}")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise core.SyncError(f"Invalid existing {MANIFEST_REL} in {base_sha}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema") != MANIFEST_SCHEMA:
        raise core.SyncError(f"Unsupported {MANIFEST_REL} schema in {base_sha}")
    return data


def _write_git_blob(root, payload_bytes):
    """Write raw bytes into the local Git object database as a blob and return its 40-char OID."""
    sha = core.git(root, "hash-object", "-w", "--stdin", data=payload_bytes).decode().strip()
    return sha


def _reconstruct_prism_tree_from_git_entries(root, manifest, bonsai_entries):
    """Reconstruct the PrismML root tree in an isolated index and return its 40-char tree OID.

    Accepts `manifest` (dict) and `bonsai_entries` (dict[str, tuple[str, str]] mapping
    repo-relative `extensionalities/bonsai/...` path -> (mode, blob_oid)).
    Raises SyncError if `ggml_merge_base` is unavailable or the reconstructed tree OID
    differs from `manifest["prism_tree"]`.
    """
    merge_base = manifest.get("ggml_merge_base", "")
    expected_base_tree = manifest.get("ggml_merge_base_tree", "")
    expected_prism_tree = manifest.get("prism_tree", "")

    probe = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-e", f"{merge_base}^{{tree}}"],
        capture_output=True,
        timeout=30,
    )
    if probe.returncode != 0:
        raise core.SyncError(
            f"Local Git history is missing ggml_merge_base {merge_base} (shallow clone?). "
            f"Run `git fetch --unshallow` or fetch commit {merge_base} before building Bonsai."
        )
    actual_base_tree = core.oid(root, f"{merge_base}^{{tree}}")
    if actual_base_tree != expected_base_tree:
        raise core.SyncError(
            f"ggml_merge_base tree mismatch: expected {expected_base_tree}, got {actual_base_tree}"
        )

    reconstructed = {
        path: (mode, sha)
        for path, (mode, _tp, sha) in _parse_tree(root, actual_base_tree).items()
    }
    for deleted in manifest.get("deleted_paths", []):
        if deleted not in reconstructed:
            raise core.SyncError(f"Deleted path {deleted!r} not present in ggml_merge_base")
        del reconstructed[deleted]

    seen_overlay_paths = set()
    for item in manifest.get("files", []):
        src_path = item["path"]
        ov_rel = f"{OVERLAY_REL}/{item['overlay_path']}"
        seen_overlay_paths.add(ov_rel)
        if ov_rel not in bonsai_entries:
            raise core.SyncError(f"Missing overlay entry in tree: {ov_rel}")
        actual_mode, actual_oid = bonsai_entries[ov_rel]
        if actual_mode != item["mode"] or actual_oid != item["oid"]:
            raise core.SyncError(
                f"Overlay entry mismatch for {src_path}: "
                f"expected ({item['mode']}, {item['oid']}), got ({actual_mode}, {actual_oid})"
            )
        reconstructed[src_path] = (actual_mode, actual_oid)

    extra_overlays = {
        p for p in bonsai_entries if p.startswith(f"{OVERLAY_REL}/")
    } - seen_overlay_paths
    if extra_overlays:
        raise core.SyncError(f"Unlisted files under {OVERLAY_REL}: {sorted(extra_overlays)[:5]}")

    records = b"".join(
        f"{mode} blob {sha}\t{path}\0".encode("utf-8")
        for path, (mode, sha) in sorted(reconstructed.items())
    )
    with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-verify-") as tmpdir:
        idx = Path(tmpdir) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(idx)}
        core.git(root, "update-index", "-z", "--index-info", data=records, env=env)
        rebuilt_tree = core.git(root, "write-tree", env=env).decode().strip()

    if rebuilt_tree != expected_prism_tree:
        raise core.SyncError(
            f"Reconstructed Bonsai tree {rebuilt_tree} != expected prism_tree {expected_prism_tree}"
        )
    return rebuilt_tree


def plan(root, base, prism, allow_rewrite=False):
    """Plan a deterministic `extensionalities/bonsai/` update from `prism` onto `base`."""
    base_sha = core.oid(root, base + "^{commit}")
    prism_sha = core.oid(root, prism + "^{commit}")
    prism_tree = core.oid(root, prism_sha + "^{tree}")

    existing_manifest = _read_existing_manifest(root, base_sha)
    last_prism = existing_manifest["prism_commit"] if existing_manifest else None
    if last_prism and not allow_rewrite:
        # Check ancestry when last_prism object is locally present; fetch history if needed.
        has_last = subprocess.run(
            ["git", "-C", str(root), "cat-file", "-e", f"{last_prism}^{{commit}}"],
            capture_output=True,
            timeout=30,
        ).returncode == 0
        if has_last and not core.is_ancestor(root, last_prism, prism_sha):
            raise core.SyncError(
                f"Bonsai upstream history rewrite detected: last accepted prism commit "
                f"{last_prism} is not an ancestor of {prism_sha}"
            )

    last_ggml_upstream = core.find_last_accepted_upstream(root, base_sha, base_sha)
    ggml_merge_base = core.git(
        root, "merge-base", last_ggml_upstream, prism_sha
    ).decode().strip()
    if len(ggml_merge_base) != 40 or not core.is_ancestor(root, ggml_merge_base, last_ggml_upstream):
        raise core.SyncError("Could not resolve a valid ggml_merge_base inside alpacacpp history")
    ggml_merge_base_tree = core.oid(root, ggml_merge_base + "^{tree}")

    base_prism_entries = _parse_tree(root, ggml_merge_base_tree)
    target_prism_entries = _parse_tree(root, prism_tree)

    deleted_paths = sorted(set(base_prism_entries) - set(target_prism_entries))
    changed_files = []
    overlay_git_entries = {}
    used_overlay_paths = set()

    for path in sorted(target_prism_entries):
        t_mode, _t_type, t_oid = target_prism_entries[path]
        b_entry = base_prism_entries.get(path)
        if b_entry is not None and b_entry[0] == t_mode and b_entry[2] == t_oid:
            continue
        ov_subpath = _encode_overlay_rel(path)
        if ov_subpath in used_overlay_paths:
            raise core.SyncError(f"Overlay path collision at {ov_subpath}")
        used_overlay_paths.add(ov_subpath)
        changed_files.append({
            "path": path,
            "overlay_path": ov_subpath,
            "mode": t_mode,
            "oid": t_oid,
        })
        overlay_git_entries[f"{OVERLAY_REL}/{ov_subpath}"] = (t_mode, t_oid)

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "upstream_repo": BONSAI_UPSTREAM_REPO,
        "upstream_branch": BONSAI_UPSTREAM_BRANCH,
        "prism_commit": prism_sha,
        "prism_tree": prism_tree,
        "ggml_merge_base": ggml_merge_base,
        "ggml_merge_base_tree": ggml_merge_base_tree,
        "overlay_file_count": len(changed_files),
        "deleted_file_count": len(deleted_paths),
        "deleted_paths": deleted_paths,
        "files": changed_files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")
    manifest_oid = _write_git_blob(root, manifest_bytes)
    gitignore_oid = _write_git_blob(root, BONSAI_GITIGNORE_TEXT.encode("utf-8"))

    bonsai_entries = {
        MANIFEST_REL: ("100644", manifest_oid),
        GITIGNORE_REL: ("100644", gitignore_oid),
        **overlay_git_entries,
    }

    # Verify round-trip reconstruction produces exact prism_tree before assembling root tree.
    _reconstruct_prism_tree_from_git_entries(root, manifest, bonsai_entries)

    base_root_entries = core.tree_entries(root, base_sha)
    bonsai_prefix = (BONSAI_REL + "/").encode("utf-8")
    selected = {
        raw_p: raw_m
        for raw_p, raw_m in base_root_entries.items()
        if raw_p != BONSAI_REL.encode("utf-8") and not raw_p.startswith(bonsai_prefix)
    }
    for rel_path, (mode, blob_oid) in bonsai_entries.items():
        selected[rel_path.encode("utf-8")] = f"{mode} blob {blob_oid}".encode("ascii")

    records = b"".join(m + b"\t" + p + b"\0" for p, m in sorted(selected.items()))
    with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-plan-") as tmpdir:
        idx = Path(tmpdir) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(idx)}
        core.git(root, "update-index", "-z", "--index-info", data=records, env=env)
        candidate_tree = core.git(root, "write-tree", env=env).decode().strip()

    # Verify zero changes outside extensionalities/bonsai/.
    result_entries = core.tree_entries(root, candidate_tree)
    non_bonsai_result = {
        p: m for p, m in result_entries.items()
        if p != BONSAI_REL.encode("utf-8") and not p.startswith(bonsai_prefix)
    }
    non_bonsai_base = {
        p: m for p, m in base_root_entries.items()
        if p != BONSAI_REL.encode("utf-8") and not p.startswith(bonsai_prefix)
    }
    if non_bonsai_result != non_bonsai_base:
        raise core.SyncError("Candidate Bonsai sync tree modified paths outside extensionalities/bonsai/")

    wf_ref = last_prism if (
        last_prism and subprocess.run(
            ["git", "-C", str(root), "cat-file", "-e", f"{last_prism}^{{tree}}"],
            capture_output=True,
            timeout=30,
        ).returncode == 0
    ) else ggml_merge_base
    workflow_changes = core.compute_workflow_changes(root, wf_ref, prism_sha)

    return {
        "base": base_sha,
        "prism": prism_sha,
        "prism_tree": prism_tree,
        "last_accepted_prism": last_prism,
        "ggml_merge_base": ggml_merge_base,
        "tree": candidate_tree,
        "overlay_file_count": len(changed_files),
        "deleted_file_count": len(deleted_paths),
        "workflow_changes": workflow_changes,
        "changed": candidate_tree != core.oid(root, base_sha + "^{tree}"),
    }


def _read_worktree_bonsai_into_git(root):
    """Load working-tree `extensionalities/bonsai/` into Git blobs and verify `prism_tree`."""
    bonsai_root = root / BONSAI_REL
    manifest_path = root / MANIFEST_REL
    if not manifest_path.is_file():
        raise core.SyncError(f"Missing {MANIFEST_REL}; seed or checkout extensionalities/bonsai first")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise core.SyncError(f"Invalid JSON in {MANIFEST_REL}: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        raise core.SyncError(f"Unsupported manifest schema in {MANIFEST_REL}")

    bonsai_entries = {}
    overlay_dir = bonsai_root / "overlay"
    if overlay_dir.exists():
        for dirpath, _dirnames, filenames in os.walk(overlay_dir, followlinks=False):
            for fname in filenames:
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(root).as_posix()
                st = fpath.lstat()
                if stat.S_ISLNK(st.st_mode):
                    mode = "120000"
                    payload = os.readlink(fpath).encode("utf-8")
                elif stat.S_ISREG(st.st_mode):
                    mode = "100755" if (st.st_mode & stat.S_IXUSR) else "100644"
                    payload = fpath.read_bytes()
                else:
                    raise core.SyncError(f"Unsupported file type in working-tree overlay: {rel}")
                blob_oid = _write_git_blob(root, payload)
                bonsai_entries[rel] = (mode, blob_oid)

    rebuilt_tree = _reconstruct_prism_tree_from_git_entries(root, manifest, bonsai_entries)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return manifest, rebuilt_tree, manifest_sha256


def sync_worktree(root, base, prism, allow_rewrite=False):
    """Plan `extensionalities/bonsai/` from `prism` and write it into the local working tree."""
    candidate = plan(root, base, prism, allow_rewrite=allow_rewrite)
    candidate_tree = candidate["tree"]

    bonsai_dir = root / BONSAI_REL
    staging_dir = root / "extensionalities" / ".bonsai-sync-staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    try:
        entries = _parse_tree(root, f"{candidate_tree}:{BONSAI_REL}")
        for rel_inside_bonsai, (mode, _tp, blob_oid) in sorted(entries.items()):
            dest = staging_dir / rel_inside_bonsai
            dest.parent.mkdir(parents=True, exist_ok=True)
            payload = core.git(root, "cat-file", "blob", blob_oid)
            if mode == "120000":
                os.symlink(payload.decode("utf-8"), dest)
            else:
                dest.write_bytes(payload)
                dest.chmod(0o755 if mode == "100755" else 0o644)

        if bonsai_dir.exists():
            shutil.rmtree(bonsai_dir)
        staging_dir.rename(bonsai_dir)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    _read_worktree_bonsai_into_git(root)
    return candidate


def materialize(root, output_dir):
    """Materialize the bit-exact `PrismML-Eng/llama.cpp` source tree into `output_dir`.

    Uses a `.alpaca-bonsai-stamp.json` cache marker so repeated CMake/Ninja invocations
    skip re-extraction when `prism_tree` and `manifest.json` are unchanged.
    """
    output_dir = Path(output_dir).resolve()
    manifest, rebuilt_tree, manifest_sha256 = _read_worktree_bonsai_into_git(root)
    stamp_path = output_dir / ".alpaca-bonsai-stamp.json"
    expected_stamp = {
        "schema": MANIFEST_SCHEMA,
        "prism_commit": manifest["prism_commit"],
        "prism_tree": rebuilt_tree,
        "manifest_sha256": manifest_sha256,
    }
    if stamp_path.is_file() and (output_dir / "CMakeLists.txt").is_file():
        try:
            current_stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            current_stamp = None
        if current_stamp == expected_stamp:
            return {"status": "cached", **expected_stamp, "output": str(output_dir)}

    parent_dir = output_dir.parent
    parent_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bonsai-mat-", dir=str(parent_dir)) as tmp_str:
        tmp_out = Path(tmp_str) / "src"
        tmp_out.mkdir(parents=True, exist_ok=True)
        idx = Path(tmp_str) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(idx)}
        core.git(root, "read-tree", rebuilt_tree, env=env)
        core.git(
            root,
            f"--work-tree={tmp_out}",
            "checkout-index",
            "-a",
            "-f",
            env=env,
            timeout=180,
        )
        (tmp_out / ".alpaca-bonsai-stamp.json").write_text(
            json.dumps(expected_stamp, indent=2) + "\n", encoding="utf-8"
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        tmp_out.rename(output_dir)

    return {"status": "materialized", **expected_stamp, "output": str(output_dir)}


def verify_bonsai_commit_matches_candidate(repository, commit_sha, candidate):
    """Verify a GitHub Bonsai sync commit has exact `candidate['tree']` and single parent `base`."""
    if not isinstance(commit_sha, str) or len(commit_sha) != 40:
        raise core.SyncError("Candidate Bonsai commit SHA is invalid")
    existing_commit = core.api(repository, f"git/commits/{commit_sha}")
    tree_sha = (existing_commit.get("tree") or {}).get("sha")
    parents = [p.get("sha") for p in (existing_commit.get("parents") or []) if isinstance(p, dict)]
    if tree_sha != candidate["tree"] or parents != [candidate["base"]]:
        raise core.SyncError("Existing bonsai-sync branch does not match verified tree/parent")
    return commit_sha


def create_and_push_bonsai_commit(root, repository, candidate, branch, token):
    """Create a single-parent downstream commit updating `extensionalities/bonsai/` and push it.

    Single-parent lineage (`parents = [base]`) preserves `upstream_sync.py`'s
    `find_last_accepted_upstream` invariant for `ggml-org/llama.cpp` merges.
    """
    message = (
        f"chore(bonsai): sync PrismML llama.cpp {candidate['prism'][:12]}\n\n"
        f"Bonsai-Upstream: {BONSAI_UPSTREAM_REPO}@{candidate['prism']}\n"
        f"Bonsai-Tree: {candidate['prism_tree']}\n"
        f"GGML-Merge-Base: {candidate['ggml_merge_base']}\n"
        f"Last-Accepted-Prism: {candidate['last_accepted_prism'] or 'none'}\n"
    )
    commit_sha = core.git(
        root,
        "commit-tree",
        candidate["tree"],
        "-p",
        candidate["base"],
        "-m",
        message,
        env=core.commit_identity_env(),
    ).decode().strip()
    raw_meta = core.git(root, "rev-list", "--parents", "-n", "1", commit_sha).decode().strip().split()
    if raw_meta != [commit_sha, candidate["base"]]:
        raise core.SyncError("Local Bonsai sync commit parent does not match planned base")
    if core.oid(root, f"{commit_sha}^{{tree}}") != candidate["tree"]:
        raise core.SyncError("Local Bonsai sync commit tree does not match planned tree")

    remote_url = f"https://github.com/{repository}.git"
    with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-askpass-") as tmpdir:
        askpass = Path(tmpdir) / "askpass.sh"
        askpass.write_text(
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  *Username*|*username*) printf '%s\\n' 'x-access-token' ;;\n"
            "  *) printf '%s\\n' \"$ALPACA_GIT_PASSWORD\" ;;\n"
            "esac\n",
            encoding="utf-8",
        )
        askpass.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env = {
            **os.environ,
            "GIT_ASKPASS": str(askpass),
            "GIT_TERMINAL_PROMPT": "0",
            "ALPACA_GIT_PASSWORD": token,
        }
        core.git(root, "push", remote_url, f"{commit_sha}:refs/heads/{branch}", env=env, timeout=180)
    return commit_sha


def format_pr_body(candidate):
    """Render the Bonsai upstream-sync pull request body."""
    wf = candidate["workflow_changes"]
    lines = [
        f"Bonsai upstream: `{BONSAI_UPSTREAM_REPO}@{candidate['prism']}` "
        f"(branch `{BONSAI_UPSTREAM_BRANCH}`, previous accepted: "
        f"`{candidate['last_accepted_prism'] or 'initial'}`).",
        "",
        "### Overlay summary (`extensionalities/bonsai/` only)",
        f"- Verified reconstructed `prism_tree`: `{candidate['prism_tree']}`",
        f"- Shared `ggml-org/llama.cpp` merge-base: `{candidate['ggml_merge_base']}`",
        f"- Overlay files (`added + modified`): `{candidate['overlay_file_count']}`",
        f"- Deleted base paths: `{candidate['deleted_file_count']}`",
        "",
        "All repository paths outside `extensionalities/bonsai/` remain bit-for-bit unchanged.",
        "",
        "### PrismML `.github/workflows/` changes (recorded in overlay only; inactive at root)",
    ]
    if not (wf["added"] or wf["modified"] or wf["deleted"]):
        lines.append("- None")
    else:
        for label, key in (("Added", "added"), ("Modified", "modified"), ("Deleted", "deleted")):
            for item in wf[key]:
                lines.append(f"- {label}: `{item}`")
    lines.extend([
        "",
        "### Merge policy",
        f"Automatic approval (distinct reviewer identity) and merge require `{core.GATE}` "
        f"(including both `upstream` and `bonsai` C++ smoke builds) and every reported PR check "
        f"to succeed under strict `{BASE_BRANCH}` branch protection.",
    ])
    return "\n".join(lines)


def approve_and_merge_bonsai(
    repository,
    number,
    branch,
    head,
    candidate,
    expected_author,
    approver_token,
):
    """Approve with a distinct reviewer identity and merge a verified Bonsai sync PR."""
    base = candidate["base"]
    core.verify_refs(repository, number, branch, head, base, expected_author=expected_author)
    verify_bonsai_commit_matches_candidate(repository, head, candidate)
    core.require_protection(core.api(repository, f"branches/{BASE_BRANCH}/protection"))
    if not core.all_green(core.pr_checks(repository, number)):
        raise core.SyncError("PR checks are no longer green before approval; PR remains open")

    if not approver_token or not approver_token.strip():
        reason = (
            "UPSTREAM_SYNC_APPROVER_TOKEN is not configured; PR passed checks and "
            "remains open for manual approval."
        )
        print(reason, flush=True)
        return {"merged": False, "status": "open_awaiting_approval", "reason": reason}

    reviewer_login = core.api_user(token=approver_token)
    if reviewer_login.lower() == expected_author.lower():
        reason = (
            f"Approver identity '{reviewer_login}' matches PR author '{expected_author}'; "
            "a distinct reviewer identity is required. PR remains open."
        )
        print(reason, flush=True)
        return {"merged": False, "status": "open_awaiting_approval", "reason": reason}

    existing_reviews = core._flatten_pages(
        core.api(repository, f"pulls/{number}/reviews?per_page=100", paginate=True)
    )
    if not core.has_valid_approval(existing_reviews, head, reviewer_login):
        core.api(
            repository,
            f"pulls/{number}/reviews",
            {
                "commit_id": head,
                "event": "APPROVE",
                "body": (
                    f"Automated distinct-identity approval for verified Bonsai sync "
                    f"`{BONSAI_UPSTREAM_REPO}@{candidate['prism'][:12]}` after `{core.GATE}` passed."
                ),
            },
            method="POST",
            token=approver_token,
        )

    verified_reviews = core._flatten_pages(
        core.api(repository, f"pulls/{number}/reviews?per_page=100", paginate=True)
    )
    if not core.has_valid_approval(verified_reviews, head, reviewer_login):
        raise core.SyncError(
            f"Could not verify APPROVED review from '{reviewer_login}' on {head}; PR remains open"
        )

    core.verify_refs(repository, number, branch, head, base, expected_author=expected_author)
    core.require_protection(core.api(repository, f"branches/{BASE_BRANCH}/protection"))
    if not core.all_green(core.pr_checks(repository, number)):
        raise core.SyncError("PR checks are no longer green after approval; PR remains open")

    result = core.api(
        repository,
        f"pulls/{number}/merge",
        {"sha": head, "merge_method": "merge"},
        method="PUT",
    )
    if not result.get("merged"):
        raise core.SyncError("GitHub refused the merge; PR remains open")
    return {"merged": True, "status": "merged", "reviewer": reviewer_login, "merge": result}


def automate(root, base, prism, wait_seconds=2400, poll_interval=15):
    """Plan, publish/reuse, wait for CI, approve with a distinct identity, and merge a Bonsai PR."""
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise core.SyncError(f"Live automation is restricted to {REPOSITORY} GitHub Actions")
    publisher_token = os.environ.get("GH_TOKEN")
    if not publisher_token:
        raise core.SyncError("Set the separately approved UPSTREAM_SYNC_TOKEN repository secret")
    approver_token = os.environ.get("GH_APPROVER_TOKEN")

    repository = REPOSITORY
    core.require_protection(core.api(repository, f"branches/{BASE_BRANCH}/protection"))
    metadata = core.api(repository)
    if metadata.get("default_branch") != BASE_BRANCH or not metadata.get("allow_merge_commit"):
        raise core.SyncError(f"Expected default branch '{BASE_BRANCH}' and merge-commit support")

    publisher_login = core.api_user(token=publisher_token)
    candidate = plan(root, base, prism)
    if core.api(repository, f"branches/{BASE_BRANCH}")["commit"]["sha"] != candidate["base"]:
        raise core.SyncError(f"{BASE_BRANCH} moved during planning")

    branch = f"{SYNC_BRANCH_PREFIX}{candidate['prism'][:12]}-{candidate['base'][:12]}"
    query = urlencode({"state": "open", "base": BASE_BRANCH, "per_page": 100})
    open_prs = core._flatten_pages(core.api(repository, f"pulls?{query}", paginate=True))
    open_sync_prs = [
        pr for pr in open_prs
        if pr.get("head", {}).get("ref", "").startswith(COMPETING_SYNC_PREFIXES)
    ]
    matching_pr = None
    for pr in open_sync_prs:
        if pr["head"]["ref"] == branch:
            matching_pr = pr
        else:
            raise core.SyncError("Another automated sync PR is already open; resolve it first")

    if not candidate["changed"]:
        if open_sync_prs:
            raise core.SyncError("An automated sync PR is already open; resolve it first")
        print("No Bonsai overlay changes", flush=True)
        return {"status": "no_changes", "changed": False, "merged": False}

    existing_ref = core.find_existing_ref(repository, branch)
    if existing_ref is not None:
        obj = existing_ref.get("object") or {}
        if obj.get("type") != "commit":
            raise core.SyncError("Existing bonsai-sync branch ref is not a commit")
        head_sha = verify_bonsai_commit_matches_candidate(repository, obj.get("sha"), candidate)
    else:
        if matching_pr is not None:
            raise core.SyncError("Matching Bonsai sync PR exists without a valid branch ref")
        head_sha = create_and_push_bonsai_commit(root, repository, candidate, branch, publisher_token)

    if matching_pr is not None:
        if matching_pr["head"]["sha"] != head_sha:
            raise core.SyncError("Existing matching Bonsai PR head SHA differs from verified commit")
        pr_author = (matching_pr.get("user") or {}).get("login", "")
        if pr_author.lower() != publisher_login.lower():
            raise core.SyncError("Existing matching Bonsai PR author differs from publisher identity")
        pr = matching_pr
        print(f"Reusing {pr['html_url']}", flush=True)
    else:
        pr = core.api(
            repository,
            "pulls",
            {
                "title": f"Sync Bonsai upstream PrismML llama.cpp {candidate['prism'][:12]}",
                "base": BASE_BRANCH,
                "head": branch,
                "body": format_pr_body(candidate),
            },
            method="POST",
        )
        print(f"Created {pr['html_url']}", flush=True)

    import time
    deadline = time.monotonic() + wait_seconds
    outcome = None
    while time.monotonic() < deadline:
        if core.all_green(core.pr_checks(repository, pr["number"])):
            outcome = approve_and_merge_bonsai(
                repository,
                pr["number"],
                branch,
                head_sha,
                candidate,
                expected_author=publisher_login,
                approver_token=approver_token,
            )
            break
        time.sleep(poll_interval)
    if outcome is None:
        raise core.SyncError("Checks did not all pass within timeout; PR remains open")

    if outcome["merged"]:
        print(f"Merged {pr['html_url']}", flush=True)
    return {
        **outcome,
        "changed": True,
        "pr_number": pr["number"],
        "pr_url": pr["html_url"],
        "branch": branch,
        "head_sha": head_sha,
    }


def main():
    """CLI entrypoint for `plan`, `sync-worktree`, `materialize`, and `automate`."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Plan and verify a Bonsai overlay update in Git")
    p_plan.add_argument("--base", default="HEAD")
    p_plan.add_argument("--prism", required=True)
    p_plan.add_argument("--allow-rewrite", action="store_true")

    p_wt = sub.add_parser("sync-worktree", help="Seed or update extensionalities/bonsai/ on disk")
    p_wt.add_argument("--base", default="HEAD")
    p_wt.add_argument("--prism", required=True)
    p_wt.add_argument("--allow-rewrite", action="store_true")

    p_mat = sub.add_parser("materialize", help="Materialize verified PrismML source tree for CMake")
    p_mat.add_argument(
        "--output",
        default=str(ROOT / "extensionalities" / "build-bonsai-src"),
    )

    p_auto = sub.add_parser("automate", help="Run weekly GitHub Actions Bonsai sync")
    p_auto.add_argument("--base", required=True)
    p_auto.add_argument("--prism", required=True)

    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(
                plan(ROOT, args.base, args.prism, allow_rewrite=args.allow_rewrite), indent=2
            ))
        elif args.command == "sync-worktree":
            print(json.dumps(
                sync_worktree(ROOT, args.base, args.prism, allow_rewrite=args.allow_rewrite),
                indent=2,
            ))
        elif args.command == "materialize":
            print(json.dumps(materialize(ROOT, args.output), indent=2))
        else:
            automate(ROOT, args.base, args.prism)
    except (core.SyncError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        parser.exit(1, f"Bonsai sync stopped: {error}\n")


if __name__ == "__main__":
    main()
