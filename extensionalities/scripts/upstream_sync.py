#!/usr/bin/env python3
"""Module: Alpaca.cpp upstream synchronization planner and automation runner.
File: extensionalities/scripts/upstream_sync.py
Responsibility: Plan deterministic upstream tree overlays against `ggml-org/llama.cpp`
while preserving exact downstream overlays (`extensionalities`, `.github/workflows`,
`.github/README.md`), surface upstream workflow changes and history rewrites, publish
verified sync branches on the standalone repository, and perform distinct-identity
auto-approval and merge under strict branch protection.

Requires Python 3.10+, Git, and GitHub CLI (`gh`) for live automation.
`plan` writes only Git tree objects via an isolated temporary index and never touches
the working tree or refs. `automate` requires GitHub Actions on `sumergoconicio/alpacacpp`,
an explicit `GH_TOKEN`, strict branch protection requiring `Alpaca downstream gate`,
and unchanged base/head SHAs.
"""

import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import time
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
REPOSITORY = "sumergoconicio/alpacacpp"
BASE_BRANCH = "main"
UPSTREAM_REPO = "ggml-org/llama.cpp"
UPSTREAM_BRANCH = "master"
GATE = "Alpaca downstream gate"
WORKFLOW = "Alpaca downstream CI"
PROTECTED = ("extensionalities", ".github/workflows")
PROTECTED_FILES = (".github/README.md",)
SYNC_BRANCH_PREFIX = "automation/upstream-sync/"
ALL_SYNC_BRANCH_PREFIXES = ("automation/upstream-sync/", "automation/bonsai-sync/")
WORKFLOW_PREFIX = b".github/workflows/"
DEFAULT_COMMIT_NAME = "github-actions[bot]"
DEFAULT_COMMIT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"


class SyncError(RuntimeError):
    """Error raised when upstream sync planning, verification, or publication stops."""


class NotFoundError(SyncError):
    """GitHub API 404 Not Found error raised when a probed resource does not exist."""


def git(root, *args, data=None, env=None, timeout=60):
    """Execute a Git command rooted at `root` and return raw stdout bytes.

    Accepts root (Path): Git repository path, *args (str): Git subcommand arguments,
    data (bytes | None): optional stdin payload, env (dict | None): optional env, and
    timeout (int): timeout in seconds.
    Returns bytes: stdout from the Git command.
    Raises SyncError on non-zero exit code or subprocess.TimeoutExpired on timeout.
    """
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        input=data,
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise SyncError(f"Git command failed ({args[0]}): {detail}" if detail else f"Git command failed: {args[0]}")
    return result.stdout


def oid(root, ref):
    """Resolve a Git revision expression to a verified 40-character SHA-1 object ID.

    Accepts root (Path): repository root, and ref (str): Git revision expression.
    Returns str: lowercase 40-character hexadecimal Git OID.
    Raises SyncError if the ref does not resolve to a valid 40-character SHA-1.
    """
    value = git(root, "rev-parse", "--verify", ref).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", value):
        raise SyncError(f"Expected a SHA-1 Git object for {ref}")
    return value


def tree_entries(root, ref):
    """List all recursive tree entries for a Git commit or tree ref.

    Accepts root (Path): repository root, and ref (str): commit or tree ref.
    Returns dict[bytes, bytes]: mapping from POSIX relative path bytes to
    `b"<mode> <type> <sha>"` metadata bytes.
    Raises SyncError if `git ls-tree` fails.
    """
    result = {}
    for record in git(root, "ls-tree", "-rz", "--full-tree", ref).split(b"\0"):
        if record:
            metadata, path = record.split(b"\t", 1)
            result[path] = metadata
    return result


def protected(path):
    """Report whether a Git tree path lies inside a protected directory or file slot.

    Accepts path (bytes): repository-relative Git tree entry path.
    Returns bool: True when path matches any entry in `PROTECTED` or `PROTECTED_FILES`
    or lies beneath one of them.
    Raises TypeError or AttributeError if path is not bytes.
    """
    return any(
        path == item.encode() or path.startswith(item.encode() + b"/")
        for item in (*PROTECTED, *PROTECTED_FILES)
    )


def _has_extensionalities(root, commit_sha):
    """Report whether a commit's root tree contains an `extensionalities` entry.

    Accepts root (Path): repository root, and commit_sha (str): 40-char commit OID.
    Returns bool: True if `commit_sha:extensionalities` exists, False otherwise.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", f"{commit_sha}:extensionalities"],
        capture_output=True,
        timeout=30,
    )
    return result.returncode == 0


def find_last_accepted_upstream(root, base, upstream):
    """Determine the last accepted upstream commit already incorporated into `base`.

    Walks `base`'s first-parent history looking for either:
    1. A downstream sync merge commit (has `extensionalities` and >=2 parents whose
       second parent does NOT have `extensionalities`), returning its second parent; or
    2. The initial upstream seed commit (first ancestor without `extensionalities`).
    Falls back to `git merge-base base upstream` if neither boundary is found.

    Accepts root (Path): repository root, base (str): resolved base commit SHA,
    and upstream (str): resolved upstream commit SHA.
    Returns str: 40-character SHA of the last accepted upstream commit.
    Raises SyncError if no common upstream ancestor can be determined.
    """
    output = git(root, "rev-list", "--first-parent", "--parents", "-n", "512", base).decode()
    for line in output.splitlines():
        parts = line.split()
        if not parts:
            continue
        commit = parts[0]
        parents = parts[1:]
        has_ext = _has_extensionalities(root, commit)
        if not has_ext:
            return commit
        if len(parents) >= 2 and not _has_extensionalities(root, parents[1]):
            return parents[1]
    merge_base = git(root, "merge-base", base, upstream).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", merge_base):
        raise SyncError("Could not determine last accepted upstream commit")
    return merge_base


def is_ancestor(root, ancestor_sha, descendant_sha):
    """Report whether `ancestor_sha` is an ancestor of `descendant_sha`.

    Accepts root (Path): repository root, ancestor_sha (str), and descendant_sha (str).
    Returns bool: True when `git merge-base --is-ancestor` exits 0, False when it exits 1.
    Raises SyncError on unexpected Git errors.
    """
    result = subprocess.run(
        ["git", "-C", str(root), "merge-base", "--is-ancestor", ancestor_sha, descendant_sha],
        capture_output=True,
        timeout=30,
    )
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    detail = result.stderr.decode("utf-8", errors="replace").strip()
    raise SyncError(f"Ancestor check failed: {detail}")


def compute_workflow_changes(root, last_upstream, upstream):
    """Compute upstream `.github/workflows/` additions, modifications, and deletions.

    Accepts root (Path): repository root, last_upstream (str): last accepted upstream SHA,
    and upstream (str): incoming upstream commit SHA.
    Returns dict[str, list[str]]: keys `added`, `modified`, `deleted` containing sorted
    repository-relative POSIX workflow paths.
    Raises SyncError if Git tree inspection fails.
    """
    old_entries = {
        path: meta
        for path, meta in tree_entries(root, last_upstream).items()
        if path.startswith(WORKFLOW_PREFIX)
    }
    new_entries = {
        path: meta
        for path, meta in tree_entries(root, upstream).items()
        if path.startswith(WORKFLOW_PREFIX)
    }
    added = sorted(
        os.fsdecode(path) for path in new_entries.keys() - old_entries.keys()
    )
    deleted = sorted(
        os.fsdecode(path) for path in old_entries.keys() - new_entries.keys()
    )
    modified = sorted(
        os.fsdecode(path)
        for path in new_entries.keys() & old_entries.keys()
        if new_entries[path] != old_entries[path]
    )
    return {"added": added, "modified": modified, "deleted": deleted}


def _check_upstream_collisions(incoming):
    """Verify upstream tree entries do not collide with reserved downstream paths.

    Accepts incoming (dict[bytes, bytes]): recursive `ls-tree` entries of upstream.
    Returns None when no collisions exist.
    Raises SyncError naming the exact colliding path on any conflict.
    """
    if b".github" in incoming:
        raise SyncError("Upstream collision with reserved path: .github (not a directory)")
    for raw_path in sorted(incoming):
        path = os.fsdecode(raw_path)
        top = path.split("/", 1)[0]
        if top.lower() == "extensionalities":
            raise SyncError(f"Upstream collision with reserved path: {path}")
        if path.lower() == ".github/readme.md" or path.lower().startswith(".github/readme.md/"):
            raise SyncError(f"Upstream collision with reserved path: {path}")


def plan(root, base, upstream):
    """Build and verify a candidate sync tree mirroring upstream with downstream overlays.

    Accepts root (Path): repository root, base (str): downstream base commit ref,
    and upstream (str): upstream commit ref.
    Returns dict: resolved commit SHAs (`base`, `upstream`, `last_accepted_upstream`),
    resulting `tree` SHA, `upstream_tree` SHA, `overlays`, `workflow_changes`, and
    boolean `changed`.
    Raises SyncError or subprocess.TimeoutExpired on invalid refs, upstream history
    rewrites, reserved-path collisions, invalid protected overlay types/modes, or
    any post-build verification mismatch.
    """
    base_sha = oid(root, base + "^{commit}")
    upstream_sha = oid(root, upstream + "^{commit}")

    last_upstream = find_last_accepted_upstream(root, base_sha, upstream_sha)
    if not is_ancestor(root, last_upstream, upstream_sha):
        raise SyncError(
            f"Upstream history rewrite detected: last accepted upstream {last_upstream} "
            f"is not an ancestor of {upstream_sha}"
        )

    base_entries = tree_entries(root, base_sha)
    overlays = []
    for path in PROTECTED:
        tree_sha = oid(root, f"{base_sha}:{path}")
        if git(root, "cat-file", "-t", tree_sha).strip() != b"tree":
            raise SyncError(f"Protected path must be a directory: {path}")
        overlays.append({"path": path, "mode": "040000", "type": "tree", "sha": tree_sha})
    for path in PROTECTED_FILES:
        blob_sha = oid(root, f"{base_sha}:{path}")
        if git(root, "cat-file", "-t", blob_sha).strip() != b"blob":
            raise SyncError(f"Protected file must be a regular file: {path}")
        entry = base_entries.get(path.encode(), b"").split()
        if len(entry) != 3 or entry[0] not in (b"100644", b"100755") or entry[1] != b"blob":
            raise SyncError(f"Protected file must be a regular file: {path}")
        overlays.append({"path": path, "mode": entry[0].decode(), "type": "blob", "sha": blob_sha})

    incoming = tree_entries(root, upstream_sha)
    _check_upstream_collisions(incoming)

    workflow_changes = compute_workflow_changes(root, last_upstream, upstream_sha)

    selected = {p: m for p, m in incoming.items() if not protected(p)}
    selected.update({p: m for p, m in base_entries.items() if protected(p)})

    records = b"".join(m + b"\t" + p + b"\0" for p, m in sorted(selected.items()))
    with tempfile.TemporaryDirectory(prefix="alpaca-sync-plan-") as tmpdir:
        index_path = Path(tmpdir) / "index"
        env = {**os.environ, "GIT_INDEX_FILE": str(index_path)}
        git(root, "update-index", "-z", "--index-info", data=records, env=env)
        candidate_tree = git(root, "write-tree", env=env).decode().strip()

    # Verify exact Git object IDs and modes of every protected overlay.
    result_entries = tree_entries(root, candidate_tree)
    for overlay in overlays:
        path = overlay["path"]
        actual_sha = oid(root, f"{candidate_tree}:{path}")
        if actual_sha != overlay["sha"]:
            raise SyncError(f"Protected overlay OID mismatch during planning: {path}")
        if overlay["type"] == "blob":
            actual_entry = result_entries.get(path.encode(), b"").split()
            if len(actual_entry) != 3 or actual_entry[0].decode() != overlay["mode"]:
                raise SyncError(f"Protected overlay mode mismatch during planning: {path}")

    # Verify exact parity: every non-protected path matches upstream identically,
    # and every protected path matches base identically.
    result_non_protected = {p: m for p, m in result_entries.items() if not protected(p)}
    upstream_non_protected = {p: m for p, m in incoming.items() if not protected(p)}
    if result_non_protected != upstream_non_protected:
        raise SyncError("Non-protected candidate tree entries differ from upstream")

    result_protected = {p: m for p, m in result_entries.items() if protected(p)}
    base_protected = {p: m for p, m in base_entries.items() if protected(p)}
    if result_protected != base_protected:
        raise SyncError("Protected candidate tree entries differ from downstream base")

    return {
        "base": base_sha,
        "upstream": upstream_sha,
        "last_accepted_upstream": last_upstream,
        "tree": candidate_tree,
        "upstream_tree": oid(root, upstream_sha + "^{tree}"),
        "overlays": overlays,
        "workflow_changes": workflow_changes,
        "changed": candidate_tree != oid(root, base_sha + "^{tree}"),
    }


def _is_not_found(result):
    """Report whether a failed `gh api` subprocess result represents HTTP 404.

    Accepts result (subprocess.CompletedProcess): failed `gh api` result.
    Returns bool: True only when stderr or JSON stdout explicitly signals HTTP 404.
    """
    stderr = result.stderr or ""
    if "HTTP 404" in stderr:
        return True
    stdout = (result.stdout or "").strip()
    if stdout:
        try:
            body = json.loads(stdout)
        except json.JSONDecodeError:
            return False
        if isinstance(body, dict) and str(body.get("status", "")) == "404":
            return True
    return False


def _gh_env(token=None):
    """Construct a subprocess environment map with an optional explicit `GH_TOKEN`.

    Accepts token (str | None): optional GitHub token override.
    Returns dict[str, str]: environment dictionary suitable for `subprocess.run`.
    """
    env = dict(os.environ)
    if token is not None:
        env["GH_TOKEN"] = token
    return env


def api(repository, path="", payload=None, method="GET", paginate=False, token=None):
    """Execute one GitHub REST API call via `gh api` with a 60-second timeout.

    Accepts repository (str): `owner/repo` slug, path (str): repo-relative endpoint,
    payload (dict | None): optional JSON request body, method (str): HTTP verb,
    paginate (bool): enable pagination with `--slurp`, and token (str | None): optional
    override token for distinct-identity API calls.
    Returns dict | list: parsed JSON response body.
    Raises NotFoundError on HTTP 404, SyncError on other failures, or
    subprocess.TimeoutExpired / json.JSONDecodeError.
    """
    endpoint = f"repos/{repository}/{path}".rstrip("/") if repository else path.lstrip("/")
    args = ["gh", "api", endpoint, "--method", method]
    if paginate:
        args.extend(["--paginate", "--slurp"])
    if payload is not None:
        args.extend(["--input", "-"])
    result = subprocess.run(
        args,
        input=json.dumps(payload) if payload is not None else None,
        capture_output=True,
        text=True,
        timeout=60,
        env=_gh_env(token),
    )
    if result.returncode:
        if _is_not_found(result):
            raise NotFoundError(f"GitHub resource not found ({method} {endpoint})")
        raise SyncError(f"GitHub request failed ({method} {endpoint}); no retry attempted")
    return json.loads(result.stdout)


def api_user(token=None):
    """Resolve the authenticated GitHub login for the active or supplied token.

    Accepts token (str | None): optional GitHub token override.
    Returns str: authenticated GitHub username (`login`).
    Raises SyncError if the user response lacks a valid login string.
    """
    response = api("", "user", method="GET", token=token)
    login = response.get("login") if isinstance(response, dict) else None
    if not isinstance(login, str) or not login.strip():
        raise SyncError("Could not resolve authenticated GitHub user login")
    return login.strip()


def find_existing_ref(repository, branch):
    """Probe GitHub for an exact `refs/heads/{branch}` reference without creating it.

    Accepts repository (str): `owner/repo` slug, and branch (str): branch name.
    Returns dict | None: exact matching GitHub ref payload or None if absent.
    Raises SyncError on non-404 API failures or unexpected response shapes.
    """
    expected_ref = f"refs/heads/{branch}"
    try:
        response = api(repository, f"git/ref/heads/{branch}")
    except NotFoundError:
        return None
    if isinstance(response, list):
        for item in response:
            if isinstance(item, dict) and item.get("ref") == expected_ref:
                return item
        return None
    if isinstance(response, dict) and response.get("ref") == expected_ref:
        return response
    raise SyncError(f"Unexpected GitHub ref response for {expected_ref}")


def verify_commit_matches_candidate(repository, commit_sha, candidate):
    """Verify a GitHub commit object matches the planned tree and ordered parent SHAs.

    Accepts repository (str): `owner/repo` slug, commit_sha (str): 40-char commit OID,
    and candidate (dict): verified planning result from `plan()`.
    Returns str: verified `commit_sha`.
    Raises SyncError if the commit SHA, tree SHA, or ordered parent SHAs differ.
    """
    if not isinstance(commit_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise SyncError("Candidate commit SHA is invalid")
    existing_commit = api(repository, f"git/commits/{commit_sha}")
    if not isinstance(existing_commit, dict):
        raise SyncError("Existing upstream-sync commit response is invalid")
    tree_obj = existing_commit.get("tree")
    tree_sha = tree_obj.get("sha") if isinstance(tree_obj, dict) else None
    parents = existing_commit.get("parents")
    parent_shas = (
        [p.get("sha") for p in parents if isinstance(p, dict)]
        if isinstance(parents, list)
        else []
    )
    expected_parents = [candidate["base"], candidate["upstream"]]
    if tree_sha != candidate["tree"] or parent_shas != expected_parents:
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    return commit_sha


def verify_existing_branch_commit(repository, ref_obj, candidate):
    """Verify an existing upstream-sync ref points to a commit matching `candidate`.

    Accepts repository (str): `owner/repo` slug, ref_obj (dict): GitHub ref payload,
    and candidate (dict): verified result from `plan()`.
    Returns str: verified 40-character commit SHA.
    Raises SyncError if ref object type, SHA, tree, or parents do not match.
    """
    obj = ref_obj.get("object")
    if not isinstance(obj, dict) or obj.get("type") != "commit":
        raise SyncError("Existing upstream-sync branch does not match verified tree/parents")
    return verify_commit_matches_candidate(repository, obj.get("sha"), candidate)


def commit_identity_env():
    """Return an environment mapping with fallback Git author/committer identity for CI runners."""
    env = dict(os.environ)
    if not env.get("GIT_AUTHOR_NAME"):
        env["GIT_AUTHOR_NAME"] = DEFAULT_COMMIT_NAME
    if not env.get("GIT_AUTHOR_EMAIL"):
        env["GIT_AUTHOR_EMAIL"] = DEFAULT_COMMIT_EMAIL
    if not env.get("GIT_COMMITTER_NAME"):
        env["GIT_COMMITTER_NAME"] = env["GIT_AUTHOR_NAME"]
    if not env.get("GIT_COMMITTER_EMAIL"):
        env["GIT_COMMITTER_EMAIL"] = env["GIT_AUTHOR_EMAIL"]
    return env


def create_and_push_commit(root, repository, candidate, branch, token):
    """Create a local verified merge commit and push it cleanly via temporary GIT_ASKPASS.

    Creates a Git merge commit with `candidate["tree"]` and ordered parents
    `[candidate["base"], candidate["upstream"]]`, verifies the local commit metadata,
    and pushes it to `https://github.com/{repository}.git` at `refs/heads/{branch}`
    without exposing `token` in command arguments, URLs, or logs.

    Accepts root (Path), repository (str), candidate (dict), branch (str), token (str).
    Returns str: 40-character SHA of the pushed merge commit.
    Raises SyncError on commit creation, verification, or push failure.
    """
    message = (
        f"chore: sync upstream llama.cpp {candidate['upstream'][:12]}\n\n"
        f"Upstream: {UPSTREAM_REPO}@{candidate['upstream']}\n"
        f"Last-accepted-upstream: {candidate['last_accepted_upstream']}\n"
    )
    commit_sha = git(
        root,
        "commit-tree",
        candidate["tree"],
        "-p",
        candidate["base"],
        "-p",
        candidate["upstream"],
        "-m",
        message,
        env=commit_identity_env(),
    ).decode().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit_sha):
        raise SyncError("Failed to create local sync merge commit")

    # Verify local commit tree and parent order before pushing.
    raw_meta = git(root, "rev-list", "--parents", "-n", "1", commit_sha).decode().strip().split()
    if raw_meta != [commit_sha, candidate["base"], candidate["upstream"]]:
        raise SyncError("Local sync commit parents do not match planned base/upstream")
    if oid(root, f"{commit_sha}^{{tree}}") != candidate["tree"]:
        raise SyncError("Local sync commit tree does not match planned tree")

    remote_url = f"https://github.com/{repository}.git"
    with tempfile.TemporaryDirectory(prefix="alpaca-askpass-") as tmpdir:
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
        git(root, "push", remote_url, f"{commit_sha}:refs/heads/{branch}", env=env, timeout=180)
    return commit_sha


def format_pr_body(candidate):
    """Render the upstream-sync pull request body including upstream workflow diffs.

    Accepts candidate (dict): verified result from `plan()`.
    Returns str: Markdown PR description.
    """
    wf = candidate["workflow_changes"]
    lines = [
        f"Upstream: `{UPSTREAM_REPO}@{candidate['upstream']}` "
        f"(previous accepted: `{candidate['last_accepted_upstream']}`).",
        "",
        "### Protected downstream overlays (preserved verbatim from `main`)",
        "- `extensionalities/`",
        "- `.github/workflows/`",
        "- `.github/README.md`",
        "",
        "All non-protected repository paths mirror upstream identically, including upstream additions, deletions, and renames.",
        "",
        "### Upstream `.github/workflows/` changes (for review; NOT auto-imported)",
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
        f"Automatic approval (distinct reviewer identity) and merge require `{GATE}` and every reported PR check to succeed, strict branch protection on `{BASE_BRANCH}`, and unchanged base/head commits.",
    ])
    return "\n".join(lines)


def require_protection(settings):
    """Verify `main` branch protection enforces strict checks, the downstream gate, and admins.

    Accepts settings (dict): GitHub branch protection API response.
    Returns None when protection meets all requirements.
    Raises SyncError when any required protection guard is missing.
    """
    checks = settings.get("required_status_checks") or {}
    contexts = set(checks.get("contexts", []))
    contexts.update(c.get("context") for c in checks.get("checks", []) if isinstance(c, dict))
    if (
        not checks.get("strict")
        or GATE not in contexts
        or not (settings.get("enforce_admins") or {}).get("enabled")
    ):
        raise SyncError(
            f"{BASE_BRANCH} must require '{GATE}', strict updates, and administrator enforcement"
        )


def all_green(checks):
    """Evaluate PR check runs: missing/pending wait; failed/skipped/neutral abort.

    Accepts checks (list[dict]): parsed JSON output from `gh pr checks`.
    Returns bool: True only when `GATE` from `WORKFLOW` is present and every check
    has state `SUCCESS`; False while checks are missing or pending.
    Raises SyncError if any check failed, was skipped/cancelled, or is non-pending/non-success.
    """
    if not checks:
        return False
    pending = {"PENDING", "QUEUED", "IN_PROGRESS", "WAITING", "REQUESTED", "EXPECTED"}
    ready = any(c.get("name") == GATE and c.get("workflow") == WORKFLOW for c in checks)
    for check in checks:
        state = check.get("state")
        if state in pending:
            ready = False
        elif state != "SUCCESS":
            raise SyncError("A PR check failed, was skipped/cancelled, or has an unknown result")
    return ready


def pr_checks(repository, number):
    """Query current PR checks via `gh pr checks --json name,state,workflow`.

    Accepts repository (str): `owner/repo` slug, and number (int): PR number.
    Returns list[dict]: list of check status records (empty list if none reported yet).
    Raises SyncError on unreadable or failed CLI responses.
    """
    result = subprocess.run(
        ["gh", "pr", "checks", str(number), "--repo", repository, "--json", "name,state,workflow"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode not in (0, 1, 8):
        raise SyncError("Could not read PR checks")
    if not result.stdout.strip():
        if "no checks reported" in result.stderr.lower():
            return []
        raise SyncError("PR checks returned no readable result")
    checks = json.loads(result.stdout)
    if not isinstance(checks, list):
        raise SyncError("Unexpected PR check response")
    return checks


def verify_refs(repository, number, branch, head, base, expected_author=None):
    """Verify PR openness, mergeability, author, repository, branch, and unchanged SHAs.

    Accepts repository (str), number (int), branch (str), head (str), base (str),
    and expected_author (str | None): optional PR author login to enforce.
    Returns dict: verified PR payload from GitHub.
    Raises SyncError if PR state, author, mergeability, or base/head SHAs changed.
    """
    pr = api(repository, f"pulls/{number}")
    current = api(repository, f"branches/{BASE_BRANCH}")
    author = (pr.get("user") or {}).get("login")
    if (
        pr.get("state") != "open"
        or pr.get("draft")
        or pr.get("mergeable") is not True
        or pr["base"]["ref"] != BASE_BRANCH
        or pr["head"]["ref"] != branch
        or pr["base"]["repo"]["full_name"] != repository
        or pr["head"]["repo"]["full_name"] != repository
        or pr["head"]["sha"] != head
        or current["commit"]["sha"] != base
        or (expected_author and (not author or author.lower() != expected_author.lower()))
    ):
        raise SyncError("PR state, author, mergeability, or base/head changed; manual review required")
    return pr


def _flatten_pages(pages):
    """Flatten a `--paginate --slurp` list of pages into a flat list of items.

    Accepts pages (list): either a list of pages (lists) or already-flat list of dicts.
    Returns list: flat list of API objects.
    """
    items = []
    for page in pages:
        if isinstance(page, list):
            items.extend(page)
        else:
            items.append(page)
    return items


def has_valid_approval(reviews, head_sha, reviewer_login):
    """Determine whether `reviewer_login` has an active `APPROVED` review on `head_sha`.

    Accepts reviews (list[dict]): GitHub PR review objects in chronological order,
    head_sha (str): expected commit SHA, and reviewer_login (str): reviewer username.
    Returns bool: True if the reviewer's latest decisive review on `head_sha` is `APPROVED`.
    """
    latest_state = None
    for review in reviews:
        if not isinstance(review, dict):
            continue
        user = (review.get("user") or {}).get("login", "")
        if user.lower() != reviewer_login.lower():
            continue
        if review.get("commit_id") != head_sha:
            continue
        state = review.get("state")
        if state in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
            latest_state = state
    return latest_state == "APPROVED"


def approve_and_merge(
    repository,
    number,
    branch,
    head,
    candidate,
    expected_author,
    approver_token,
):
    """Perform distinct-identity approval (reusing on retry), readback, and merge.

    Accepts repository (str), number (int), branch (str), head (str), candidate (dict),
    expected_author (str): PR author login, and approver_token (str | None): distinct
    reviewer token from `GH_APPROVER_TOKEN`.
    Returns dict: structured outcome (`merged` bool, `status`, and `reason` or `merge`).
    Raises SyncError if refs, commit identity, protection, checks, approval readback,
    or merge API fail. Leaves PR open cleanly (without raising) when `approver_token`
    is missing or matches `expected_author`.
    """
    base = candidate["base"]
    verify_refs(repository, number, branch, head, base, expected_author=expected_author)
    verify_commit_matches_candidate(repository, head, candidate)
    require_protection(api(repository, f"branches/{BASE_BRANCH}/protection"))
    if not all_green(pr_checks(repository, number)):
        raise SyncError("PR checks are no longer green before approval; PR remains open")

    if not approver_token or not approver_token.strip():
        reason = (
            "UPSTREAM_SYNC_APPROVER_TOKEN is not configured; PR passed checks and "
            "remains open for manual approval."
        )
        print(reason, flush=True)
        return {"merged": False, "status": "open_awaiting_approval", "reason": reason}

    reviewer_login = api_user(token=approver_token)
    if reviewer_login.lower() == expected_author.lower():
        reason = (
            f"Approver identity '{reviewer_login}' matches PR author '{expected_author}'; "
            "a distinct reviewer identity is required. PR remains open."
        )
        print(reason, flush=True)
        return {"merged": False, "status": "open_awaiting_approval", "reason": reason}

    existing_reviews = _flatten_pages(
        api(repository, f"pulls/{number}/reviews?per_page=100", paginate=True)
    )
    if not has_valid_approval(existing_reviews, head, reviewer_login):
        api(
            repository,
            f"pulls/{number}/reviews",
            {
                "commit_id": head,
                "event": "APPROVE",
                "body": (
                    f"Automated distinct-identity approval for verified upstream sync "
                    f"`{UPSTREAM_REPO}@{candidate['upstream'][:12]}` after `{GATE}` passed."
                ),
            },
            method="POST",
            token=approver_token,
        )

    # Read back reviews from GitHub to confirm the approving review on head_sha.
    verified_reviews = _flatten_pages(
        api(repository, f"pulls/{number}/reviews?per_page=100", paginate=True)
    )
    if not has_valid_approval(verified_reviews, head, reviewer_login):
        raise SyncError(
            f"Could not verify APPROVED review from '{reviewer_login}' on {head}; PR remains open"
        )

    # Final guard re-check immediately before merge.
    verify_refs(repository, number, branch, head, base, expected_author=expected_author)
    require_protection(api(repository, f"branches/{BASE_BRANCH}/protection"))
    if not all_green(pr_checks(repository, number)):
        raise SyncError("PR checks are no longer green after approval; PR remains open")

    result = api(
        repository,
        f"pulls/{number}/merge",
        {"sha": head, "merge_method": "merge"},
        method="PUT",
    )
    if not result.get("merged"):
        raise SyncError("GitHub refused the merge; PR remains open")
    return {
        "merged": True,
        "status": "merged",
        "reviewer": reviewer_login,
        "merge": result,
    }


def wait_and_merge_when_green(
    repository,
    number,
    branch,
    head,
    candidate,
    expected_author,
    approver_token,
    wait_seconds=2400,
    poll_interval=15,
):
    """Poll PR checks until all succeed, then execute distinct-identity approval and merge.

    Accepts repository (str), number (int), branch (str), head (str), candidate (dict),
    expected_author (str), approver_token (str | None), wait_seconds (int | float),
    and poll_interval (int | float).
    Returns dict: structured outcome from `approve_and_merge`.
    Raises SyncError on timeout, failed checks, or guard violations.
    """
    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if all_green(pr_checks(repository, number)):
            return approve_and_merge(
                repository,
                number,
                branch,
                head,
                candidate,
                expected_author,
                approver_token,
            )
        time.sleep(poll_interval)
    raise SyncError("Checks did not all pass within timeout; PR remains open")


def automate(root, base, upstream, wait_seconds=2400, poll_interval=15):
    """Plan, publish/reuse, wait for CI, approve with a distinct identity, and merge a sync PR.

    Accepts root (Path): repository root, base (str): base commit ref on `main`,
    upstream (str): upstream commit ref, wait_seconds (int): check wait deadline,
    and poll_interval (int): polling interval in seconds.
    Returns dict: structured automation summary (`status`, `changed`, and optional PR/merge info).
    Raises SyncError if environment guards, branch protection, open-PR locks, planning,
    publication, check execution, or merge verification fail.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
        raise SyncError(f"Live automation is restricted to {REPOSITORY} GitHub Actions")
    publisher_token = os.environ.get("GH_TOKEN")
    if not publisher_token:
        raise SyncError("Set the separately approved UPSTREAM_SYNC_TOKEN repository secret")
    approver_token = os.environ.get("GH_APPROVER_TOKEN")

    repository = REPOSITORY
    require_protection(api(repository, f"branches/{BASE_BRANCH}/protection"))
    metadata = api(repository)
    if metadata.get("default_branch") != BASE_BRANCH or not metadata.get("allow_merge_commit"):
        raise SyncError(f"Expected default branch '{BASE_BRANCH}' and merge-commit support")

    publisher_login = api_user(token=publisher_token)
    candidate = plan(root, base, upstream)
    if api(repository, f"branches/{BASE_BRANCH}")["commit"]["sha"] != candidate["base"]:
        raise SyncError(f"{BASE_BRANCH} moved during planning")

    branch = f"{SYNC_BRANCH_PREFIX}{candidate['upstream'][:12]}-{candidate['base'][:12]}"
    query = urlencode({"state": "open", "base": BASE_BRANCH, "per_page": 100})
    open_prs = _flatten_pages(api(repository, f"pulls?{query}", paginate=True))
    open_sync_prs = [
        pr for pr in open_prs
        if pr.get("head", {}).get("ref", "").startswith(ALL_SYNC_BRANCH_PREFIXES)
    ]
    matching_pr = None
    for pr in open_sync_prs:
        if pr["head"]["ref"] == branch:
            matching_pr = pr
        else:
            raise SyncError("Another upstream-sync PR is already open; resolve it before another sync")

    if not candidate["changed"]:
        if open_sync_prs:
            raise SyncError("An upstream-sync PR is already open; resolve it before another sync")
        print("No upstream-owned file changes", flush=True)
        return {"status": "no_changes", "changed": False, "merged": False}

    existing_ref = find_existing_ref(repository, branch)
    if existing_ref is not None:
        head_sha = verify_existing_branch_commit(repository, existing_ref, candidate)
    else:
        if matching_pr is not None:
            raise SyncError("Matching sync PR exists without a valid branch ref")
        head_sha = create_and_push_commit(root, repository, candidate, branch, publisher_token)

    if matching_pr is not None:
        if matching_pr["head"]["sha"] != head_sha:
            raise SyncError("Existing matching sync PR head SHA differs from verified commit")
        pr_author = (matching_pr.get("user") or {}).get("login", "")
        if pr_author.lower() != publisher_login.lower():
            raise SyncError("Existing matching sync PR author differs from publisher identity")
        pr = matching_pr
        print(f"Reusing {pr['html_url']}", flush=True)
    else:
        pr = api(
            repository,
            "pulls",
            {
                "title": f"Sync upstream llama.cpp {candidate['upstream'][:12]}",
                "base": BASE_BRANCH,
                "head": branch,
                "body": format_pr_body(candidate),
            },
            method="POST",
        )
        print(f"Created {pr['html_url']}", flush=True)

    outcome = wait_and_merge_when_green(
        repository,
        pr["number"],
        branch,
        head_sha,
        candidate,
        expected_author=publisher_login,
        approver_token=approver_token,
        wait_seconds=wait_seconds,
        poll_interval=poll_interval,
    )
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
    """CLI entrypoint for `plan` and `automate` subcommands.

    Accepts no parameters and reads arguments from `sys.argv`.
    Exits with code 1 and a clear message on `SyncError`, timeouts, or invalid JSON.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "automate"))
    parser.add_argument("--base", required=True)
    parser.add_argument("--upstream", required=True)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(plan(ROOT, args.base, args.upstream), indent=2))
        else:
            automate(ROOT, args.base, args.upstream)
    except (SyncError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        parser.exit(1, f"Upstream sync stopped: {error}\n")


if __name__ == "__main__":
    main()
