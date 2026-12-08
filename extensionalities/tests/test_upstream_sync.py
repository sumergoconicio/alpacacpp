#!/usr/bin/env python3
"""Module: Alpaca.cpp upstream synchronization and CI verification suite.
File: extensionalities/tests/test_upstream_sync.py
Responsibility: Test deterministic tree planning, reserved-path collision detection,
upstream history rewrite rejection, workflow diff reporting, upstream C++ API break
detection via isolated CMake compilation, CI change-detection rules, and distinct-
identity auto-approval / merge / fallback paths.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ci  # noqa: E402
import upstream_sync  # noqa: E402


def _git(repo, *args):
    """Run a Git command in an isolated test repository and return stripped stdout.

    Accepts repo (Path): test repository path, and *args (str): Git arguments.
    Returns str: UTF-8 decoded stdout stripped of surrounding whitespace.
    Raises subprocess.CalledProcessError on non-zero exit status.
    """
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_files(repo, files):
    """Write or delete relative files in a test repository.

    Accepts repo (Path): repository root, and files (dict[str, str | None]): mapping
    of POSIX relative path to UTF-8 text (or None to unlink the file).
    Returns None.
    """
    for rel, content in files.items():
        path = repo / rel
        if content is None:
            if path.exists() or path.is_symlink():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")


def _commit_all(repo, message):
    """Stage all changes and create a commit in an isolated test repository.

    Accepts repo (Path): test repository root, and message (str): commit message.
    Returns str: 40-character commit SHA of HEAD.
    """
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _init_extensionality_repo(repo):
    """Initialize an isolated Git repo with an upstream branch and downstream main branch.

    Accepts repo (Path): empty temporary directory.
    Returns dict[str, str]: initial commit SHAs (`u0` on `upstream`, `main0` on `main`).
    """
    _git(repo, "init", "-b", "upstream")
    _git(repo, "config", "user.name", "Alpaca Test")
    _git(repo, "config", "user.email", "alpaca-test@example.com")

    _write_files(repo, {
        "README.md": "Upstream llama.cpp v0\n",
        ".gitignore": "build/\n",
        "src/core.cpp": "int core_v0() { return 0; }\n",
        "src/to_delete.cpp": "int old_fn() { return 1; }\n",
        "src/to_rename.cpp": "int rename_me() { return 2; }\n",
        ".github/workflows/upstream-build.yml": "name: Upstream Build v0\n",
        ".github/workflows/upstream-old.yml": "name: Upstream Old\n",
    })
    u0 = _commit_all(repo, "upstream: initial v0")

    _git(repo, "checkout", "-b", "main", u0)
    # Replace upstream workflows with downstream workflows and add downstream overlays.
    _write_files(repo, {
        ".github/workflows/upstream-build.yml": None,
        ".github/workflows/upstream-old.yml": None,
        ".github/workflows/alpaca-ci.yml": "name: Alpaca downstream CI\n",
        ".github/workflows/alpaca-upstream-sync.yml": "name: Alpaca upstream sync\n",
        ".github/README.md": "# Alpaca.cpp downstream landing\n",
        "extensionalities/README.md": "# Alpaca.cpp extensionalities\n",
        "extensionalities/src/ext.cpp": "int ext() { return 42; }\n",
    })
    main0 = _commit_all(repo, "downstream: scaffold extensionalities")
    return {"u0": u0, "main0": main0}


class UpstreamSyncPlannerTests(unittest.TestCase):
    """Unit tests exercising `upstream_sync.plan()` in isolated temporary Git repos."""

    def test_addition_deletion_rename_preserves_overlays_and_upstream_parity(self):
        """Verify upstream add/delete/rename mirrors identically while overlays keep exact OIDs."""
        with tempfile.TemporaryDirectory(prefix="alpaca-sync-test-") as tmp:
            repo = Path(tmp)
            refs = _init_extensionality_repo(repo)

            _git(repo, "checkout", "upstream")
            _write_files(repo, {
                "src/core.cpp": "int core_v1() { return 1; }\n",
                "src/added.cpp": "int added() { return 7; }\n",
                "src/to_delete.cpp": None,
            })
            _git(repo, "mv", "src/to_rename.cpp", "src/renamed.cpp")
            u1 = _commit_all(repo, "upstream: add, delete, rename")

            plan = upstream_sync.plan(repo, refs["main0"], u1)
            self.assertTrue(plan["changed"])
            self.assertEqual(plan["base"], refs["main0"])
            self.assertEqual(plan["upstream"], u1)
            self.assertEqual(plan["last_accepted_upstream"], refs["u0"])

            # Verify exact protected tree and file OIDs match downstream main0 verbatim.
            for protected_path in ("extensionalities", ".github/workflows", ".github/README.md"):
                self.assertEqual(
                    upstream_sync.oid(repo, f"{plan['tree']}:{protected_path}"),
                    upstream_sync.oid(repo, f"{refs['main0']}:{protected_path}"),
                )

            # Verify exact non-protected parity with upstream u1.
            cand_entries = upstream_sync.tree_entries(repo, plan["tree"])
            up_entries = upstream_sync.tree_entries(repo, u1)
            self.assertIn(b"src/added.cpp", cand_entries)
            self.assertIn(b"src/renamed.cpp", cand_entries)
            self.assertNotIn(b"src/to_delete.cpp", cand_entries)
            self.assertNotIn(b"src/to_rename.cpp", cand_entries)
            self.assertEqual(
                {p: m for p, m in cand_entries.items() if not upstream_sync.protected(p)},
                {p: m for p, m in up_entries.items() if not upstream_sync.protected(p)},
            )

    def test_unchanged_rerun_reports_changed_false(self):
        """Verify planning against an already-synced upstream tip reports `changed=False`."""
        with tempfile.TemporaryDirectory(prefix="alpaca-sync-test-") as tmp:
            repo = Path(tmp)
            refs = _init_extensionality_repo(repo)

            _git(repo, "checkout", "upstream")
            _write_files(repo, {"src/core.cpp": "int core_v1() { return 1; }\n"})
            u1 = _commit_all(repo, "upstream: update core")

            first = upstream_sync.plan(repo, refs["main0"], u1)
            self.assertTrue(first["changed"])

            merge_commit = _git(
                repo, "commit-tree", first["tree"],
                "-p", refs["main0"], "-p", u1, "-m", "chore: sync upstream",
            )
            rerun = upstream_sync.plan(repo, merge_commit, u1)
            self.assertFalse(rerun["changed"])
            self.assertEqual(rerun["tree"], first["tree"])
            self.assertEqual(rerun["last_accepted_upstream"], u1)

    def test_reserved_name_collisions_are_rejected_with_exact_path(self):
        """Verify upstream collisions with `extensionalities/` or `.github/README.md` raise SyncError."""
        for colliding_path in (
            "extensionalities/foo.txt",
            "Extensionalities/bar.txt",
            ".github/README.md",
        ):
            with self.subTest(colliding_path=colliding_path):
                with tempfile.TemporaryDirectory(prefix="alpaca-sync-test-") as tmp:
                    repo = Path(tmp)
                    refs = _init_extensionality_repo(repo)

                    _git(repo, "checkout", "upstream")
                    _write_files(repo, {colliding_path: "collision\n"})
                    u_bad = _commit_all(repo, f"upstream: collide {colliding_path}")

                    with self.assertRaises(upstream_sync.SyncError) as ctx:
                        upstream_sync.plan(repo, refs["main0"], u_bad)
                    self.assertIn(colliding_path, str(ctx.exception))

    def test_upstream_history_rewrite_is_rejected(self):
        """Verify a non-ancestor upstream commit (force-push rewrite) raises SyncError."""
        with tempfile.TemporaryDirectory(prefix="alpaca-sync-test-") as tmp:
            repo = Path(tmp)
            refs = _init_extensionality_repo(repo)

            # Create an unrelated orphan upstream commit that does not contain u0.
            _git(repo, "checkout", "--orphan", "rewritten-upstream")
            _git(repo, "rm", "-rf", ".")
            _write_files(repo, {
                "README.md": "Rewritten history\n",
                "src/core.cpp": "int rewritten() { return 99; }\n",
            })
            u_rewritten = _commit_all(repo, "upstream: rewritten history")

            with self.assertRaises(upstream_sync.SyncError) as ctx:
                upstream_sync.plan(repo, refs["main0"], u_rewritten)
            self.assertIn("history rewrite", str(ctx.exception).lower())

    def test_upstream_workflow_changes_surface_in_plan_and_pr_body(self):
        """Verify added, modified, and deleted upstream workflows appear in plan and PR body."""
        with tempfile.TemporaryDirectory(prefix="alpaca-sync-test-") as tmp:
            repo = Path(tmp)
            refs = _init_extensionality_repo(repo)

            _git(repo, "checkout", "upstream")
            _write_files(repo, {
                ".github/workflows/upstream-build.yml": "name: Upstream Build v1\n",
                ".github/workflows/upstream-old.yml": None,
                ".github/workflows/upstream-new.yml": "name: Upstream New\n",
            })
            u1 = _commit_all(repo, "upstream: update workflows")

            plan = upstream_sync.plan(repo, refs["main0"], u1)
            self.assertEqual(
                plan["workflow_changes"],
                {
                    "added": [".github/workflows/upstream-new.yml"],
                    "modified": [".github/workflows/upstream-build.yml"],
                    "deleted": [".github/workflows/upstream-old.yml"],
                },
            )
            body = upstream_sync.format_pr_body(plan)
            self.assertIn(".github/workflows/upstream-new.yml", body)
            self.assertIn(".github/workflows/upstream-build.yml", body)
            self.assertIn(".github/workflows/upstream-old.yml", body)
            # Downstream workflows must remain completely unchanged in the candidate tree.
            self.assertEqual(
                upstream_sync.oid(repo, f"{plan['tree']}:.github/workflows"),
                upstream_sync.oid(repo, f"{refs['main0']}:.github/workflows"),
            )

    def test_upstream_api_breaking_change_fails_extension_smoke_build(self):
        """Prove an upstream C++ header change breaks compilation of the downstream bridge smoke test."""
        if not shutil.which("cmake"):
            self.skipTest("cmake is not available")
        with tempfile.TemporaryDirectory(prefix="alpaca-api-break-") as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            _git(repo, "init", "-b", "upstream")
            _git(repo, "config", "user.name", "Alpaca Test")
            _git(repo, "config", "user.email", "alpaca-test@example.com")

            _write_files(repo, {
                "src/llama-model.h": (
                    "#pragma once\n"
                    "struct ggml_tensor { int dummy; };\n"
                    "struct llama_model {\n"
                    "    struct ggml_tensor * output = nullptr;\n"
                    "    struct ggml_tensor * tok_embd = nullptr;\n"
                    "};\n"
                ),
                ".github/workflows/upstream.yml": "name: Upstream\n",
            })
            u0 = _commit_all(repo, "upstream: llama_model with output & tok_embd")

            _git(repo, "checkout", "-b", "main", u0)
            _write_files(repo, {
                ".github/workflows/upstream.yml": None,
                ".github/workflows/alpaca-ci.yml": "name: Alpaca downstream CI\n",
                ".github/README.md": "# Alpaca\n",
                "extensionalities/CMakeLists.txt": (
                    "cmake_minimum_required(VERSION 3.18)\n"
                    "project(alpaca_fixture LANGUAGES CXX)\n"
                    "add_executable(smoke_fixture bridge_smoke.cpp)\n"
                    "target_include_directories(smoke_fixture PRIVATE \"${CMAKE_CURRENT_SOURCE_DIR}/../src\")\n"
                    "target_compile_features(smoke_fixture PRIVATE cxx_std_17)\n"
                ),
                "extensionalities/bridge_smoke.cpp": (
                    "#include \"llama-model.h\"\n"
                    "#include <type_traits>\n"
                    "static_assert(std::is_same_v<decltype(llama_model::output), struct ggml_tensor *>);\n"
                    "int main() { llama_model m; return m.output == nullptr ? 0 : 1; }\n"
                ),
            })
            main0 = _commit_all(repo, "downstream: add bridge smoke fixture")

            # Verify baseline builds and passes.
            build_ok = Path(tmp) / "build-ok"
            subprocess.run(
                ["cmake", "-S", str(repo / "extensionalities"), "-B", str(build_ok)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run(
                ["cmake", "--build", str(build_ok)],
                check=True, capture_output=True, text=True,
            )
            subprocess.run([str(build_ok / "smoke_fixture")], check=True)

            # Upstream renames `output` -> `output_proj`, breaking the downstream bridge.
            _git(repo, "checkout", "upstream")
            _write_files(repo, {
                "src/llama-model.h": (
                    "#pragma once\n"
                    "struct ggml_tensor { int dummy; };\n"
                    "struct llama_model {\n"
                    "    struct ggml_tensor * output_proj = nullptr;\n"
                    "    struct ggml_tensor * tok_embd = nullptr;\n"
                    "};\n"
                ),
            })
            u_break = _commit_all(repo, "upstream: breaking rename of llama_model::output")

            plan = upstream_sync.plan(repo, main0, u_break)
            self.assertTrue(plan["changed"])

            # Materialize the candidate tree into an isolated checkout and confirm build fails.
            candidate_dir = Path(tmp) / "candidate"
            candidate_dir.mkdir()
            _git(repo, "checkout", "--force", "main")
            archive = subprocess.run(
                ["git", "-C", str(repo), "archive", plan["tree"]],
                check=True, capture_output=True,
            )
            subprocess.run(
                ["tar", "-xf", "-", "-C", str(candidate_dir)],
                input=archive.stdout, check=True,
            )

            build_fail = Path(tmp) / "build-fail"
            subprocess.run(
                ["cmake", "-S", str(candidate_dir / "extensionalities"), "-B", str(build_fail)],
                check=True, capture_output=True, text=True,
            )
            compiled = subprocess.run(
                ["cmake", "--build", str(build_fail)],
                capture_output=True, text=True,
            )
            self.assertNotEqual(compiled.returncode, 0, "Expected breaking upstream header change to fail build")
            self.assertIn("output", compiled.stderr + compiled.stdout)


class CIChangeDetectionTests(unittest.TestCase):
    """Unit tests verifying `ci.py` path-relevance and change-detection logic."""

    def test_relevant_paths(self):
        """Verify downstream, workflow, and upstream C++/CMake paths trigger CI."""
        self.assertTrue(ci.relevant("extensionalities/src/clairic-head/clairic_head.cpp"))
        self.assertTrue(ci.relevant("extensionalities/scripts/upstream_sync.py"))
        self.assertTrue(ci.relevant(".github/workflows/alpaca-ci.yml"))
        self.assertTrue(ci.relevant("include/llama.h"))
        self.assertTrue(ci.relevant("src/llama-model.cpp"))
        self.assertTrue(ci.relevant("ggml/src/ggml.c"))
        self.assertTrue(ci.relevant("CMakeLists.txt"))
        self.assertFalse(ci.relevant("README.md"))
        self.assertFalse(ci.relevant("docs/ops.md"))

    def test_needs_checks_forces_on_upstream_sync_branch(self):
        """Verify `force=True` (used for `automation/upstream-sync/*`) always runs checks."""
        with tempfile.TemporaryDirectory(prefix="alpaca-ci-test-") as tmp:
            repo = Path(tmp)
            _git(repo, "init", "-b", "main")
            _git(repo, "config", "user.name", "Alpaca Test")
            _git(repo, "config", "user.email", "alpaca-test@example.com")
            _write_files(repo, {"README.md": "v0\n"})
            c0 = _commit_all(repo, "c0")
            _write_files(repo, {"README.md": "v1\n"})
            c1 = _commit_all(repo, "c1")

            self.assertFalse(ci.needs_checks(repo, c0, c1, force=False))
            self.assertTrue(ci.needs_checks(repo, c0, c1, force=True))


class AutoApprovalAndAutomateTests(unittest.TestCase):
    """Unit tests verifying distinct-identity auto-approval, reuse, merge, and fallbacks."""

    def _base_candidate(self):
        """Return a deterministic synthetic candidate dict for API tests."""
        return {
            "base": "1" * 40,
            "upstream": "2" * 40,
            "last_accepted_upstream": "0" * 40,
            "tree": "3" * 40,
            "upstream_tree": "4" * 40,
            "overlays": [],
            "workflow_changes": {"added": [], "modified": [], "deleted": []},
            "changed": True,
        }

    def _protection_ok(self):
        """Return a valid GitHub branch protection payload."""
        return {
            "required_status_checks": {
                "strict": True,
                "contexts": [upstream_sync.GATE],
            },
            "enforce_admins": {"enabled": True},
        }

    def _green_checks(self):
        """Return a passing PR checks payload including the downstream gate."""
        return [
            {"name": upstream_sync.GATE, "state": "SUCCESS", "workflow": upstream_sync.WORKFLOW},
            {"name": "C++ build and smoke test", "state": "SUCCESS", "workflow": upstream_sync.WORKFLOW},
        ]

    def _open_pr(self, branch, head_sha, author="sync-publisher"):
        """Return an open mergeable PR payload matching expected repository/branch."""
        return {
            "number": 17,
            "html_url": "https://github.com/sumergoconicio/alpacacpp/pull/17",
            "state": "open",
            "draft": False,
            "mergeable": True,
            "user": {"login": author},
            "base": {
                "ref": upstream_sync.BASE_BRANCH,
                "repo": {"full_name": upstream_sync.REPOSITORY},
            },
            "head": {
                "ref": branch,
                "sha": head_sha,
                "repo": {"full_name": upstream_sync.REPOSITORY},
            },
        }

    def test_distinct_identity_approves_reads_back_and_merges(self):
        """Verify distinct reviewer submits approval, reads it back, and merges head SHA."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40
        reviews = []
        calls = []

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            calls.append((method, path, token))
            if path == "user":
                return {"login": "sync-reviewer" if token == "approver-tok" else "sync-publisher"}
            if path == "pulls/17" and method == "GET":
                return self._open_pr(branch, head_sha)
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            if path == f"git/commits/{head_sha}":
                return {
                    "tree": {"sha": candidate["tree"]},
                    "parents": [{"sha": candidate["base"]}, {"sha": candidate["upstream"]}],
                }
            if path == "branches/main/protection":
                return self._protection_ok()
            if path.startswith("pulls/17/reviews") and method == "GET":
                return [list(reviews)]
            if path == "pulls/17/reviews" and method == "POST":
                self.assertEqual(token, "approver-tok")
                self.assertEqual(payload["commit_id"], head_sha)
                self.assertEqual(payload["event"], "APPROVE")
                reviews.append({
                    "user": {"login": "sync-reviewer"},
                    "commit_id": head_sha,
                    "state": "APPROVED",
                })
                return {"id": 99, "state": "APPROVED"}
            if path == "pulls/17/merge" and method == "PUT":
                self.assertEqual(payload["sha"], head_sha)
                self.assertEqual(payload["merge_method"], "merge")
                return {"merged": True, "sha": "6" * 40}
            raise AssertionError(f"Unexpected API call: {method} {path}")

        with mock.patch.object(upstream_sync, "api", side_effect=fake_api), \
             mock.patch.object(upstream_sync, "pr_checks", return_value=self._green_checks()):
            outcome = upstream_sync.approve_and_merge(
                upstream_sync.REPOSITORY, 17, branch, head_sha, candidate,
                expected_author="sync-publisher", approver_token="approver-tok",
            )

        self.assertTrue(outcome["merged"])
        self.assertEqual(outcome["reviewer"], "sync-reviewer")
        self.assertTrue(any(m == "POST" and p == "pulls/17/reviews" for m, p, _ in calls))
        self.assertTrue(any(m == "PUT" and p == "pulls/17/merge" for m, p, _ in calls))

    def test_existing_valid_approval_is_reused_on_retry(self):
        """Verify retry reuses existing valid APPROVED review without duplicate POST."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40
        reviews = [{
            "user": {"login": "sync-reviewer"},
            "commit_id": head_sha,
            "state": "APPROVED",
        }]
        post_reviews = []

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            if path == "user":
                return {"login": "sync-reviewer"}
            if path == "pulls/17" and method == "GET":
                return self._open_pr(branch, head_sha)
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            if path == f"git/commits/{head_sha}":
                return {
                    "tree": {"sha": candidate["tree"]},
                    "parents": [{"sha": candidate["base"]}, {"sha": candidate["upstream"]}],
                }
            if path == "branches/main/protection":
                return self._protection_ok()
            if path.startswith("pulls/17/reviews") and method == "GET":
                return [list(reviews)]
            if path == "pulls/17/reviews" and method == "POST":
                post_reviews.append(payload)
                return {"id": 100}
            if path == "pulls/17/merge" and method == "PUT":
                return {"merged": True, "sha": "6" * 40}
            raise AssertionError(f"Unexpected API call: {method} {path}")

        with mock.patch.object(upstream_sync, "api", side_effect=fake_api), \
             mock.patch.object(upstream_sync, "pr_checks", return_value=self._green_checks()):
            outcome = upstream_sync.approve_and_merge(
                upstream_sync.REPOSITORY, 17, branch, head_sha, candidate,
                expected_author="sync-publisher", approver_token="approver-tok",
            )

        self.assertTrue(outcome["merged"])
        self.assertEqual(post_reviews, [])

    def test_missing_approver_token_leaves_pr_open_cleanly(self):
        """Verify missing `GH_APPROVER_TOKEN` leaves PR open and reports reason without merging."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            if path == "pulls/17":
                return self._open_pr(branch, head_sha)
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            if path == f"git/commits/{head_sha}":
                return {
                    "tree": {"sha": candidate["tree"]},
                    "parents": [{"sha": candidate["base"]}, {"sha": candidate["upstream"]}],
                }
            if path == "branches/main/protection":
                return self._protection_ok()
            raise AssertionError(f"Unexpected API call (must not approve or merge): {method} {path}")

        with mock.patch.object(upstream_sync, "api", side_effect=fake_api), \
             mock.patch.object(upstream_sync, "pr_checks", return_value=self._green_checks()):
            outcome = upstream_sync.approve_and_merge(
                upstream_sync.REPOSITORY, 17, branch, head_sha, candidate,
                expected_author="sync-publisher", approver_token=None,
            )

        self.assertFalse(outcome["merged"])
        self.assertEqual(outcome["status"], "open_awaiting_approval")
        self.assertIn("UPSTREAM_SYNC_APPROVER_TOKEN", outcome["reason"])

    def test_same_approver_identity_as_author_leaves_pr_open_cleanly(self):
        """Verify approver == author avoids self-approval error and leaves PR open."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            if path == "user":
                return {"login": "sync-publisher"}
            if path == "pulls/17":
                return self._open_pr(branch, head_sha, author="sync-publisher")
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            if path == f"git/commits/{head_sha}":
                return {
                    "tree": {"sha": candidate["tree"]},
                    "parents": [{"sha": candidate["base"]}, {"sha": candidate["upstream"]}],
                }
            if path == "branches/main/protection":
                return self._protection_ok()
            raise AssertionError(f"Unexpected API call (must not self-approve or merge): {method} {path}")

        with mock.patch.object(upstream_sync, "api", side_effect=fake_api), \
             mock.patch.object(upstream_sync, "pr_checks", return_value=self._green_checks()):
            outcome = upstream_sync.approve_and_merge(
                upstream_sync.REPOSITORY, 17, branch, head_sha, candidate,
                expected_author="sync-publisher", approver_token="same-user-tok",
            )

        self.assertFalse(outcome["merged"])
        self.assertEqual(outcome["status"], "open_awaiting_approval")
        self.assertIn("distinct reviewer", outcome["reason"].lower())

    def test_changed_head_sha_blocks_approval_and_merge(self):
        """Verify head SHA drift raises SyncError and leaves PR unapproved/unmerged."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        expected_head = "5" * 40
        drifted_head = "9" * 40

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            if path == "pulls/17":
                return self._open_pr(branch, drifted_head)
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            raise AssertionError(f"Unexpected API call after head drift: {method} {path}")

        with mock.patch.object(upstream_sync, "api", side_effect=fake_api):
            with self.assertRaises(upstream_sync.SyncError):
                upstream_sync.approve_and_merge(
                    upstream_sync.REPOSITORY, 17, branch, expected_head, candidate,
                    expected_author="sync-publisher", approver_token="approver-tok",
                )

    def test_failed_gate_blocks_approval_and_merge(self):
        """Verify a failed check raises SyncError before approval or merge."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40
        failed_checks = [
            {"name": upstream_sync.GATE, "state": "FAILURE", "workflow": upstream_sync.WORKFLOW},
        ]

        with mock.patch.object(upstream_sync, "pr_checks", return_value=failed_checks), \
             mock.patch.object(upstream_sync, "approve_and_merge") as mock_approve:
            with self.assertRaises(upstream_sync.SyncError):
                upstream_sync.wait_and_merge_when_green(
                    upstream_sync.REPOSITORY, 17, branch, head_sha, candidate,
                    expected_author="sync-publisher", approver_token="approver-tok",
                    wait_seconds=1, poll_interval=0,
                )
            mock_approve.assert_not_called()

    def test_automate_reuses_existing_branch_and_pr_on_retry(self):
        """Verify `automate()` reuses an existing verified sync branch/PR and completes merge."""
        candidate = self._base_candidate()
        branch = f"automation/upstream-sync/{candidate['upstream'][:12]}-{candidate['base'][:12]}"
        head_sha = "5" * 40
        reviews = []

        def fake_api(repository, path="", payload=None, method="GET", paginate=False, token=None):
            if path == "user":
                return {"login": "sync-reviewer" if token == "approver-tok" else "sync-publisher"}
            if path == "branches/main/protection":
                return self._protection_ok()
            if path == "":
                return {"default_branch": "main", "allow_merge_commit": True}
            if path == "branches/main":
                return {"commit": {"sha": candidate["base"]}}
            if path.startswith("pulls?") and method == "GET":
                return [[self._open_pr(branch, head_sha)]]
            if path == f"git/ref/heads/{branch}":
                return {"ref": f"refs/heads/{branch}", "object": {"type": "commit", "sha": head_sha}}
            if path == f"git/commits/{head_sha}":
                return {
                    "tree": {"sha": candidate["tree"]},
                    "parents": [{"sha": candidate["base"]}, {"sha": candidate["upstream"]}],
                }
            if path == "pulls/17" and method == "GET":
                return self._open_pr(branch, head_sha)
            if path.startswith("pulls/17/reviews") and method == "GET":
                return [list(reviews)]
            if path == "pulls/17/reviews" and method == "POST":
                reviews.append({
                    "user": {"login": "sync-reviewer"},
                    "commit_id": head_sha,
                    "state": "APPROVED",
                })
                return {"id": 101}
            if path == "pulls/17/merge" and method == "PUT":
                return {"merged": True, "sha": "7" * 40}
            raise AssertionError(f"Unexpected API call: {method} {path}")

        env = {
            "GITHUB_ACTIONS": "true",
            "GITHUB_REPOSITORY": upstream_sync.REPOSITORY,
            "GH_TOKEN": "publisher-tok",
            "GH_APPROVER_TOKEN": "approver-tok",
        }
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.object(upstream_sync, "plan", return_value=candidate), \
             mock.patch.object(upstream_sync, "api", side_effect=fake_api), \
             mock.patch.object(upstream_sync, "pr_checks", return_value=self._green_checks()), \
             mock.patch.object(upstream_sync, "create_and_push_commit") as mock_push:
            outcome = upstream_sync.automate(
                Path("."), "HEAD", "FETCH_HEAD", wait_seconds=5, poll_interval=0,
            )

        self.assertTrue(outcome["merged"])
        self.assertEqual(outcome["pr_number"], 17)
        mock_push.assert_not_called()

    def test_create_and_push_commit_uses_fallback_identity_without_git_config(self):
        """Verify `create_and_push_commit` succeeds on CI runners lacking Git user.name/email."""
        with tempfile.TemporaryDirectory(prefix="alpaca-ident-") as tmp:
            repo = Path(tmp)
            _init_extensionality_repo(repo)
            _git(repo, "checkout", "upstream")
            _write_files(repo, {"src/core.cpp": "int core_v1() { return 1; }\n"})
            u1 = _commit_all(repo, "upstream: v1")
            _git(repo, "checkout", "main")
            candidate = upstream_sync.plan(repo, "main", u1)

            _git(repo, "config", "--unset", "user.name")
            _git(repo, "config", "--unset", "user.email")

            real_git = upstream_sync.git
            pushed = []

            def intercept_git(root, *args, **kwargs):
                if args and args[0] == "push":
                    pushed.append(args)
                    return b""
                return real_git(root, *args, **kwargs)

            clean_env = {
                k: v for k, v in os.environ.items()
                if k not in (
                    "GIT_AUTHOR_NAME",
                    "GIT_AUTHOR_EMAIL",
                    "GIT_COMMITTER_NAME",
                    "GIT_COMMITTER_EMAIL",
                )
            }
            clean_env["GIT_CONFIG_GLOBAL"] = os.devnull
            clean_env["GIT_CONFIG_NOSYSTEM"] = "1"

            with mock.patch.dict(os.environ, clean_env, clear=True), \
                 mock.patch.object(upstream_sync, "git", side_effect=intercept_git):
                sha = upstream_sync.create_and_push_commit(
                    repo,
                    upstream_sync.REPOSITORY,
                    candidate,
                    "automation/upstream-sync/test",
                    "fake-token",
                )

            ident = _git(repo, "show", "-s", "--format=%an <%ae>|%cn <%ce>", sha)
            expected = f"{upstream_sync.DEFAULT_COMMIT_NAME} <{upstream_sync.DEFAULT_COMMIT_EMAIL}>"
            self.assertEqual(ident, f"{expected}|{expected}")
            self.assertEqual(len(pushed), 1)
            self.assertIn(f"{sha}:refs/heads/automation/upstream-sync/test", pushed[0])


if __name__ == "__main__":
    unittest.main()
