#!/usr/bin/env python3
"""Module: Alpaca.cpp Bonsai delta-overlay synchronization and materialization test suite.
File: extensionalities/tests/test_bonsai_sync.py
Responsibility: Verify `bonsai_sync.py` delta planning against a divergent `ggml_merge_base`,
dot-git control-file escaping, offline `materialize` reconstruction and cache stamps,
tamper detection, dual-upstream interlocking with `upstream_sync.py` (confirming Bonsai
merges never perturb `find_last_accepted_upstream`), history-rewrite rejection, and
distinct-identity GitHub Actions auto-approval / merge behavior.
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bonsai_sync  # noqa: E402
import upstream_sync  # noqa: E402


def _git(repo, *args):
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _write_files(repo, files, modes=None):
    modes = modes or {}
    for rel, content in files.items():
        path = repo / rel
        if content is None:
            if path.exists() or path.is_symlink():
                path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            if rel in modes:
                path.chmod(modes[rel])


def _commit_all(repo, message):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _init_dual_upstream_repo(repo):
    """Create a synthetic repo with `upstream` (ggml), `prism` (PrismML), and `main` (Alpaca)."""
    _git(repo, "init", "-b", "upstream")
    _git(repo, "config", "user.name", "Alpaca Test")
    _git(repo, "config", "user.email", "alpaca-test@example.com")

    _write_files(repo, {
        "CMakeLists.txt": "cmake_minimum_required(VERSION 3.18)\nproject(fake_llama)\n",
        "README.md": "Upstream v0\n",
        ".gitignore": "*.gguf\n*.bat\n",
        "ggml/include/ggml.h": "enum ggml_type { GGML_TYPE_F32 = 0 };\n",
        "src/legacy.cpp": "int legacy() { return 1; }\n",
        ".github/workflows/build.yml": "name: Upstream Build\n",
    })
    u0 = _commit_all(repo, "upstream: v0 shared base")

    # Branch `prism` from u0 (modifying ggml.h, deleting legacy.cpp, adding .gitignore & .bat).
    _git(repo, "checkout", "-b", "prism", u0)
    _write_files(
        repo,
        {
            "ggml/include/ggml.h": "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_PQ2_0 = 142 };\n",
            "src/legacy.cpp": None,
            "scripts/run_prism.sh": "#!/bin/sh\necho prism\n",
            "examples/win/build.bat": "@echo off\n",
            "subdir/.gitignore": "*.tmp\n",
            ".github/workflows/release-prism.yml": "name: Prism Release\n",
        },
        modes={"scripts/run_prism.sh": 0o755},
    )
    p1 = _commit_all(repo, "prism: add PQ2_0 and scripts")

    # Advance `upstream` independently ahead of u0 (simulating upstream moving 1,000+ commits ahead).
    _git(repo, "checkout", "upstream")
    _write_files(repo, {
        "ggml/include/ggml.h": "enum ggml_type { GGML_TYPE_F32 = 0, GGML_TYPE_NEW_UPSTREAM = 99 };\n",
        "src/upstream_only.cpp": "int upstream_only() { return 99; }\n",
    })
    u1 = _commit_all(repo, "upstream: v1 ahead of prism merge-base")

    # Create downstream `main` seeded from u1 with `extensionalities/` and `.github/`.
    _git(repo, "checkout", "-b", "main", u1)
    _write_files(repo, {
        ".github/workflows/build.yml": None,
        ".github/workflows/alpaca-ci.yml": "name: Alpaca downstream CI\n",
        ".github/workflows/alpaca-upstream-sync.yml": "name: Alpaca upstream sync\n",
        ".github/workflows/alpaca-bonsai-sync.yml": "name: Alpaca Bonsai sync\n",
        ".github/README.md": "# Alpaca.cpp\n",
        "extensionalities/README.md": "# Extensionalities\n",
        "extensionalities/src/head.cpp": "int head() { return 7; }\n",
    })
    m0 = _commit_all(repo, "downstream: scaffold extensionalities on u1")
    return {"u0": u0, "u1": u1, "p1": p1, "m0": m0}


class BonsaiSyncTests(unittest.TestCase):
    """Test suite for `bonsai_sync.py` and its interaction with `upstream_sync.py`."""

    def test_plan_sync_worktree_and_materialize_round_trip(self):
        """Verify delta overlay planning, escaped dot-git files, materialization, and tamper detection."""
        with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-test-") as tmp:
            repo = Path(tmp)
            refs = _init_dual_upstream_repo(repo)

            result = bonsai_sync.sync_worktree(repo, "main", refs["p1"])
            self.assertTrue(result["changed"])
            self.assertEqual(result["ggml_merge_base"], refs["u0"])
            self.assertEqual(result["prism_tree"], _git(repo, "rev-parse", f"{refs['p1']}^{{tree}}"))
            self.assertEqual(result["deleted_file_count"], 1)
            self.assertIn(".github/workflows/release-prism.yml", result["workflow_changes"]["added"])

            # Escaped subdir/.gitignore must not exist as literal `.gitignore` inside overlay/.
            self.assertFalse((repo / "extensionalities/bonsai/overlay/subdir/.gitignore").exists())
            self.assertTrue(
                (repo / "extensionalities/bonsai/overlay/subdir/.alpaca_dotgit_gitignore").is_file()
            )
            # `.bat` file must be visible to `git status` despite root `*.bat` ignore rule!
            status_out = _git(repo, "status", "--porcelain", "extensionalities/bonsai")
            self.assertTrue(status_out)
            _commit_all(repo, "chore(bonsai): seed initial overlay")

            # Materialize offline into build-bonsai-src and verify bit-exact file & mode parity.
            out_dir = repo / "extensionalities" / "build-bonsai-src"
            mat1 = bonsai_sync.materialize(repo, out_dir)
            self.assertEqual(mat1["status"], "materialized")
            self.assertEqual(mat1["prism_tree"], result["prism_tree"])
            self.assertIn("GGML_TYPE_PQ2_0", (out_dir / "ggml/include/ggml.h").read_text())
            self.assertFalse((out_dir / "src/legacy.cpp").exists())
            self.assertFalse((out_dir / "src/upstream_only.cpp").exists())
            self.assertEqual((out_dir / "subdir/.gitignore").read_text(), "*.tmp\n")
            self.assertTrue(os.access(out_dir / "scripts/run_prism.sh", os.X_OK))

            # Second materialize call hits the fast stamp cache.
            mat2 = bonsai_sync.materialize(repo, out_dir)
            self.assertEqual(mat2["status"], "cached")

            # Corrupting an overlay file on disk must fail materialization immediately.
            target = repo / "extensionalities/bonsai/overlay/ggml/include/ggml.h"
            target.write_text("corrupted\n", encoding="utf-8")
            with self.assertRaises(upstream_sync.SyncError):
                bonsai_sync.materialize(repo, out_dir)

    def test_dual_upstream_interlocking_preserves_ancestry_both_ways(self):
        """Verify Bonsai PR merges on `main` never confuse `upstream_sync.py`, and vice versa."""
        with tempfile.TemporaryDirectory(prefix="alpaca-dual-sync-") as tmp:
            repo = Path(tmp)
            refs = _init_dual_upstream_repo(repo)

            # 1. Plan Bonsai sync on m0, create single-parent PR commit, and merge with `--no-ff` into main.
            b_plan = bonsai_sync.plan(repo, "main", refs["p1"])
            b_commit = _git(
                repo, "commit-tree", b_plan["tree"], "-p", b_plan["base"], "-m", "bonsai sync 1"
            )
            _git(repo, "checkout", "main")
            _git(repo, "merge", "--no-ff", "-m", "Merge PR #1 (bonsai sync)", b_commit)
            m1 = _git(repo, "rev-parse", "HEAD")

            # Crucial invariant: `find_last_accepted_upstream` must still return `u1`, NOT `b_commit` or `p1`!
            last_u = upstream_sync.find_last_accepted_upstream(repo, m1, m1)
            self.assertEqual(last_u, refs["u1"])

            # 2. Advance `upstream` (ggml-org/llama.cpp) to u2 and run `upstream_sync.plan()`.
            _git(repo, "checkout", "upstream")
            _write_files(repo, {"src/u2_feature.cpp": "int u2() { return 2; }\n"})
            u2 = _commit_all(repo, "upstream: v2")

            _git(repo, "checkout", "main")
            u_plan = upstream_sync.plan(repo, "main", u2)
            self.assertTrue(u_plan["changed"])
            u_merge = _git(
                repo,
                "commit-tree",
                u_plan["tree"],
                "-p",
                u_plan["base"],
                "-p",
                u2,
                "-m",
                "chore: sync upstream u2",
            )
            _git(repo, "merge", "--ff-only", u_merge)

            # Verify `extensionalities/bonsai` survived `upstream_sync` bit-for-bit!
            self.assertEqual(
                _git(repo, "rev-parse", f"HEAD:{bonsai_sync.BONSAI_REL}"),
                _git(repo, "rev-parse", f"{m1}:{bonsai_sync.BONSAI_REL}"),
            )

            # 3. Now PrismML merges `u1` into `prism` (`p2`) — `ggml_merge_base` advances from `u0` to `u1`!
            _git(repo, "checkout", "prism")
            _git(repo, "merge", "--no-edit", "-X", "ours", refs["u1"])
            p2 = _git(repo, "rev-parse", "HEAD")

            _git(repo, "checkout", "main")
            b_plan2 = bonsai_sync.plan(repo, "main", p2)
            self.assertTrue(b_plan2["changed"])
            self.assertEqual(b_plan2["last_accepted_prism"], refs["p1"])
            self.assertEqual(b_plan2["ggml_merge_base"], refs["u1"])
            self.assertEqual(b_plan2["prism_tree"], _git(repo, "rev-parse", f"{p2}^{{tree}}"))

    def test_rejects_non_ancestor_prism_history_rewrite_by_default(self):
        """Verify force-pushed non-ancestor `prism` commits abort unless `allow_rewrite=True`."""
        with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-rewrite-") as tmp:
            repo = Path(tmp)
            refs = _init_dual_upstream_repo(repo)
            bonsai_sync.sync_worktree(repo, "main", refs["p1"])
            _commit_all(repo, "seed bonsai p1")

            # Create a divergent branch from u0 that is NOT a descendant of p1.
            _git(repo, "checkout", "-b", "prism-rewritten", refs["u0"])
            _write_files(repo, {"src/rewritten.cpp": "int r() { return 0; }\n"})
            p_rewritten = _commit_all(repo, "prism force-pushed")

            _git(repo, "checkout", "main")
            with self.assertRaisesRegex(upstream_sync.SyncError, "history rewrite"):
                bonsai_sync.plan(repo, "main", p_rewritten)

            allowed = bonsai_sync.plan(repo, "main", p_rewritten, allow_rewrite=True)
            self.assertEqual(allowed["prism"], p_rewritten)

    def test_automate_blocks_when_competing_upstream_sync_pr_is_open(self):
        """Verify `bonsai_sync.automate` refuses to race an open `automation/upstream-sync/*` PR."""
        with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-auto-") as tmp:
            repo = Path(tmp)
            refs = _init_dual_upstream_repo(repo)

            def fake_api(_repository, path="", payload=None, method="GET", paginate=False, token=None):
                del payload, method, paginate, token
                if path == "":
                    return {"default_branch": "main", "allow_merge_commit": True}
                if path == "user":
                    return {"login": "publisher-bot"}
                if path == "branches/main/protection":
                    return {
                        "required_status_checks": {
                            "strict": True,
                            "contexts": ["Alpaca downstream gate"],
                        },
                        "enforce_admins": {"enabled": True},
                    }
                if path == "branches/main":
                    return {"commit": {"sha": refs["m0"]}}
                if path.startswith("pulls?"):
                    return [[{
                        "number": 9,
                        "head": {"ref": "automation/upstream-sync/deadbeef1234-cafebabe1234"},
                    }]]
                raise AssertionError(f"Unexpected API call: {path}")

            env = {
                "GITHUB_ACTIONS": "true",
                "GITHUB_REPOSITORY": "sumergoconicio/alpacacpp",
                "GH_TOKEN": "fake-pub-token",
                "GH_APPROVER_TOKEN": "fake-rev-token",
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                upstream_sync, "api", side_effect=fake_api
            ):
                with self.assertRaisesRegex(upstream_sync.SyncError, "Another automated sync PR"):
                    bonsai_sync.automate(repo, "main", refs["p1"])

    def test_create_and_push_bonsai_commit_uses_fallback_identity_without_git_config(self):
        """Verify `create_and_push_bonsai_commit` succeeds on CI runners lacking Git identity."""
        with tempfile.TemporaryDirectory(prefix="alpaca-bonsai-ident-") as tmp:
            repo = Path(tmp)
            refs = _init_dual_upstream_repo(repo)
            candidate = bonsai_sync.plan(repo, "main", refs["p1"])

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
                sha = bonsai_sync.create_and_push_bonsai_commit(
                    repo,
                    bonsai_sync.REPOSITORY,
                    candidate,
                    "automation/bonsai-sync/test",
                    "fake-token",
                )

            ident = _git(repo, "show", "-s", "--format=%an <%ae>|%cn <%ce>", sha)
            expected = f"{upstream_sync.DEFAULT_COMMIT_NAME} <{upstream_sync.DEFAULT_COMMIT_EMAIL}>"
            self.assertEqual(ident, f"{expected}|{expected}")
            self.assertEqual(len(pushed), 1)
            self.assertIn(f"{sha}:refs/heads/automation/bonsai-sync/test", pushed[0])


if __name__ == "__main__":
    unittest.main()
