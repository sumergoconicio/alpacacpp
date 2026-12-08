#!/usr/bin/env python3
"""Module: Alpaca.cpp downstream automation.
File: extensionalities/scripts/ci.py
Responsibility: Run scoped change detection, workflow linting, Python sync tests,
and CPU C++ build/smoke verification for Alpaca.cpp without running upstream tests.

Requires Python 3.10+, Git, CMake, a C++17 compiler (and Ninja when available).
The `workflows` command additionally requires Go 1.21+ and network access to run
pinned `actionlint`. All build outputs stay inside gitignored `extensionalities/build-*`
directories.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXT_ROOT = ROOT / "extensionalities"
WORKFLOW_FILES = (
    ".github/workflows/alpaca-ci.yml",
    ".github/workflows/alpaca-upstream-sync.yml",
    ".github/workflows/alpaca-bonsai-sync.yml",
)
CPP_SOURCE_SUFFIXES = (
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".cmake",
)


def relevant(path):
    """Determine whether a changed repository path requires downstream Alpaca CI checks.

    Accepts path (str): repository-relative POSIX path reported by Git diff.
    Returns bool: True when the path affects `extensionalities/`, `.github/workflows/`,
    or upstream C/C++/CMake files consumed by Alpaca targets; False otherwise.
    Raises AttributeError or TypeError if path is not a str.
    """
    return (
        path.startswith("extensionalities/")
        or path.startswith(".github/workflows/")
        or path.startswith(("src/", "include/", "ggml/", "vendor/", "cmake/"))
        or path == "CMakeLists.txt"
        or path.endswith("/CMakeLists.txt")
        or path.endswith(CPP_SOURCE_SUFFIXES)
    )


def needs_checks(root, base, head, force=False):
    """Determine whether downstream CI checks must run for a Git commit range.

    Accepts root (Path): repository root, base (str | None): base commit SHA,
    head (str | None): head commit SHA, and force (bool): override forcing checks on.
    Returns bool: True when checks must run (always True on forced runs, missing SHAs,
    all-zero base SHAs, Git diff errors, or any relevant path change).
    Raises subprocess.TimeoutExpired if `git diff` exceeds 30 seconds.
    """
    if force or not base or not head or set(base) == {"0"}:
        return True
    result = subprocess.run(
        ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", base, head, "--"],
        capture_output=True,
        timeout=30,
    )
    if result.returncode:
        return True
    return any(relevant(os.fsdecode(p)) for p in result.stdout.split(b"\0") if p)


def run(*args, env=None, timeout=None):
    """Execute a subprocess command from the repository root and require exit 0.

    Accepts *args (str): argv sequence, env (dict | None): optional environment map,
    and timeout (int | float | None): optional timeout in seconds.
    Returns subprocess.CompletedProcess on success.
    Raises subprocess.CalledProcessError or subprocess.TimeoutExpired on failure.
    """
    return subprocess.run(args, cwd=ROOT, env=env, check=True, timeout=timeout)


def workflows():
    """Validate downstream GitHub Actions workflows with pinned `actionlint`.

    Accepts no parameters.
    Returns None after validating every file in `WORKFLOW_FILES`.
    Raises subprocess.CalledProcessError or subprocess.TimeoutExpired on lint errors.
    """
    cache = EXT_ROOT / "build-workflow-lint"
    cache.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GOPATH": str(cache / "go"),
        "GOMODCACHE": str(cache / "modules"),
        "GOCACHE": str(cache / "build"),
    }
    run(
        "go",
        "run",
        "github.com/rhysd/actionlint/cmd/actionlint@v1.7.12",
        "-shellcheck=",
        "-pyflakes=",
        *WORKFLOW_FILES,
        env=env,
        timeout=240,
    )
    print("PASS: actionlint validated downstream workflows")


def python_tests():
    """Run all Python unit tests under `extensionalities/tests/`.

    Accepts no parameters.
    Returns None after all discovered unittest cases pass.
    Raises subprocess.CalledProcessError on test failure.
    """
    run(
        sys.executable,
        "-B",
        "-m",
        "unittest",
        "discover",
        "-s",
        "extensionalities/tests",
        "-v",
    )


def _build_and_smoke(flavor, build_subdir):
    """Configure, build, and execute CPU downstream C++ targets for `flavor` (`upstream` or `bonsai`)."""
    build_dir = EXT_ROOT / build_subdir
    configure_cmd = [
        "cmake",
        "-S",
        "extensionalities",
        "-B",
        str(build_dir),
    ]
    if shutil.which("ninja"):
        configure_cmd.extend(["-G", "Ninja"])
    configure_cmd.extend([
        f"-DALPACA_FLAVOR={flavor}",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_CUDA=OFF",
        "-DBUILD_SHARED_LIBS=OFF",
    ])
    run(*configure_cmd, timeout=300)
    jobs = str(os.cpu_count() or 2)
    run(
        "cmake",
        "--build",
        str(build_dir),
        "--target",
        "alpaca-smoke-test",
        "alpaca-clairic-head",
        "alpaca-clairic-live",
        "clairvoyance-2b-decisions-test",
        "clairvoyance-2b-decisions",
        "-j",
        jobs,
        timeout=1200,
    )
    run(str(build_dir / "bin" / "alpaca-smoke-test"), timeout=60)
    run(str(build_dir / "bin" / "clairvoyance-2b-decisions-test"), timeout=60)


def cpp_smoke():
    """Configure, build, and execute CPU downstream C++ targets against upstream `llama.cpp`."""
    _build_and_smoke("upstream", "build-smoke")


def bonsai_smoke():
    """Materialize `extensionalities/bonsai/`, build C++ targets (`-DALPACA_FLAVOR=bonsai`), and run smoke test."""
    _build_and_smoke("bonsai", "build-bonsai-smoke")


def main():
    """Dispatch one scoped Alpaca.cpp downstream CI command.

    Accepts no parameters and parses command-line arguments from `sys.argv`.
    Returns None on success.
    Raises SystemExit on invalid CLI arguments or propagates check failures.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("changes", "workflows", "python-tests", "cpp-smoke", "bonsai-smoke", "check"),
    )
    args = parser.parse_args()
    if args.command == "changes":
        force = (
            os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            or os.environ.get("HEAD_BRANCH", "").startswith(
                ("automation/upstream-sync/", "automation/bonsai-sync/")
            )
        )
        required = needs_checks(
            ROOT,
            os.environ.get("BASE_SHA"),
            os.environ.get("HEAD_SHA"),
            force=force,
        )
        value = str(required).lower()
        output = os.environ.get("GITHUB_OUTPUT")
        if output:
            with open(output, "a", encoding="utf-8") as stream:
                stream.write(f"run={value}\n")
        print(f"Downstream checks required: {value}")
    elif args.command == "workflows":
        workflows()
    elif args.command == "python-tests":
        python_tests()
    elif args.command == "cpp-smoke":
        cpp_smoke()
    elif args.command == "bonsai-smoke":
        bonsai_smoke()
    else:
        workflows()
        python_tests()
        cpp_smoke()
        bonsai_smoke()


if __name__ == "__main__":
    main()
