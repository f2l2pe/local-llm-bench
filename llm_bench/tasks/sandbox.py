"""Self-contained 3-task coding and agentic benchmark suite + Windows-safe graders."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

WINDOWS_RESERVED = ("nul", "NUL", "con", "CON", "prn", "PRN", "aux", "AUX")


def safe_rmtree(path: Path) -> None:
    """Remove a directory tree, tolerating Windows reserved names or read-only files."""
    if not path.exists():
        return

    def _onerror(_func, p, _exc_info):
        try:
            os.chmod(p, 0o700)
            _func(p)
        except OSError:
            pass

    shutil.rmtree(path, onerror=_onerror)


def safe_copytree(src: Path, dst: Path) -> None:
    """Copy a directory tree while ignoring Windows reserved filenames like `nul`."""
    safe_rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*WINDOWS_RESERVED))


def run_unittest_code(
    solution_code: str,
    test_code: str,
    workdir: Path,
    expected_total: int,
) -> tuple[int, int, list[str]]:
    """Write `solution.py` + `test_eval.py` and run unittest in an isolated subprocess."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "solution.py").write_text(solution_code, encoding="utf-8")
    (workdir / "test_eval.py").write_text(test_code, encoding="utf-8")
    runner = textwrap.dedent(
        f"""
        import json, sys, unittest
        sys.path.insert(0, ".")
        loader = unittest.TestLoader()
        try:
            suite = loader.loadTestsFromName("test_eval")
        except Exception as e:
            print(json.dumps({{"passed": 0, "total": {expected_total}, "errors": [f"ImportError: {{e}}"]}}))
            raise SystemExit(0)
        res = unittest.TestResult()
        suite.run(res)
        total = res.testsRun
        errs = [f"{{t}}: {{tb.splitlines()[-1]}}" for t, tb in (res.failures + res.errors)]
        if total == 0 or (total == 1 and res.errors and "_FailedTest" in str(res.errors[0][0])):
            print(json.dumps({{"passed": 0, "total": {expected_total}, "errors": errs or ["No tests loaded"]}}))
            raise SystemExit(0)
        # subTest failures can outnumber testsRun; never report a negative pass count.
        passed = max(0, total - len(res.failures) - len(res.errors))
        print(json.dumps({{"passed": passed, "total": total, "errors": errs}}))
        """
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", runner],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        return 0, expected_total, ["Timed out after 30s"]

    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip().startswith("{")]
    if not lines:
        return 0, expected_total, [f"Runner crash: {proc.stderr[-400:]}"]
    out = json.loads(lines[-1])
    return int(out["passed"]), int(out["total"]), list(out["errors"])
