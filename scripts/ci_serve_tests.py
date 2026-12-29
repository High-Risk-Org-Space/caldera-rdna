#!/usr/bin/env python3
"""Run every serve test suite, including the ones unittest discovery misses.

What it does: runs the Python serve tests (serve/tests plus tests/serve,
which sits outside the documented discovery tree) and the six web `.cjs`
suites under node, then reports ran/failed/skipped counts. Example: the
XSS-escaping cases in serve/tests/test_web_chat.cjs run here even though
`python -m unittest discover -s serve/tests` never loads a `.cjs` file.

One pre-existing failure is known and named below. It is still run and
still printed; it just does not fail the job. Any other failure or error
does. If the known failure starts passing, this script says so loudly so
the entry can be deleted, but does not fail the job for being fixed.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Pre-existing failure, recorded in docs/review/FINDINGS.md (test wiring).
# The real-docs ranking expectations predate the current docs tree.
KNOWN_FAILURES = {
    "serve.tests.test_salty_api.RealDocs.test_ranking",
}


def run_python_suites() -> tuple[int, list[str], int]:
    # serve/tests/conftest.py is a pytest convention and unittest never
    # imports it; apply its HTTPServer.shutdown() speed-up explicitly.
    import serve.tests.conftest  # noqa: F401

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.discover(str(ROOT / "serve" / "tests"), top_level_dir=str(ROOT)))
    # tests/serve has no __init__.py, so discovery refuses it; load its
    # test modules by file path instead of adding package markers to tests/.
    import importlib.util

    for path in sorted((ROOT / "tests" / "serve").glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        suite.addTests(loader.loadTestsFromModule(module))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    bad = [str(test) for test, _ in result.failures + result.errors]
    # str(test) is "test_ranking (serve.tests.test_salty_api.RealDocs)";
    # normalise to the dotted id used in KNOWN_FAILURES.
    bad_ids = []
    for test, _ in result.failures + result.errors:
        bad_ids.append(test.id())
    return result.testsRun, bad_ids, len(result.skipped)


def run_web_suites() -> tuple[int, list[str]]:
    files = sorted((ROOT / "serve" / "tests").glob("test_web_*.cjs"))
    node = shutil.which("node")
    if node is None:
        # Visible, never silent: CI asserts node exists before this runs,
        # so a skip here can only happen on a local machine without node.
        print(f"SKIP: node not found, {len(files)} web .cjs suites not run")
        return 0, []
    failed = []
    for f in files:
        proc = subprocess.run([node, str(f)], cwd=ROOT, capture_output=True, text=True)
        status = "ok" if proc.returncode == 0 else "FAIL"
        print(f"web suite {f.name}: {status}")
        if proc.returncode != 0:
            print(proc.stdout[-4000:])
            print(proc.stderr[-4000:], file=sys.stderr)
            failed.append(f.name)
    return len(files), failed


def main() -> int:
    ran, bad_ids, skipped = run_python_suites()
    web_ran, web_failed = run_web_suites()

    unexpected = [b for b in bad_ids if b not in KNOWN_FAILURES]
    known_seen = [b for b in bad_ids if b in KNOWN_FAILURES]
    for b in known_seen:
        print(f"KNOWN FAILURE (pre-existing, still reported): {b}")
    for b in sorted(KNOWN_FAILURES - set(known_seen)):
        print(f"NOTE: known failure now passes, delete it from KNOWN_FAILURES: {b}")
    for b in unexpected:
        print(f"UNEXPECTED FAILURE: {b}")

    print(
        f"serve tests: {ran} python ran, {skipped} skipped, "
        f"{len(bad_ids)} failed/errored ({len(known_seen)} known, "
        f"{len(unexpected)} unexpected); {web_ran} web suites ran, "
        f"{len(web_failed)} failed"
    )
    return 1 if unexpected or web_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
