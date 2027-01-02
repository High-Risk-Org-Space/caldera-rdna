"""Phase 5 group 5 falsifiers: tools F1-F3 and tests-native-b F1.

Each test pins the fixed behaviour and fails on the pre-fix tree:
- F1 install scripts must not advise download-and-execute, and must not
  claim CMake fetches uv (it does not; the build fetches nothing).
- F2 the container must run non-root, bind loopback by default, document
  the explicit keyed exposure, and carry a HEALTHCHECK.
- F3 the web shell must be served with a CSP (header and meta, identical)
  and the stored API key must have a clear/forget path.
- tests-native-b F1: the five registered test files the review found with
  zero inventoried functions must each have at least one, and a multiline
  CHECK macro must not swallow the following main() in the extractor.
"""
from __future__ import annotations

import importlib.util
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


class InstallScripts(unittest.TestCase):
    def test_no_download_and_execute_advice(self):
        for rel in ("scripts/install.ps1", "scripts/install.sh"):
            text = read(rel)
            self.assertNotIn("irm ", text, rel)
            self.assertNotIn("| iex", text, rel)
            self.assertNotRegex(text, r"(curl|wget)[^\n]*\|\s*(sh|bash)", rel)

    def test_no_false_cmake_uv_claim(self):
        for rel in ("scripts/install.ps1", "scripts/install.sh"):
            text = read(rel)
            self.assertNotIn("CMake will fetch uv", text, rel)
            # The replacement guidance points at the vendor docs and says
            # uv is optional, so a missing uv is not a dead end.
            self.assertIn("docs.astral.sh/uv", text, rel)
            self.assertIn("optional", text.lower(), rel)


class Container(unittest.TestCase):
    def test_non_root_loopback_healthcheck(self):
        text = read("Dockerfile")
        users = re.findall(r"(?m)^USER\s+(\S+)", text)
        self.assertTrue(users, "Dockerfile has no USER")
        self.assertNotIn(users[-1], ("root", "0", "0:0"), users)
        entry = re.search(r"(?m)^ENTRYPOINT\s+(.*)$", text).group(1)
        self.assertIn('"127.0.0.1"', entry)
        self.assertNotIn("0.0.0.0", entry)
        self.assertRegex(text, r"(?m)^HEALTHCHECK\b")
        self.assertIn("/health", text)

    def test_exposure_is_documented_as_explicit_and_keyed(self):
        doc = read("docs/platforms.md")
        self.assertIn("--api-key-file", doc)
        self.assertIn("--host 0.0.0.0", doc)
        # The data mount must be writable by the non-root user.
        self.assertIn("10001", doc)


class WebShellKey(unittest.TestCase):
    def test_csp_header_and_meta_agree(self):
        handler = read("serve/handler.py")
        m = re.search(r'CONTENT_SECURITY_POLICY\s*=\s*"([^"]+)"', handler)
        self.assertIsNotNone(m, "handler defines no CSP constant")
        csp = m.group(1)
        for directive in ("default-src 'self'", "script-src 'self'",
                          "object-src 'none'", "base-uri 'none'",
                          "frame-ancestors 'none'"):
            self.assertIn(directive, csp)
        self.assertNotIn("unsafe-eval", csp)
        self.assertNotRegex(csp, r"script-src[^;]*unsafe-inline")
        index = read("serve/web/index.html")
        meta = re.search(
            r'<meta http-equiv="Content-Security-Policy" content="([^"]+)">', index)
        self.assertIsNotNone(meta, "index.html has no CSP meta")
        self.assertEqual(meta.group(1), csp)
        # The header is actually sent, from the one end_headers choke point.
        self.assertIn('"Content-Security-Policy", CONTENT_SECURITY_POLICY', handler)

    def test_clear_key_path(self):
        lock = read("serve/web/lock.js")
        self.assertIn("forget", lock)
        self.assertIn('sessionStorage.removeItem("basalt.key")', lock)
        topbar = read("serve/web/topbar.js")
        self.assertIn("forget-key", topbar)
        self.assertIn("BTLock.forget()", topbar)
        for lang in ("en", "es", "it", "ru", "zh"):
            self.assertIn('"topbar.forgetKey"', read(f"serve/web/i18n-{lang}.js"), lang)


class CodegraphInventory(unittest.TestCase):
    FIVE = ("tests/core/tier_policy_test.cpp",
            "tests/prefill/chunk_plan_test.cpp",
            "tests/prefill/peer_take_test.cpp",
            "tests/prefill/share_rates_test.cpp",
            "tests/core/protocol_test.py")

    def test_five_files_are_inventoried(self):
        counts = {f: 0 for f in self.FIVE}
        for line in read("docs/codegraph/functions.jsonl").splitlines():
            rec = json.loads(line)
            if rec["file"] in counts:
                counts[rec["file"]] += 1
        for f, n in counts.items():
            self.assertGreaterEqual(n, 1, f"{f} has no inventoried function")

    def test_multiline_macro_does_not_swallow_main(self):
        spec = importlib.util.spec_from_file_location(
            "codegraph", ROOT / "tools" / "codegraph" / "codegraph.py")
        cg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cg)
        src = ("#define CHECK(c) \\\n"
               "    do { if (!(c)) { ++g_fail; } } while (0)\n"
               "static int g_fail = 0;\n"
               "int main() { CHECK(1); return g_fail; }\n")
        names = [f["name"] for f in cg.parse_c_like("tests/x_test.cpp", src, "cpp")]
        self.assertIn("main", names)

    def test_registered_test_sources_check(self):
        spec = importlib.util.spec_from_file_location(
            "codegraph", ROOT / "tools" / "codegraph" / "codegraph.py")
        cg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cg)
        cmake = ("add_executable(a_test tests/core/a_test.cpp)\n"
                 "basalt_cpu_test(NAME b COMMAND ${Python3_EXECUTABLE} "
                 "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/b_test.py)\n")
        funcs = [{"file": "tests/core/a_test.cpp"}]
        self.assertEqual(
            cg.missing_registered_test_sources(funcs, cmake),
            ["tests/core/b_test.py"])
        funcs.append({"file": "tests/core/b_test.py"})
        self.assertEqual(cg.missing_registered_test_sources(funcs, cmake), [])


if __name__ == "__main__":
    unittest.main()
