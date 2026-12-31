#!/usr/bin/env python3
"""Unit tests for scripts/check_gpu_calls.py, including the injected-site falsifier:
a newly added bare GPU call must fail the lint, a checked one must pass."""
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_gpu_calls as lint


class Classify(unittest.TestCase):
    def test_bare_statement(self):
        counts = lint.classify_file("src/core/x.cpp", "void f() {\n    cudaMemcpy(a, b, n, k);\n}\n")
        self.assertEqual(counts["bare"], 1)

    def test_checked_forms(self):
        text = ("void f() {\n"
                "    BASALT_GPU_CHECK(cudaMemcpy(a, b, n, k));\n"
                "    if (cudaMalloc(&p, n) != cudaSuccess) return;\n"
                "    cudaError_t e = cudaFree(p);\n"
                "}\n")
        counts = lint.classify_file("src/core/x.cpp", text)
        self.assertEqual(counts.get("bare", 0), 0)

    def test_continuation_of_condition_is_checked(self):
        text = ("void f() {\n"
                "    if (cudaEventCreate(&a) != cudaSuccess ||\n"
                "        cudaEventCreate(&b) != cudaSuccess) return;\n"
                "}\n")
        counts = lint.classify_file("src/core/x.cpp", text)
        self.assertEqual(counts.get("bare", 0), 0)

    def test_assignment_continuation_is_checked(self):
        # Call at line start continuing an assignment: result is used.
        text = ("void f() {\n"
                "    const cudaError_t e =\n"
                "        cudaFuncSetAttribute(k, attr, n);\n"
                "    if (e != cudaSuccess) return;\n"
                "}\n")
        counts = lint.classify_file("src/models/x/k.cu", text)
        self.assertEqual(counts.get("bare", 0), 0)

    def test_launch_checked_and_unchecked(self):
        checked = lint.classify_file("src/kernels/x.cu",
                                     "void f() {\n    k<<<1, 1>>>(x);\n    BASALT_GPU_CHECK_LAUNCH();\n}\n")
        self.assertEqual(checked.get("launch", 0), 0)
        self.assertEqual(checked["launch_checked"], 1)
        bare = lint.classify_file("src/kernels/x.cu", "void f() {\n    k<<<1, 1>>>(x);\n}\n")
        self.assertEqual(bare["launch"], 1)

    def test_launch_followed_by_local_check_helper(self):
        # Model kernels define void check(const char*) / check_launch(...) that
        # throw on cudaGetLastError; a launch followed by one is already checked.
        for helper in ('check("k");', 'check_launch("k");', 'check_launch();'):
            counts = lint.classify_file(
                "src/models/x/k.cu",
                "void f() {\n    k<<<1, 1>>>(x);\n    " + helper + "\n}\n")
            self.assertEqual(counts.get("launch", 0), 0, helper)
            self.assertEqual(counts["launch_checked"], 1, helper)
        # check(bool, ...) is a test assertion, not a launch check.
        counts = lint.classify_file(
            "src/models/x/k.cu",
            'void f() {\n    k<<<1, 1>>>(x);\n    check(ok, "k");\n}\n')
        self.assertEqual(counts["launch"], 1)


class InjectedSite(unittest.TestCase):
    def _tree(self, body):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "src", "core"))
        with open(os.path.join(root, "src", "core", "x.cpp"), "w") as fh:
            fh.write(body)
        baseline = os.path.join(root, "baseline.json")
        with open(baseline, "w") as fh:
            json.dump({}, fh)
        return root, baseline

    def test_injected_bare_call_fails(self):
        root, baseline = self._tree("void f() {\n    cudaMemcpy(a, b, n, k);\n}\n")
        self.assertEqual(lint.main(["--root", root, "--baseline", baseline]), 1)

    def test_inc_body_file_is_scanned(self):
        # .inc kernel-body files are included into .cu translation units; their
        # unchecked sites count too (they were invisible to the lint before).
        root, baseline = self._tree("void f() {}\n")
        with open(os.path.join(root, "src", "core", "body.inc"), "w") as fh:
            fh.write("void g() {\n    cudaMemcpy(a, b, n, k);\n}\n")
        self.assertEqual(lint.main(["--root", root, "--baseline", baseline]), 1)

    def test_checked_call_passes(self):
        root, baseline = self._tree("void f() {\n    BASALT_GPU_CHECK(cudaMemcpy(a, b, n, k));\n}\n")
        self.assertEqual(lint.main(["--root", root, "--baseline", baseline]), 0)


if __name__ == "__main__":
    unittest.main()
