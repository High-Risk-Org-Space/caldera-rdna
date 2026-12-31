#!/usr/bin/env python3
"""Checked-GPU-call lint and inventory (docs/review/FINDINGS.md theme 2).

Counts GPU runtime call sites and kernel launches, classifying each as:
  bare            statement-start cuda*/hip*/cublas*/hipblas* call whose result is discarded
  launch          <<<>>> launch with no BASALT_GPU_CHECK_LAUNCH / GetLastError check nearby
  checked         result used (assigned, compared, returned, wrapped in a check macro, ...)
  other           result passed onward in a context this line-based scan cannot prove checked
  shim            definition inside include/basalt/gpu/runtime.hpp (the CUDA->HIP mapping itself)

Enforcement: scripts/gpu_call_baseline.json records the exact remaining bare+launch
count per file (the explicit allowlist of not-yet-converted sites). The lint fails
when any file's count grows above its baseline entry or a new file appears with
unchecked sites, so new unchecked code cannot land while the sweep proceeds by
subsystem. `--update-baseline` rewrites the allowlist after a conversion batch;
review that diff like any other: counts must only go down.

Usage:
  check_gpu_calls.py [--root DIR] [--baseline FILE] [--update-baseline] [--inventory]
Exit 0 = within baseline, 1 = new unchecked sites, 2 = usage/io error.
"""
import argparse
import collections
import json
import os
import re
import sys

ROOTS = ["src", "include", "tests", "tools", "examples"]
EXTS = (".cpp", ".cu", ".hpp", ".h", ".cuh", ".cc", ".inc")
API = re.compile(r"\b(cuda[A-Z]\w*|hip[A-Z]\w*|cublas\w*|hipblas\w*)\s*\(")
# Names that return text/void or are the check itself: never a discarded error code.
EXEMPT_NAMES = {
    "cudaGetErrorString", "cudaGetErrorName", "hipGetErrorString", "hipGetErrorName",
    "cudaPeekAtLastError", "hipPeekAtLastError", "cudaGetLastError", "hipGetLastError",
}
SHIM = "include/basalt/gpu/runtime.hpp"


def subsystem(path):
    parts = path.split("/")
    if parts[0] == "include" and len(parts) > 2:
        return "include/" + parts[2]
    if parts[0] == "src" and len(parts) > 1:
        return "src/" + parts[1]
    return parts[0]


def _semi_after_call(text, paren):
    """True when the call opening at `paren` is a whole statement: `name(...);`."""
    depth = 0
    i = paren
    while i < len(text):
        c = text[i]
        if c in "\"'":
            quote = c
            i += 1
            while i < len(text) and text[i] != quote:
                if text[i] == "\\":
                    i += 1
                i += 1
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                j = i + 1
                while j < len(text) and text[j] in " \t\r\n":
                    j += 1
                return j < len(text) and text[j] == ";"
        i += 1
    return False


def _continuation(lines, i):
    """True when line i continues an expression from the previous line
    (assignment, ternary, operator, return...): the call result is used,
    even though the call starts the line and ends with a semicolon."""
    j = i - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    if j < 0:
        return False
    prev = lines[j].rstrip()
    if prev.endswith(("==", "!=", "<=", ">=", "->", "++", "--")):
        return False
    return bool(re.search(r"(=|\?|&&|\|\||\+|-|\*|/|%|<|>|!|&|\||\^|~|,|\(|\[|\breturn|\bthrow)\s*$", prev))


def classify_file(path, text):
    """Return Counter of categories for one file's text."""
    counts = collections.Counter()
    lines = text.splitlines()
    offsets = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line) + 1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(("//", "*", "/*")):
            continue
        for m in API.finditer(line):
            name = m.group(1)
            if name in EXEMPT_NAMES:
                continue
            if path == SHIM:
                counts["shim"] += 1
            elif re.match(r"\s*(?:\(void\)\s*)?" + re.escape(name) + r"\s*\(", line) and \
                    _semi_after_call(text, offsets[i] + m.end() - 1) and \
                    not _continuation(lines, i):
                counts["bare"] += 1
            elif re.match(r"\s*(?:\(void\)\s*)?" + re.escape(name) + r"\s*\(", line):
                counts["checked"] += 1  # continuation of a condition/assignment: result is used
            elif re.search(r"(if|while|return|=|!=|==|&&|\|\||\?|CHECK|check|throw|CK\(|ck\()",
                           line[:m.start()]):
                counts["checked"] += 1
            else:
                counts["other"] += 1
        if "<<<" in line:
            # Checked when a launch check follows the launch statement itself
            # (within the next few lines after its terminating semicolon).
            tail = text[offsets[i]:offsets[i] + 4000]
            semi = tail.find(";")
            after = tail[semi:semi + 2500] if semi >= 0 else ""
            # Local launch-check helpers (void check(const char*) / check_launch(...)
            # in the model kernels) throw on cudaGetLastError themselves; a launch
            # followed by one is checked, not bare. check(bool, ...) does not match:
            # the string must be the first argument.
            if ("BASALT_GPU_CHECK_LAUNCH" in after or "GetLastError" in after
                    or re.search(r'\bcheck_launch\s*\(', after)
                    or re.search(r'\bcheck\s*\(\s*"', after)):
                counts["launch_checked"] += 1
            else:
                counts["launch"] += 1
    return counts


def scan(root):
    per_file = {}
    for base in ROOTS:
        for dirpath, _dirnames, filenames in os.walk(os.path.join(root, base)):
            for name in filenames:
                if not name.endswith(EXTS):
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                with open(full, errors="ignore") as fh:
                    counts = classify_file(rel, fh.read())
                if counts:
                    per_file[rel] = counts
    return per_file


def unchecked(counts):
    return counts.get("bare", 0) + counts.get("launch", 0)


def print_inventory(per_file):
    cats = ["bare", "launch", "checked", "launch_checked", "other", "shim"]
    by_sub = collections.defaultdict(collections.Counter)
    for path, counts in per_file.items():
        by_sub[subsystem(path)].update(counts)
    print("subsystem " + " ".join(cats) + " total")
    grand = collections.Counter()
    for sub in sorted(by_sub):
        row = by_sub[sub]
        grand.update(row)
        print(sub, *[row[c] for c in cats], sum(row[c] for c in cats))
    print("TOTAL", *[grand[c] for c in cats], sum(grand[c] for c in cats))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--baseline", default=None,
                    help="default: <root>/scripts/gpu_call_baseline.json")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--inventory", action="store_true", help="print the subsystem table")
    args = ap.parse_args(argv)
    baseline_path = args.baseline or os.path.join(args.root, "scripts", "gpu_call_baseline.json")
    per_file = scan(args.root)
    if args.inventory:
        print_inventory(per_file)
    current = {p: unchecked(c) for p, c in sorted(per_file.items()) if unchecked(c) > 0}
    if args.update_baseline:
        with open(baseline_path, "w") as fh:
            json.dump(current, fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(f"baseline written: {len(current)} files, {sum(current.values())} unchecked sites")
        return 0
    try:
        with open(baseline_path) as fh:
            baseline = json.load(fh)
    except (OSError, ValueError) as e:
        print(f"cannot read baseline {baseline_path}: {e}", file=sys.stderr)
        return 2
    failures = []
    for path, n in current.items():
        allowed = baseline.get(path, 0)
        if n > allowed:
            failures.append(f"{path}: {n} unchecked GPU sites, baseline allows {allowed} "
                            f"(+{n - allowed} new) - wrap in BASALT_GPU_CHECK / "
                            f"BASALT_GPU_CHECK_LAUNCH, or BASALT_GPU_IGNORE with a reason")
    if failures:
        print("unchecked GPU call lint FAILED:")
        for f in failures:
            print(" ", f)
        return 1
    total = sum(current.values())
    print(f"unchecked GPU call lint ok: {total} known sites in {len(current)} files "
          f"(baseline {sum(baseline.values())} in {len(baseline)} files), no new sites")
    return 0


if __name__ == "__main__":
    sys.exit(main())
