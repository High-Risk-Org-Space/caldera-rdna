#!/usr/bin/env python3
"""Generate a full codegraph for this repository.

Parses every source file with the best available local parser:
  - Python: stdlib ``ast`` (exact).
  - C/C++/CUDA/HIP headers and implementations: a brace-tracking definition
    scanner over comment/string-blanked source. It finds function *definitions*
    (declarations without bodies are not counted), including ``__global__``
    kernels and inline header definitions. It is a heuristic parser, not a
    compiler: macro-generated functions and some template-heavy definitions
    can be missed or merged, and ANALYSIS.md states that coverage honestly.
  - JavaScript: declaration/arrow/method scanner over blanked source.
  - Shell / PowerShell / CMake: definition-pattern scanners.

Outputs (deterministic, sorted):
  docs/codegraph/functions.jsonl  one JSON object per function
  docs/codegraph/README.md        architecture map + regeneration
  docs/codegraph/ANALYSIS.md      subsystem analysis computed from the graph

Usage:
  python3 tools/codegraph/codegraph.py            # regenerate
  python3 tools/codegraph/codegraph.py --verify   # fail if graph is stale or a registered test source is uninventoried

The repository's own code is never executed; this script only reads text.
"""

from __future__ import annotations

import ast
import bisect
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "codegraph"

LANG_BY_EXT = {
    ".py": "python",
    ".cpp": "cpp", ".cc": "cpp", ".cxx": "cpp", ".c": "cpp",
    ".hpp": "cpp", ".hh": "cpp", ".h": "cpp", ".inc": "cpp",
    ".cu": "cuda", ".cuh": "cuda",
    ".js": "javascript", ".cjs": "javascript", ".mjs": "javascript",
    ".sh": "shell",
    ".ps1": "powershell",
    ".cmake": "cmake",
}
SKIP_DIRS = {".git", "__pycache__", "node_modules"}
# Generated output must not feed back into the graph.
SKIP_PATHS = {"docs/codegraph"}
VENDORED = {"serve/web/marked.js"}

CONTROL_WORDS = {
    "if", "for", "while", "switch", "catch", "return", "sizeof", "alignof",
    "alignas", "noexcept", "static_assert", "decltype", "typeof", "requires",
    "co_return", "co_yield", "co_await", "throw", "new", "delete", "case",
    "and", "or", "not", "else", "do", "goto", "typedef", "using",
    "__launch_bounds__", "__attribute__", "__align__", "defined",
}
# Callee names that are language/library noise, kept but marked external.
KNOWN_EXTERNAL_PREFIXES = (
    "std::", "cuda", "hip", "printf", "fprintf", "snprintf", "memcpy",
    "memset", "malloc", "free", "abort", "assert",
)

TAG_PATTERNS = [
    ("network", re.compile(r"\b(urllib|requests\.|socket|http\.client|fetch\(|XMLHttpRequest|WebSocket|curl_|getaddrinfo|send\(|recv\()")),
    ("subprocess", re.compile(r"\b(subprocess\.|Popen|os\.system|system\(|popen|exec[lvp]|fork\(\))")),
    ("filesystem", re.compile(r"\b(open\(|fopen|ofstream|ifstream|filesystem::|os\.path|Path\(|readFile|writeFile|mmap)")),
    ("gpu-kernel", re.compile(r"(__global__|<<<)")),
    ("parser", re.compile(r"\b(parse|decode|deserialize|from_json|load_pack|read_header)\w*\s*\(", re.I)),
    ("auth", re.compile(r"\b(api[_-]?key|authorization|authenticate|hmac|compare_digest)\b", re.I)),
]


def subsystem_of(rel: str) -> str:
    parts = rel.split("/")
    if parts[0] in ("src", "include"):
        # include/basalt/<sub>/... and src/<sub>/...
        idx = 2 if parts[0] == "include" and len(parts) > 2 else 1
        if len(parts) > idx:
            sub = parts[idx]
            if sub == "models" and len(parts) > idx + 1:
                return f"engine/models/{parts[idx + 1]}"
            return f"engine/{sub}"
        return "engine"
    if parts[0] == "serve":
        if len(parts) > 2:
            return f"serve/{parts[1]}"
        return "serve"
    if parts[0] == "tools":
        if len(parts) > 2:
            return f"tools/{parts[1]}"
        return "tools"
    if parts[0] == "tests":
        if len(parts) > 2:
            return f"tests/{parts[1]}"
        return "tests"
    return parts[0] if len(parts) > 1 else "root"


def is_test(rel: str) -> bool:
    return (
        rel.startswith("tests/")
        or "/tests/" in rel
        or Path(rel).name.startswith("test_")
        or "_test." in Path(rel).name
        or "_test_" in Path(rel).name
        or "parity" in Path(rel).name
    )


_BLANK_RE = re.compile(
    r"//[^\n]*"
    r"|/\*.*?\*/"
    r'|R"([^()\s]{0,16})\(.*?\)\1"'
    r'|"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'",
    re.S,
)


def blank_c_like(text: str) -> str:
    """Blank comments and string/char literals, preserving offsets/newlines."""
    def repl(m):
        return "".join(ch if ch == "\n" else " " for ch in m.group(0))
    blanked = _BLANK_RE.sub(repl, text)
    # Blank preprocessor directive lines, including backslash-continued ones
    # (a multiline macro body is not code: left in, its braces swallow the
    # next real definition, which is how single-main test files vanished
    # from the inventory). The continuation lines are matched first, because
    # a greedy [^\n]* would eat the trailing backslash itself.
    return re.sub(r"(?m)^[ \t]*#(?:[^\n]*\\\n)*[^\n]*",
                  lambda m: "".join(ch if ch == "\n" else " " for ch in m.group(0)),
                  blanked)


def match_delim(s: str, open_idx: int, opener: str, closer: str) -> int:
    depth = 0
    for m in re.finditer(re.escape(opener) + "|" + re.escape(closer), s[open_idx:]):
        if m.group(0) == opener:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return open_idx + m.start()
    return -1


_LINE_CACHE = {}


def line_of(s: str, idx: int) -> int:
    key = id(s)
    offsets = _LINE_CACHE.get(key)
    if offsets is None or offsets[0] is not s:
        starts = [0]
        pos = s.find("\n")
        while pos >= 0:
            starts.append(pos + 1)
            pos = s.find("\n", pos + 1)
        offsets = (s, starts)
        _LINE_CACHE.clear()
        _LINE_CACHE[key] = offsets
    return bisect.bisect_right(offsets[1], idx)


IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
CALL_RE = re.compile(r"(?<![A-Za-z0-9_])(" + IDENT + r"(?:::" + IDENT + r")*)\s*(?:<[^;{}()]*>)?\s*\(")


def extract_callees(body: str, self_name: str) -> list[str]:
    names = []
    for m in CALL_RE.finditer(body):
        name = m.group(1)
        short = name.split("::")[-1]
        if short in CONTROL_WORDS or short == self_name:
            continue
        names.append(name)
    # Kernel launches: name<<<grid, block>>>(...)
    for m in re.finditer(r"(?<![A-Za-z0-9_])(" + IDENT + r")\s*<<<", body):
        if m.group(1) != self_name:
            names.append(m.group(1))
    return sorted(set(names))


def namespace_ranges(blanked: str):
    """Return [(start, end, 'a::b')] for namespace blocks."""
    ranges = []
    for m in re.finditer(r"\bnamespace\s+(" + IDENT + r"(?:::" + IDENT + r")*)\s*\{", blanked):
        brace = blanked.index("{", m.start())
        end = match_delim(blanked, brace, "{", "}")
        if end > 0:
            ranges.append((brace, end, m.group(1)))
    return ranges


def parse_c_like(rel: str, text: str, lang: str) -> list[dict]:
    blanked = blank_c_like(text)
    ns_ranges = namespace_ranges(blanked)
    funcs = []
    i, n = 0, len(blanked)
    while i < n:
        paren = blanked.find("(", i)
        if paren < 0:
            break
        i = paren + 1
        # Name immediately before '(' (allowing ~dtor and operator forms).
        win_start = max(0, paren - 2000)
        before = blanked[win_start:paren].rstrip()
        # Manual backwards scan for the (possibly qualified) name before '('.
        end = len(before)
        start = end
        while start > 0 and (before[start - 1].isalnum() or before[start - 1] == "_"):
            start -= 1
        if start == end:
            continue
        name = before[start:end]
        while before[:start].rstrip().endswith("::"):
            head = before[:start].rstrip()[:-2].rstrip()
            hstart = len(head)
            while hstart > 0 and (head[hstart - 1].isalnum() or head[hstart - 1] == "_"):
                hstart -= 1
            if hstart == len(head):
                break
            name = head[hstart:] + "::" + name
            start = hstart
        if start > 0 and before[start - 1] == "~":
            name = "~" + name
            start -= 1
        short = name.split("::")[-1].lstrip("~")
        if short in CONTROL_WORDS or short == "__launch_bounds__":
            continue
        # Segment since previous statement/block boundary = return type etc.
        seg_rel = max(before.rfind(";", 0, start), before.rfind("{", 0, start),
                      before.rfind("}", 0, start)) + 1
        seg_start = win_start + seg_rel
        segment = before[seg_rel:start].strip()
        if not segment and "::" not in name:
            continue  # bare call / control construct, no return type
        if not segment and start > 0 and before[:start].rstrip()[-1:] in ("{", ","):
            continue  # initializer-list constructor call, not a definition
        if re.search(r"(^|\s)(return|if|else|while|for|switch|case|throw)\b", segment):
            continue
        if "=" in segment and "operator" not in name:
            continue  # assignment / variable init with a call
        seg_clean = re.sub(r"__(?:attribute|launch_bounds)__\s*\(\([^)]*\)\)", "", segment)
        seg_clean = re.sub(r"__launch_bounds__\s*\([^)]*\)", "", seg_clean)
        if "(" in seg_clean or "." in seg_clean or "->" in seg_clean:
            continue  # call context, not a definition
        if segment.endswith((".", "->", "(", ",", "?", ":", "&&", "||", "!")):
            continue
        close = match_delim(blanked, paren, "(", ")")
        if close < 0:
            continue
        # After ')': qualifiers, trailing return, ctor init, then '{' (def),
        # ';' (declaration) or '=' (default/delete/pure virtual).
        j = close + 1
        body_brace = -1
        while j < n:
            ch = blanked[j]
            if ch == "{":
                body_brace = j
                break
            if ch in ";=":
                break
            if ch == "(":
                k = match_delim(blanked, j, "(", ")")
                if k < 0:
                    break
                j = k + 1
                continue
            if ch == ":" and blanked[j:j + 2] != "::":
                # constructor initializer list: scan to '{' at depth 0
                depth = 0
                k = j + 1
                while k < n:
                    if blanked[k] in "([<":
                        depth += 1
                    elif blanked[k] in ")]>":
                        depth = max(0, depth - 1)
                    elif blanked[k] == "{" and depth == 0:
                        break
                    elif blanked[k] == ";" and depth == 0:
                        break
                    k += 1
                if k < n and blanked[k] == "{":
                    body_brace = k
                break
            if ch == "\n" and blanked[j:j + 200].strip().startswith("#"):
                break
            j += 1
            if j - close > 400:
                break
        if body_brace < 0:
            continue
        body_end = match_delim(blanked, body_brace, "{", "}")
        if body_end < 0:
            continue
        body = blanked[body_brace:body_end + 1]
        raw_body = text[body_brace:body_end + 1]
        sig = re.sub(r"\s+", " ", blanked[seg_start:close + 1]).strip()
        if len(sig) > 300:
            sig = sig[:297] + "..."
        ns = [name_ for (a, b, name_) in ns_ranges if a < paren < b]
        qualified = name
        if "::" not in name and ns:
            qualified = "::".join(ns) + "::" + name
        tags = []
        if "__global__" in segment or "__global__" in sig:
            tags.append("gpu-kernel")
        if short == "main":
            tags.append("entry-point")
        funcs.append({
            "name": short,
            "qualified": qualified,
            "file": rel,
            "line": line_of(blanked, seg_start + (len(before[seg_rel:start]) - len(segment))),
            "end_line": line_of(blanked, body_end),
            "language": lang,
            "signature": sig,
            "callee_names": extract_callees(body, short),
            "tags": tags,
            "_raw": raw_body,
        })
        i = body_brace + 1  # still find nested lambdas/classes inside
    return funcs


def parse_python(rel: str, text: str) -> list[dict]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    funcs = []

    def callee_names(node) -> list[str]:
        names = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                f = sub.func
                if isinstance(f, ast.Name):
                    names.add(f.id)
                elif isinstance(f, ast.Attribute):
                    parts = []
                    cur = f
                    while isinstance(cur, ast.Attribute):
                        parts.append(cur.attr)
                        cur = cur.value
                    if isinstance(cur, ast.Name):
                        parts.append(cur.id)
                    names.add(".".join(reversed(parts)))
        return sorted(names)

    def visit(node, prefix):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join(prefix + [child.name])
                args = ast.unparse(child.args) if hasattr(ast, "unparse") else ""
                tags = []
                if child.name == "main":
                    tags.append("entry-point")
                funcs.append({
                    "name": child.name,
                    "qualified": qual,
                    "file": rel,
                    "line": child.lineno,
                    "end_line": child.end_lineno or child.lineno,
                    "language": "python",
                    "signature": f"def {child.name}({args})"[:300],
                    "callee_names": callee_names(child),
                    "tags": tags,
                    "_raw": "\n".join(text.splitlines()[child.lineno - 1:(child.end_lineno or child.lineno)]),
                })
                visit(child, prefix + [child.name])
            elif isinstance(child, ast.ClassDef):
                visit(child, prefix + [child.name])
            else:
                visit(child, prefix)

    visit(tree, [])
    return funcs


JS_PATTERNS = [
    re.compile(r"\b(?:async\s+)?function\s*\*?\s*(" + IDENT + r")\s*\("),
    re.compile(r"\b(?:const|let|var)\s+(" + IDENT + r")\s*=\s*(?:async\s*)?(?:function\s*)?\("),
    re.compile(r"\b(?:const|let|var)\s+(" + IDENT + r")\s*=\s*(?:async\s*)?" + IDENT + r"\s*=>"),
    re.compile(r"^\s*(?:async\s+)?(" + IDENT + r")\s*\([^)]*\)\s*\{", re.M),
]


def parse_js(rel: str, text: str) -> list[dict]:
    blanked = blank_c_like(text)
    found = {}
    for pat in JS_PATTERNS:
        for m in pat.finditer(blanked):
            name = m.group(1)
            if name in CONTROL_WORDS:
                continue
            paren = blanked.find("(", m.start())
            body_brace = -1
            if paren >= 0 and paren < m.end() + 2:
                close = match_delim(blanked, paren, "(", ")")
                if close > 0:
                    j = close + 1
                    while j < len(blanked) and blanked[j] in " \t\r\n":
                        j += 1
                    if blanked[j:j + 2] == "=>":
                        j += 2
                        while j < len(blanked) and blanked[j] in " \t\r\n":
                            j += 1
                    if j < len(blanked) and blanked[j] == "{":
                        body_brace = j
            if body_brace < 0:
                # expression-bodied arrow: body is the rest of the statement
                semi = blanked.find(";", m.end())
                body_brace = m.end()
                body_end = semi if semi > 0 else m.end()
            else:
                body_end = match_delim(blanked, body_brace, "{", "}")
                if body_end < 0:
                    continue
            key = (name, line_of(blanked, m.start()))
            if key in found:
                continue
            body = blanked[body_brace:body_end + 1]
            sig = re.sub(r"\s+", " ", text[m.start():m.end()]).strip()[:300]
            found[key] = {
                "name": name,
                "qualified": name,
                "file": rel,
                "line": line_of(blanked, m.start()),
                "end_line": line_of(blanked, body_end),
                "language": "javascript",
                "signature": sig,
                "callee_names": extract_callees(body, name),
                "tags": [],
                "_raw": text[body_brace:body_end + 1],
            }
    return list(found.values())


def parse_shell(rel: str, text: str, lang: str) -> list[dict]:
    funcs = []
    if lang == "shell":
        pat = re.compile(r"^\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_-]*)\s*\(\s*\)\s*\{", re.M)
    elif lang == "powershell":
        pat = re.compile(r"^\s*function\s+([A-Za-z][A-Za-z0-9-]*)\s*(?:\([^)]*\))?\s*\{", re.M | re.I)
    else:  # cmake
        pat = re.compile(r"^\s*(?:function|macro)\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\b", re.M | re.I)
    for m in pat.finditer(text):
        name = m.group(1)
        if lang == "cmake":
            end_m = re.search(r"^\s*end(?:function|macro)\b", text[m.end():], re.M | re.I)
            end_idx = m.end() + (end_m.end() if end_m else 0)
        else:
            brace = text.find("{", m.start())
            end_idx = match_delim(blank_c_like(text), brace, "{", "}") if brace >= 0 else m.end()
            if end_idx < 0:
                end_idx = m.end()
        body = text[m.start():end_idx + 1]
        funcs.append({
            "name": name,
            "qualified": name,
            "file": rel,
            "line": line_of(text, m.start()),
            "end_line": line_of(text, max(end_idx, m.start())),
            "language": lang,
            "signature": re.sub(r"\s+", " ", text[m.start():m.end()]).strip()[:300],
            "callee_names": extract_callees(blank_c_like(body), name),
            "tags": [],
            "_raw": body,
        })
    return funcs


def collect_files():
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if any(part in SKIP_DIRS for part in rel.split("/")):
            continue
        if any(rel == p or rel.startswith(p + "/") for p in SKIP_PATHS):
            continue
        lang = LANG_BY_EXT.get(path.suffix)
        if path.name == "CMakeLists.txt":
            lang = "cmake"
        if lang:
            files.append((rel, lang, path))
    return files


def build_graph():
    files = collect_files()
    all_funcs = []
    file_counts = Counter()
    for rel, lang, path in files:
        file_counts[lang] += 1
        text = path.read_text(encoding="utf-8", errors="replace")
        if lang == "python":
            funcs = parse_python(rel, text)
        elif lang in ("cpp", "cuda"):
            funcs = parse_c_like(rel, text, lang)
        elif lang == "javascript":
            funcs = parse_js(rel, text)
        else:
            funcs = parse_shell(rel, text, lang)
        for f in funcs:
            f["subsystem"] = subsystem_of(rel)
            if is_test(rel):
                f["tags"].append("test")
            if rel in VENDORED:
                f["tags"].append("vendored")
            for tag, pat in TAG_PATTERNS:
                if pat.search(f["_raw"]) and tag not in f["tags"]:
                    f["tags"].append(tag)
            f["tags"] = sorted(set(f["tags"]))
        all_funcs.extend(funcs)

    all_funcs.sort(key=lambda f: (f["file"], f["line"], f["name"]))
    for idx, f in enumerate(all_funcs):
        f["id"] = idx

    by_name = defaultdict(list)
    by_qualified = defaultdict(list)
    for f in all_funcs:
        by_name[f["name"]].append(f)
        by_qualified[f["qualified"]].append(f)
        by_qualified[f["qualified"].replace("::", ".")].append(f)

    edges_resolved = edges_ambiguous = edges_external = 0
    caller_counts = Counter()
    for f in all_funcs:
        callees = []
        for name in f["callee_names"]:
            short = name.split("::")[-1].split(".")[-1]
            candidates = by_qualified.get(name) or by_qualified.get(name.replace(".", "::")) or by_name.get(short, [])
            # Prefer same file, then same subsystem, then same language.
            same_file = [c for c in candidates if c["file"] == f["file"]]
            same_sub = [c for c in candidates if c["subsystem"] == f["subsystem"]]
            same_lang = [c for c in candidates if c["language"] == f["language"]]
            chosen = same_file or same_sub or same_lang or candidates
            chosen = [c for c in chosen if c["id"] != f["id"]]
            if len(chosen) == 1:
                status = "resolved"
                edges_resolved += 1
            elif len(chosen) > 1:
                status = "ambiguous"
                edges_ambiguous += 1
            else:
                status = "external"
                edges_external += 1
            ids = sorted(c["id"] for c in chosen)[:10]
            if status == "resolved":
                for cid in ids:
                    caller_counts[cid] += 1
            callees.append({"name": name, "status": status, "resolved_ids": ids})
        f["callees"] = callees
        del f["callee_names"]
    for f in all_funcs:
        f["callers"] = caller_counts.get(f["id"], 0)
        f["lines"] = f["end_line"] - f["line"] + 1
        del f["_raw"]

    stats = {
        "files_by_language": dict(sorted(file_counts.items())),
        "functions_by_language": dict(sorted(Counter(f["language"] for f in all_funcs).items())),
        "total_files": sum(file_counts.values()),
        "total_functions": len(all_funcs),
        "edges_resolved": edges_resolved,
        "edges_ambiguous": edges_ambiguous,
        "edges_external": edges_external,
    }
    return all_funcs, stats


def render_jsonl(funcs) -> str:
    lines = []
    for f in funcs:
        record = {
            "id": f["id"], "name": f["name"], "qualified": f["qualified"],
            "file": f["file"], "line": f["line"], "end_line": f["end_line"],
            "lines": f["lines"], "language": f["language"],
            "signature": f["signature"], "subsystem": f["subsystem"],
            "tags": f["tags"], "callers": f["callers"], "callees": f["callees"],
        }
        lines.append(json.dumps(record, sort_keys=True, ensure_ascii=False))
    return "\n".join(lines) + "\n"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def subsystem_stats(funcs):
    subs = defaultdict(list)
    for f in funcs:
        subs[f["subsystem"]].append(f)
    return subs


def render_readme(funcs, stats) -> str:
    subs = subsystem_stats(funcs)
    rows = []
    for sub in sorted(subs, key=lambda s: -len(subs[s])):
        fs = subs[sub]
        rows.append([f"`{sub}`", len(fs), len({f['file'] for f in fs}),
                     sum(1 for f in fs if "gpu-kernel" in f["tags"])])
    entries = [f for f in funcs if "entry-point" in f["tags"]]
    entry_rows = [[f"`{f['qualified']}`", f"`{f['file']}:{f['line']}`"] for f in entries[:40]]
    lang_rows = [[lang, stats["files_by_language"].get(lang, 0),
                  stats["functions_by_language"].get(lang, 0)]
                 for lang in sorted(stats["files_by_language"])]
    return f"""# Codegraph

A generated map of every function in this repository: what exists, where it
lives, what it calls, and which subsystem it belongs to. Generated by
`tools/codegraph/codegraph.py`; do not edit by hand.

## Regenerate / verify

```sh
python3 tools/codegraph/codegraph.py            # regenerate docs/codegraph/
python3 tools/codegraph/codegraph.py --verify   # fail if the graph is stale
```

The generator only reads source text (Python via `ast`; C/C++/CUDA via a
brace-tracking definition scanner; JS/shell/PowerShell/CMake via pattern
scanners). It never builds or executes repository code. Output is sorted
and deterministic: rerunning on an unchanged tree produces byte-identical
files.

## Coverage

{md_table(["Language", "Files", "Functions"], lang_rows)}

Total: {stats['total_files']} source files, {stats['total_functions']} function
definitions. Call edges: {stats['edges_resolved']} resolved to one definition,
{stats['edges_ambiguous']} ambiguous (same name defined in several places; up to
10 candidate ids recorded), {stats['edges_external']} external/unresolved
(library, macro, or generated code). Declarations without bodies are not
counted as functions. Vendored `serve/web/marked.js` is included and tagged
`vendored`; tests are included and tagged `test`.

## Architecture map

The engine is C++/CUDA/HIP under `src/` with headers in `include/basalt/`;
the serving layer is Python under `serve/` and drives the engine binary as a
subprocess; `tools/` holds Python conversion/maintenance utilities; the web
UI is plain JS under `serve/web/`.

Data flow: model pack file -> engine loader (`engine/core`, `engine/model`)
-> per-model runtime (`engine/models/*`) over kernels (`engine/kernels`,
`engine/prefill`) -> generation loop (`engine/program`) -> Python serve
layer (`serve/`) exposing OpenAI/Anthropic-compatible HTTP APIs and the web
UI. External interfaces: HTTP server (loopback by default, see
`SECURITY-REVIEW.md`), subprocesses (engine binary, ffmpeg, nvidia-smi),
filesystem (model packs, config, conversation store), GPU (CUDA/HIP kernels,
expert cache tiering across VRAM/RAM).

Dependency direction (from resolved call edges, subsystem level) is computed
in `ANALYSIS.md`.

## Subsystems by function count

{md_table(["Subsystem", "Functions", "Files", "GPU kernels"], rows)}

## Entry points (`main`)

{md_table(["Function", "Location"], entry_rows) if entry_rows else "None found."}

## Files

- `functions.jsonl` — one JSON object per function: id, name, qualified
  name, file, line span, language, signature, subsystem, tags
  (entry-point, network, subprocess, filesystem, gpu-kernel, parser, auth,
  test, vendored), caller count, and callees with resolution status.
- `ANALYSIS.md` — subsystem analysis computed from this graph.
"""


def render_analysis(funcs, stats) -> str:
    subs = subsystem_stats(funcs)
    by_id = {f["id"]: f for f in funcs}

    # Subsystem dependency direction from resolved+ambiguous edges.
    dep = Counter()
    for f in funcs:
        for c in f["callees"]:
            if c["status"] != "resolved":
                continue
            for cid in c["resolved_ids"]:
                target = by_id[cid]["subsystem"]
                if target != f["subsystem"]:
                    dep[(f["subsystem"], target)] += 1
    dep_rows = [[f"`{a}`", f"`{b}`", n] for (a, b), n in dep.most_common(25)]

    largest = sorted(funcs, key=lambda f: -f["lines"])[:20]
    largest_rows = [[f"`{f['qualified']}`", f"`{f['file']}:{f['line']}`", f["lines"]]
                    for f in largest]
    connected = sorted(funcs, key=lambda f: -(f["callers"] + len(f["callees"])))[:20]
    connected_rows = [[f"`{f['qualified']}`", f"`{f['file']}:{f['line']}`",
                       f["callers"], len(f["callees"])] for f in connected]
    most_called = sorted(funcs, key=lambda f: -f["callers"])[:15]
    called_rows = [[f"`{f['qualified']}`", f"`{f['file']}:{f['line']}`", f["callers"]]
                   for f in most_called]

    dead = [f for f in funcs if f["callers"] == 0
            and not ({"entry-point", "test", "vendored", "gpu-kernel"} & set(f["tags"]))
            and f["language"] in ("cpp", "cuda", "python")]
    dead_by_sub = Counter(f["subsystem"] for f in dead)
    dead_rows = [[f"`{s}`", n] for s, n in dead_by_sub.most_common(15)]

    tag_counts = Counter(t for f in funcs for t in f["tags"])
    risky_rows = []
    for tag in ("subprocess", "network", "auth", "parser", "filesystem"):
        tagged = [f for f in funcs if tag in f["tags"] and "test" not in f["tags"]]
        examples = "; ".join(f"`{f['file']}:{f['line']}`" for f in tagged[:5])
        risky_rows.append([tag, len(tagged), examples or "-"])

    name_counts = Counter(f["name"] for f in funcs)
    dup_rows = [[f"`{n}`", c] for n, c in name_counts.most_common(15) if c > 1]

    sub_rows = []
    for sub in sorted(subs, key=lambda s: -len(subs[s])):
        fs = subs[sub]
        internal = sum(1 for f in fs for c in f["callees"] if c["status"] == "resolved"
                       for cid in c["resolved_ids"] if by_id[cid]["subsystem"] == sub)
        external = sum(1 for f in fs for c in f["callees"] if c["status"] == "external")
        sub_rows.append([f"`{sub}`", len(fs), len({f['file'] for f in fs}),
                         internal, external,
                         sum(1 for f in fs if "test" in f["tags"])])

    kernels = [f for f in funcs if "gpu-kernel" in f["tags"]]
    tests = [f for f in funcs if "test" in f["tags"]]

    return f"""# Function analysis

Computed from `functions.jsonl` by `tools/codegraph/codegraph.py`. Every
count below is derived from the graph, not hand-typed. Coverage:
{stats['total_functions']} function definitions in {stats['total_files']} source
files; {stats['edges_resolved']} call edges resolved to a single definition,
{stats['edges_ambiguous']} ambiguous, {stats['edges_external']} external or
unresolved. {len(kernels)} functions are GPU kernels (`__global__` or launch
sites); {len(tests)} are test functions.

Parser honesty: Python functions come from `ast` and are exact. C/C++/CUDA
functions come from a brace-tracking definition scanner — accurate for
ordinary definitions, but macro-generated functions, some template
instantiations, and functions produced by preprocessor conditionals can be
missed, and declarations without bodies are excluded by design. JS method
detection is heuristic. Treat caller counts as a lower bound: virtual
dispatch, function pointers, kernel launches through wrappers, and
cross-language calls (Python -> engine subprocess, JS -> HTTP API) do not
appear as edges. Caller counts count resolved edges only. Both branches of
preprocessor conditionals are scanned, so conditional duplicate definitions
can appear twice.

## Subsystems

{md_table(["Subsystem", "Functions", "Files", "Internal edges", "External calls", "Test fns"], sub_rows)}

Reading guide: `engine/core` is model loading, expert cache/tiering, and
memory management; `engine/models/*` is one runtime per model family;
`engine/kernels` + `engine/prefill` are the compute kernels;
`engine/program` is CLI/generation/grammar/tokenizer; `serve/` is the
Python HTTP layer (router, handler, engine subprocess management, web UI
assets); `tools/` is conversion and maintenance utilities; `tests/` mirrors
the engine layout.

## Dependency direction (top cross-subsystem edges)

{md_table(["From", "To", "Edges"], dep_rows)}

## Largest functions

{md_table(["Function", "Location", "Lines"], largest_rows)}

## Most connected (callers + callees)

{md_table(["Function", "Location", "Callers", "Callees"], connected_rows)}

## Most called

{md_table(["Function", "Location", "Callers"], called_rows)}

## Risky-function surface (cross-reference SECURITY-REVIEW.md)

Tag counts across all functions: {", ".join(f"{t}={tag_counts[t]}" for t in sorted(tag_counts))}.
Non-test functions per risk tag, with examples:

{md_table(["Tag", "Functions", "Examples"], risky_rows)}

The shell-execution and auth findings in `SECURITY-REVIEW.md` live in the
`subprocess`/`auth` sets above (`serve/service.py` `before_load` hook;
`serve/config.py`/`serve/server.py` API-key handling). Pack parsing risk
concentrates in the `parser`-tagged engine functions; only load trusted
packs.

## Dead / unreferenced candidates

{len(dead)} non-test, non-entry, non-kernel functions have zero resolved
callers. This is a candidate list, not proof of dead code: virtual
overrides, exported/header-inline APIs, macro or template instantiation,
function-pointer tables, and cross-language entry points all show up here.
By subsystem (top 15):

{md_table(["Subsystem", "Zero-caller functions"], dead_rows)}

## Duplicated names (possible duplicated logic / per-model copies)

{md_table(["Name", "Definitions"], dup_rows)}

Per-model-family runtimes under `engine/models/*` intentionally repeat
similarly-named functions; ambiguous call edges are the measurable cost of
that duplication in this graph.

## Error-handling shape

External/unresolved edges ({stats['edges_external']}) are dominated by
standard-library, CUDA/HIP runtime, and macro calls — the engine checks
runtime return codes inline rather than throwing across kernel boundaries,
while the Python serve layer raises/returns HTTP errors at the handler
boundary. Functions tagged `filesystem`/`parser` are where malformed-input
handling concentrates; see `SECURITY-REVIEW.md` limits.
"""


def missing_registered_test_sources(funcs, cmake_text: str) -> list[str]:
    """CMake-registered tests/** sources with no inventoried function.

    A registered test file the extractor cannot see makes every coverage
    denominator built on the inventory overstate completeness, so --verify
    fails on it instead of letting the drift back in silently.
    """
    registered = sorted(set(re.findall(
        r"tests/[A-Za-z0-9_./-]+\.(?:cpp|cxx|cuh|hpp|cjs|cc|cu|py|js|hh|c|h)(?![A-Za-z0-9])",
        cmake_text)))
    seen = {f["file"] for f in funcs}
    return [rel for rel in registered if rel not in seen]


def main() -> int:
    verify = "--verify" in sys.argv[1:]
    funcs, stats = build_graph()
    outputs = {
        "functions.jsonl": render_jsonl(funcs),
        "README.md": render_readme(funcs, stats),
        "ANALYSIS.md": render_analysis(funcs, stats),
    }
    if verify:
        stale = []
        for name, content in outputs.items():
            path = OUT_DIR / name
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
        if stale:
            print(f"codegraph stale: {', '.join(stale)} — rerun tools/codegraph/codegraph.py")
            return 1
        cmake = ROOT / "CMakeLists.txt"
        missing = missing_registered_test_sources(
            funcs, cmake.read_text(encoding="utf-8") if cmake.exists() else "")
        if missing:
            print("codegraph inventory misses registered test sources "
                  f"(no inventoried function): {', '.join(missing)}")
            return 1
        print(f"codegraph up to date: {stats['total_functions']} functions, "
              f"{stats['total_files']} files, all registered test sources inventoried")
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (OUT_DIR / name).write_text(content, encoding="utf-8")
        digest = hashlib.sha256(content.encode()).hexdigest()[:12]
        print(f"wrote docs/codegraph/{name} ({len(content)} bytes, sha256:{digest})")
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
