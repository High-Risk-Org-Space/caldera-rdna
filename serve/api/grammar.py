"""The `grammar` key of an engine request: what the engine builds its constraint from.

Sent only for a request with tools or a JSON response format, and only when the server option is on or the request
sets strict: true on the schema or on a tool function. A JSON format with tools offered (tool_choice auto) holds the
answer to tool calls or the JSON value; a forced call keeps the tools grammar alone. A request whose thinking is off also
says "think": false (Service.run) for a model that thinks in blocks of its reply or whose dialect bans thinking in the
grammar: it answers at once and never opens a thinking block. Without any grammar a reply of blocks sends
{"kind": "text", "calls": <tools offered>, "think": false}."""
from __future__ import annotations

import copy
import json

from serve.frontend import tool_choice_of

REQUEST_KEY = "_grammar"        # in the request dict handed to the engine
GPROMPT_KEY = "_gprompt"        # token count of the original prompt when generated/forced tokens follow it

# Safety caps for a request's own GBNF text (not measured product limits): the native parser recurses once per
# nested group and expands {m,n} by copying the repeated item, so one request must not be able to force
# unbounded stack or allocation. The native parser enforces its own backstop caps for grammars from any source.
MAX_GBNF_BYTES = 64 * 1024          # the GBNF text itself
MAX_GBNF_DEPTH = 256                # nested groups
MAX_GBNF_RULES = 4096               # rule definitions
MAX_GBNF_EXPANDED = 1_048_576       # estimated rule elements after {m,n} expansion


def check_gbnf(text: str) -> None:
    """Raise ValueError when a request's GBNF text exceeds a safety cap above. Only the caps are checked here;
    syntax is the engine parser's to judge, so a malformed grammar under the caps passes through to its error.
    The expanded size is an estimate: a literal counts its characters, a class its members, a group the sum of
    its contents, and {m,n} multiplies the item before it (an unbounded or over-2000 maximum expands like the
    native parser: the minimum copies plus one recursive rule)."""
    if len(text.encode("utf-8", "surrogatepass")) > MAX_GBNF_BYTES:
        raise ValueError(f"grammar: GBNF text is larger than {MAX_GBNF_BYTES} bytes")
    frames = [[0, 0]]               # per group: [estimated elements so far, size of the last item]
    rules = 0
    i, n = 0, len(text)

    def add(size: int) -> None:
        frame = frames[-1]
        frame[0] = min(frame[0] + size, MAX_GBNF_EXPANDED + 1)
        frame[1] = size
        if frame[0] > MAX_GBNF_EXPANDED:
            raise ValueError(f"grammar: GBNF expands past {MAX_GBNF_EXPANDED} rule elements")

    def escape_len(at: int) -> int:
        """Characters a backslash escape at `at` spans (it counts as one element)."""
        kind = text[at + 1] if at + 1 < n else ""
        return {"x": 4, "u": 6, "U": 10}.get(kind, 2)

    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            while i < n and text[i] not in "\r\n":
                i += 1
        elif c == '"':
            i += 1
            size = 0
            while i < n and text[i] != '"':
                i += escape_len(i) if text[i] == "\\" else 1
                size += 1
            i += 1
            add(size)
        elif c == "[":
            i += 1
            if i < n and text[i] == "^":
                i += 1
            size = 0
            while i < n and text[i] != "]":
                i += escape_len(i) if text[i] == "\\" else 1
                size += 1
            i += 1
            add(size)
        elif c == "(":
            if len(frames) > MAX_GBNF_DEPTH:
                raise ValueError(f"grammar: GBNF groups nest deeper than {MAX_GBNF_DEPTH}")
            frames.append([0, 0])
            i += 1
        elif c == ")":
            if len(frames) > 1:
                add(max(frames.pop()[0], 1))
            i += 1
        elif c == "|":
            frames[-1][1] = 0
            i += 1
        elif c == ".":
            add(1)
            i += 1
        elif c in "*+?":
            i += 1                  # one recursive rule in the native parser: no element expansion
        elif c == "{":
            end = text.find("}", i)
            if end < 0:
                break
            lo, _, hi = text[i + 1:end].partition(",")
            try:
                minimum = int(lo)
                maximum = int(hi) if hi.strip() else None
            except ValueError:
                minimum, maximum = 0, None
            if "," not in text[i + 1:end]:
                maximum = minimum
            multiplier = maximum if maximum is not None and maximum <= 2000 else min(minimum, 2001) + 1
            frame = frames[-1]
            if frame[1] and multiplier > 1:
                add(frame[1] * (multiplier - 1))
                frame[1] *= multiplier
            i = end + 1
        elif c == "<" or (c == "!" and text[i + 1:i + 2] == "<"):
            end = text.find(">", i)
            i = n if end < 0 else end + 1
            add(1)
        elif c.isalnum() or c in "_-":
            start = i
            while i < n and (text[i].isalnum() or text[i] in "_-"):
                i += 1
            rest = text[i:].lstrip(" \t")
            if rest.startswith("::="):
                rules += 1
                if rules > MAX_GBNF_RULES:
                    raise ValueError(f"grammar: GBNF has more than {MAX_GBNF_RULES} rules")
                i = n - len(rest) + 3
                frames[-1][1] = 0
            else:
                add(1)
        else:
            i += 1                  # anything else is the engine parser's syntax error to report


def _strict(value) -> bool:
    """True when a tool list (any API shape, namespaces included) or a schema spec has strict: true."""
    if isinstance(value, dict):
        return value.get("strict") is True or _strict(value.get("function")) or _strict(value.get("tools"))
    if isinstance(value, list):
        return any(_strict(v) for v in value)
    return False


def _as_function(tool: dict) -> dict:
    """A tool in the OpenAI function-object shape."""
    return tool if tool.get("type") == "function" and isinstance(tool.get("function"), dict) \
        else {"type": "function", "function": tool}


def grammar_spec(enabled: bool, tools, tool_choice, raw_tools, response_format) -> dict | None:
    """The `grammar` value for a request, or None. `tools`: the tools offered (None when there are none or
    tool_choice is none); `raw_tools`: the request's tools as received, for strict; `response_format`: the chat
    path's shape ({"type": "json_schema", "json_schema": {...}} or {"type": "json_object"}), None for text.
    A JSON format with tools under tool_choice auto: the answer is tool calls or the JSON value."""
    answer = None
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_schema":
        spec = response_format.get("json_schema") or {}
        if enabled or spec.get("strict") is True:
            answer = {"kind": "json_schema", "schema": spec["schema"]}
    elif kind == "json_object" and enabled:
        answer = {"kind": "json_object"}
    if not tools:
        return answer
    calls = [copy.deepcopy(_as_function(t)) for t in tools]
    for call in calls:
        fn = call["function"]
        if not fn.get("strict"):
            params = fn.setdefault("parameters", {})
            if isinstance(params, dict) and "additionalProperties" not in params:
                params["additionalProperties"] = True
    kind_tc, forced_name = tool_choice_of(tool_choice)
    if answer and kind_tc == "auto":
        return dict(answer, tools=calls)
    if enabled or _strict(raw_tools):
        tc = "auto" if tool_choice is None else tool_choice
        if kind_tc == "named" and isinstance(tool_choice, dict) and tool_choice.get("namespace"):
            tc = {"type": "function", "function": {"name": forced_name}}
        return {"kind": "tools", "tools": calls, "tool_choice": tc}
    return None


def unenforced(enabled: bool, response_format) -> bool:
    """True when response_format asks for JSON output but the request would get no grammar key."""
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    return kind in ("json_schema", "json_object") and grammar_spec(enabled, None, None, None, response_format) is None


def engine_key(spec: dict | None) -> str:
    """The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces)."""
    if not spec:
        return ""
    text = json.dumps(spec, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return " grammar=" + text.replace(" ", "\\u0020")


def gprompt_key(gprompt) -> str:
    """The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt."""
    return f" gprompt={int(gprompt)}" if gprompt is not None and int(gprompt) > 0 else ""

