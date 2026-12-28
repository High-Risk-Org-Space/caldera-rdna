# Batch 1b findings: serve/engine + serve/models

Static review only. Quotes are exact source lines. `UNVERIFIED` items name the exact test needed; nothing was executed. Prior `SECURITY-REVIEW.md` findings are cross-referenced (F45/F46), not repeated.

Counts: High 0, Medium 14, Low 30, Info 2 (total 46). No High findings.


## F01 [Medium] [security] Video options interpolated unsanitised into the ENCV protocol line

Location: `serve/engine/vision.py:514-518`

```python
    def _encode_video(self, data: bytes, opts: dict, pins: list[str]) -> tuple[bytes, VideoRows]:
        """One video through ENCV, cached by its bytes and the sampling asked for."""
        words = " ".join(f"{k}={opts[k]!r}" if isinstance(opts[k], float) else f"{k}={opts[k]}" for k in sorted(opts))
        key = hashlib.sha256(data + b"\0" + words.encode()).hexdigest()[:32]
        with self.lock:
```

Impact: opts keys/values are joined as k=v with no validation; a value containing a space or newline injects extra encoder options or a whole second protocol line (ENC/QUIT) into the sidecar/engine pipe. Same pattern for paths with spaces in ENC/ENCV (vision.py _enc/_encv, process.py encode_images/encode_video): a temp dir containing a space breaks the command.

Suggested fix: Validate opts against an allowlist of keys with typed, range-checked values; reject whitespace/control characters in every interpolated field and path, or length-prefix paths.

Verification: UNVERIFIED reachability: trace where video opts originate; test opts={'fps':'1\nQUIT'} and a workdir path with a space against a fake encoder and observe the line sent.


## F02 [Medium] [security] _send and direct stdin writes have no newline-injection guard and inconsistent locking

Location: `serve/engine/process.py:1151-1159`

```python
    def _send(self, text: str, *, target=None):
        try:
            proc, lock = (self.proc, self.wlock) if target is None else target
            with lock:
                proc.stdin.write(text + "\n")
                proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone
            raise self._died() from None

```

Impact: _send writes text+'\n' verbatim; embeddings paths, sampling keys (grammar/bias/logprobs sub-encoders), held-prompt handles and PFREE handles are interpolated into command lines. A newline in any of them is a second engine command. _generate_once/_hold_prompt also write proc.stdin directly (process.py:2009,2175) without wlock, so a concurrent TRACE/STOP via _send can interleave inside a GEN/GENT line.

Suggested fix: Centralise all writes through _send under wlock; assert no '\n'/'\r' in single-line commands (GENT/PROMPT bodies excepted, length-prefixed); validate embeddings is a path under the vision workdir with no whitespace.

Verification: UNVERIFIED: test embeddings='x\nQUIT' and concurrent trace() during _generate_once with a fake engine recording stdin bytes.


## F03 [Medium] [concurrency] Vision lock held across the whole encode (up to 300 s)

Location: `serve/engine/vision.py:573-579`

```python
    def _encode_one(self, data: bytes, pins: list[str]) -> tuple[bytes, int]:
        rkey = hashlib.sha256(data).hexdigest()[:32]
        raw_keys = getattr(self, "raw_keys", {})
        with self.lock:
            nkey = raw_keys.get(rkey)
            if nkey is not None:
                blob = self._read_verified(nkey)
```

Impact: _encode_one and _encode_video hold self.lock while writing the image and waiting for ENC/ENCV; EngineVision._encode_pinned holds it across engine.encode_images. Cache reads, read()'s raw-key check, attach() and pin/unpin all block for the encode duration, so one slow image stalls every other request's vision work and any attach during restart.

Suggested fix: Pin under the lock, encode outside it (per-key in-flight future to dedupe), re-acquire to publish; keep eviction pin-aware as now.

Verification: Static: lock scope spans _enc/_encv calls whose timeout is VISION_ENCODE_S=300.


## F04 [Medium] [correctness] Vision.read counts a repeated source once toward the request byte cap

Location: `serve/engine/vision.py:352-385`

```python
    def read(self, sources: list, allowed: ImageSources | None = None) -> list[bytes]:
        """The request's images, read under its policy and normalized, each source once. Called outside the request
        turn, so a slow source holds up only its own request."""
        seen: dict[str, bytes] = {}
        out, total = [], 0
        lock = getattr(self, "lock", None)
        raw_keys = getattr(self, "raw_keys", None)
        cache = getattr(self, "cache", None)
        for source in sources:
            if not isinstance(source, str) or source not in seen:
                raw = load_image(source, allowed)
                hit = False
                rkey = None
                if lock is not None and raw_keys is not None and cache is not None:
                    rkey = hashlib.sha256(raw).hexdigest()[:32]
                    with lock:
                        nkey = raw_keys.get(rkey)
                        hit = nkey is not None and nkey in cache
                if hit:
                    data = raw
                else:
                    data = self.normalize(raw)
                    if data is not raw and rkey is not None and lock is not None and raw_keys is not None:
                        nkey = hashlib.sha256(data).hexdigest()[:32]
                        with lock:
                            raw_keys[rkey] = nkey
                            if len(raw_keys) > 256:
                                raw_keys.pop(next(iter(raw_keys)))
                total += len(data)
                if total > IMAGE_REQUEST_BYTES:
                    raise ValueError(f"the request's images are larger than {IMAGE_REQUEST_BYTES >> 20} MiB")
                seen[source] = data
            out.append(seen[source])
        return out
```

Impact: seen{} dedupes by source string and total only grows on first sight, but out appends the bytes per occurrence; repeating one 32 MiB source 100 times returns 3.2 GiB of references past IMAGE_REQUEST_BYTES, and encode then processes each copy. sources length itself is unbounded here.

Suggested fix: Count len(data) per occurrence (or cap len(sources) and dedupe the returned list contract); check total before normalize expands the data.

Verification: Static: total+=len(data) is inside the not-seen branch; out.append is outside it.


## F05 [Medium] [error-handling] Malformed READY/INFO during start leaks a running engine and the narrator

Location: `serve/engine/process.py:480-486`

```python
                self.video = line[6:].strip()
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                break
        loading.set()
```

Impact: int(f[1]) on a bare 'READY' line, info_facts() on a huge-digit value, int(flag_value(--max-context)) and int(info batch_slots) raise ValueError/IndexError outside the EngineStartError path: the child keeps running (only lifeline contains it), loading is never set so narrate_start keeps polling the log, and self.log stays open. restart() only retries EngineStartError.

Suggested fix: Wrap the whole start sequence so any exception kills/reaps the child, sets loading, joins the narrator and closes the log, then raises EngineStartError.

Verification: Static: the try/except around popen covers OSError only; READY parsing is after it.


## F06 [Medium] [memory-safety] Engine-reported batch_slots is trusted for unbounded allocation; pump queues and lines are unbounded

Location: `serve/engine/process.py:538-546`

```python
        # the engine reports the slots it actually runs (INFO batch_slots=N), possibly fewer than asked
        asked = int(flag_value(args, "--max-running") or 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[server] warning: {asked} running requests asked, the engine runs {self.batch or 'one'}", flush=True)
        self.slot_order = list(range(self.batch))
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # tokens each slot holds (the engine's count, kept up to date as requests end), when it was last used, and a
```

Impact: self.batch=int(info batch_slots) sizes slot_q/slot_busy/etc with no clamp: a bogus INFO batch_slots=100000000 allocates hundreds of MB of queues; negative values silently mean no batch. Separately _ready_pump/_pump put every stdout line into unbounded queues and readline has no length cap, so a flooding/hung engine grows server memory without limit (vision _readline same).

Suggested fix: Clamp batch_slots to a sane range (e.g. 0..1024) and treat out-of-range as a start error; bound queues (drop/coalesce console lines) and cap line length in the pumps.

Verification: Static: no validation between INFO parsing and list construction.


## F07 [Medium] [concurrency] _vram_command/_encode consume and discard unrelated reply lines

Location: `serve/engine/process.py:930-963`

```python
    def _vram_command(self, command: str, timeout: float) -> dict:
        """Send a VRAM, SLEEP or WAKE command and read its VRAM line."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        what = command.split()[0]
        try:
            self._send(command)
        except EngineDied:
            self._retire(f"the {what} command failed")
            raise
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or f"the engine refused the {what} command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.monotonic() > deadline:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command")

```

Impact: Both read self.lines until their own reply and silently drop anything else (only ERR/VRAM/ENC OK handled). Correctness rests entirely on callers holding the service FIFO/ctl; any concurrent solo request, late DONE or stray reply is eaten and that request then times out and retires the engine. _encode has the identical loop (process.py:1027).

Suggested fix: Route replies by kind in _pump (dedicated queues like trace_q/prompt_q) or assert/document and enforce the FIFO precondition in code.

Verification: UNVERIFIED: audit callers of vram()/sleep()/wake()/encode_images for FIFO/ctl coverage, incl. error paths.


## F08 [Medium] [error-handling] sleep() leaves the engine cache down if ram_check raises; wake() state on EngineDied

Location: `serve/engine/process.py:883-901`

```python
    def sleep(self, ram_check=None, timeout: float = 120.0) -> dict:
        """SLEEP: the engine gives its expert cache's VRAM back (its experts stay in RAM), then the driver moves the
        rest of its GPU state to host memory and releases the VRAM. `ram_check()`, asked once the cache is down, says
        why the rest would not fit in RAM (None: it fits). Caller holds the service FIFO and the control lines.
        ValueError: not asleep (the engine is as it was)."""
        with self.sleep_lock:
            out = self._vram_command("SLEEP", timeout)
            why = ram_check() if ram_check is not None else None
            held = None
            if why is None:
                held = vram.process_by_gpu(self.proc.pid)   # what the driver is about to move out of VRAM, per card
                why = suspend.suspend(self.proc.pid)
            if why is not None:
                self._vram_command("WAKE", timeout)
                raise why if isinstance(why, ValueError) else ValueError(why)    # a RamShort keeps its numbers
            self.parked = held
            self.asleep = True
            return out

```

Impact: After SLEEP succeeds, an exception from ram_check() or vram.process_by_gpu propagates without the compensating WAKE, leaving expert cache evicted while asleep=False. In wake(), an EngineDied from _vram_command(WAKE) is not caught (only ValueError), so the kill/EngineDied path is skipped and asleep was already cleared.

Suggested fix: Wrap the post-SLEEP section so any failure attempts WAKE; in wake() treat EngineDied like ValueError (retire + raise).

Verification: Static control-flow read.


## F09 [Medium] [concurrency] _bounded spawns an unbounded daemon thread per read; timeouts leak threads and buffers

Location: `serve/engine/image_source.py:545-572`

```python
def _bounded(read, allowed: ImageSources, source: str, kind: Kind = IMAGE) -> bytes:
    """`read(watch)` with a deadline, whatever blocks it. A slow host's connection is ended at the deadline, so its
    thread ends too. A name lookup or a dead network mount cannot be ended: that thread stays until the system gives
    up, as a daemon, and the request goes on."""
    done: queue.Queue = queue.Queue(1)
    watch = _Watch()

    def run():
        try:
            done.put((read(watch), None))
        except BaseException as e:  # noqa: BLE001 - raised again on the request's thread
            done.put((None, e))
        finally:
            watch.close()

    threading.Thread(target=run, daemon=True, name="image-read").start()
    try:
        data, error = done.get(timeout=IMAGE_READ_S)
    except queue.Empty:
        watch.close()
        message = f"the {kind.noun} source did not answer within {IMAGE_READ_S:.0f} s"
        raise ImageRefused(message if not allowed.local else f"{message}: {shown(source)}",
                           f"{message}: peer={shown(allowed.peer)}") from None
    if error is not None:
        raise error
    return data


```

Impact: Every URL/file read gets a fresh thread with no pool or semaphore. A remote client naming an allowed host whose DNS/connect hangs, or a dead NFS mount, leaves the daemon thread (and up to 1 GiB of video buffer) alive past the 60 s deadline; repeated requests accumulate threads/fds without bound in this layer.

Suggested fix: Bound concurrent bounded-reads with a semaphore/pool and reject or queue past it; document the caller-side limit if one exists.

Verification: UNVERIFIED: check whether callers cap concurrent load_image calls per client/server.


## F10 [Medium] [security] Tool names and parameter keys interpolated into call markup without escaping (all dialects)

Location: `serve/models/ernie55.py:177-192`

```python
                    for call in calls:
                        fn = call.get("function") or call
                        body.extend(['<invoke name="', str(fn["name"]), '">'])
                        arguments = fn.get("arguments")
                        if arguments is None:
                            arguments = {}
                        elif isinstance(arguments, str):
                            arguments = json.loads(arguments) if arguments.strip() else {}
                        if not isinstance(arguments, dict):
                            raise TypeError("tool call arguments must be a JSON object or JSON object string")
                        keys = sorted(arguments) if sort_keys else list(arguments)
                        for k in keys:
                            val = arguments[k]
                            val_text = val if isinstance(val, str) else _json(val, sort_keys)
                            body.extend(['<parameter name="', str(k), '">', val_text, PARAM_END])
                        body.append(INVOKE_END + "\n")
```

Impact: Ernie55 render writes fn name and parameter keys inside name="..." verbatim; same pattern in deepseek41_encoding.encode_arguments_to_dsml (key=), qwen4_encoding._tool_call_segments (<function=name>, <parameter=key>), nemotron_h render, and every forced_opening(name) (glm5next, hy4flash, museglimmer, inkling2, ernie55, deepseek41). A name/key containing '"', '>' or the closing tag breaks out of the call structure in the prompt; parameter string values containing the parameter close tag do the same. literal_tags marking covers control tokens in message text, not these structural delimiters (ernie <invoke>/<parameter> are not in OWN_TOKENS).

Suggested fix: Validate tool/parameter names against a strict pattern at render and forced_opening, and add structural delimiters to each dialect's literal_tags; reject or escape quotes/angle brackets.

Verification: UNVERIFIED: check upstream tool-name validation; test a tool named 'x\"><invoke name=\"y' and a string argument containing '</parameter>' through each renderer.


## F11 [Medium] [memory-safety] Gemma4 _value recurses on nested arrays/objects with no depth cap; float overflow emits Infinity

Location: `serve/models/gemma4.py:52-67`

```python
def _value(s: str, i: int):
    """(value, end) of the value written at `s[i:]`, or None while the text may still grow into one. A bare value ends
    before the `,`, `}` or `]` that follows it. Text that cannot be a value is a ValueError."""
    if i >= len(s):
        return None
    if s.startswith(QUOTE, i):
        j = s.find(QUOTE, i + len(QUOTE))
        return None if j < 0 else (s[i + len(QUOTE):j], j + len(QUOTE))
    if s[i] == "[":
        pos, items = i + 1, []
        while True:
            if pos >= len(s):
                return None
            if s[pos] == "]":
                return items, pos + 1
            r = _value(s, pos)
```

Impact: A model reply with deeply nested [[[[...]]]] in a call argument recurses in _value until RecursionError, which feed() does not catch (only ValueError), crashing the request handler instead of closing the call. A bare 1e999 parses to inf and json.dumps in _put emits 'Infinity', invalid JSON for the client.

Suggested fix: Cap nesting depth (e.g. 64) raising ValueError; reject non-finite numbers.

Verification: Static: _value calls itself for '[' and '{' with no depth parameter.


## F12 [Medium] [correctness] parse_xslot accepts malformed accept tuples that crash _slot; counts/slots unvalidated

Location: `serve/engine/console.py:37-47`

```python
def parse_xslot(line: str) -> tuple[int, dict] | None:
    """An XSLOT line as (slot, counts); None when it is not one."""
    f = line.split()
    if len(f) < 9 or f[0] != "XSLOT":
        return None
    try:
        counts = dict(zip(COUNTS, (int(x) for x in f[2:8])))
        accept = [] if f[8] == "-" else [tuple(int(v) for v in p.split("/")) for p in f[8].split(",")]
        return int(f[1]), {**counts, "accept": accept}
    except ValueError:
        return None
```

Impact: accept entries are tuple(int(v) for v in p.split('/')) with no arity check: 'XSLOT 0 1 2 3 4 5 6 7' (single) or '1/2/3' passes parsing, then _slot unpacks (a,o) and raises ValueError inside feed(), i.e. in the engine pump thread. Negative slot/counts and unbounded slot ids/accept length also pass, growing slots/runs/deltas dicts per distinct id.

Suggested fix: Require exactly two non-negative ints per accept entry, slot in a sane range, counts non-negative; return None otherwise.

Verification: Static: parse and _slot unpack shapes differ.


## F13 [Medium] [memory-safety] parse_l3 expands ranges without bound

Location: `serve/engine/console.py:335-346`

```python
def parse_l3(words) -> list[list[int]]:
    """INFO cpu_l3=0-7,16-23;8-15,24-31 as the logical processors of each L3 cache."""
    groups = []
    for part in str(words or "").split(";"):
        g = []
        for r in part.split(","):
            lo, _, hi = r.partition("-")
            if lo.isdigit() and (not hi or hi.isdigit()):
                g.extend(range(int(lo), int(hi or lo) + 1))
        if g:
            groups.append(g)
    return groups
```

Impact: INFO cpu_l3=0-999999999 builds a list of a billion ints (range extend) from one engine line; negative/huge values in parse_cards/parse_peer_slots similarly pass (negative expert MiB, nan h2d_gbps, norm_bus '' key collisions).

Suggested fix: Cap range width and total entries (e.g. 8192), require lo<=hi and plausible CPU ids; validate card numbers non-negative/finite.

Verification: Static: g.extend(range(int(lo), int(hi or lo)+1)) with no cap.


## F14 [Medium] [performance] Start-failure log reads are unbounded; narrator re-reads a newline-less log every 50 ms

Location: `serve/engine/progress.py:19-34`

```python
def start_failure_hint(log: str | None, offset: int) -> str:
    """Advice when the start failed because the MTP draft head did not fit the free VRAM; "" for other failures."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [e.text for x in text.splitlines()
            if (e := engine_line(x.strip())) is not None and e.tag == "basalt mtp"
            and ("draft head over" in e.text or "hint:" in e.text)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)
```

Impact: start_failure_hint and start_errors read the whole log from offset into memory (start_last_line bounds to 64 KiB, these do not). narrate_start reads from pos to EOF each 50 ms and only advances pos past the last newline, so a long line without '\n' (or a fast-growing log) is re-read and re-scanned quadratically; if the log is truncated/rotated, pos stays past EOF and narration silently stops.

Suggested fix: Bound reads to a tail window; cap chunk size and advance/handle truncation (size < pos resets pos).

Verification: Static read of the three functions.


## F15 [Low] [security] Public-address tables miss some special-use ranges

Location: `serve/engine/image_source.py:49-55`

```python
_V4_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24",
    "192.0.2.0/24", "192.31.196.0/24", "192.52.193.0/24", "192.88.99.0/24", "192.168.0.0/16", "192.175.48.0/24",
    "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "224.0.0.0/4", "240.0.0.0/4"))
_V6_UNICAST = ipaddress.ip_network("2000::/3")          # everything else is special: mapped, link- and site-local, NAT64...
_V6_NOT_PUBLIC = tuple(ipaddress.ip_network(n) for n in (
    "2001::/23", "2001:db8::/32", "2002::/16", "2620:4f:8000::/48", "3fff::/20"))   # IETF, docs, 6to4, AS112, docs
```

Impact: IPv4 192.12.109.0/24 (AS112-v4) is absent from _V4_NOT_PUBLIC and IPv6 5f00::/16 (SRv6 SIDs) is inside 2000::/3 but absent from _V6_NOT_PUBLIC, so an allowed hostname resolving only to those is treated as public. Impact is small (anycast/SID space, and the host must already be operator-allowlisted), but the table claims completeness.

Suggested fix: Add 192.12.109.0/24 and 5f00::/16; add a test enumerating the IANA special registries against the tables.

Verification: Static comparison with IANA special-purpose registries; confirm current allocations before adding.


## F16 [Low] [correctness] data: URL cap check allows 1-2 bytes over the cap; ';base64' substring check is loose

Location: `serve/engine/image_source.py:172-186`

```python
def _read_data(source: str, kind: Kind = IMAGE) -> bytes:
    head, comma, payload = source.partition(",")
    if not comma:
        raise ValueError("a data: URL needs a comma before its payload")
    if ";base64" not in head.lower():
        raise ValueError("a data: URL must be base64")
    payload = payload.translate(_WS)                    # line-wrapped base64 is common
    if not payload:
        raise ValueError("a data: URL's payload is empty")
    if len(payload) > (kind.max_bytes + 2) // 3 * 4:   # checked before anything is decoded
        raise ValueError(f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB")
    try:
        return base64.b64decode(payload, validate=True)
    except ValueError:
        raise ValueError("a data: URL's payload is not valid base64") from None
```

Impact: len(payload) > (max+2)//3*4 admits a payload decoding to max+1 bytes (image) / max+2 (video) with no post-decode check. ';base64' anywhere in the header passes, e.g. data:text/plain;base64junk,... .

Suggested fix: Check len(decoded) <= max_bytes after decode (keep the pre-check); require the header to end with ';base64' (allowing parameters before it).

Verification: Arithmetic: 32 MiB cap, payload of 44739244 chars without padding decodes to 33554433 bytes.


## F17 [Low] [security] Local URL fetch follows redirects via default urllib handlers incl. ftp and env proxies

Location: `serve/engine/image_source.py:398-415`

```python
def _read_local_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind = IMAGE) -> bytes:
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    handlers = _WatchedHTTP(), _WatchedHTTPS()
    for handler in handlers:
        handler.watch = watch
    try:
        with urllib.request.build_opener(*handlers).open(req, timeout=IMAGE_READ_S) as r:
            return _read_response(r, kind.max_bytes)
    except OverflowError:
        raise _local_failed(allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", source) from None
    except urllib.error.HTTPError as e:
        e.close()
        raise _local_failed(allowed, f"the {kind.noun} URL answered HTTP {e.code}", source) from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        raise _local_failed(allowed, f"the {kind.noun} URL could not be read", source, shown(reason)) from None


```

Impact: build_opener(*handlers) adds the default FTP/File/Data/redirect/proxy handlers around the watched HTTP(S) ones, so a local client's http URL can redirect to ftp:// and is fetched through any proxy in the environment (with URL credentials forwarded to that proxy). Local clients are trusted, but the remote path's no-redirect/no-proxy discipline does not apply here.

Suggested fix: Build an opener with only HTTP/HTTPS + redirect-to-http(s) handlers and ProxyHandler({}) unless proxy use is intended.

Verification: UNVERIFIED: confirm build_opener handler set on the target Python and test an http->ftp redirect against a local fixture.


## F18 [Low] [correctness] Negative batch slot index wraps to the last slot's queue

Location: `serve/engine/process.py:654-665`

```python
                if line.startswith(("BT ", "BP ", "BDONE ")) and slot_q:   # a batch slot's own lines (BT <slot> <id> [<id> ..])
                    try:
                        slot_q[int(line.split()[1])].put(line)
                        if line.startswith("BDONE "):       # a request that waits for KV room asks again
                            with self.slot_cv:
                                if self.proc is proc and self.slot_q is slot_q:
                                    self.slot_ends += 1
                                    self.slot_cv.notify_all()
                        continue
                    except (IndexError, ValueError):
                        pass
                lines.put(line)
```

Impact: BT/BP/BDONE routing does slot_q[int(line.split()[1])]; slot -1 indexes the final queue instead of being rejected (only IndexError/ValueError are caught), delivering one slot's tokens/DONE to another request. _release_slot_when_done likewise checks slot >= len but not slot < 0.

Suggested fix: Validate 0 <= slot < len(slot_q) before indexing.

Verification: Static: Python negative indexing.


## F19 [Low] [error-handling] split_err raises on huge integer fields; duplicate keys silently overwrite

Location: `serve/engine/errors.py:8-21`

```python
def split_err(text: str) -> tuple[str | None, dict[str, int], str]:
    """(code, fields, message) of an ERR text (the line without `ERR `): the code and integer fields of a coded error,
    else (None, {}, text)."""
    head, sep, message = text.partition(": ")
    words = head.split()
    if sep and len(words) > 1 and words[0] in ERR_CODES:
        fields = {}
        for w in words[1:]:
            k, _, v = w.partition("=")
            if not v.lstrip("-").isdigit():
                return None, {}, text
            fields[k] = int(v)
        return words[0], fields, message
    return None, {}, text
```

Impact: v.lstrip('-').isdigit() passes a 5000-digit field, then int(v) raises ValueError (int max digits) inside request_err, escaping as an unhandled error instead of an EngineError. Repeated key= fields keep the last.

Suggested fix: Bound field length/value, catch ValueError from int(), reject duplicates.

Verification: Static; Python 3.11+ int conversion limit.


## F20 [Low] [concurrency] reap() grace is per child and sequential; terminate reaches only the leader

Location: `serve/engine/lifeline.py:148-170`

```python
def reap(grace: float = 5.0) -> int:
    """End every process started through ``popen`` that still runs: terminate, then kill after ``grace`` seconds each.
    The server's stop path calls it last, so no engine outlives a server that reports itself stopped, whichever
    engine object held it. Returns how many were still running."""
    with _children_lock:
        running = [c for c in _children if c.poll() is None]
    for c in running:
        try:
            c.terminate()
        except OSError:
            pass
    for c in running:
        try:
            c.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                c.kill()
                c.wait(timeout=grace)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass
    return len(running)
```

Impact: Each child gets grace for wait plus grace after kill, serially, so N stuck engines take up to 2*grace*N despite the docstring's per-child wording being easy to misread as a total. terminate()/kill() signal the leader only, not its process group, so grandchildren the engine spawned survive reap (PDEATHSIG covers only the direct child).

Suggested fix: Compute one deadline for all children; signal the process group on POSIX (killpg) where the child was made a group leader.

Verification: Static read.


## F21 [Low] [concurrency] Windows job assignment happens after the child starts

Location: `serve/engine/lifeline.py:137-145`

```python
def popen(args, **kw) -> subprocess.Popen:
    """``subprocess.Popen(args, **kw)`` for a process that must not outlive the server."""
    if WINDOWS:
        kw["creationflags"] = kw.get("creationflags", 0) | NEW_PROCESS_GROUP
        child = subprocess.Popen(args, **kw)
        _contain(child)
        return _remember(child)
    kw["preexec_fn"] = _child_setup(os.getpid(), kw.get("preexec_fn"))
    return _remember(_the_anchor().call(lambda: subprocess.Popen(args, **kw)))
```

Impact: On Windows the child is created, then _contain assigns it to the kill-on-close job; a child that spawns grandchildren or exits in between escapes containment, and _contain returning False is ignored by popen. On non-Linux POSIX there is no PDEATHSIG equivalent, only the process group.

Suggested fix: Create suspended (CREATE_SUSPENDED), assign to job, then resume; log/raise when containment fails if the guarantee is required.

Verification: UNVERIFIED on Windows: test a child that immediately spawns a grandchild and kill the server.


## F22 [Low] [error-handling] resume() unlock failure leaves the process restored but locked; suspend() ignores unlock result

Location: `serve/engine/suspend.py:64-75`

```python
def resume(pid: int) -> str | None:
    """Put `pid`'s GPU state back and unlock it; None on success, else why not."""
    cu = _driver()
    if cu is None:
        return "the driver cannot resume a process here"
    rc = cu.cuCheckpointProcessRestore(int(pid), None)
    if rc != 0:
        return f"the driver could not restore the engine's GPU state (CUresult {rc})"
    rc = cu.cuCheckpointProcessUnlock(int(pid), None)
    if rc != 0:
        return f"the driver could not unlock the engine (CUresult {rc})"
    return None
```

Impact: If cuCheckpointProcessUnlock fails after a successful restore, resume reports failure and callers (wake/close) treat the engine as dead/kill it although its GPU state is back. In suspend(), a failed checkpoint unlocks but the unlock result is discarded, so the process may stay locked while reported as merely unsuspended. pid is trusted with no identity check (pid-reuse race if the engine died and the pid was recycled).

Suggested fix: Surface unlock failure distinctly and retry; check unlock result in suspend; verify pid identity (start time) before checkpoint calls.

Verification: UNVERIFIED: needs CUDA checkpoint-capable driver to fault-inject unlock failure.


## F23 [Low] [correctness] _remember double-counts cache_bytes on overwrite; video_rows parsed after publishing

Location: `serve/engine/vision.py:633-642`

```python
    def _remember(self, key: str, out: Path, n: int) -> tuple[bytes, int]:
        """Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that
        published them sends the very bytes it verified rather than trusting a later read of a Low-writable file."""
        blob = out.read_bytes()
        self.cache[key] = (out, n, len(blob), hashlib.sha256(blob).hexdigest())
        self.cache_bytes += len(blob)
        if getattr(self, "media_cache", False):
            self._verified_blobs[key] = blob
        self._evict()
        return blob, n
```

Impact: cache[key] is replaced and cache_bytes += len(blob) without subtracting any previous entry for the key, so re-remembering a key inflates accounting and evicts early (or, with _forget subtracting once, drifts). In _encode_video, os.replace(part,out) publishes the .sve before video_rows(line) parses the reply; a malformed OK line raises ValueError/IndexError leaving an uncached published file and no cache entry.

Suggested fix: Subtract the old entry's size in _remember; parse rows before os.replace, or unlink out on parse failure.

Verification: Static read; overwrite path needs blob present but videos entry missing.


## F24 [Low] [concurrency] Vision _readline spawns a thread per line; timeout kill failure leaves competing readers

Location: `serve/engine/vision.py:307-327`

```python
    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s. On a timeout the encoder is killed, so the next
        request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None
```

Impact: Each call starts a reader thread on proc.stdout. On timeout it kills the proc, but if kill fails or the pipe stays open (grandchild holds stdout), the thread remains blocked in readline and the next _readline's thread races it for lines, desyncing replies. proc.stdout being None kills the reader with AttributeError (not caught) and the caller waits the full timeout.

Suggested fix: Use one persistent reader thread + queue per proc (as process.py does); catch AttributeError in the reader.

Verification: Static read.


## F25 [Low] [correctness] normalize passes JPEG/PNG/BMP/GIF through by magic bytes only

Location: `serve/engine/vision.py:399-448`

```python
    @staticmethod
    def normalize(data: bytes) -> bytes:
        """Formats the decoder reads pass through; others are converted to PNG. A JPEG with an EXIF Orientation
        other than 1 is turned upright first (needs Pillow). An image past IMAGE_MAX_PIXELS is refused before its
        pixels are loaded; the decoder enforces the same budget for the formats it reads itself."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        with _decodes:
            return Vision._converted(data)

    @staticmethod
    def _converted(data: bytes) -> bytes:
        """The image through Pillow, as a PNG."""
        try:
            import io
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            Image.init()                                 # plugin sets differ between builds
            im = Image.open(io.BytesIO(data), formats=[f for f in PILLOW_FORMATS if f in Image.OPEN])
            width, height = im.size
            if width * height > IMAGE_MAX_PIXELS:
                raise ValueError(f"the image is {width}x{height} pixels; the limit is "
                                 f"{IMAGE_MAX_PIXELS >> 20} megapixels")
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied
        except ValueError:
            raise                                        # the pixel budget's own message
        except Image.DecompressionBombError:
            raise ValueError(f"the image is larger than {IMAGE_MAX_PIXELS >> 20} megapixels") from None
        except UnidentifiedImageError:
            raise ValueError("the image could not be read: not a format this server decodes") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparency becomes white
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG", compress_level=1)
        return out.getvalue()

```

Impact: Pixel-count enforcement for pass-through formats is delegated to the native decoder (comment says it enforces the same budget); a crafted BMP/GIF header is not checked in Python at all. _converted does not close the Pillow image, animated formats silently become first-frame PNG, and the PNG output size is only capped later by the request total.

Suggested fix: Verify the native decoder's pixel cap for each pass-through format in tests; close images via context manager.

Verification: UNVERIFIED: test a BMP/GIF declaring >64 MPixels against the sidecar/in-engine decoder.


## F26 [Low] [correctness] MockEngine: empty script list crashes; shared state unsynchronised in batch mode

Location: `serve/engine/mock.py:22-35`

```python
    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 batch: int = 0, route=None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # batch >= 2: that many requests generate at once, the rest wait their turn (first come, first served)
        self.batch = batch if batch >= 2 else 0
        self.cv, self.admission, self.busy = threading.Condition(), AdmissionQueue(), 0
        self.route = route                              # prompt ids -> index of the script to answer with
        self.peak = 0                                   # most requests generating at once
        self.requests: list[tuple[list[int], dict]] = []    # (prompt, sampling) of each request, in arrival order
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []
```

Impact: script=[] makes self.scripts[0] raise IndexError. _run mutates requests/turns/script/last_prompt without the condition lock, so concurrent batch requests race turn assignment. route() index and negative max_new (script[:max_new]) are unchecked.

Suggested fix: Reject empty script; guard _run bookkeeping with cv; clamp max_new >= 0.

Verification: Static read; mock is test support, hence Low.


## F27 [Low] [security] Operator engine_words can override --model/--vision; cache dir created before validation

Location: `serve/engine/modelfile.py:99-116`

```python
def model_config(spec: ModelSpec, engine_bin: str) -> dict:
    """The engine settings a model implies; its `engine_words` follow its arguments as given (the engine's parser lets
    a later flag win), its `vision` adds the sidecar or, "dynamic", the in-engine encoder (ValueError if it cannot be
    set up)."""
    path, vision = spec.path, spec.vision
    mf = ModelFile(path)
    meta = json.loads(mf.read("meta"))
    path = os.path.abspath(path)
    cdir = cache_dir(mf)
    words = with_conversation_dir(list(spec.engine_words), cdir)
    args = ["--model", path]   # settings come from the engine defaults and the server
    args += words
    cdir.mkdir(parents=True, exist_ok=True)
    cfg = {"engine_bin": os.path.abspath(engine_bin), "args": args, "model_name": spec.alias or meta.get("name") or "basalt",
           "sampling": sampling_defaults(meta),
           "arch": (meta.get("gguf_kv") or {}).get("general.architecture"),
           "chat_protocol": chat_protocol(meta.get("gguf_kv") or {}), "log": str(cdir / "engine.log"),
           "tokenizer": tokenizer_files(mf)}
```

Impact: args = [--model, path] + engine_words and the engine parser lets a later flag win, so engine_words containing --model silently points the engine at a different file than the tokenizer/vision config was built from; '--vision' in args checks are similarly spoofable. cdir.mkdir happens before vision validation, so a refused config still creates directories. cache_dir KeyErrors if meta section is absent.

Suggested fix: Reject --model/--vision/--vision-external in engine_words or append managed flags last; validate before mkdir.

Verification: Operator-supplied words, hence Low; still a footgun for config generators.


## F28 [Low] [concurrency] LoadBars global _active and unlocked accessors

Location: `serve/engine/progress.py:425-433`

```python
def server_line(text: str) -> None:
    """Print a `[server]` line; while load bars are on screen it goes above them, so they are redrawn in place."""
    bars = _active
    if bars is not None:
        bars.say(text)
    else:
        print(text, flush=True)


```

Impact: narrate_start sets the module-global _active, so two concurrent engine starts overwrite each other and server_line prints into the wrong bars; the loser never clears it if it finishes first (identity check only on its own finish). set_kv/set_kv_room/set_total/lines/done/split/label read or mutate state without the lock that say/update hold. Engine warning text is printed to the tty unsanitised (terminal escape sequences from log lines).

Suggested fix: Key active bars per engine or guard with a lock/refcount; take the lock in accessors; strip ESC/control chars from relayed lines.

Verification: Static read.


## F29 [Low] [correctness] Console parsers accept negative/NaN/inf and duplicate keys

Location: `serve/engine/console.py:68-106`

```python
def parse_xgap(line: str) -> dict | None:
    """An XGAP line as its fields, the times still the engine's steady ms; None when it is not one, a field does
    not parse or a known counts name is repeated or missing.  An unknown key or an unknown counts name is ignored:
    a newer engine's addition.  A last= site is kept whole even when it holds a ':'."""
    f = line.split()
    if not f or f[0] != "XGAP":
        return None
    w = {}
    for word in f[1:]:
        key, sep, value = word.partition("=")
        if not sep:
            return None
        w[key] = value
    try:
        if int(w["v"]) != 1:                      # not this format: a later version is parsed differently
            return None
        cp = {}
        for p in w["counts"].split(","):
            name, sep, value = p.partition(":")
            if not sep:
                return None
            if name not in GAP_COUNTS:            # an unknown cause: a newer engine's addition, ignored
                continue
            if name in cp:                        # a known cause repeated: reject the line
                return None
            cp[name] = int(value)
        if len(cp) != len(GAP_COUNTS):            # a known cause missing: reject the line
            return None
        last = [] if w["last"] == "-" else [
            {"slot": int(p[0]), "t_ms": int(p[1]), "gap_ms": float(p[2]), "cause": p[3], "site": p[4]}
            for p in (e.split(":", 4) for e in w["last"].split(";"))]
        slots = {} if w["slots"] == "-" else {p[0]: float(p[1]) for p in (e.split(":") for e in w["slots"].split(","))}
        return {"v": int(w["v"]), "enabled": w["enabled"] == "1", "bar_ms": float(w["bar_ms"]),
                "now_ms": int(w["now_ms"]), "start_ms": int(w["start_ms"]),
                "counts": cp, "gap_max_ms": float(w["gap_max_ms"]),
                "decode_busy_s": float(w["decode_busy_s"]), "decode_tokens": int(w["decode_tokens"]),
                "last": last, "slots": slots}
    except (IndexError, KeyError, ValueError):
        return None
```

Impact: parse_xgap: duplicate top-level keys overwrite, float fields accept nan/inf, counts can be negative; feed() returns True even when the line failed to parse. parse_cards accepts negative MiB and nan; hardware_view can produce negative ram experts when ram_experts_mib is negative, and cpu_ccd indexing wraps for negative core ids.

Suggested fix: Validate finiteness/sign in parsers; make feed return whether the line was taken.

Verification: Static read.


## F30 [Low] [performance] model_plan/flag_refused capture unbounded output, inherit stdin and environment

Location: `serve/engine/vision.py:48-69`

```python
def model_plan(engine_bin: str, path: str, value, words: list[str], mode=None, share=None) -> dict:
    """The engine's choice for the gpu, gpu-mode and gpu-share settings (`basalt --gpu-plan`) for a model with its flags: the
    cards, main first, as "devices" (their CUDA_VISIBLE_DEVICES spelling) and "cards", the "mode" and the "shares", plus the
    lines to print once. The engine parses the flags by the model's own rules first and loads nothing. ValueError with the
    engine's reason."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cmd = [engine_bin, "--model", path, *words, "--gpu-plan"] + (["--gpu", text] if text else []) + \
        (["--gpu-mode", mode_text] if mode_text else []) + (["--gpu-share", share_text] if share_text else [])
    try:
        run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.SubprocessError):
        raise ValueError(f"{engine_bin} could not check this model's flags") from None
    errors = [ln.split("error: ", 1)[1].strip() for ln in run.stderr.splitlines() if "error: " in ln]
    try:
        plan = json.loads(run.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        plan = {}
    if plan.get("error"):
        raise ValueError(plan["error"])
    if run.returncode != 0 or not plan:
        raise ValueError("; ".join(errors) or f"{engine_bin} could not check this model's flags (exit code {run.returncode})")
    return plan
```

Impact: subprocess.run(capture_output=True) with no output cap: a misbehaving engine binary can exhaust memory during a flag check. stdin is inherited (the child can read the server's stdin), env is inherited whole (child_env likewise copies os.environ incl. any API keys to engine/vision children). plan.get crashes with AttributeError if stdout JSON is a list; flag_refused IndexErrors on empty group.

Suggested fix: Cap captured output (communicate with limit or redirect to temp file), stdin=DEVNULL, pass a scrubbed env; type-check plan.

Verification: Static read.


## F31 [Low] [correctness] Mistral5 render ignores add_generation_prompt=False

Location: `serve/models/mistral5.py:37-46`

```python
    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None,
                     reasoning_effort=None, preserve_thinking=True, **_) -> tuple[str, list, list]:
        if tools or any(m.get("role") == "tool" or m.get("tool_calls") for m in messages):
            raise TemplateRequestError(NO_TOOLS)
        if not messages or add_generation_prompt and messages[-1].get("role") not in ("user", "system"):
            raise TemplateRequestError("Mistral 5 conversations must end with a user or system message to generate")
        effort = reasoning_effort or "high"
        if enable_thinking is False or effort not in EFFORTS:
            raise TemplateRequestError("Mistral 5 reasoning_effort must be low, high or max; thinking cannot be disabled")

```

Impact: render_spans validates the last role only when add_generation_prompt is true but then renders identically either way (no generation header exists to omit, yet a trailing assistant message still gets </s> and a conversation ending in user gets [INST]...[/INST] with nothing after). Callers asking for a continuation/completion prompt get a full-turn rendering silently.

Suggested fix: Either honour the flag or raise TemplateRequestError when False so callers do not assume continuation semantics.

Verification: UNVERIFIED: check callers that pass add_generation_prompt=False (e.g. completion endpoint) with this dialect.


## F32 [Low] [concurrency] Hy4Flash.template() mutates the dialect's tags

Location: `serve/models/hy4flash.py:285-291`

```python
    def template(self, source):
        self.tags = Tags(suffix_of(source))
        self._tokens()
        return frontend.ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return Hy4Parser(self.tags, thinking=thinking, tools=tools, stream_tools=stream_tools)
```

Impact: template(source) replaces self.tags/self.stop_texts etc from the template's HYTK suffix. If one dialect instance is shared across models/requests, a second template() call changes the tags an in-flight parser()/literal_tags()/forced_opening() will use. Other dialects are stateless here.

Suggested fix: Return a renderer carrying its own Tags and make parser/literal_tags take the suffix from the template, or document one-instance-per-model and enforce it.

Verification: UNVERIFIED: check dialect instance lifetime in the service (per model vs shared).


## F33 [Low] [correctness] Inkling _args_text finds the first '"args":' anywhere in the call JSON

Location: `serve/models/inkling2.py:158-179`

```python
    def _args_text(self) -> str | None:
        """The arguments' JSON text read so far, once the `{"name":...,"args":` prefix has passed."""
        if not self.head:
            m = _ARGS.search(self.raw)
            if not m:
                return None
            self.head = self.raw[:m.end()]
        return self.raw[len(self.head):]

    def _stream_args(self, out: list) -> None:
        """Streams the arguments up to where they can be closed into valid JSON (the call object's own closing brace
        and the whitespace around the arguments stay out). Arguments that are no object are not streamed: the call's
        end reports them as {}."""
        args = self._args_text()
        if args is None or not args.lstrip().startswith("{"):
            return
        self.json.feed(args[self.fed:])
        self.fed = len(args)
        if self.started and self.json.safe > self.streamed:
            out.append(Event("tool_args", args[self.streamed:self.json.safe], call=self.call))
            self.streamed = self.json.safe

```

Impact: The search is not anchored to the top-level object: a name or earlier string value containing '"args":' makes the streamed arguments start mid-string, so streamed tool_args diverge from the final parsed args. _XmlCalls also buffers a potential XML call unboundedly and re-runs parse_xml over the whole buffer per push (quadratic on long parameter values without '>').

Suggested fix: Parse the prefix with the JSON scanner (JsonPrefix) to locate the top-level args value; cap/resume XML scanning incrementally.

Verification: Static read; construct {"name":"x \"args\": 1","args":{...}} to confirm.


## F34 [Low] [correctness] Unknown tool results sort to the front; to_json bare except; asserts as validation

Location: `serve/models/deepseek41_encoding.py:236-269`

```python
def sort_tool_results_by_call_order(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort tool_result blocks within user messages by the order of tool_calls
    in the preceding assistant message.
    """
    last_tool_call_order: Dict[str, int] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx

        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [b for b in msg["content_blocks"] if b.get("type") == "tool_result"]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks,
                    key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0)
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks

    return messages
```

Impact: sort key defaults unknown tool_use_id to 0, tying with the first known call and (stable sort) potentially moving unknown results ahead of it. to_json catches bare except then retries with ensure_ascii, which fails identically for non-serialisable values. parse_message_from_completion_text validates with assert, which vanishes under -O and raises AssertionError (500) on malformed model text otherwise.

Suggested fix: Default unknown to len(order); narrow to_json except to (TypeError, ValueError) and re-raise; replace asserts with ValueError.

Verification: Static read.


## F35 [Low] [correctness] Qwen4 encoder deep-copies all messages and crashes on malformed parts

Location: `serve/models/qwen4_encoding.py:133-153`

```python
    def normalize_messages(
        self,
        messages: list[dict],
        *,
        preserve_thinking: bool | None = True,
    ) -> list[dict]:
        """Return the message view shared by rendering and media extraction.

        Apply reasoning/role normalization, then align tool results. The input
        is not mutated; nested content may be shared. Prompt-only system instructions
        and generation prefixes are not added.
        """
        if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
            raise ValueError(
                f"unsupported preserve_thinking value: {preserve_thinking!r}, expected True, False, or None"
            )

        if preserve_thinking is None:
            preserve_thinking = True

        msgs = copy.deepcopy(messages)
```

Impact: normalize_messages copy.deepcopy(messages) on every render (large histories, image data URLs copied); m['role'] KeyErrors, non-dict content parts AttributeError, non-string text parts produce non-string segments. The template wrapper converts these to TemplateRequestError, so impact is cost and error quality, not a 500.

Suggested fix: Shallow-copy message dicts (only role/reasoning keys are mutated); validate part shapes with clear ValueErrors.

Verification: Static read.


## F36 [Low] [correctness] Ernie55 reasoning extraction drops text between first and last think-end

Location: `serve/models/ernie55.py:156-172`

```python
            elif role == "assistant":
                reasoning = msg.get("thoughts")
                if not isinstance(reasoning, str):
                    reasoning = msg.get("reasoning_content")
                if not isinstance(reasoning, str):
                    if THINK_END in text:
                        first = text.index(THINK_END)
                        start = text.rfind(THINK, 0, first)
                        reasoning = text[start + len(THINK) if start >= 0 else 0:first]
                        text = text[text.rindex(THINK_END) + len(THINK_END):]
                    else:
                        reasoning = ""
                keep_thought = (not thinking_off) and (preserve_thinking or i > last_user)
                body.extend([START, "assistant\n", THINK])
                if keep_thought and reasoning.strip():
                    body.append(reasoning)
                body.extend([THINK_END, text])
```

Impact: When reasoning is embedded in content, reasoning is taken up to the first THINK_END but content resumes after the last THINK_END (rindex), silently deleting everything between. _content_text also stringifies non-string text parts and drops non-text parts without error, so image parts vanish from the prompt.

Suggested fix: Use the first THINK_END for both cuts (or document multi-block handling); surface unsupported parts.

Verification: Static read.


## F37 [Low] [correctness] Effort handling inconsistent across dialects; bool is an int

Location: `serve/models/__init__.py:62-84`

```python
    def effort_level(self, level):
        """The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return "xhigh" if level in ("high", "max") else level

    def supported_efforts(self) -> list[str]:
        """The reasoning effort tiers a client may name for this model, as /v1/models lists them in
        `reasoning.supported_efforts`: the frontend tiers the template takes a level for, highest first as
        OpenRouter's /models lists them, then `none` (thinking off, every model's switch) last. `minimal` is one
        only where the template has that level, elsewhere it is thinking off, which `none` already is. An aliased
        tier (Qwen4's `medium` runs as its `high`) is listed as the client spells it; `effort_level` normalizes at
        request time."""
        if not self.caps["supports_reasoning_effort"]:
            return ["none"]                       # the thinking switch only, no levels to name (Gemma 4)
        tiers = []
        for tier in ("max", "xhigh", "high", "medium", "low", "minimal"):
            if tier == "minimal" and not self.minimal_effort:
                continue
            self.effort_level(frontend.EFFORT[tier])    # a tier the template refuses raises here
            tiers.append(tier)
        tiers.append("none")                      # thinking off last, where OpenRouter's descending order ends
        return tiers
```

Impact: Base effort_level rejects int but accepts any string (unknown levels pass through to templates); subclasses variously KeyError (glm5next), clamp (inkling2 negative int -> negative effort, museglimmer bool -> nearest), or pass through (deepseek41). supported_efforts indexes caps[...] directly, KeyError if a dialect's caps dict is partial.

Suggested fix: Validate level against a known set in the base class; reject bool explicitly; use caps.get.

Verification: Static read.


## F38 [Low] [correctness] Duplicate argument keys: streamed JSON duplicates, final args overwrite (several parsers)

Location: `serve/models/glm5next.py:79-99`

```python
    def _commit(self, out: list) -> None:
        """Close the current argument: a string stays as written, anything else the schema's type reads it as."""
        text = self.raw.strip("\n")
        if self.schema and self.schema.get("type") != "string":
            try:
                value = json.loads(text)
            except ValueError:
                value = text                      # the model wrote a number or object the schema type cannot parse
        else:
            value = text
        self.args[self.key] = value
        self._frag(out, self.key, value)
        self.key, self.schema, self.raw = "", None, ""

    def _end_call(self, out: list) -> None:
        if self.call is not None:
            if self.stream_tools:
                out.append(Event("tool_args", "}" if not self.first else "{}", call=self.call))
            out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=self.args,
                                                        id=self.call.id)))
        self.call, self.args, self.first = None, {}, True
```

Impact: GlmParser._commit streams each argument as it arrives and stores into dict; a repeated key produces duplicate keys in the streamed JSON (last wins for most clients) while tool_call arguments keep the last. Same shape in hy4flash, ernie55, deepseek41 and gemma4 parsers. deepseek41 finish() also streams a non-string parameter's raw text as a JSON string, inconsistent with the parsed value.

Suggested fix: Decide one semantics: reject/keep-first duplicate keys consistently in both streamed and final forms.

Verification: Static read.


## F39 [Low] [memory-safety] Parser buffers grow unboundedly inside a call/name/header

Location: `serve/models/inkling2.py:180-198`

```python
    def _call(self, out: list) -> bool:
        end = self.buf.find(END)
        keep = 0 if end >= 0 else frontend.hold_back(self.buf, (END,))
        take = self.buf[:end] if end >= 0 else self.buf[:len(self.buf) - keep]
        self.buf = self.buf[end + len(END):] if end >= 0 else self.buf[len(self.buf) - keep:]
        if self.state == "literal_call":
            if take:
                out.append(Event("content", take))
            if end >= 0:
                self.state = "between"
            return end >= 0
        self.raw += take
        self._start(out)
        self._stream_args(out)
        if end < 0:
            return False
        self._end_call(out)
        self.state = "between"
        return True
```

Impact: Inkling _call accumulates raw until END, _name until TOOL_JSON, GlimmerParser._call until message end, Hy4/Deepseek/Ernie value buffers likewise; a model that never closes a call makes the parser hold the whole generation (bounded only by max_new). _between in inkling2 also rescans buf per feed.

Suggested fix: Cap buffered call size and fail the call past it; note max_new bound in the parser contract.

Verification: Static read.


## F40 [Low] [concurrency] _take_control can starve a long prompt behind shorter ones; release is unowned

Location: `serve/engine/process.py:1453-1496`

```python
    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Wait for the control lines, yielding None heartbeats; False when cancelled. `after_epoch`: let requests
        already waiting go first."""
        entry = [plen]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        acquired = False
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                if turn and self.ctl.acquire(timeout=0.5):
                    # a much shorter waiting request goes first: a decoder asking again is not held behind long reads
                    with self.slot_cv:
                        shorter = any(e is not entry and e[0] * 2 <= plen for e in self.wait_lens)
                    if self.alive() and not shorter:
                        acquired = True
                        break
                    self.ctl.release()                  # died or restarting while acquiring, or a shorter one goes first
                    turn = False
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= self.BEAT_S:
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if acquired:
                    self.admitting = getattr(self, "admitting", 0) + 1
                    self.ctl_epoch += 1
                    self.slot_cv.notify_all()
        return True

```

Impact: A waiter that acquires ctl but sees a shorter waiting prompt releases and retries with no aging, so a steady stream of short prompts can starve a long one indefinitely. _release_control decrements admitting and releases the plain Lock from any thread; a double release raises RuntimeError or releases another holder's turn.

Suggested fix: Add aging/FIFO fairness bound; track ownership (RLock + owner check) in release.

Verification: Static read.


## F41 [Low] [error-handling] restart(tries<=0) silently succeeds without starting; close() races sleep()

Location: `serve/engine/process.py:810-844`

```python
    def restart(self, tries: int = 3):
        """Start the engine again after it died; a start that exits before READY is retried."""
        info = dict(self.info)
        with self.slot_cv:
            self.starting = True                 # prepare() answers 503 meanwhile
        self.loading, self.load_status = True, {}
        try:
            self.close()
            for i in range(tries):
                # not alive until READY, so no request sees a half-started engine; __init__ clears `ended`
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except EngineStartError:
                    if self.proc is None:               # the program could not be started: a retry cannot help
                        raise
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if self.proc.poll() is None:
                        raise EngineStuck("the engine is still releasing GPU/RAM; retry starting after it exits") from None
                    if i == tries - 1:
                        raise
                    print(f"[server] warning: the engine did not start (try {i + 1} of {tries}), retrying in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.loading = False
            with self.slot_cv:                   # wake the requests that waited through the restart
                self.starting = False
                self.slot_cv.notify_all()
        self.info = {**info, **self.info}

```

Impact: range(tries) empty means restart returns normally with the engine closed and loading cleared. close() releases sleep_lock after the resume check, so a concurrent sleep() can send SLEEP to an engine being QUIT; concurrent close() calls both drive QUIT/terminate on self.proc which restart may have replaced mid-close (proc is re-read, not captured).

Suggested fix: Validate tries>=1; capture proc locally in close; hold sleep_lock across close or add a closing flag sleep() checks.

Verification: Static read.


## F42 [Low] [correctness] Media-cache-miss fallback silently ends the request if cancel fired

Location: `serve/engine/process.py:2134-2154`

```python
    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                 pin_session=False):
        """Yield token ids, and None as a 10 s heartbeat while the engine is quiet. An early-leaving consumer or
        `cancel` makes the engine STOP. `stop_soon` (an Event), once set, makes it STOP too, but the tokens of the
        windows already under way still come and the generator ends at the DONE: the engine holds exactly the prompt
        and every token yielded but the last, so a next request that extends them reads only its new tokens."""
        fallback = getattr(embeddings, "legacy_path", None)
        if fallback is None:
            yield from self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session)
            return
        emitted = False
        try:
            for token in self._generate_once(ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session):
                emitted |= token is not None
                yield token
        except EngineError as e:
            if emitted or str(e) != "media cache miss":
                raise
            if not cancel.is_set():
                yield from self._generate_once(ids, max_new, sampling, cancel, fallback(), session, stop_soon, pin_session)

```

Impact: generate() catches 'media cache miss' and retries with legacy_path only if not cancel.is_set(); if cancel fired meanwhile it returns having yielded nothing, indistinguishable from an empty completion. legacy_path itself truncates/rewrites the manifest file non-atomically (vision.py MediaManifest).

Suggested fix: Re-raise or surface the cancellation distinctly; write legacy file via temp+replace.

Verification: Static read.


## F43 [Low] [correctness] check_gpu/gpu_list accept unicode digits and crash on huge numbers

Location: `serve/engine/vision.py:826-872`

```python

def gpu_text(value) -> str:
    """A gpu setting as the engine reads it: "" (unset) or the text; a config may give a number or a list of them."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(x).strip() for x in value)
    return str(value).strip()


GPU_MODES = ("peer", "split", "tensor", "pool")


def check_gpu(value, mode=None, share=None) -> None:
    """ValueError with the engine's text unless gpu, gpu-mode and gpu-share read as settings. What needs the cards (`all`)
    or the model is left to the engine's --gpu-plan."""
    text, mode_text, share_text = gpu_text(value), gpu_text(mode), gpu_text(share)
    cards = None                                    # how many cards gpu names; None: not known without the engine
    if text == "":
        cards = 1
    elif text != "all":
        items = [x.strip() for x in text.split(",")]
        if not all(x.isdigit() for x in items) or len(set(int(x) for x in items)) != len(items):
            raise ValueError(f'gpu "{text}": expected a card number like 0, a list like 0,1 (the first is the main card), '
                             "or all; see docs/configuration/gpus.md")
        cards = len(items)
    if mode_text and mode_text not in GPU_MODES:
        raise ValueError(f'gpu-mode "{mode_text}": expected peer, split, tensor or pool; see docs/configuration/gpus.md')
    shown = text or "0"
    if cards is not None and cards > 1 and not mode_text:
        raise ValueError(f"gpu {text} names {cards} cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md")
    if cards == 1 and mode_text:
        raise ValueError(f'gpu-mode {mode_text}: gpu names one card (gpu "{shown}"); a mode needs two or more')
    if cards == 1 and share_text:
        raise ValueError(f'gpu-share: gpu names one card (gpu "{shown}"); shares need two or more')
    if mode_text == "pool" and share_text:
        raise ValueError("gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica")
    if share_text:
        items = [x.strip() for x in share_text.split(",")]
        try:
            numbers = [float(x) for x in items]
        except ValueError:
            numbers = []
        if not numbers or not all(n > 0 and n != float("inf") for n in numbers) or (cards is not None and len(numbers) != cards):
            n = f" ({cards} cards)" if cards is not None else ""
            raise ValueError(f'gpu-share "{share_text}": expected one positive number per card of gpu{n}, like 3,1')

```

Impact: x.isdigit() accepts non-ASCII digits that int() also parses, so gpu settings can be spelled in ways the engine may not accept; a 5000-digit card number raises ValueError from int() uncaught. gpu_list returns strings for non-digit items (UUIDs) while gpus_in_play filters to ints, and bool counts as int there.

Suggested fix: Require ASCII digits and bound length; validate UUID shape explicitly.

Verification: Static read.


## F44 [Low] [dead-code] Dead code and duplication across dialects

Location: `serve/models/qwen4_encoding.py:26-35`

```python
TOOL_RESP_O, TOOL_RESP_C = "<tool_response>", "</tool_response>"  # no longer in use
THINK_O, THINK_C = "<think>", "</think>"
# vision / audio delimiters
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = (
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"
```

Impact: TOOL_RESP_O/C marked 'no longer in use'; deepseek41_encoding parse_tool_calls/parse_message_from_completion_text and _read_until_stop appear unused by the dialect (its own parser is used); process.py imports os twice (lines 56,61); WakeEvent.clear is not overridden so callbacks registered before a clear can fire on a later set; the five XML-ish parsers duplicate ~80% of their state machines (glm/hy/ernie/deepseek/gemma) with divergent malformed-input recovery.

Suggested fix: Delete or mark vendored-unused code; extract the shared parser skeleton or table-drive the markers.

Verification: UNVERIFIED dead-code: grep callers of parse_message_from_completion_text/_read_until_stop across the repo before deleting.


## F45 [Info] [security] SSRF guard design is sound; residuals are narrow

Location: `serve/engine/image_source.py:489-543`

```python
def _read_allowed_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind = IMAGE) -> bytes:
    """A URL a remote request names: exactly an allowed host and port. A name must resolve to public addresses only,
    and the connection goes to those; an IP literal the operator named is taken as written. No proxy, no redirect."""
    refused = _refused(allowed, "and the URL's host and port are not among those allowed with --image-url-host"
                       if allowed.url_hosts else "so an http(s) URL needs --image-url-host HOST on the server",
                       f"kind=url host={_url_host(source)}")
    if _UNSAFE_URL.search(source):
        raise refused
    try:
        parts = urllib.parse.urlsplit(source)
        host, port = _canonical_host((parts.hostname or "").lower()), parts.port
    except ValueError:
        raise refused from None
    if parts.username is not None or parts.password is not None or not host:
        raise refused
    default = 443 if parts.scheme == "https" else 80
    if not any(h == host and (p or default) == (port or default) for h, p in allowed.url_hosts):
        raise refused
    port = port or default
    fetch_failed = _failed(allowed, f"the {kind.noun} URL could not be fetched", f"host={shown(host)}")
    if is_ip(host):
        addresses = [host]
    else:
        try:
            addresses = _resolve(host, port)
        except (OSError, UnicodeError) as e:
            fetch_failed.log_line += f" reason={shown(e)}"
            raise fetch_failed from None
        if not addresses or not all(is_public_address(a) for a in addresses):
            raise ImageRefused(f"{POLICY}: the allowed host {shown(host)} resolves to a non-public address; name the "
                               f"address itself in --image-url-host to allow it. {DATA_WORKS}",
                               f"{POLICY}: peer={shown(allowed.peer)} host={shown(host)} non-public")
    opener = urllib.request.OpenerDirector()            # no proxy, redirect, ftp or file handler
    for handler in (_PinnedHandler(host, port, addresses, watch), urllib.request.HTTPDefaultErrorHandler(),
                    urllib.request.HTTPErrorProcessor()):
        opener.add_handler(handler)
    req = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
    try:
        with opener.open(req, timeout=IMAGE_READ_S) as r:
            return _read_response(r, kind.max_bytes)
    except OverflowError:
        raise _failed(allowed, f"the {kind.noun} is larger than {kind.max_bytes >> 20} MiB", f"host={shown(host)}") from None
    except urllib.error.HTTPError as e:                 # with no redirect handler, every 3xx lands here too
        e.close()
        if 300 <= e.code < 400:
            raise ImageRefused(f"{POLICY}: the {kind.noun} URL redirected, and redirects are not followed for this client; "
                               f"name the final URL's host with --image-url-host on the server. {DATA_WORKS}",
                               f"{POLICY}: peer={shown(allowed.peer)} redirect={e.code} "
                               f"host={shown(host)}") from None
        raise _failed(allowed, f"the {kind.noun} URL answered HTTP {e.code}", f"host={shown(host)}") from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        fetch_failed.log_line += f" reason={shown(e)}"
        raise fetch_failed from None


```

Impact: Remote URL fetch: exact host+port allowlist, credentials refused, unsafe characters refused, DNS answers must all be public, connection pinned to the checked addresses with TLS SNI/cert on the original name, no proxy, no redirects. Allowed-file path resolves under --image-dir and opens fd-relative with O_NOFOLLOW per component. Residuals: F15 table gaps, hardlinks inside an allowed dir pointing outside are followed (inode-level, inherent), root dir itself can be swapped via symlink after config, and an operator-allowlisted IP literal is taken as written by design.

Suggested fix: No change beyond F15; document hardlink/root-swap residuals for operators.

Verification: Cross-reference SECURITY-REVIEW.md low/outbound-network: consistent, not repeated as a finding.


## F46 [Info] [security] Subprocess invocation is list-form throughout the scope

Location: `serve/engine/process.py:431-436`

```python
        try:
            proc = lifeline.popen([engine_bin, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE if sink or stamped else self.log,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
            with self.slot_cv:
                self.proc = proc
```

Impact: Engine, vision sidecar, ffmpeg/nvidia-smi call sites in scope use argv lists; no shell=True, eval/exec/pickle in serve/engine or serve/models. Residuals are protocol-line injection (F01/F02) and environment inheritance (F30), not shell injection.

Suggested fix: None.

Verification: Cross-reference SECURITY-REVIEW.md low/subprocess: consistent.


## Coverage

Reviewed 581/581 functions (serve/engine 318, serve/models 263) across 28 files. Unread functions: none.

