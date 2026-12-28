# Batch 1a — serve core: findings

Scope: `serve`, `serve/api`, `serve/util` (777 functions, 38 files), read line by line; static review only. Prior findings in the root `SECURITY-REVIEW.md` (before_load shell hook, optional API key/Host protection, list-form subprocess use, SSRF guards, pinned requirements) are not repeated here.

Counts: critical 0, high 1, medium 10, low 41, info 10 — 62 total. Severity assumes the server may be reachable beyond loopback; where a finding needs an API key, a config choice, or a planted file, the impact text says so.

## 1. [high] [security] Embeddings `dimensions` has no upper bound: one request allocates an arbitrarily large vector

Location: serve/api/embeddings.py:50-53, serve/api/embeddings.py:88-91

```python
50:     dimensions = req.get("dimensions")
51:     if dimensions is not None:
52:         if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions < 1:
53:             raise ValueError(f"dimensions: expected a positive integer, not {dimensions!r}")
```

```python
88:         raw_vecs = hook(tokenized, dimensions=dim)
89:     else:
90:         target_dim = dim if dim is not None else DEFAULT_EMBEDDING_DIM
91:         raw_vecs = [_fallback_embed(ids, target_dim) for ids in tokenized]
```

Impact: A single POST /v1/embeddings with dimensions=1000000000 and one short input makes the fallback path allocate [0.0]*dim per input (about 8 bytes per slot in a list, so ~8 GB) before any check. With no API key, or with any authorized key, that is a one-request memory-exhaustion kill of the server process. Input count and total text length are likewise bounded only by the 256 MiB payload cap, and the hook's returned vector count is never checked against the input count.

Suggested fix: Cap dimensions (e.g. <= 8192, or the model's native size), cap input count and total characters, and verify len(raw_vecs) == len(inputs) before formatting.

## 2. [medium] [security] No API-key rate limiting, delay or lockout

Location: serve/handler.py:672-680

```python
672:         def _authorized(self) -> bool:
673:             if not shared.api_key:
674:                 return True
675:             auth = self.headers.get("Authorization", "")
676:             given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
677:             if key_matches(given, shared.api_key):
678:                 return True
679:             self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
680:             return False
```

Impact: When the server is reachable beyond loopback with a key set, online guessing is bounded only by connection/thread capacity: each wrong key costs one constant-time compare and a 401. There is no per-address throttle, backoff, or failure logging with counts. A wrong Bearer header also prevents falling back to a correct x-api-key, which can lock out clients that send both.

Suggested fix: Add a per-source failure throttle (token bucket or progressive delay) and log repeated failures; try x-api-key when Bearer does not match.

## 3. [medium] [security] Own-page control routes pass under DNS rebinding when --allowed-host * is set without a key

Location: serve/handler.py:1184-1199, serve/handler.py:381-388

```python
1184:         def _own_page(self, what) -> bool:
1185:             """Require a JSON body and no foreign Origin, so another site's page cannot control the model."""
1186:             if not self._is_json_content_type():
1187:                 self._json(415, {"error": {"message": "send application/json"}})
1188:                 return False
1189:             # Origin must be this server's address (http/https) or a trusted origin; proxy-added headers prove nothing
1190:             origin = (self.headers.get("Origin") or "").strip().rstrip("/")
1191:             if origin:
1192:                 host = (self.headers.get("Host") or "").strip().lower()
1193:                 scheme, sep, rest = origin.lower().partition("://")
1194:                 same_host = bool(sep and host and scheme in ("http", "https") and rest == host)
1195:                 trusted = any(origin.lower() == t.strip().rstrip("/").lower() for t in shared.trusted_origins)
1196:                 if not same_host and not trusted:
1197:                     self._json(403, {"error": {"message": f"{what} only from the server's own page"}})
1198:                     return False
1199:             return True
```

```python
381:         def parse_request(self):
382:             """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
383:             if not super().parse_request():
384:                 return False
385:             self.unread_body = self._chunked() or self.headers.get("Content-Length", "0") != "0"
386:             host = self.headers.get("Host")
387:             if shared.api_key or host_allowed(host, shared.host_names, "*" in shared.allowed_hosts):
388:                 return True
```

Impact: parse_request skips the Host check when an API key is set or the host is allowed; with --allowed-host * and no key, any Host passes. _own_page then accepts an Origin whose host equals the Host header. A DNS-rebound page (attacker name resolving to 127.0.0.1) sends Origin http://attacker-name and Host attacker-name, so they match and the load/unload/sleep/wake/monitor-clear routes accept the request. The combination is opt-in (--allowed-host * prints a warning), but the warning does not mention that the own-page guard is defeated too.

Suggested fix: When the Host check is disabled by '*', require a key for own-page routes, or compare Origin against the actual bind/loopback names rather than the Host header. Mention the interaction in the startup warning.

## 4. [medium] [memory-safety] Monitor dumps the entire request JSON before truncating it

Location: serve/monitor.py:133-138

```python
133:     def begin(self, path: str, req: dict):
134:         try:
135:             raw = json.dumps(req, ensure_ascii=False, indent=2)
136:         except (TypeError, ValueError):
137:             raw = repr(req)
138:         text, cut = _truncate(raw)
```

Impact: begin() json.dumps the whole request with indent=2 and only then truncates to the record cap. At the default 256 MiB payload cap, one chat request holds the body bytes, the parsed object, and a larger indented dump at once; several concurrent large requests multiply that. The dump is pure overhead beyond the first cap-sized prefix.

Suggested fix: Serialize with a bounded writer (stop after the cap), or truncate the parsed structure before dumping; lower the default payload cap for chat routes.

## 5. [medium] [concurrency] Router worker thread has no exception guard and is never restarted

Location: serve/router.py:498-501, serve/router.py:562-589

```python
498:     def _start_worker(self) -> None:
499:         if self.worker is None:
500:             self.worker = threading.Thread(target=self._run, daemon=True, name="router")
501:             self.worker.start()
```

```python
562:     def _run(self) -> None:
563:         while True:
564:             with self.cv:
565:                 while True:
566:                     if self.stopping:
567:                         return
568:                     head = self.queue[0].svc if self.queue else None
569:                     if head is not None and head is self.current and not self._unloading:
570:                         self._grant_batch(head)
571:                     elif head is not None and self.running == 0 and not self._unloading:
572:                         break
573:                     else:
574:                         self.cv.wait()
575:                 self.swap = {"svc": head, "from": self.current.model if self.current else None,
576:                              "phase": "unloading" if self.current else "loading", "since": time.time()}
577:                 old, waiting = self.current, len(self.queue)
578:             failure = self._swap(old, head, waiting)
579:             with self.cv:
580:                 if failure is None:
581:                     self.current = head
582:                     self.swaps += 1
583:                     self.errors.pop(id(head), None)
584:                     self._grant_batch(head)
585:                 else:
586:                     self.errors[id(head)] = str(failure)
587:                     self._fail_batch(head, load_failure(head.model, failure))
588:                 self.swap = None
589:                 self.cv.notify_all()
```

Impact: _run() calls _grant_batch/_swap/_fail_batch with no try/except. _swap catches exceptions from its load section, but prune/cache-take before it (router.py:596-599), _grant's affinity/session bookkeeping, and the final logging are outside that guard. Any exception there kills the only router worker; _start_worker only starts when worker is None, so the queue wedges with swap possibly still set and every later model switch hangs until restart.

Suggested fix: Wrap the worker loop body in try/except that fails the waiting batch, clears swap, and continues; make _start_worker check is_alive().

## 6. [medium] [concurrency] Router queue is unbounded and grants are all-at-once

Location: serve/router.py:549-554

```python
549:     def _grant_batch(self, svc) -> None:
550:         """Every queued request for `svc` goes now. Caller holds the lock."""
551:         for turn in [t for t in self.queue if t.svc is svc]:
552:             self.queue.remove(turn)
553:             self._grant(turn)
554:         self.cv.notify_all()
```

Impact: join() appends to an unbounded queue (each turn retaining up to a 4096-char prefix), and _grant_batch grants every queued turn for the current model at once, pushing unbounded concurrency into the service/engine layer, which then queues again on the fifo/slots. There is no queue timeout in the router; only the handler's disconnect poll bounds a wait. A flood of requests grows memory and thread count (one handler thread each) without backpressure.

Suggested fix: Bound the queue (refuse with 503/429 past a depth), grant up to the replica slot count, and add a queue deadline.

## 7. [medium] [concurrency] No cap on HTTP handler threads; refusal drain holds threads

Location: serve/handler.py:1947-1950, serve/handler.py:335-343

```python
1947: class Server(ThreadingHTTPServer):
1948:     # On Windows SO_REUSEADDR lets a second process hijack an already-bound port; use SO_EXCLUSIVEADDRUSE instead.
1949:     allow_reuse_address = os.name != "nt"
1950:     request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections
```

```python
335:         def _drop_body(self) -> None:
336:             end = time.monotonic() + DRAIN_S
337:             try:
338:                 self.connection.shutdown(socket.SHUT_WR)
339:                 self.connection.settimeout(DRAIN_IDLE_S)
340:                 while time.monotonic() < end and self.connection.recv(1 << 16):
341:                     pass
342:             except OSError:
343:                 pass
```

Impact: ThreadingHTTPServer spawns a thread per connection with no limit (backlog 256). Each connection can hold its thread through the 60 s body timeout, a queued turn, or the refusal drain (up to DRAIN_S). Slow-loris-style connection floods therefore grow thread/memory use without bound, and there is no admission control in front of the auth check either.

Suggested fix: Use a bounded thread pool / semaphore for handler threads with 503 on saturation, and shorten the drain for unauthenticated refusals.

## 8. [medium] [memory-safety] PDF document cache is entry-counted, not byte-budgeted

Location: serve/api/documents.py:31-36, serve/api/documents.py:220-230

```python
31: _CACHE_ENTRIES = 32
32: 
33: _cache: OrderedDict[str, tuple] = OrderedDict()
34: _cache_lock = threading.Lock()
35: _request = threading.local()                # the image-source policy of the request this thread serves
36: _parses = threading.Semaphore(2)            # PDFs are parsed outside the request turn: this bounds the CPU and memory
```

```python
220:         with _cache_lock:
221:             hit = _cache.get(key)
222:             if hit is not None:
223:                 _cache.move_to_end(key)
224:         if hit is None:
225:             with _parses:
226:                 hit = _read_pdf(data, name, want)
227:             with _cache_lock:
228:                 _cache[key] = hit
229:                 while len(_cache) > _CACHE_ENTRIES:
230:                     _cache.popitem(last=False)
```

Impact: The cache holds 32 parsed PDFs regardless of size. One entry can carry up to 600 pages of extracted text plus base64 page images, so 32 large documents pin effectively unbounded RAM for the life of the process. Concurrent parses of the same document are not single-flighted either: the semaphore allows 2 parses and unbounded waiting threads.

Suggested fix: Budget the cache by total bytes/text length with LRU eviction, and single-flight identical parses.

## 9. [medium] [performance] Tokenize/detokenize/template/count routes bypass the turn queue and model load

Location: serve/handler.py:1860-1894

```python
1860:         def _tokenize(self, req):
1861:             """llama.cpp's /tokenize: the model's token ids for `content`, special-token text read as its token unless
1862:             `parse_special` is false."""
1863:             content, parse = req.get("content"), req.get("parse_special", True)
1864:             if not isinstance(content, str):
1865:                 raise ValueError("content: a string")
1866:             if not isinstance(parse, bool):
1867:                 raise ValueError("parse_special: true or false")
1868:             self._json(200, {"tokens": self.svc.tok.encode(content, parse_special=parse)})
1869: 
1870:         def _detokenize(self, req):
1871:             """llama.cpp's /detokenize: the text of `tokens`, a list of the model's token ids."""
1872:             ids = req.get("tokens")
1873:             if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
1874:                 raise ValueError("tokens: a list of token ids")
1875:             try:
1876:                 text = self.svc.tok.decode(ids)
1877:             except (IndexError, KeyError):
1878:                 raise ValueError("tokens: an id outside the model's vocabulary") from None
1879:             self._json(200, {"content": text})
1880: 
1881:         def _apply_template(self, req):
1882:             """llama.cpp's /apply-template: render the chat template for `messages` (and optional `tools`,
1883:             `reasoning_effort`, `chat_template_kwargs`, etc.) without generating or taking a slot."""
1884:             messages, tools, kw = openai_to_messages(req)
1885:             tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)
1886:             prompt = self.svc.render_text(messages, tools, self.svc.thinking_kwargs(kw))[0]
1887:             self._json(200, {"prompt": prompt})
1888: 
1889:         def _count_tokens(self, req):
1890:             """Anthropic's token count: the rendered, tokenized prompt, without running the model."""
1891:             messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
1892:             tools, _ = forced_call(req.get("tool_choice"), tools, self.svc.dialect.forced_opening)   # same 400 as the request itself ("none": no tools)
1893:             stop_strings(req)                                 # same 400 as the request itself
1894:             self._json(200, {"input_tokens": len(self.svc.encode_prompt(messages, tools, kw))})
```

Impact: /tokenize, /detokenize, /apply-template, /v1/messages/count_tokens and /api/extra/tokencount run immediately on the handler thread: no router turn, no load wait. A 256 MiB content string or token list is tokenized/detokenized/rendered at full CPU outside the generation queue, in parallel with generation and with each other, and can race a model swap (tokenizer of the shown model while another loads). Authorized clients can starve generation with cheap requests.

Suggested fix: Take a lightweight turn (or a separate bounded semaphore) for these routes and cap content/token-list sizes well below the payload cap.

## 10. [medium] [memory-safety] Request images are fully read into RAM before the waiting-bytes budget is checked

Location: serve/service.py:1504-1526

```python
1504:         try:                                            # before the fifo: a slow source must not hold the turn
1505:             read = iter(self.vision.read(images, image_access)) if images else iter(())
1506:             datas, video_bytes = [], 0
1507:             for item in media:
1508:                 if item["type"] == "image":
1509:                     datas.append(next(read))
1510:                 else:
1511:                     data = self.vision.read_video(item["source"], image_access)
1512:                     video_bytes += len(data)
1513:                     if video_bytes > VIDEO_REQUEST_BYTES:
1514:                         raise ValueError(f"the request's videos are larger than {VIDEO_REQUEST_BYTES >> 20} MiB")
1515:                     datas.append(data)
1516:         except ImageRefused as e:
1517:             print(f"[server] error: {e.log_line}", flush=True)
1518:             raise
1519:         except ValueError as e:
1520:             print(f"[server] error: {e}", flush=True)
1521:             raise
1522:         held = sum(len(d) for d in {id(d): d for d in datas}.values())
1523:         with self.images_lock:
1524:             if self.images_waiting + held > IMAGE_WAITING_BYTES:
1525:                 raise ModelBusy("too many images are waiting to be encoded; try again shortly")
1526:             self.images_waiting += held
```

Impact: _encode_media reads every image/video of the request into memory first and only then checks images_waiting against IMAGE_WAITING_BYTES. Concurrent requests each materialize their full media set before any of them is refused, so the budget does not bound peak memory; image count per request is also unbounded apart from the payload cap.

Suggested fix: Check/reserve budget incrementally while reading (or cap count and per-request bytes first), and refuse before materializing the whole set.

## 11. [medium] [concurrency] run() accounting runs under status_lock, including a disk write; an accounting error wedges status

Location: serve/service.py:2285-2292, serve/service.py:2306-2312

```python
2285:                 finally:
2286:                     # settle status and history under the fifo, before the next request sets its own
2287:                     with self.status_lock:
2288:                         if st.get("busy"):
2289:                             # same object as before: no DONE arrived
2290:                             last = dict(getattr(self.engine, "last", {}) or {}) \
2291:                                 if getattr(self.engine, "last", None) is not engine_last0 else {}
2292:                             if (st.get("passes") or 0) > 1 and last.get("decode_ms") is not None:
```

```python
2306:                             account = self.accounting
2307:                             account.requests_done += 1
2308:                             for key, add in (("prompt", seen), ("reused", last.get("reused") or 0), ("written", n),
2309:                                              ("prompt_ms", last.get("prompt_ms") or 0.0),
2310:                                              ("decode_ms", last.get("decode_ms") or 0.0)):
2311:                                 account.totals[key] += add
2312:                             account._save_totals()
```

Impact: The finally block holds status_lock for history/totals/Prometheus updates, _save_totals() file I/O, and the done-line print, on every request. Worse, busy=False and live_reqs cleanup happen after the accounting block inside the same lock: if accounting raises (e.g. engine `last` with lookups but no hits, service.py:2299), the exception masks the request's real outcome and the service stays busy with a stale live entry, which also blocks sleep/unload/vram-apply checks that read busy/live_reqs.

Suggested fix: Compute accounting outside the lock (snapshot under it, write/print after), and put busy/live cleanup in its own finally that cannot be skipped.

## 12. [low] [security] GPU-busy messages disclose other processes' command lines to API clients

Location: serve/util/vram.py:15-22, serve/service.py:518-521

```python
15: def _command(pid: int) -> str:
16:     """The first words of a process's command line, else its pid alone."""
17:     try:
18:         with open(f"/proc/{pid}/cmdline", "rb") as f:
19:             words = f.read().decode("utf-8", "replace").split("\0")
20:         return " ".join(w for w in words[:3] if w)[:80] or f"pid {pid}"
21:     except OSError:
22:         return f"pid {pid}"
```

```python
518:                 held = vram.holders([int(getattr(self, "gpu_index", 0) or 0)])
519:                 raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
520:                               f"{self.min_free_vram_mib} (min_free_vram_mib)" + (f"; held by {held}" if held else "") +
521:                               " - it stays unloaded until that is free")
```

Impact: holders() reads /proc/<pid>/cmdline for every GPU process and embeds the first three words (80 chars) in GpuBusy/wake-refusal messages, which are returned in HTTP error bodies. On a shared machine another user's argv can contain paths, tokens or endpoints; an authorized (or, without a key, any) client that triggers a load while the GPU is busy receives them.

Suggested fix: Report pid and memory only in client-facing messages; keep command lines in the server log.

## 13. [low] [security] /health answers without a key and describes the deployment

Location: serve/handler.py:774-783

```python
774:             elif path in ("/health", "/api/health"):
775:                 if router.registering and not router.services:
776:                     return self._json(503, {"status": "starting", "service": "basalt", "api_key": bool(shared.api_key),
777:                                             "startup": router.registry.status()}, {"Retry-After": str(RETRY_AFTER_S)})
778:                 shown = router.shown()
779:                 load = shown.load_progress()
780:                 body = {"status": "ok", "max_context": shown.engine.max_context, "model": shown.model,
781:                         "images": shown.vision is not None, "api_key": bool(shared.api_key),
782:                         "loaded": shown.loaded(), "loading": shown.loading, "service": "basalt",
783:                         "percent": load.get("percent") if load else None, "swap": router.swap_status()}
```

Impact: Even with an API key set, /health and /api/health return model name, context size, loaded/loading state, vision availability, swap state and whether a key exists; /api/extra/version is likewise open. That is useful fingerprinting/recon for an exposed server and tells an attacker exactly when a swap/load makes other routes vulnerable to timing.

Suggested fix: Return only {status: ok} unauthenticated (full body with a key), or gate the detailed fields behind _authorized().

## 14. [low] [security] /api/salty/config filters only top-level key names

Location: serve/handler.py:1280-1281

```python
1280:             self._json(200, {"model": shown.model, "entry": {k: v for k, v in entry.items()
1281:                                                               if not re.search(r"key|token|secret|password", str(k), re.I)}})
```

Impact: The loaded model's config entry is returned to authorized callers with only top-level keys matching key|token|secret|password removed. Nested objects, file paths, engine flags and command values such as before_load are returned verbatim. With no API key, reachability is the only boundary, and these routes exist for model-driven console tools, so prompt-injected tool use can read them.

Suggested fix: Allowlist the fields the console needs and scrub recursively; drop command/path-bearing keys.

## 15. [low] [security] Docs search indexes symlinked Markdown files outside docs/

Location: serve/docs_api.py:63-68

```python
63:             if e.is_dir(follow_symlinks=False):
64:                 if top and name in SKIP:
65:                     continue
66:                 walk(e.path, f"{prefix}{name}/", False)
67:             elif name.endswith(".md") and e.is_file():
68:                 out.append((f"{prefix}{name}", e.path, e.stat().st_mtime_ns))
```

Impact: _files does not follow symlinked directories, but e.is_file() follows symlinks, so a symlinked .md inside docs/ pointing outside is read during indexing and its text is returned in search snippets, even though read() later resolves and rejects outside paths. Anyone who can plant a symlink in docs/ (or a checkout that contains one) exposes the target's text to authorized search callers.

Suggested fix: Skip symlinked files in _files (is_file(follow_symlinks=False)) or resolve and confine each path to base during indexing, as read() does.

## 16. [low] [security] Session and request identity are client-chosen with no ownership

Location: serve/handler.py:352-361, serve/live.py:49-53

```python
352:         def _session_id(self, req) -> str | None:
353:             """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
354:             extra = getattr(router.shared, "session_headers", ())
355:             headers = (*extra, *(h for h in self.SESSION_HEADERS if h not in extra)) if extra else self.SESSION_HEADERS
356:             for h in headers:
357:                 v = (self.headers.get(h) or "").strip()
358:                 if v:
359:                     return v
360:             v = req.get("session_id") if isinstance(req, dict) else None
361:             return v if isinstance(v, str) and v else None
```

```python
49:     def open(self, rid: str, session: str | None = None, client_id: str | None = None) -> LiveRequest:
50:         req = LiveRequest(rid, session, client_id)
51:         with self.lock:
52:             self.live[rid] = req
53:         return req
```

Impact: Session id comes from headers or the request body, unbounded in length, and answer-now/pool affinity/conversation pinning key off it. Any authorized client can name another client's session to answer-now its thinking, steal its pool affinity, or pin its slot. Duplicate live request ids overwrite the previous registry entry, so finished-id lookups can name the wrong request. The shared API key is the only identity boundary; this matters when one key is shared by several users/tools.

Suggested fix: Namespace sessions by a server-issued token or at least cap length and document that sessions are cooperative, not isolating; refuse or uniquify duplicate live ids.

## 17. [low] [correctness] Audio voice allowlists are dead code; arbitrary voice reaches the prompt

Location: serve/api/audio.py:20-22, serve/api/audio.py:80-82

```python
20: ORPHEUS_VOICES = ("tara", "leah", "jess", "leo", "dan", "mia", "zac", "zoe")
21: OPENAI_VOICES = ("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse")
22: ALL_VOICES = frozenset(ORPHEUS_VOICES) | frozenset(OPENAI_VOICES)
```

```python
80:     voice = req.get("voice", "tara")
81:     if not isinstance(voice, str) or not voice.strip():
82:         raise ValueError("voice: expected a non-empty string")
```

Impact: ORPHEUS_VOICES/OPENAI_VOICES/ALL_VOICES are defined but never checked: any non-empty voice string is passed to the synthesis hook or interpolated into the fallback prompt at audio.py:134, which is then tokenized with parse_special=True, so voice text can inject control-token spellings into the speech prompt. The fallback can also return silent audio instead of an error.

Suggested fix: Validate voice against ALL_VOICES (or the hook's list) and tokenize the fallback prompt with the voice as plain text.

## 18. [low] [correctness] stream is truthiness-checked: "false" streams

Location: serve/handler.py:1405-1416

```python
1405:             self._take_turn(bool(req.get("stream")), messages=messages)
1406:             self.svc.load()
1407:             req[BIAS_KEY] = checked_bias(req, self.svc.engine)     # a bad logit_bias is a 400 before streaming
1408:             ids, thinking, max_new = self.svc.prepare(messages, tools, kw, max_new, force=force,
1409:                                                  image_access=self._image_access())
1410:             _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
1411:             cancel = self._client_cancel()
1412:             chunks = primed(self.svc.monitor.capture(
1413:                 openai_chunks(self.svc, req, ids, thinking, tools, max_new, cancel, force=force,
1414:                               session=self._session_id(req), live=self.live, include_usage=include_usage,
1415:                               pin_session=self._pin_session()), "openai"), ids)
1416:             if not req.get("stream"):
```

Impact: bool(req.get('stream')) and `if not req.get('stream')` treat any non-empty string as true, so a client sending stream: "false" (some SDKs serialize booleans as strings) gets an SSE stream it cannot parse, and take-turn keep-alives are enabled. The same pattern repeats on the Anthropic, Responses and completions paths.

Suggested fix: Validate stream as a boolean (400 otherwise), as parse_special already is at handler.py:1866-1867.

## 19. [low] [security] Request-body framing differentials (duplicate Content-Length, int() forms, Transfer-Encoding)

Location: serve/handler.py:398-401, serve/handler.py:464-469

```python
398:         def _chunked(self) -> bool:
399:             """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
400:             te = self.headers.get("Transfer-Encoding", "") or ""
401:             return te.split(",")[-1].strip().lower() == "chunked"
```

```python
464:             try:
465:                 length = int(self.headers.get("Content-Length", 0))
466:             except ValueError:
467:                 raise BadBody(400, "invalid Content-Length") from None
468:             if length < 0:
469:                 raise BadBody(400, "invalid Content-Length")
```

Impact: Duplicate Content-Length headers are not rejected (headers.get takes the first), int() accepts '+5', surrounding whitespace, Unicode digits and '1_0', chunk sizes accept sign/underscore forms before checks, and Transfer-Encoding is honored when only the last comma token is 'chunked' without decoding other codings. Directly exposed this is mostly harmless (HTTP/1.0, close after response); behind a proxy that parses framing differently it is the classic request-smuggling shape.

Suggested fix: Reject duplicate Content-Length, validate lengths/chunk sizes with a strict digit regex, and reject Transfer-Encoding values other than exactly 'chunked'.

## 20. [low] [performance] Responses Assembler.snapshot() deep-copies the whole response per lifecycle event

Location: serve/api/responses.py:486-491

```python
486:     def snapshot(self) -> dict:
487:         return copy.deepcopy(self.response)
488: 
489:     def start(self) -> list[dict]:
490:         return [self.event("response.created", response=self.snapshot()),
491:                 self.event("response.in_progress", response=self.snapshot())]
```

Impact: snapshot() copy.deepcopy's the entire growing response (output, echoed tools/metadata) and start() emits two of them; in-progress/keep-alive paths repeat it. On long streams with large tool schemas this is quadratic copying in the request thread, delaying tokens.

Suggested fix: Build snapshots shallowly (copy the top dict and output list, share immutable item dicts) or only snapshot on created.

## 21. [low] [performance] Stop sequences are unbounded and scanned per chunk

Location: serve/util/text.py:99-105, serve/util/text.py:114-118

```python
99:     elif req.get("stop_sequences") is not None:
100:         stop = req["stop_sequences"]
101:         if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
102:             raise ValueError("stop_sequences must be a list of strings")
103:     else:
104:         return []
105:     return [x for x in stop if x]
```

```python
114:     def push(self, text: str) -> str:
115:         """Return the text safe to send; after a match self.hit is the stop string and nothing more comes."""
116:         if self.hit is not None:
117:             return ""
118:         buf = self.held + text
```

Impact: The Anthropic path caps neither stop_sequences count nor each string's length (the OpenAI path caps count at 4, not length). StopMatcher.push scans every stop against every chunk, so a request with thousands of long stops makes each generated token cost O(stops x length) in the generation loop.

Suggested fix: Cap count (e.g. 16) and total stop length at validation; index stops by first character or use a trie/Aho-Corasick.

## 22. [low] [performance] Fallback Detokenizer re-decodes all accumulated ids on every token

Location: serve/util/text.py:57-60, serve/util/text.py:68-83

```python
57:     def __init__(self, tok, marks=None):
58:         self.tok, self.ids, self.sent = tok, [], 0
59:         self.marks = marks or {}
60:         self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None
```

```python
68:     def push(self, t: int) -> str:
69:         mark = self.marks.get(t)
70:         if mark is not None:                # a split character before it is cut there
71:             if self.inc is not None:
72:                 return self.inc.decode(b"", final=True) + mark
73:             held = self.tok.decode(self.ids)[self.sent:]
74:             self.ids, self.sent = [], 0
75:             return held + mark
76:         if self.inc is not None:
77:             return self.inc.decode(self.tok.token_bytes(t))
78:         self.ids.append(t)
79:         text = self.tok.decode(self.ids)
80:         if text.endswith("�"):
81:             return ""
82:         delta, self.sent = text[self.sent:], len(text)
83:         return delta
```

Impact: When the tokenizer has no token_bytes, Detokenizer keeps every generated id and re-decodes the whole list per push: quadratic time and linear memory for long replies, in the per-token path. ByteTokenizer.decode also raises on out-of-range ids rather than replacing.

Suggested fix: Cache decoded prefix length and decode only the tail (with a small overlap for split characters), or require token_bytes for generation.

## 23. [low] [correctness] PromptText.ids() returns the mutable cached list

Location: serve/prompt.py:50-58

```python
50:     def ids(self) -> list[int]:
51:         if self._ids is None:
52:             ids = self.tok.encode(self.body, parse_special=True, plain=self.plain, cuts=self.cuts) \
53:                 if self.plain or self.cuts else self.tok.encode(self.body, parse_special=True)
54:             if self.tail:
55:                 ids = ids + self.tok.encode(self.tail, parse_special=True)
56:             self._ids = ids
57:             self.n = len(ids)
58:         return self._ids
```

Impact: Callers receive the cached id list itself; any caller that appends/sorts in place corrupts the cache and desynchronizes len(ids) from the engine-counted n. run() builds continuation prompts with prompt + seg + extra, which is safe today, but the API invites the bug and __len__ is only an estimate before counting, so mixing the two miscounts usage.

Suggested fix: Return a copy (or tuple) from ids(), and name the estimate clearly.

## 24. [low] [correctness] _tool_properties returns a non-dict `properties` as-is

Location: serve/frontend.py:1141-1147

```python
1141: def _tool_properties(tool: dict | None) -> dict:
1142:     """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
1143:     properties of every variant, string enums united, as the tool-call grammar does."""
1144:     params = (tool or {}).get("parameters") or {}
1145:     props = params.get("properties") if isinstance(params, dict) else None
1146:     if props or not isinstance(params, dict):
1147:         return props or {}
```

Impact: If a client tool's parameters.properties is a list/string (truthy, non-dict), it is returned unchanged and callers call .get() on it, raising AttributeError mid-stream instead of a 400 at validation. The same shape assumption recurs in schema handling: validation and parsing disagree about what a tool may look like.

Suggested fix: Validate parameters/properties are dicts when tools are accepted; return {} for non-dict properties here.

## 25. [low] [performance] Global tool-order cache retains client tool names across clients

Location: serve/frontend.py:578-637

```python
578: _TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
579: _TOOL_ORDERS_LOCK = threading.Lock()
580: _TOOL_ORDERS_MAX = 64
581: 
582: 
583: def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
584:     """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
585:     keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
586:     conversation). The closest remembered order that shares at least half the names decides: its tools keep its
587:     order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
588:     relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
589:     if len(tools) < 2:
590:         return tools
591:     names = [name_of(t) for t in tools]
592:     have = set(names)
593:     if len(have) != len(names):
594:         return tools
595:     with _TOOL_ORDERS_LOCK:
596:         best, shared = None, 0
597:         for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
598:             n = len(have.intersection(order))
599:             if n > shared:
600:                 best, shared = order, n
601:         if best is None or shared * 2 < len(names):
602:             result = tuple(names)
603:         else:
604:             known = set(best)
605:             result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
606:         _TOOL_ORDERS.pop(result, None)
607:         _TOOL_ORDERS[result] = None
608:         while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
609:             _TOOL_ORDERS.popitem(last=False)
610:     if list(result) == names:
611:         return tools
612:     pos = {n: k for k, n in enumerate(result)}
613:     return sorted(tools, key=lambda t: pos[name_of(t)])
614: 
615: 
616: def _tool_list(value, wrapper: str | None) -> list[dict]:
617:     """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
618:     anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
619:     when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
620:     if not value:
621:         return []
622:     shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
623:              '{"name": ..., "input_schema": {...}}')
624:     try:
625:         tools = _object_list(value, "tools")
626:     except ValueError:
627:         raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
628:     key = "parameters" if wrapper else "input_schema"
629:     for i, t in enumerate(tools):
630:         fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
631:         if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
632:             raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
633:         schema = fn.get(key)
634:         if schema is not None and not isinstance(schema, dict):
635:             raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
636:                              f"parameters), not {type(schema).__name__}")
637:     return stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])
```

Impact: The stable tool-order cache keeps up to 64 tuples of client-supplied tool names for the process lifetime. Tool count and name lengths are unbounded apart from the payload cap, so retained memory and lock hold time can be large, and one client's tool ordering is influenced by another client's earlier names (cache-ordering side channel / surprising prompt changes). Duplicate tool names bypass stabilization entirely.

Suggested fix: Cap tool count/name length at validation, bound cache entry size, or scope the cache per API key/session.

## 26. [low] [performance] Chat-template rendering has no timeout or output cap

Location: serve/frontend.py:54-71

```python
54:     def __init__(self, source: str):
55:         def raise_exception(message):
56:             raise TemplateRequestError(message)
57: 
58:         def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
59:             return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
60: 
61:         env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
62:                                             extensions=["jinja2.ext.loopcontrols", _Generation])
63:         env.filters["tojson"] = tojson
64:         env.globals["raise_exception"] = raise_exception
65:         self.source = source
66:         self.template = env.from_string(self.source)
67: 
68:     def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
69:                **kwargs) -> str:
70:         return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
71:                                     **kwargs)
```

Impact: The Jinja environment is sandboxed, but the template comes from the model pack and client messages/tools drive its loops; render() has no time or output-size limit in this layer. A pathological template plus large tool list burns a handler thread (and, on /apply-template, bypasses the queue entirely — see that finding).

Suggested fix: Render with a deadline (worker thread/process) or cap messages/tools/total input size before rendering; cap rendered prompt length.

## 27. [low] [memory-safety] Document extraction expansion is unbounded per page/image

Location: serve/api/documents.py:251-356

```python
251: def _read_pdf(data: bytes, name: str, want) -> tuple[int, str | None, tuple]:
252:     """(pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an
253:     image item per page read as its image. Items carry page text only; _framed adds the frame."""
254:     try:
255:         from pypdf import PdfReader
256:     except ImportError:
257:         raise ValueError("this server cannot read PDF documents: pypdf is missing (pip install -r requirements.txt)") \
258:             from None
259:     logging.getLogger("pypdf").setLevel(logging.ERROR)     # damaged-but-readable files warn on every object
260:     t0 = time.monotonic()
261:     try:
262:         reader = PdfReader(io.BytesIO(data), strict=False)
263:         if reader.is_encrypted and not reader.decrypt(""):
264:             raise ValueError(f"document {name!r} is a password-protected PDF")
265:         n = len(reader.pages)
266:     except ValueError:
267:         raise
268:     except Exception as e:  # noqa: BLE001  pypdf raises many kinds on a damaged file
269:         raise ValueError(f"document {name!r} could not be read as a PDF: {e}") from None
270:     chosen, read = _page_list(want, n, name)
271:     if len(chosen) > MAX_PAGES:
272:         raise ValueError(f"document {name!r}: {len(chosen)} pages; at most {MAX_PAGES} are read per document "
273:                          "(name the ones to read with \"pages\")")
274:     items, text, scans, chars = [], [], 0, 0
275:     for k in chosen:
276:         try:
277:             page = reader.pages[k]
278:             body = _clean(page.extract_text() or "")
279:         except Exception as e:  # noqa: BLE001
280:             raise ValueError(f"document {name!r}: page {k + 1} could not be read: {e}") from None
281:         chars += len(body)
282:         image = None if len(body) >= SPARSE_TEXT else _scan_of(page, MIN_PICTURE_PIXELS if body else MIN_SCAN_PIXELS)
283:         if image is None:
284:             text.append(f"[page {k + 1}]\n{body}\n" if body else f"[page {k + 1}: no text]\n")
285:             continue
286:         scans += 1
287:         text.append(f"[page {k + 1}, with its image]\n{body}\n" if body else f"[page {k + 1}: scanned, as an image]\n")
288:         items.append(_text_item("\n".join(text)))
289:         items.append({"type": "image_url", "image_url": image})
290:         text = []
291:     if text:
292:         items.append(_text_item("\n".join(text)))
293:     print(f"[server] document: {_quoted(name)} {n} pages" + (f", read {read}" if read else "") +
294:           f", {scans} as images, {chars} chars of text, {time.monotonic() - t0:.2f}s", flush=True)
295:     return n, read, tuple(items)
296: 
297: 
298: def _page_list(want, n: int, name: str) -> tuple[list[int], str | None]:
299:     """The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based
300:     ranges as text; None names every page."""
301:     if want is None:
302:         return list(range(n)), None
303:     if isinstance(want, int) and not isinstance(want, bool):
304:         want = str(want)
305:     usage = f"document {name!r}: pages must name pages and ranges such as \"1-5,8\", not {want!r}"
306:     if not isinstance(want, str) or not want.strip():
307:         raise ValueError(usage)
308:     chosen = set()
309:     for piece in want.split(","):
310:         m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", piece)
311:         if not m:
312:             raise ValueError(usage)
313:         first, last = int(m.group(1)), int(m.group(2) or m.group(1))
314:         if first < 1 or last < first:
315:             raise ValueError(usage)
316:         if last > n:
317:             raise ValueError(f"document {name!r}: page {last} is past its end ({n} pages)")
318:         chosen.update(range(first - 1, last))
319:     pages = sorted(chosen)
320:     runs, start = [], pages[0]
321:     for a, b in zip(pages, pages[1:] + [None]):
322:         if b != a + 1:
323:             runs.append(f"{start + 1}" if start == a else f"{start + 1}-{a + 1}")
324:             start = b
325:     return pages, ",".join(runs)
326: 
327: 
328: def _scan_of(page, min_pixels: int) -> str | None:
329:     """The largest embedded image of a page as a data: URL, or None when it has fewer than `min_pixels`."""
330:     try:
331:         images = list(page.images)
332:     except Exception:  # noqa: BLE001  an image filter pypdf cannot decode
333:         return None
334:     best, size = None, 0
335:     for img in images:
336:         try:
337:             pil = img.image
338:         except Exception:  # noqa: BLE001
339:             continue
340:         if pil is None:
341:             continue
342:         pixels = pil.width * pil.height
343:         if pixels > size:
344:             best, size = (img, pil), pixels
345:     if best is None or size < min_pixels:
346:         return None
347:     img, pil = best
348:     if (pil.format or "").upper() == "JPEG" and img.data[:2] == b"\xff\xd8":
349:         raw, media = img.data, "image/jpeg"           # the scan's own bytes, not a second encoding
350:     else:
351:         out = io.BytesIO()
352:         if pil.mode not in ("RGB", "L", "RGBA", "LA"):
353:             pil = pil.convert("RGB")
354:         pil.save(out, format="PNG")
355:         raw, media = out.getvalue(), "image/png"
356:     return f"data:{media};base64,{base64.b64encode(raw).decode()}"
```

Impact: Extracted PDF text per page and embedded image pixel dimensions have minimums but no maximums; a small, highly compressed PDF or image can expand greatly in memory, including PNG re-encode of the largest embedded image (_scan_of has no upper pixel/byte cap). Office parts are capped cumulatively, but shared-strings count and sheet rows/cells are bounded mainly by the 64 MiB XML cap, and _column on a very long cell reference builds a huge integer.

Suggested fix: Cap per-page text, image pixels/bytes, shared-string and cell counts; reject absurd cell references early.

## 28. [low] [performance] Docs search: unbounded terms, prefix expansion over the vocabulary

Location: serve/docs_api.py:154-204

```python
154:     def search(self, query: str) -> list[dict]:
155:         terms = query_terms(query)
156:         if not terms:
157:             raise DocsError(400, "q is empty: give words to search for")
158:         sections, vocab, postings, norm, changelog = self._load()
159:         n = len(sections)
160:         if not n:
161:             return []
162:         n_vocab = len(vocab)
163:         scores: dict[int, float] = {}
164:         hits: dict[int, int] = {}
165:         scores_get = scores.get
166:         hits_get = hits.get
167:         for t in terms:
168:             lo = bisect.bisect_left(vocab, t)
169:             if lo == n_vocab or not vocab[lo].startswith(t):
170:                 continue
171:             hi = bisect.bisect_left(vocab, t[:-1] + chr(ord(t[-1]) + 1), lo)
172:             if hi - lo == 1:
173:                 plist = postings[lo]
174:                 df = len(plist)
175:                 idf_t = math.log(1 + (n - df + 0.5) / (df + 0.5))
176:                 for idx, text_tf, fl in plist:
177:                     tf = text_tf + _BONUS[fl]
178:                     hits[idx] = hits_get(idx, 0) + 1
179:                     scores[idx] = scores_get(idx, 0.0) + idf_t * tf * 2.2 / (tf + norm[idx])
180:             else:
181:                 term_text: dict[int, int] = {}
182:                 term_flags: dict[int, int] = {}
183:                 tt_get = term_text.get
184:                 tf_get = term_flags.get
185:                 for k in range(lo, hi):
186:                     for idx, text_tf, fl in postings[k]:
187:                         term_text[idx] = tt_get(idx, 0) + text_tf
188:                         if fl:
189:                             term_flags[idx] = tf_get(idx, 0) | fl
190:                 df = len(term_text)
191:                 idf_t = math.log(1 + (n - df + 0.5) / (df + 0.5))
192:                 for idx, text_tf in term_text.items():
193:                     tf = text_tf + _BONUS[tf_get(idx, 0)]
194:                     hits[idx] = hits_get(idx, 0) + 1
195:                     scores[idx] = scores_get(idx, 0.0) + idf_t * tf * 2.2 / (tf + norm[idx])
196:         if not hits:
197:             return []
198:         scored = [(-h, -(scores[idx] * 0.5 if changelog[idx] else scores[idx]),
199:                    sections[idx]["path"], sections[idx]["heading"], idx)
200:                   for idx, h in hits.items()]
201:         top = heapq.nsmallest(TOP, scored)
202:         return [{"path": sections[idx]["path"], "heading": sections[idx]["heading"],
203:                  "snippet": _snippet(sections[idx]["body"], terms)}
204:                 for *_, idx in top]
```

Impact: Query term count is unbounded and a short prefix term expands across much of the vocabulary/postings, so one authorized search request can force a large scan; _load also holds the index lock while reading/building the whole index, stalling concurrent searches, and the path+mtime stamp can serve stale content after a same-mtime edit. A file deleted between scan and read raises uncaught OSError.

Suggested fix: Cap query terms/length, build the index outside the lock and swap it in, include size/inode in the stamp, and tolerate vanished files.

## 29. [low] [correctness] Monitor finish can attach another request's timings

Location: serve/monitor.py:194-214

```python
194:     def finish(self):
195:         """Close this request's record; safe to call more than once."""
196:         record = getattr(self.trace, "record", None)
197:         if record is None:
198:             return
199:         with self.lock:
200:             self._flush(record, final=True)
201:             if record.get("_cleared") and record in self.records:
202:                 self.records.remove(record)
203:             if record["finished_at"] is None:
204:                 record["finished_at"] = time.time()
205:                 record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
206:                 if record["http_status"] is None and record["state"] != "error":
207:                     record["http_status"] = 200          # SSE replies never go through _json
208:                 if record["state"] != "error":
209:                     record["state"] = "completed"
210:                 if not record["timings"]:
211:                     last = getattr(self.svc, "last_timings", None)
212:                     if isinstance(last, dict):
213:                         record["timings"] = dict(last)
214:         self.trace.record = None
```

Impact: finish() copies svc.last_timings, which is whichever request finished last on that service; under concurrency a record can carry a neighbour's timings. Capture also assumes content/reasoning/arguments are strings inside the locked section, so a malformed internal item can break the stream it is only observing.

Suggested fix: Pass timings through the capture path per request instead of reading service-global state; coerce non-strings defensively.

## 30. [low] [correctness] Invalid JSON can be emitted: NaN/Infinity pass through dumps

Location: serve/api/logprobs.py:36-45, serve/handler.py:651-658

```python
36: def parse_line(fields: list[str]) -> tuple[int, float, list[tuple[int, float]]] | None:
37:     """`<id> <lp> [<id>:<lp> ...]` (a P line after its tag, a BP line after its slot); None if malformed."""
38:     try:
39:         alts = []
40:         for f in fields[2:]:
41:             i, _, v = f.partition(":")
42:             alts.append((int(i), float(v)))
43:         return int(fields[0]), float(fields[1]), alts
44:     except (IndexError, ValueError):
45:         return None
```

```python
651:         def _json(self, code, obj, headers=None):
652:             if code >= 400 and request_path(self.path).startswith("/v1/messages"):
653:                 obj = anthropic_error(code, obj["error"]["message"])
654:             if getattr(self, "svc", None) is not None:
655:                 self.svc.monitor.json(code, obj)
656:             if self.sse_open:
657:                 return self._stream_error(obj)
658:             body = _wire(obj)
```

Impact: Engine logprob values and other float fields are not finiteness-checked, and _wire/_json use json.dumps with default allow_nan=True, so NaN/Infinity become bare NaN/Infinity tokens that strict JSON parsers reject — mid-stream, after a 200. The same applies to timings/metrics floats.

Suggested fix: Dump with allow_nan=False and map the failure to a clean error, or sanitize non-finite floats at the source (logprobs entry, timings).

## 31. [low] [correctness] Numeric CLI/config options lack bounds: negative idle times act immediately

Location: serve/config.py:723-756, serve/service.py:927-944

```python
723:     ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
724:                     help="unload the model after this many seconds without requests; the next request loads it again")
725:     ap.add_argument("--model-cache-mib", type=int, default=0, metavar="MIB",
726:                     help="park a model the router switches away from in RAM, up to this many MiB across all parked "
727:                          "models (least recently used out first), so switching back is a RAM copy and not a load from the "
728:                          "SSD; 0 = off (Linux; the driver suspends the engine's GPU state)")
729:     ap.add_argument("--idle-sleep", type=float, default=None, metavar="SECONDS",
730:                     help="put the model to sleep after this many seconds without requests: its VRAM is freed, its RAM "
731:                          "copy, conversations and learned expert placement stay, and the next request wakes it in a few "
732:                          "seconds (Linux; the driver suspends the engine's GPU state)")
733:     for key, text in (
734:             ("temperature", "0 = greedy; higher is more random"),
735:             ("top-p", "nucleus cutoff, 0 < value <= 1 (1 = off)"),
736:             ("top-k", "keep the K likeliest tokens (0 = off: every token)"),
737:             ("min-p", "drop tokens less likely than this times the likeliest, 0..1 (0 = off)"),
738:             ("presence-penalty", "flat penalty on a token seen in the window"),
739:             ("frequency-penalty", "penalty growing with how often a token was seen"),
740:             ("repetition-penalty", "multiplicative penalty on seen tokens, > 0 (1 = off)"),
741:             ("penalty-last-n", "the window the penalties look back over, in tokens (at most 4096)"),
742:             ("seed", "fix the random draw, an integer"),
743:             ("tfs", "tail-free cutoff 0..1 (0 or 1 = off)"),
744:             ("typical", "locally typical cutoff 0..1 (0 or 1 = off)"),
745:             ("top-a", "keep p >= top_a * p_max^2, 0..1 (0 = off)"),
746:             ("xtc-threshold", "xtc's drop threshold 0..0.5"),
747:             ("xtc-probability", "xtc's drop chance 0..1 (0 = off)"),
748:             ("dynatemp-min", "dynamic temperature floor >= 0 (off when = dynatemp-max)"),
749:             ("dynatemp-max", "dynamic temperature ceiling >= 0"),
750:             ("dynatemp-exponent", "dynamic temperature entropy exponent >= 0"),
751:             ("smoothing-factor", "koboldcpp smoothing strength >= 0 (0 = off)"),
752:             ("smoothing-curve", "koboldcpp smoothing curve (a number)"),
753:             ("thinking-temperature", "the thinking block's temperature; temperature applies after </think>")):
754:         ap.add_argument(f"--{key}", type=sampling_option(key.replace("-", "_")), metavar="N", default=None,
755:                         help=f"default {key.replace('-', '_')} for requests that leave it out, over the model file's: {text}")
756:     ap.add_argument("--min-free-vram-mib", type=int, default=None,
```

```python
927:     def start_idle_sleep(self, announce: bool = True, name: str | None = None):
928:         """Put the model to sleep after idle_sleep_s; `announce` prints the line, naming `name` when given."""
929:         if not self.idle_sleep_s or not hasattr(self.engine, "sleep"):
930:             return
931:         if not self.engine.can_sleep():
932:             print("[server] warning: idle sleep is not available here (the driver cannot suspend a process); "
933:                   "use idle_unload", flush=True)
934:             return
935:         if announce:
936:             print(f"[server] {name or 'model'} sleeps after {self.idle_sleep_s:g} s idle", flush=True)
937: 
938:         def loop():
939:             while True:
940:                 time.sleep(max(1.0, min(30.0, self.idle_sleep_s / 4)))
941:                 try:
942:                     self.sleep(idle_for=self.idle_sleep_s)
943:                 except EngineDied as e:                 # the next request starts it again
944:                     print(f"[server] warning: idle sleep failed ({e})", flush=True)
```

Impact: --idle-sleep/--idle-unload are bare float, --min-free-vram-mib bare int. A negative idle-sleep is truthy, so the idle thread starts and sleep(idle_for=negative) passes the idle check at once: the model is put to sleep about a second after start and after every wake. Negative idle-unload similarly unloads immediately; NaN/Infinity can arrive via JSON config numbers and stringify into engine words unchecked for several options.

Suggested fix: Validate ranges in build_parser/model_settings (idle >= 0 or off, vram >= 0, finite), and reject non-finite numbers from config JSON.

## 32. [low] [security] Client-triggerable per-request log lines (log spam)

Location: serve/config.py:493-495, serve/service.py:430-432

```python
493:     if _num(req.get("rep_pen_slope")) and float(req["rep_pen_slope"]) not in (0.0, 1.0):
494:         print("[server] warning: rep_pen_slope is ignored (the engine's repetition penalty has no slope)",
495:               flush=True)
```

```python
430:         if budget is None or budget > room:
431:             print(f"[server] thinking budget {room} tokens, output cap {max_new} (answer-room {self.answer_room})",
432:                   flush=True)
```

Impact: checked_sampling prints a warning for every request carrying a non-default rep_pen_slope, and answer_budget prints on every budget-capped request. An authorized client can flood the server log (and the in-memory log buffer / log stream) at request rate, burying real warnings. Sampling-option warnings at config.py:518 have the same shape.

Suggested fix: Warn once per process (or per distinct value), or move these to debug logging.

## 33. [low] [correctness] Duplicate config keys silently last-win, including normalized duplicates

Location: serve/config.py:196-259, serve/util/config_json.py:5-30

```python
196: def load_config_file(path: str, ap: argparse.ArgumentParser) -> ConfigFile:
197:     """A --config JSON file {"version": 2, "server": {...}, "engine": {...}, "models": [{...}]}. `server` holds what the
198:     whole server shares; `engine` what applies to every model that takes it; each entry of `models` names one model, and
199:     its settings win over `engine`'s. Engine flags map to values (true: switch, false: off, a list: several values). Paths
200:     are relative to the file; ValueError for anything else."""
201:     raw = read_config(path)
202:     server, shared, entries = raw.get("server", {}), raw.get("engine", {}), raw["models"]
203:     for k, v in (("server", server), ("engine", shared)):
204:         if not isinstance(v, dict):
205:             raise ValueError(f'"{k}" must be an object')
206:     if not isinstance(entries, list) or not entries or not all(isinstance(e, dict) for e in entries):
207:         raise ValueError('"models" must be a list of at least one {"model": FILE, ...}')
208:     for section in (server, shared, *entries):
209:         for key in section:
210:             if re.sub(r"[^a-z]", "", str(key).lower()).startswith("apikey"):
211:                 raise ValueError("api-key can't be set in a config file; pass --api-key on the command line")
212:     here = config_dir(path)
213:     known = server_options(ap)
214:     server_argv: list[str] = []
215:     for key, value in server.items():
216:         name = config_name(key)
217:         if name == "engine-bin":
218:             raise ValueError("server.engine-bin: engine-bin is set by basalt serve")
219:         if name in ENTRY_OPTIONS or name in MODEL_OPTIONS:
220:             raise ValueError(f'server.{key}: a model setting, set it under "engine" or in a model entry')
221:         if name not in known:
222:             raise ValueError(f'server.{key}: not a server option (engine flags go under "engine")')
223:         server_argv += option_words("server", key, value, known[name], here)
224:     shared_model: dict[str, list[str]] = {}
225:     shared_engine: dict[str, list[str]] = {}
226:     for key, value in shared.items():
227:         name = config_name(key)
228:         if name in ENTRY_OPTIONS:
229:             raise ValueError(f"engine.{key}: set it in a model entry")
230:         if name in MODEL_OPTIONS:
231:             shared_model[name] = option_words("engine", key, value, known[name], here)
232:         elif name in known:
233:             raise ValueError(f'engine.{key}: a server option, set it under "server"')
234:         else:
235:             shared_engine[name] = engine_words(key, value)
236:     models: list[ModelEntry] = []
237:     for i, entry in enumerate(entries):
238:         where = f"models[{i}]"
239:         if not isinstance(entry.get("model"), str) or not entry["model"].strip():
240:             raise ValueError(f'{where}: "model" names the model file')
241:         entry_model: dict[str, list[str]] = {}
242:         entry_engine: dict[str, list[str]] = {}
243:         for key, value in entry.items():
244:             name = config_name(key)
245:             if name in ENTRY_OPTIONS or name in MODEL_OPTIONS:
246:                 entry_model[name] = option_words(where, key, value, known[name], here)
247:             elif name in known:
248:                 raise ValueError(f'{where}.{key}: a server option, set it under "server"')
249:             else:
250:                 entry_engine[name] = engine_words(key, value)
251:         argv = [w for k, words in shared_model.items() if k not in entry_model for w in words]
252:         argv += [w for words in entry_model.values() for w in words]
253:         s_words = [w for k, words in shared_engine.items() if k not in entry_engine for w in words]
254:         own_words = [w for words in entry_engine.values() for w in words]
255:         vision_exe = entry.get("vision-exe") or entry.get("vision_exe")
256:         if vision_exe is not None and not isinstance(vision_exe, str):
257:             raise ValueError(f'{where}.vision-exe: expected a string path')
258:         models.append(ModelEntry(str(here / os.path.expanduser(entry["model"])), argv, s_words, own_words, vision_exe))
259:     return ConfigFile(server_argv, models)
```

```python
5: def load_config_json(path: str):
6:     with open(path, encoding="utf-8") as f:
7:         text = f.read()
8:     if "//" not in text:
9:         return json.loads(text)
10: 
11:     # Blank each comment so the JSON decoder still reports positions in the original file.
12:     parts = []
13:     start = i = 0
14:     quoted = False
15:     while i < len(text):
16:         if quoted and text[i] == "\\":
17:             i += 2
18:             continue
19:         if text[i] == '"':
20:             quoted = not quoted
21:         elif not quoted and text.startswith("//", i):
22:             end = text.find("\n", i)
23:             if end < 0:
24:                 end = len(text)
25:             parts.extend((text[start:i], " " * (end - i)))
26:             start = i = end
27:             continue
28:         i += 1
29:     parts.append(text[start:])
30:     return json.loads("".join(parts))
```

Impact: json.loads keeps the last duplicate key, and normalization makes 'max-running' and 'max_running' collide: in model/engine dicts one silently overwrites the other, for server options both can append. An operator editing a config can change a value and have the other spelling win with no warning. Model count is unbounded, and vision-exe/totals-file paths are not resolved relative to the config file unlike CONFIG_PATHS.

Suggested fix: Reject duplicate keys via object_pairs_hook, detect normalized collisions, and resolve all path options consistently.

## 34. [low] [concurrency] Router stop and pool unload are partially destructive / can hang shutdown

Location: serve/router.py:317-342, serve/router.py:437-464

```python
317:     def stop(self) -> None:
318:         """Shutdown: the waiting requests get an error and no swap starts."""
319:         with self.cv:
320:             self.stopping = True
321:             current = self.current
322:             for turn in self.queue:
323:                 turn.state, turn.error = FAILED, EngineDied("the server is stopping")
324:             self.queue.clear()
325:             self.cv.notify_all()
326:         for svc in self.engines:
327:             svc.stop()
328:         with self.cv:
329:             self.cv.wait_for(lambda: not self._sleep_control)
330:         for svc in self.engines:
331:             if svc.external_sleep:
332:                 with svc.fifo:
333:                     if getattr(svc.engine, "asleep", False) is True:
334:                         svc.engine.discard()
335:         if self.cache is not None:                      # the loaded model ends first: a parked one gets its VRAM back to exit
336:             with self.park_lock:
337:                 parked = self.cache.keys()
338:             for svc in list(self.replicas_for(current) if current else ()) + parked:
339:                 close = getattr(svc.engine, "close", None)
340:                 if close is not None:
341:                     close()
342:         self.stop_telemetry()
```

```python
437:     def _unload_pool(self, primary, svc, idle_for) -> str:
438:         replicas = (svc,) if idle_for is not None else self.pools[primary]
439:         with self.cv:
440:             if self.swap or self._unloading or (self.current is primary and self.running) or any(
441:                     t.svc is primary for t in self.queue):
442:                 return "busy"
443:             if idle_for is not None and self.current is not primary:
444:                 return "not loaded"
445:             self._unloading = primary
446:         results = []
447:         try:
448:             if self.cache is not None and idle_for is None:
449:                 with self.park_lock:
450:                     self.prune()
451:                     for replica in replicas:
452:                         if replica in self.cache:
453:                             self._evict(replica, "unloaded")
454:                             results.append("unloaded")
455:             results.extend(replica.unload(idle_for=idle_for) for replica in replicas)
456:             if "busy" in results:
457:                 return "busy"
458:             return "unloaded" if "unloaded" in results else "not loaded"
459:         finally:
460:             with self.cv:
461:                 if idle_for is None and self.current is primary and all(not r.loaded() for r in replicas):
462:                     self.current = None
463:                 self._unloading = None
464:                 self.cv.notify_all()
```

Impact: stop() waits indefinitely for sleep control to clear and one svc.stop() exception can abort stopping the rest; server shutdown then hangs in closers with no timeout (server.py:813-825), and the 10 s hard-exit timer only starts after main() returns. Pool unload evicts parked replicas before discovering another replica is busy, so a refused unload has already destroyed parked state.

Suggested fix: Bound stop waits, isolate per-service stop errors, check all replicas before evicting any, and add a shutdown deadline.

## 35. [low] [concurrency] Park guard can multiply and dies on first exception

Location: serve/router.py:711-717

```python
711:     def start_guard(self) -> None:
712:         """Keep the machine's RAM above the floor while models are parked."""
713:         def loop():
714:             while not self.stopping:
715:                 time.sleep(GUARD_BEAT_S)
716:                 self.guard_once()
717:         threading.Thread(target=loop, daemon=True, name="park-guard").start()
```

Impact: start_guard() unconditionally spawns a thread; called twice, two guards race prune/evict under park_lock (correct but wasteful and confusing). The loop has no exception guard: one guard_once failure (e.g. cache is None after a cache reset, prune/guard_once assume it exists) silently ends RAM-floor enforcement for the process lifetime.

Suggested fix: Guard start with a flag, wrap guard_once in try/except with logging, and tolerate cache=None.

## 36. [low] [correctness] Register: one model's unexpected crash aborts the whole start and leaks built replicas

Location: serve/server.py:704-726, serve/server.py:777-783

```python
704:         for i in ok:
705:             if stopped.is_set():
706:                 return
707:             m = checked[i][0]
708:             cfgs[i]["shared_items"], cfgs[i]["name_width"] = shared_items, width
709:             try:
710:                 configs = replica_configs(cfgs[i])
711:                 replicas = [build_model(m, cfg, logs, multi or len(configs) > 1, known) for cfg in configs]
712:                 s = replicas[0]
713:                 pool = replicas if len(replicas) > 1 else []
714:                 check_models([*router.services, s], {**router.pools, s: replicas})
715:                 for replica in replicas[1:]:
716:                     replica.share_model_state(s)
717:                 tp = totals_path_of(a.totals_file, a.config)
718:                 if tp and multi:
719:                     tp = totals_path_for_model(tp, s.model)
720:                     if tp in totals_owner:
721:                         raise ModelError(f"models {totals_owner[tp]!r} and {s.model!r} would share the totals file {tp}; "
722:                                          "rename one of them")
723:                     totals_owner[tp] = s.model
724:             except ModelError as e:
725:                 refuse(i, str(e))
726:                 continue
```

```python
777:     def register_guarded() -> None:
778:         try:
779:             register()
780:         except Exception:
781:             import traceback
782:             traceback.print_exc()
783:             give_up("the model checks crashed")
```

Impact: register() catches ModelError per model, but any other exception from build_model/check_models (e.g. gpu_indices[0] IndexError, vision constructor failure, totals path errors) escapes to register_guarded and give_up()s the entire start, even if other models are fine. Replicas already built for the failing model (vision sidecars started) are never closed, and check_models runs after building, so a duplicate-alias refusal also leaks them.

Suggested fix: Catch Exception per model (log + refuse that model), close partially built replicas, and run cheap identity checks before building.

## 37. [low] [correctness] Shutdown never closes the listening socket; closers have no deadline

Location: serve/server.py:813-830, serve/server.py:833-839

```python
813:         services = list(router.services)
814:         closers = [router.stop, httpd.shutdown]
815:         for s in router.engines:
816:             closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
817:         for close in filter(None, closers):
818:             try:
819:                 close()
820:             except KeyboardInterrupt:                   # second Ctrl+C: do not wait for the engine
821:                 for s in router.engines:
822:                     if getattr(s.engine, "proc", None):
823:                         s.engine.proc.kill()
824:             except Exception as exc:                    # an engine that would not end (EngineStuck): the rest still close
825:                 print(f"[server] warning: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
826:         # no engine outlives a server that says it stopped: whatever one an engine object no longer holds ends here
827:         if lifeline.reap():
828:             print("[server] an engine was still running and was ended", file=sys.stderr, flush=True)
829:         print("[server] stopped", flush=True)
830:     return rc
```

```python
833: if __name__ == "__main__":
834:     code = main()
835:     # a thread still busy with a late request must not keep a server that has stopped alive
836:     exiter = threading.Timer(10.0, os._exit, [code if isinstance(code, int) else 1])
837:     exiter.daemon = True
838:     exiter.start()
839:     sys.exit(code)
```

Impact: closers run router.stop, httpd.shutdown and engine/vision closes sequentially; httpd.server_close() is never called, handler threads are non-daemon (ThreadingHTTPServer default), and a hanging close blocks forever — the os._exit timer is only armed after main() returns. A second Ctrl+C kills engines but not a stuck router.stop.

Suggested fix: Call server_close(), run closers with a deadline, and arm the hard-exit timer before shutdown begins.

## 38. [low] [correctness] Totals file: negative/NaN values accepted, no fsync, permissions from temp file

Location: serve/totals.py:42-80, serve/service.py:335-337

```python
42: def totals_load_file(path: str | Path) -> dict:
43:     """Read a saved totals file. A missing or broken file is a first start: returns {}.
44:     A file whose top-level value is not a dict (a list, string, number, etc.) is treated the same way."""
45:     try:
46:         with open(path, "r", encoding="utf-8") as f:
47:             data = json.load(f)
48:     except (OSError, json.JSONDecodeError, ValueError):
49:         return {}
50:     if not isinstance(data, dict):
51:         return {}
52:     return data
53: 
54: 
55: def _finite_number(v) -> bool:
56:     if not isinstance(v, (int, float)) or isinstance(v, bool):
57:         return False
58:     try:
59:         return math.isfinite(v)
60:     except OverflowError:
61:         return False
62: 
63: 
64: def totals_add_saved(totals: dict, saved: dict) -> dict:
65:     """Add a saved file's counts into the live totals dict. Only finite numbers are added; a file another
66:     version wrote or a hand-edit cannot spoil a start. The 'since' timestamp moves back to the
67:     saved one so the printed window covers every start the file remembers."""
68:     for key in TOTALS_KEYS:
69:         v = saved.get(key)
70:         if _finite_number(v):
71:             totals[key] = totals.get(key, 0) + v
72:     since = saved.get("since")
73:     if _finite_number(since) and since < totals.get("since", float("inf")):
74:         totals["since"] = since
75:     return totals
76: 
77: 
78: def totals_write_file(path: str | Path, totals: dict) -> None:
79:     """Write the totals to a file atomically (via a temp file in the same directory)."""
80:     data = {"since": totals.get("since", time.time())}
```

```python
335:                 file_val = saved.get(field)
336:                 if file_val is not None and isinstance(file_val, (int, float)):
337:                     setattr(self, field, float(file_val))
```

Impact: totals load accepts negative counts and load_totals accepts bool/NaN pricing (isinstance(True, int) is True), which then poison cost math and JSON output. Writes are atomic via temp+replace but not fsynced, so a crash can lose or tear the counters the file exists to keep; the temp file's permissions become the totals file's after replace. Deeply nested totals JSON raises RecursionError uncaught at startup.

Suggested fix: Validate counts/pricing as finite and non-negative on load, fsync before replace, and set explicit file permissions.

## 39. [low] [memory-safety] Log streams accumulate partial lines without a cap; tail_file can busy-loop

Location: serve/util/logbuf.py:74-82, serve/util/logbuf.py:149-172

```python
74:     def write(self, text):
75:         n = self._stream.write(text)
76:         if isinstance(text, str):
77:             with self._lock:
78:                 self._partial += text
79:                 *done, self._partial = self._partial.split("\n")
80:             for line in done:
81:                 self._buffer.add(self._src, line)
82:         return n
```

```python
149:     while True:
150:         try:
151:             size = os.path.getsize(path)
152:             if size < pos:
153:                 pos, partial = 0, b""
154:             if size > pos:
155:                 with open(path, "rb") as f:
156:                     f.seek(pos)
157:                     data = f.read(min(size - pos, 1 << 20))
158:                 line_end = pos - len(partial)
159:                 pos += len(data)
160:                 *done, partial = (partial + data).split(b"\n")
161:                 for line in done:
162:                     line_end += len(line) + 1
163:                     text = line.rstrip(b"\r").decode("utf-8", "replace")
164:                     if skip is not None and skip(text):
165:                         continue
166:                     buffer.add(src, text)
167:                     if on_line is not None:
168:                         on_line(text, line_end)
169:                 continue
170:         except OSError:
171:             pass
172:         time.sleep(poll_s)
```

Impact: TeeStream, ColorStream and tail_file hold the current partial line in memory with no bound: a no-newline stream (engine progress output, a binary dump to stdout, a log file with one huge line) grows RAM until a newline arrives. tail_file also busy-loops when size says data exists but read returns 0 after a truncation race (continue without sleep), misses rotation to a same-size/larger inode, and a non-OSError from on_line kills the tail thread silently.

Suggested fix: Cap partial-line length (flush as a line at the cap), sleep on zero-read, detect inode change, and guard on_line.

## 40. [low] [correctness] Telemetry sampler thread dies silently on any sample error

Location: serve/util/telemetry.py:574-577

```python
574:     def _loop(self):
575:         while not self._stopped.is_set():
576:             self.record(self.sample())
577:             self._stopped.wait(1.0)
```

Impact: _loop calls record(sample()) with no try/except. An unexpected error from psutil, extra(), or record()'s assumption that s['gpus'] is a list of dicts ends the sampler thread; /metrics then serves increasingly stale hardware data with no signal. extra() can also overwrite core sample keys such as gpus.

Suggested fix: Wrap the loop body in try/except with rate-limited logging; validate/merge extra() keys.

## 41. [low] [correctness] AMD sysfs reader can raise despite its never-raise contract; NVML failure skips AMD fallback

Location: serve/util/telemetry.py:281-303, serve/util/vram.py:88-99

```python
281:     def __init__(self, index=0, root="/sys/class/drm"):
282:         self.dev = self.hwmon = None
283:         cards = _amd_cards(root)
284:         if 0 <= index < len(cards):
285:             self.dev = cards[index]
286:             try:
287:                 # device/hwmon/hwmon<N>/ — pick the first hwmon<N> under the card's hwmon dir
288:                 for h in sorted(os.listdir(os.path.join(self.dev, "hwmon"))):
289:                     if h.startswith("hwmon"):
290:                         self.hwmon = os.path.join(self.dev, "hwmon", h)
291:                         break
292:             except OSError:
293:                 pass
294: 
295:     def ok(self):
296:         return self.dev is not None
297: 
298:     def _read(self, path, scale=1, cast=int):
299:         try:
300:             with open(path, encoding="ascii") as fp:
301:                 return cast(fp.read().strip()) * scale
302:         except (OSError, ValueError):
303:             return None
```

```python
88: def free_mib(index: int, drm_root: str = "/sys/class/drm") -> int | None:
89:     """Free memory on GPU `index` in MiB from NVML or AMD sysfs; None when unreadable."""
90:     try:
91:         nv = _Nvml(index)
92:         if nv.ok():
93:             m = nv.Mem()
94:             if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
95:                 return None
96:             return int(m.free >> 20)
97:     except Exception:
98:         return None
99:     mem = _amd_mem_bytes(index, root=drm_root)
```

Impact: _AmdSysfs with dev=None raises TypeError from os.path.join/realpath in read()/name()/bus_id(), against the documented contract; callers usually gate on ok(), and gpu_reader can return a non-ok reader. Separately, free_mib/used_mib return None when NVML is present but the memory query fails, without trying the AMD sysfs fallback, so sleep/VRAM checks treat a readable AMD card as unknown.

Suggested fix: Make _AmdSysfs methods total when dev is None; fall through to sysfs when the NVML query fails.

## 42. [low] [security] ADLX runtime loaded by bare DLL name (Windows search order)

Location: serve/util/adlx.py:22, serve/util/adlx.py:265

```python
22: _DLL = "amdadlx64.dll"
```

```python
265:             _runtime = _init_runtime(ctypes.CDLL(_DLL))
```

Impact: Comments say amdadlx64.dll lives in System32, but ctypes.CDLL('amdadlx64.dll') uses the standard Windows search order, which can include the application/current directory. If the server is launched from a directory a less-trusted party can write, a planted DLL runs in the server process. Telemetry's bare-name library loads and rocm-smi via PATH (telemetry.py:47) have the same shape. Vtable pointers are also dereferenced without null checks, so a mismatched driver runtime crashes the process.

Suggested fix: Load by absolute System32 path (or LoadLibraryEx with LOAD_LIBRARY_SEARCH_SYSTEM32); null-check returned interface pointers.

## 43. [low] [correctness] NVML process list: one struct for v3 and v2, fixed 64 entries, no retry — unverified, needs ABI test

Location: serve/util/vram.py:10-12, serve/util/vram.py:34-44

```python
10: class _ProcInfo(ctypes.Structure):
11:     _fields_ = [("pid", ctypes.c_uint), ("used", ctypes.c_ulonglong), ("gpu_instance", ctypes.c_uint),
12:                 ("compute_instance", ctypes.c_uint)]
```

```python
34:     for fn in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"):
35:         try:
36:             call = getattr(nv.lib, fn)
37:         except AttributeError:
38:             continue
39:         n = ctypes.c_uint(64)
40:         arr = (_ProcInfo * 64)()
41:         if call(nv.dev, ctypes.byref(n), arr) == 0:
42:             return [(int(arr[i].pid), None if arr[i].used == _NOT_AVAILABLE else int(arr[i].used))
43:                     for i in range(min(n.value, 64))]
44:     return []
```

Impact: processes() uses the same _ProcInfo layout (pid, used, gpu_instance, compute_instance) for nvmlDeviceGetComputeRunningProcesses_v3 and _v2. If the v2 struct is smaller (no instance ids), entries after the first are read at the wrong stride and pids/memory are garbage. The buffer is fixed at 64: with more compute processes, NVML's insufficient-size return is treated as failure and [] is returned instead of retrying with the reported count, so holders/process_mib silently under-report.

Suggested fix: Unverified — needs a test against nvml.h for the target driver: compare sizeof(nvmlProcessInfo_t) v2 vs v3, and run processes() on a GPU with >64 compute processes (or a stub lib) to confirm the retry behavior. Then use per-version structs and grow the buffer.

## 44. [low] [correctness] Host/origin validation accepts malformed names; loopback detection is exact-match only

Location: serve/security.py:80-93, serve/security.py:21-23

```python
80: def host_name(value) -> str:
81:     """The lowercase name of a Host header or origin host[:port] ("[::1]:8095" -> "::1"); "" when malformed."""
82:     v = (value or "").strip().lower()
83:     if v.startswith("["):
84:         name, sep, rest = v[1:].partition("]")
85:         return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
86:     if v.count(":") == 1:
87:         v, port = v.split(":")
88:         if not port.isdigit():
89:             return ""
90:     elif ":" in v:                                       # a bare IPv6 address
91:         return v
92:     v = v.rstrip(".")
93:     return v if v and all(c.isalnum() or c in "-._" for c in v) else ""
```

```python
21: def exposed_without_key(host: str, api_key: str) -> bool:
22:     """True when the server listens beyond this PC without an API key."""
23:     return host not in LOOPBACK_NAMES and not api_key
```

Impact: host_name returns bare multi-colon values without checking they are IPv6 (a:b:c passes), accepts oversized and Unicode-digit ports, and allowed-host parsing uses the same function, so malformed names can be configured and then never match a real Host. exposed_without_key recognizes only localhost/127.0.0.1/::1, so binding 127.0.0.2 or [::1] prints the exposed-to-network warning and LAN addresses although it is loopback-only; binding '' (all interfaces) prints a loopback URL.

Suggested fix: Validate bare-colon values with ipaddress, cap port digits/value, and test loopback by address class rather than string equality.

## 45. [low] [correctness] Responses tools: duplicate names overwrite, unknown types silently skipped

Location: serve/api/responses.py:296-325

```python
296:     def add(tool, param, namespace=None, ns_description=""):
297:         kind = tool.get("type")
298:         name = tool.get("name")
299:         if not isinstance(name, str) or not name:
300:             raise ResponsesError("a tool needs a name", param + ".name")
301:         flat = f"{namespace}.{name}" if namespace else name
302:         description = tool.get("description")
303:         if description is not None and not isinstance(description, str):
304:             raise ResponsesError("tool description must be a string", param + ".description")
305:         description = description or ""
306:         if ns_description:
307:             description = ns_description + ("\n\n" + description if description else "")
308:         if kind == "function":
309:             params = tool.get("parameters")
310:             if params is not None and not isinstance(params, dict):
311:                 raise ResponsesError(f'tool "{name}": "parameters" must be an object (its JSON schema)',
312:                                      param + ".parameters")
313:             params = params or {"type": "object", "properties": {}}
314:         else:                                        # custom: free-form text, maybe in a grammar the model reads
315:             fmt = tool.get("format") or {}
316:             if isinstance(fmt, dict) and fmt.get("type") == "grammar" and fmt.get("definition"):
317:                 syntax = fmt.get("syntax", "")
318:                 defn = fmt["definition"]
319:                 if not isinstance(defn, str) or (syntax is not None and not isinstance(syntax, str)):
320:                     raise ResponsesError("custom tool grammar definition and syntax must be strings", param + ".format")
321:                 description += f"\n\nThe input must follow this {syntax or ''} grammar:\n{defn}"
322:             params = {"type": "object", "properties": {"input": {"type": "string", "description": "the raw input"}},
323:                       "required": ["input"]}
324:         tools.append({"name": flat, "description": description, "parameters": params})
325:         names[flat] = (namespace, name, kind)
```

Impact: Two tools with the same name both stay in the offered list while the name map keeps only the last, so a call to that name is attributed to the wrong schema. Unknown string tool types are silently treated as hosted tools and dropped, so a client typo produces a model that simply never calls the tool, with no 400. _arguments JSON parsing can also raise RecursionError on deeply nested arguments.

Suggested fix: Reject duplicate tool names and unknown tool types at validation (or warn in the response), matching the strictness elsewhere.

## 46. [low] [correctness] Frontend conversion silently drops or accepts malformed message shapes

Location: serve/frontend.py:217-253, serve/frontend.py:678-837

```python
217: def _parts_of(content):
218:     """The one form of message and tool result content in every API: a string without images or videos, else its list
219:     of text, image and video items. Documents become their text and page images first."""
220:     if isinstance(content, dict):
221:         content = [content]
222:     elif content is not None and not isinstance(content, (str, list)):
223:         raise ValueError("content must be a string, list, or object")
224:     if has_document(content):
225:         content = expand_documents(content)
226:     if not _has_image(content):
227:         return _text_of(content)
228:     items = []
229:     for part in content:
230:         if not isinstance(part, dict):
231:             continue
232:         if part.get("type") in IMAGE_PARTS:
233:             items.append({"type": "image", "source": _image_source(part)})
234:         elif part.get("type") in VIDEO_PARTS:
235:             items.append(_video_item(part))
236:         elif part.get("type") in ("text", "input_text", None) and "text" in part:
237:             text = part.get("text")
238:             if text is not None and not isinstance(text, str):
239:                 raise ValueError("content text must be a string")
240:             items.append({"type": "text", "text": text or ""})
241:     return items
242: 
243: 
244: def images_of(messages: list[dict]) -> list[str]:
245:     """The image sources of the conversation in prompt order."""
246:     return [item["source"] for m in messages if isinstance(m.get("content"), list)
247:             for item in m["content"] if item.get("type") == "image"]
248: 
249: 
250: def media_of(messages) -> list[dict]:
251:     """The image and video items of the conversation in prompt order, each with the role of its message."""
252:     return [dict(item, role=m.get("role")) for m in messages if isinstance(m.get("content"), list)
253:             for item in m["content"] if item.get("type") in ("image", "video")]
```

```python
678: def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
679:     """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
680:     messages = []
681:     for m in _object_list(req.get("messages"), "messages"):
682:         role = m.get("role")
683:         if not isinstance(role, str) or not role:
684:             raise ValueError("each message must have a string role")
685:         if role == "developer":
686:             role = "system"
687:         out = {"role": role, "content": _parts_of(m.get("content"))}
688:         if role == "tool":
689:             out["_call_id"] = m.get("tool_call_id")
690:         rc = m.get("reasoning_content")
691:         if rc is not None:
692:             if not isinstance(rc, str):
693:                 raise ValueError("reasoning_content must be a string")
694:             if rc:
695:                 out["reasoning_content"] = rc
696:         if m.get("tool_calls"):
697:             calls = []
698:             for c in _object_list(m["tool_calls"], "tool_calls"):
699:                 fn = c.get("function", c)
700:                 if not isinstance(fn, dict):
701:                     raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
702:                 args = fn.get("arguments")
703:                 if isinstance(args, str):               # the template needs a mapping
704:                     # a call the model left unparsable (cut off, unescaped) is history like any other: it goes to
705:                     # the template as written, beside the client's error result, so the model sees what it sent
706:                     try:
707:                         args = json.loads(args) if args.strip() else {}
708:                     except json.JSONDecodeError:
709:                         pass
710:                 calls.append(_checked_tool_call(
711:                     {"function": {"name": fn.get("name"), "arguments": args}, "_call_id": c.get("id")},
712:                     "each tool call"))
713:             out["tool_calls"] = calls
714:         messages.append(out)
715:     _order_chat_tool_results(messages)
716:     tools = [t.get("function", t) if t.get("type") == "function" else t
717:              for t in _tool_list(req.get("tools"), "function")] or None
718:     # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, reasoning_budget 0,
719:     # a "reasoning": {"enabled": false}), then chat_template_kwargs.reasoning_effort, "reasoning_effort" or
720:     # Responses-style "reasoning": {"effort": ...}, and last the level a reasoning_budget implies
721:     # (-1: the highest, N: as Anthropic's budget_tokens)
722:     reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
723:     template_kw = req.get("chat_template_kwargs")
724:     if template_kw is None:
725:         template_kw = {}
726:     elif not isinstance(template_kw, dict):
727:         raise ValueError("chat_template_kwargs must be an object")
728:     kwargs = {**llama_budget(req.get("reasoning_budget")),
729:               **effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"))}
730:     if reasoning.get("enabled") is False:                 # the generic off switch; true is the route's default
731:         kwargs["enable_thinking"] = False
732:     if req.get("enable_thinking") is False:               # the top-level switch (vLLM, DashScope); true is the default
733:         kwargs["enable_thinking"] = False
734:     if "reasoning_effort" in template_kw:
735:         kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
736:     # chat_template_kwargs.thinking is Qwen4's own name for enable_thinking and wins over it
737:     if "enable_thinking" in template_kw and "thinking" not in template_kw and not template_kw["enable_thinking"]:
738:         kwargs["enable_thinking"] = False
739:     elif "thinking" in template_kw and not template_kw["thinking"]:
740:         kwargs["enable_thinking"] = False
741:     if kwargs.get("enable_thinking") is False:
742:         kwargs = {"enable_thinking": False}
743:     kwargs.update(preserve_kwargs(template_kw.get("preserve_reasoning")))
744:     return _late_system_to_user(messages), tools, kwargs
745: 
746: 
747: BILLING_HEADER = "x-anthropic-billing-header:"
748: 
749: 
750: def pin_billing_stamp(system: str) -> str:
751:     """Pin Claude Code's per-request billing stamp to f's. The header at the start of its system prompt carries a
752:     `cch=` value that changes on every request and a `cc_version` 4th part that changes on every session; left alone
753:     they change the prompt ahead of the cached prefix. Only a header at the very start of the system text is
754:     touched, and only inside its first 160 characters."""
755:     if not system.startswith(BILLING_HEADER):
756:         return system
757:     s = list(system)
758:     cch = system.find("cch=", len(BILLING_HEADER))
759:     if 0 <= cch <= 160:
760:         v, end = cch + 4, system.find(";", cch + 4)
761:         if end > v and end - v <= 16:
762:             s[v:end] = "f" * (end - v)
763:     cv = system.find("cc_version=")
764:     if 0 <= cv <= 160:
765:         v, end = cv + len("cc_version="), system.find(";", cv)
766:         if v < end and end - v <= 64:
767:             parts = system[v:end].split(".")
768:             if len(parts) > 3:
769:                 tail = v + len(".".join(parts[:3])) + 1
770:                 s[tail:end] = "f" * (end - tail)
771:     return "".join(s)
772: 
773: 
774: def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
775:     """Anthropic Messages -> (template messages, tools, kwargs). `think_unasked`: a request that asks nothing about
776:     thinking gets the template default; False renders it without thinking."""
777:     messages = []
778:     system = req.get("system")
779:     if system:
780:         system = _parts_of(system)
781:         messages.append({"role": "system", "content": pin_billing_stamp(system) if isinstance(system, str) else system})
782:     for m in _object_list(req.get("messages"), "messages"):
783:         role = m.get("role")
784:         if not isinstance(role, str) or not role:
785:             raise ValueError("each message must have a string role")
786:         content = m.get("content")
787:         if isinstance(content, str):
788:             messages.append({"role": role, "content": content})
789:             continue
790:         if content is None:
791:             content = []
792:         elif isinstance(content, dict):
793:             content = [content]
794:         elif not isinstance(content, list):
795:             raise ValueError("message content must be a string, list, or object")
796:         parts, reasoning, calls = [], [], []
797:         for block in content:
798:             if not isinstance(block, dict):
799:                 raise ValueError("message content blocks must be objects")
800:             kind = block.get("type")
801:             if kind in ("text", "input_text", None) or kind in IMAGE_PARTS or kind in VIDEO_PARTS or kind == "document":
802:                 parts.append(block)
803:             elif kind == "thinking":
804:                 thought = block.get("thinking")
805:                 if thought is not None and not isinstance(thought, str):
806:                     raise ValueError("thinking block must have a string thinking field")
807:                 reasoning.append(thought or "")
808:             elif kind == "tool_use":
809:                 calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}},
810:                               "_call_id": block.get("id")})
811:             elif kind == "tool_result":
812:                 messages.append({"role": "tool", "content": _parts_of(block.get("content")),
813:                                  "_call_id": block.get("tool_use_id")})
814:         if parts or calls or reasoning:
815:             out = {"role": role, "content": _parts_of(parts)}
816:             if reasoning:
817:                 out["reasoning_content"] = "".join(reasoning)
818:             if calls:
819:                 out["tool_calls"] = [_checked_tool_call(c, "tool_use block") for c in calls]
820:             messages.append(out)
821:     tools = [{"name": t["name"], "description": t.get("description") or "", "parameters": t.get("input_schema") or {}}
822:              for t in _tool_list(req.get("tools"), None)] or None
823:     kwargs = {}
824:     # "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
825:     thinking = req.get("thinking")
826:     effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
827:     if isinstance(thinking, dict) and thinking.get("type") == "disabled":
828:         kwargs["enable_thinking"] = False
829:     elif effort:
830:         kwargs.update(effort_kwargs(effort))
831:     elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
832:         kwargs.update(budget_effort(thinking["budget_tokens"]))
833:     elif thinking is None and not (req.get("reasoning_budget_tokens") or req.get("thinking_budget_tokens")) and not think_unasked:
834:         # opt-in thinking: short helper calls that ask for none would otherwise spend their tokens thinking
835:         kwargs["enable_thinking"] = False
836:     _order_chat_tool_results(messages)
837:     return _late_system_to_user(messages), tools, kwargs
```

Impact: _parts_of drops unknown/non-dict content parts, _image_source can return non-string URLs, Anthropic base64 media type/data are interpolated without type validation, arbitrary non-empty roles and empty message lists are accepted, and unknown Anthropic blocks vanish. The model then answers a different conversation than the client sent, with no error — hard to debug and a quiet correctness/security boundary (dropped system/tool parts).

Suggested fix: Validate part/block types and roles at conversion, 400 on unknown shapes (or collect and report drops).

## 47. [low] [performance] UI-state worker wakes streamers every second and retries errors without backoff

Location: serve/util/ui_state.py:39-59

```python
39:     def _run(self):
40:         previous, deadline, last_error = None, 0, None
41:         while not self.stop.is_set():
42:             try:
43:                 key = self._key()
44:                 if key != previous or time.monotonic() >= deadline:
45:                     data = self.router.metrics(self.router.shown(), include_slots=True) if self.router.services \
46:                         else self.router.starting_frame()
47:                     frame = b"event: state\ndata: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"
48:                     with self.cv:
49:                         self.frame = frame
50:                         self.version += 1
51:                         self.cv.notify_all()
52:                     previous, deadline = key, time.monotonic() + 1
53:                 last_error = None
54:             except Exception as e:
55:                 err = (type(e), str(e))
56:                 if err != last_error:
57:                     print(f"[server] warning: UI state update failed ({str(e) or type(e).__name__})", flush=True)
58:                     last_error = err
59:             self.stop.wait(.1)
```

Impact: The worker increments the version about once per second even when nothing changed, so every /api/state/stream client wakes and re-renders constantly; on exception it retries every 0.1 s with deduplicated printing but no backoff, spinning a thread during a persistent failure. _key reads service fields with only partial locking.

Suggested fix: Only bump/notify when the key changes; back off exponentially on repeated errors.

## 48. [low] [correctness] tokenizer_of does not validate vocab indices

Location: serve/server.py:296-308

```python
296: def tokenizer_of(files: dict):
297:     """The tokenizer the files describe: the byte one for none."""
298:     if "vocab.json" not in files:
299:         return ByteTokenizer()
300:     import tokenizer as ST
301:     vocab = json.loads(files["vocab.json"].decode("utf-8"))
302:     tokens = [None] * len(vocab)
303:     for t, i in vocab.items():
304:         tokens[i] = t
305:     merges = merge_lines(files["merges.txt"])
306:     types = json.loads(files["token_type.json"])
307:     pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
308:     return ST.Tokenizer(tokens, merges, types, pre=pre)
```

Impact: Vocab ids from the model pack index tokens[i] unchecked: a negative id wraps, a huge id raises IndexError inside the Lazy at first request (500s instead of a startup refusal), duplicates leave None holes that later crash encoding. The pack is operator-supplied, so this is robustness, not a client boundary.

Suggested fix: Validate ids are a permutation of range(len(vocab)) when building, and fail the model at registration.

## 49. [low] [dead-code] /v1/images/generations can never succeed: no generate_image anywhere

Location: serve/api/images.py:123-128, serve/handler.py:1043-1044

```python
123: def handle_images_generation(svc: Any, req: dict[str, Any]) -> dict[str, Any]:
124:     """Execute `/v1/images/generations` against `svc` and return OpenAI-formatted JSON."""
125:     params = validate_images_request(req)
126:     generate_fn = getattr(svc, "generate_image", None)
127:     if generate_fn is None:
128:         raise ValueError("loaded model does not support image generation")
```

```python
1043:                     elif path == "/v1/images/generations":
1044:                         self._json(200, handle_images_generation(self.svc, req))
```

Impact: handle_images_generation looks up svc.generate_image, which no Service or engine class in serve/ defines, so every valid request 400s with 'loaded model does not support image generation' — after validation that itself accepts NaN guidance_scale (images.py:81-83) and unbounded seed/prompt. The route also bypasses _take_turn/svc.load(), unlike embeddings/audio, so if a hook appears it will race swaps/unloads. Either wire it up or return 501 like other unimplemented families.

Suggested fix: Return 501 via unimplemented_family until a backend exists; when adding one, take a turn and load first, and bound guidance/seed/prompt.

## 50. [low] [correctness] Audio speech: unbounded hook output, unvalidated WAV fields

Location: serve/api/audio.py:27-52, serve/api/audio.py:120-140

```python
27: def wav_header(
28:     sample_rate: int = SAMPLE_RATE,
29:     channels: int = CHANNELS,
30:     bits_per_sample: int = BITS_PER_SAMPLE,
31:     data_bytes: int = 0,
32: ) -> bytes:
33:     """Build a 44-byte little-endian RIFF/WAVE header (use 0xFFFFFFFF for streaming)."""
34:     block_align = channels * (bits_per_sample // 8)
35:     byte_rate = sample_rate * block_align
36:     riff_size = 0xFFFFFFFF if data_bytes == 0xFFFFFFFF else min(0xFFFFFFFF, 36 + data_bytes)
37:     return struct.pack(
38:         "<4sI4s4sIHHIIHH4sI",
39:         b"RIFF",
40:         riff_size,
41:         b"WAVE",
42:         b"fmt ",
43:         16,
44:         1,  # PCM
45:         channels,
46:         sample_rate,
47:         byte_rate,
48:         block_align,
49:         bits_per_sample,
50:         b"data",
51:         data_bytes,
52:     )
```

```python
120: 
121: 
122: def _synthesize_pcm_chunks(svc, parsed: dict, cancel: threading.Event | None) -> Iterator[bytes]:
123:     """Yield raw PCM16 byte chunks from the service/engine or a fallback token-driven frame."""
124:     hook = getattr(svc, "synthesize_speech", None) or getattr(getattr(svc, "engine", None), "synthesize_speech", None)
125:     if callable(hook):
126:         yield from hook(
127:             parsed["input"],
128:             voice=parsed["voice"],
129:             speed=parsed["speed"],
130:             cancel=cancel,
131:         )
132:         return
133: 
134:     prompt = f"{parsed['voice']}: {parsed['input']}"
135:     ids = svc.tok.encode(prompt, parse_special=True)
136:     if cancel is None:
137:         cancel = threading.Event()
138:     engine = getattr(svc, "engine", None)
139:     if engine is not None and hasattr(engine, "generate"):
140:         # Drain engine generation so MockEngine / real engines participate in the request lifecycle.
```

Impact: collect_speech joins hook output with no size cap, wav_header packs sample_rate/channels/bits/data_bytes without range checks (struct.error on overflow, wrong header on negative), and pcm16_from_floats requires len(samples) so a generator hook fails. Internal-hook robustness; the client-visible part is an unbounded response body.

Suggested fix: Cap collected bytes, validate header fields, and accept iterables in pcm16_from_floats.

## 51. [low] [concurrency] Concurrent vram() calls can return each other's result

Location: serve/service.py:555-581

```python
555:     def vram(self, reserve_mib: int | None) -> dict:
556:         """POST /v1/vram: keep `reserve_mib` of VRAM free (None: the starting reserve). Applied now when no request
557:         runs; otherwise queued ({"status": "pending"}), replacing an earlier queued one, and applied when the running
558:         requests have finished: requests arriving meanwhile wait, so a steady load cannot hold it off. Needs
559:         --vram-elastic; an unloaded engine applies it on load."""
560:         if not hasattr(self.engine, "vram"):
561:             raise ValueError("this engine cannot resize its VRAM use")
562:         mine = {"reserve_mib": reserve_mib}
563:         with self.vram_cv:
564:             replaced = self.vram_queued is not None
565:             self.vram_queued = mine
566:         out = self._apply_vram(0)
567:         if out is not None:
568:             return out
569:         with self.vram_cv:
570:             if self.vram_queued is None:                # the worker got there first
571:                 if "error" in mine:
572:                     raise mine["error"]
573:                 if "result" in mine:
574:                     return mine["result"]
575:                 if self.stopping.is_set():
576:                     raise EngineDied("the server is stopping")
577:                 return {"status": "ok", **(self.vram_applied or {})}
578:             if self.vram_worker is None:
579:                 self.vram_worker = threading.Thread(target=self._vram_worker, daemon=True)
580:                 self.vram_worker.start()
581:             return {"status": "pending", "reserve_mib": self.vram_queued["reserve_mib"], "replaced": replaced}
```

Impact: vram() replaces vram_queued unconditionally; if two calls race, the first caller's _apply_vram may apply the second caller's job and return its result, and the replaced caller can be told 'pending' for a job that will never run as theirs. Reserve changes are operator actions, so impact is confusion, not corruption.

Suggested fix: Serialize vram() callers or tag jobs with an owner and only return that job's outcome.

## 52. [low] [correctness] Idle-sleep thread ignores stopping and most errors

Location: serve/service.py:938-944

```python
938:         def loop():
939:             while True:
940:                 time.sleep(max(1.0, min(30.0, self.idle_sleep_s / 4)))
941:                 try:
942:                     self.sleep(idle_for=self.idle_sleep_s)
943:                 except EngineDied as e:                 # the next request starts it again
944:                     print(f"[server] warning: idle sleep failed ({e})", flush=True)
```

Impact: start_idle_sleep's loop is while True with no stopping check (unlike idle-unload), and only EngineDied is caught: another exception kills the thread silently and idle sleep stops working; during shutdown it can also race engine close. Negative idle_sleep_s makes it act immediately (see config bounds finding).

Suggested fix: Check stopping each iteration and catch/log other exceptions with backoff.

## 53. [info] [error-handling] Startup registry wait can report 'starting' after done — unverified, needs race test

Location: serve/startup.py:90-105

```python
90:     def wait(self, name, timeout: float = REGISTER_WAIT_S) -> tuple[str, Slot | None]:
91:         """Wait for the slot that answers to `name` to leave `starting`; a name no slot has yet, or none, waits for them
92:         all (the real name of a model without an alias is known only once its file is read). (outcome, slot): `ready`,
93:         `failed` or `starting` (the wait ran out); `unknown` for a name that no slot has once all are done."""
94:         end = time.monotonic() + timeout
95:         with self.cv:
96:             while True:
97:                 slot = self.slot_for(name)
98:                 if slot is not None and slot.state != STARTING:
99:                     return slot.state, slot
100:                 if self.done:
101:                     return ("unknown", None) if slot is None else (slot.state, slot)
102:                 left = end - time.monotonic()
103:                 if left <= 0:
104:                     return STARTING, slot
105:                 self.cv.wait(left)
```

Impact: wait() can return a 'starting' slot even when registration is done, if a slot somehow remains in starting state; placeholder/status read slot fields without consistently holding the condition lock. Whether the invariant can actually break depends on registration ordering in server.py.

Suggested fix: Unverified — needs a test that registers models with one failing late while polling wait()/status() concurrently, asserting no 'starting' answer after finish/abort.

## 54. [info] [dead-code] run_raw records no Prometheus stats; run/run_raw duplicate queue and accounting logic

Location: serve/service.py:2319-2325, serve/service.py:2570-2593

```python
2319:                             account.prom.record(
2320:                                 finish=finish,
2321:                                 ttft_s=(ft - arrived) if ft else None,
2322:                                 duration_s=now_done - arrived,
2323:                                 decode_ms=last.get("decode_ms"), output_tokens=n,
2324:                                 drafts_offered=last.get("drafts_offered"), drafts_accepted=last.get("drafts_accepted"),
2325:                             )
```

```python
2570:                 finally:
2571:                     with self.status_lock:
2572:                         if st.get("busy"):
2573:                             last = dict(getattr(self.engine, "last", {}) or {}) \
2574:                                 if getattr(self.engine, "last", None) is not engine_last0 else {}
2575:                             if reused0 is not None and last.get("reused") is not None:
2576:                                 last["reused"] = reused0
2577:                                 if prompt_ms0 is not None:
2578:                                     last["prompt_ms"] = prompt_ms0
2579:                             started = st.get("started", time.time())
2580:                             hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
2581:                             routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
2582:                             pcie_share = round(last["offloaded"] / routed, 3) \
2583:                                 if last.get("offloaded") is not None and routed else None
2584:                             ssd_share = round(last["file_reads"] / routed, 3) \
2585:                                 if last.get("file_reads") and routed else None
2586:                             seen = prompt_tokens_seen(len(ids), last)
2587:                             account = self.accounting
2588:                             account.requests_done += 1
2589:                             for key, add in (("prompt", seen), ("reused", last.get("reused") or 0), ("written", n),
2590:                                              ("prompt_ms", last.get("prompt_ms") or 0.0),
2591:                                              ("decode_ms", last.get("decode_ms") or 0.0)):
2592:                                 account.totals[key] += add
2593:                             account._save_totals()
```

Impact: Only run() calls prom.record; completions/Kobold traffic is invisible in latency/finish histograms. The two paths duplicate ~150 lines of queueing, status and accounting, and they have already drifted (this omission, tail lengths, prom).

Suggested fix: Extract the shared turn/accounting helper; record prom stats on both paths.

## 55. [info] [performance] raw_ids accumulates every generated id though only --debug reads it

Location: serve/service.py:1750, serve/service.py:2354-2355

```python
1750:         raw_ids = []                                    # every generated id (--debug)
```

```python
2354:                             if DEBUG and raw_ids:
2355:                                 print(f"[server] raw: {self.tok.decode(raw_ids)!r}", flush=True)
```

Impact: Every chat request appends each generated token id to raw_ids for the whole reply, bounded only by the output cap (context-sized). Only the DEBUG print reads it.

Suggested fix: Append only when DEBUG is on.

## 56. [info] [concurrency] Lazy: factory failure retries; re-entrant factory deadlocks

Location: serve/util/lazy.py:11-18

```python
11:     def get(self):
12:         if not self._done:
13:             with self._lock:
14:                 if not self._done:
15:                     self._value = self._make()
16:                     self._done = True
17:                     self._make = None
18:         return self._value
```

Impact: If the factory raises, the next get() retries from scratch (a permanently broken tokenizer/template re-fails per request, with full traceback cost each time), and a factory that calls get() on itself deadlocks on the non-reentrant lock.

Suggested fix: Cache the failure (re-raise the same error) or document retry; use an RLock with a building flag that raises on re-entry.

## 57. [info] [correctness] ModelCache.add does not enforce its budget

Location: serve/parking.py:14-30

```python
14:     def __init__(self, budget_mib: int):
15:         if budget_mib < 1:
16:             raise ValueError("the model cache budget must be at least 1 MiB")
17:         self.budget_mib = budget_mib
18:         self._held: collections.OrderedDict[object, int] = collections.OrderedDict()
19: 
20:     def __contains__(self, key) -> bool:
21:         return key in self._held
22: 
23:     def __len__(self) -> int:
24:         return len(self._held)
25: 
26:     def total_mib(self) -> int:
27:         return sum(self._held.values())
28: 
29:     def held_mib(self, key) -> int:
30:         return self._held[key]
```

Impact: add() clamps negative MiB to 0 and stores without checking budget_mib; enforcement lives entirely in router._park. held_mib/take raise KeyError for absent keys, so a caller that races prune() crashes the swap path (see router worker finding).

Suggested fix: Enforce or assert the budget in add(); make take/held_mib total (return None/0).

## 58. [info] [security] Non-HTTP(S) Origin schemes are trusted by construction

Location: serve/security.py:159-175

```python
159: def origin_allowed(origin: str, host, names, origins=()) -> bool:
160:     """Whether an Origin may use the model without an API key: this server's own page, a known name on any port,
161:     or a listed origin. Unlike the Host check no IP passes on trust, and "null" fails (any site can send it);
162:     non-http(s) schemes pass since no web site can send them."""
163:     origin = (origin or "").strip().rstrip("/")
164:     origin_low = origin.lower()
165:     if any(o == "*" or origin_low == o.strip().rstrip("/").lower() for o in origins):             # "*": every page
166:         return True
167:     scheme, sep, rest = origin_low.partition("://")
168:     if not sep or not scheme:
169:         return False
170:     if scheme not in ("http", "https"):
171:         return True
172:     if host and rest == host.strip().lower():
173:         return True
174:     name = host_name(rest)
175:     return bool(name) and (name in LOOPBACK_NAMES or name.endswith(".localhost") or _name_in(name, names))
```

Impact: origin_allowed accepts any Origin whose scheme is not http/https, on the rationale that websites cannot send those. Browser extensions and custom-scheme apps can, so they bypass the foreign-page guard without a key. Deliberate trade-off, but it should be a documented, opt-out-able choice rather than a silent one.

Suggested fix: Document the trust assumption; consider an option to require http/https origins.

## 59. [info] [correctness] Disconnect watcher consumes pipelined/post-request bytes

Location: serve/handler.py:549-560

```python
549:         def _watch_client(self, cancel: threading.Event) -> None:
550:             """Cancel the request when its client hangs up. Uses a socketpair to wake on done/cancel without polling."""
551:             done = self.watch_done = WakeEvent()
552:             sock = self.connection
553: 
554:             def watch():
555:                 wake_r = wake_w = None
556:                 detach_done = detach_cancel = None
557:                 try:
558:                     wake_r, wake_w = socket.socketpair()
559:                     def wake():
560:                         try:
```

Impact: The watcher recv()s up to 64 KiB from the client socket to detect hang-up, discarding whatever arrives. With HTTP/1.0 and close-after-response this is mostly moot, but a client that pipelines a second request on the same connection (some proxies do) loses it silently. Each watched request also costs a thread and a socketpair.

Suggested fix: Peek with MSG_PEEK instead of consuming, or only watch for POLLRDHUP via select.

## 60. [info] [performance] OutputParser scan tail grows by string concatenation

Location: serve/frontend.py:1847-1848

```python
1847:                     elif self._scan_tail is not None:
1848:                         self._scan_tail += delta
```

Impact: While a tool call header streams without its closing '>', _scan_tail += delta copies the accumulated tail per token: quadratic in header length. Bounded in practice by tool-name length the model emits, but a model looping in a call header makes the parser the bottleneck.

Suggested fix: Accumulate tail parts in a list and join on scan, as _call_parts already does.

## 61. [info] [security] metrics() merges engine info wholesale into the reply

Location: serve/service.py:1191-1197

```python
1191:         info = dict(getattr(self.engine, "info", {}) or {})
1192:         experts_total = info.get("spill_total")          # every routed (layer, expert) pair, on the SSD or not
1193:         spill = spill_of(info)
1194:         cards, l3 = engine_facts(info)
1195:         # a start under way reads 0; the last READY's context stands in until the new one arrives
1196:         engine = {"model": self.model, "max_context": self.engine.max_context or getattr(self.engine, "known_ctx", 0), **info,
1197:                   "spill": spill, "expert_total": experts_total if isinstance(experts_total, int) else None}
```

Impact: Whatever the engine reports in info (paths, flags, build details) is returned to authorized /metrics callers, and the same dict feeds Prometheus labels. Authorized-only, but the console/monitor surface is broader than the generation API's audience in shared-key deployments.

Suggested fix: Allowlist engine info keys for the API reply.

## 62. [info] [correctness] check_models compares conversation folders as strings

Location: serve/server.py:487-492

```python
487:         for replica in pools.get(svc, [svc]):
488:             args = getattr(replica.engine, "spawn", (None, []))[1]
489:             where = flag_value(args, "--conversation-cache-dir")
490:             if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
491:                     folders.setdefault(where, svc.model) != svc.model:
492:                 raise ModelError(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")
```

Impact: Two models sharing one conversation-cache folder via different relative paths, symlinks or case variants are not detected, defeating the per-model budget isolation the check exists for (same shape as the totals-file check, which compares resolved paths).

Suggested fix: Compare resolved absolute paths (os.path.realpath) for folder identity.
