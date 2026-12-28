# Batch 1b review: serve/engine + serve/models — per-function inventory

Scope: every function in `docs/codegraph/functions.jsonl` with subsystem `serve/engine` (318) or `serve/models` (263), read line by line in the working tree (branch `bot/muse/codegraph-security-review`; task said dev — the checkout was already on this branch and was not switched, read-only). Static review only; nothing was built or run. Prior findings in `SECURITY-REVIEW.md` are cross-referenced, not repeated (see F45/F46 in the findings file).

Format per function: name (lines) — signature; what it does (docstring first sentence where present, else derived from body); side effects; verdict. `ok` = no issue found in this pass. Finding ids refer to `serve-engine-models-findings.md`.


## serve/engine/console.py (19 functions, 390 lines)

- `parse_xslot` (serve/engine/console.py:37-47) — `def parse_xslot(line: str)`; An XSLOT line as (slot, counts); None when it is not one. Side effects: none apparent. Verdict: see F12.
- `parse_xmap` (serve/engine/console.py:53-65) — `def parse_xmap(line: str)`; An XMAP line as (kind, total, homes, routed); None when it is not one. Side effects: none apparent. Verdict: ok.
- `parse_xgap` (serve/engine/console.py:68-106) — `def parse_xgap(line: str)`; An XGAP line as its fields, the times still the engine's steady ms; None when it is not one, a field does not parse or a known counts name is repeated or missing. Side effects: none apparent. Verdict: see F29.
- `ConsoleLines.__init__` (serve/engine/console.py:113-124) — `def __init__(self, clock=time.time)`; no docstring; calls Lock Side effects: mutates self, threading. Verdict: ok.
- `ConsoleLines.feed` (serve/engine/console.py:126-144) — `def feed(self, line: str)`; Take an XSLOT, XMAP or XGAP line; False for any other line. Side effects: mutates self. Verdict: ok.
- `ConsoleLines._slot` (serve/engine/console.py:146-182) — `def _slot(self, b: int, c: dict, now: float)`; no docstring; calls get, setdefault, enumerate, append, deque, any Side effects: mutates self. Verdict: ok.
- `ConsoleLines._map` (serve/engine/console.py:184-196) — `def _map(self, kind: str, total: int, homes: list[int], routed: list[int], now: float)`; no docstring; calls append, min, deque, len, max, zip Side effects: mutates self. Verdict: ok.
- `ConsoleLines.slot` (serve/engine/console.py:198-223) — `def slot(self, b: int, since: float | None=None)`; Slot `b`'s console fields: acceptance by draft position and its own expert split over the request that started at `since` (a request may take several engine runs: theirs added up; None: the last run), tokens per windo... Side effects: none apparent. Verdict: ok.
- `ConsoleLines._hit` (serve/engine/console.py:226-242) — `def _hit(c: dict, deltas: list, now: float)`; no docstring; calls round, update, len, sum Side effects: none apparent. Verdict: ok.
- `ConsoleLines.expert_map` (serve/engine/console.py:244-267) — `def expert_map(self)`; The map's sample: each expert's home, its lookups a second lately and a count of its recent lookups that fades by DECAY a second; None before the first XMAP line. Side effects: none apparent. Verdict: ok.
- `ConsoleLines.prom_totals` (serve/engine/console.py:269-275) — `def prom_totals(self)`; Cumulative expert lookup tiers and per-position draft acceptance since the engine started. Side effects: none apparent. Verdict: ok.
- `ConsoleLines.gaps` (serve/engine/console.py:277-294) — `def gaps(self)`; The decode-gap warnings of the latest XGAP, its steady-clock times placed on the server's clock with the receive time r as `epoch(t_ms) = r - (now_ms - t_ms) / 1000`; card is None: this engine does not say which card ... Side effects: none apparent. Verdict: ok.
- `ConsoleLines.gaps.epoch` (serve/engine/console.py:286-287) — `def epoch(t_ms: int)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `norm_bus` (serve/engine/console.py:297-300) — `def norm_bus(bus)`; A PCI address as domain:bus:device.function in plain hex, so NVML's and CUDA's spellings compare equal. Side effects: none apparent. Verdict: ok.
- `parse_cards` (serve/engine/console.py:303-316) — `def parse_cards(words)`; INFO cards=<bus>/<expert slots>/<GB/s or ->/<expert MiB>/<KV MiB or ->;... Side effects: none apparent. Verdict: ok.
- `parse_peer_slots` (serve/engine/console.py:319-332) — `def parse_peer_slots(words)`; The peer tiers' slot state and cumulative promotion-refill skips at the request boundary. Side effects: none apparent. Verdict: ok.
- `parse_l3` (serve/engine/console.py:335-346) — `def parse_l3(words)`; INFO cpu_l3=0-7,16-23;8-15,24-31 as the logical processors of each L3 cache. Side effects: none apparent. Verdict: see F13.
- `engine_facts` (serve/engine/console.py:349-359) — `def engine_facts(info: dict)`; Takes the per-card and CPU words out of the engine's INFO facts; with cards, the engine's expert slots are their sum, the one count every view shows. Side effects: none apparent. Verdict: ok.
- `hardware_view` (serve/engine/console.py:362-390) — `def hardware_view(now: dict, static: dict, info: dict, cards: dict, l3: list[list[int]])`; The sampler's reading with what needs the engine: each card's experts, measured link and VRAM split (the expert slots, the KV cache when the engine says, and the rest of what is in use: weights, workspaces, other proc... Side effects: none apparent. Verdict: ok.

## serve/engine/errors.py (2 functions, 75 lines)

- `split_err` (serve/engine/errors.py:8-21) — `def split_err(text: str)`; (code, fields, message) of an ERR text (the line without `ERR `): the code and integer fields of a coded error, else (None, {}, text). Side effects: none apparent. Verdict: see F19.
- `EngineStartError.__init__` (serve/engine/errors.py:31-33) — `def __init__(self, message: str, log: str | None=None)`; no docstring; calls __init__, super Side effects: mutates self. Verdict: ok.

## serve/engine/flags.py (2 functions, 13 lines)

- `flag_index` (serve/engine/flags.py:5-7) — `def flag_index(words: list[str], flag: str)`; The index of the last `flag` in `words` (the engine's parser lets a later one win), or None. Side effects: none apparent. Verdict: ok.
- `flag_value` (serve/engine/flags.py:10-13) — `def flag_value(words: list[str], flag: str)`; The word after the last `flag`; None when absent or when no word follows. Side effects: none apparent. Verdict: ok.

## serve/engine/image_source.py (42 functions, 589 lines)

- `Kind.max_bytes` (serve/engine/image_source.py:68-69) — `def max_bytes(self)`; no docstring; calls globals Side effects: none apparent. Verdict: ok.
- `ImageRefused.__init__` (serve/engine/image_source.py:91-93) — `def __init__(self, message: str, log_line: str)`; no docstring; calls __init__, super Side effects: mutates self. Verdict: ok.
- `shown` (serve/engine/image_source.py:96-98) — `def shown(text)`; Client-named text as one safe, short line: no line ends or terminal escapes get through. Side effects: none apparent. Verdict: ok.
- `parse_url_host` (serve/engine/image_source.py:101-113) — `def parse_url_host(text: str)`; A --image-url-host entry, HOST or HOST:PORT ([ADDR] for IPv6), as (host, port). Side effects: raises. Verdict: ok.
- `image_sources_of` (serve/engine/image_source.py:116-125) — `def image_sources_of(hosts=(), dirs=(), remote_only: bool=False)`; The operator's settings: --image-url-host, --image-dir, --image-remote-only. Side effects: raises. Verdict: ok.
- `_canonical_host` (serve/engine/image_source.py:128-132) — `def _canonical_host(host: str)`; no docstring; calls str, ip_address Side effects: none apparent. Verdict: ok.
- `is_public_address` (serve/engine/image_source.py:135-143) — `def is_public_address(text: str)`; An address on the public internet, by this module's own tables, so the answer is the same on every Python. Side effects: none apparent. Verdict: ok.
- `_refused` (serve/engine/image_source.py:146-149) — `def _refused(allowed: ImageSources, what: str, detail: str='')`; no docstring; calls get, ImageRefused, rstrip, shown Side effects: none apparent. Verdict: ok.
- `_failed` (serve/engine/image_source.py:152-153) — `def _failed(allowed: ImageSources, message: str, detail: str='')`; no docstring; calls ImageRefused, rstrip, shown Side effects: none apparent. Verdict: ok.
- `_local_failed` (serve/engine/image_source.py:156-160) — `def _local_failed(allowed: ImageSources, message: str, source: str, reason: str='')`; A local client's specific error: it names the source and the reason. Side effects: none apparent. Verdict: ok.
- `_url_host` (serve/engine/image_source.py:163-168) — `def _url_host(source: str)`; The host of a URL, for the log: never its credentials, path or query. Side effects: none apparent. Verdict: ok.
- `_read_data` (serve/engine/image_source.py:172-186) — `def _read_data(source: str, kind: Kind=IMAGE)`; no docstring; calls partition, translate, ValueError, lower, len, b64decode Side effects: raises. Verdict: see F16.
- `file_url_path` (serve/engine/image_source.py:190-204) — `def file_url_path(source: str, windows: bool=os.name == 'nt', relative: bool=False, decode: bool=True)`; The path of a file: URL. Side effects: raises. Verdict: ok.
- `windows_path_refused` (serve/engine/image_source.py:207-219) — `def windows_path_refused(path: str)`; Forms a remote request may not name on Windows: anything but a plain `C:\...` path. Side effects: none apparent. Verdict: ok.
- `_read_handle` (serve/engine/image_source.py:222-238) — `def _read_handle(fd: int, limit: int)`; The bytes of an open regular file, at most the cap; the handle is closed. Side effects: raises. Verdict: ok.
- `_open_flags` (serve/engine/image_source.py:241-244) — `def _open_flags()`; no docstring; calls getattr Side effects: none apparent. Verdict: ok.
- `_read_local_file` (serve/engine/image_source.py:247-266) — `def _read_local_file(source: str, allowed: ImageSources, kind: Kind=IMAGE)`; no docstring; calls lower, file_url_path, ValueError, _read_handle, S_ISREG, _local_failed Side effects: file I/O, raises. Verdict: ok.
- `_within` (serve/engine/image_source.py:269-271) — `def _within(path: str, root: str)`; no docstring; calls normcase, startswith, rstrip Side effects: none apparent. Verdict: ok.
- `_open_under` (serve/engine/image_source.py:274-299) — `def _open_under(root: str, real: str)`; Open `real`, a path with no symlinks below `root`, so that a component swapped for a symlink after the check is refused. Side effects: file I/O, raises. Verdict: ok.
- `_read_allowed_file` (serve/engine/image_source.py:302-324) — `def _read_allowed_file(source: str, allowed: ImageSources, windows: bool=os.name == 'nt', kind: Kind=IMAGE)`; A file a remote request names: it must resolve under an --image-dir. Side effects: raises. Verdict: ok.
- `_Watch.__init__` (serve/engine/image_source.py:332-333) — `def __init__(self)`; no docstring; calls Lock Side effects: mutates self, threading. Verdict: ok.
- `_Watch.add` (serve/engine/image_source.py:335-341) — `def add(self, sock: socket.socket)`; no docstring; calls dup, _end, append Side effects: network. Verdict: ok.
- `_Watch.close` (serve/engine/image_source.py:343-348) — `def close(self)`; no docstring; calls _end Side effects: mutates self. Verdict: ok.
- `_Watch._end` (serve/engine/image_source.py:351-354) — `def _end(sock: socket.socket)`; no docstring; calls close, suppress, shutdown Side effects: network. Verdict: ok.
- `_Watched.do_open` (serve/engine/image_source.py:361-372) — `def do_open(self, http_class, req, **kw)`; no docstring; calls do_open, http_class, create, add, super Side effects: none apparent. Verdict: ok.
- `_Watched.do_open.make` (serve/engine/image_source.py:362-371) — `def make(host, **args)`; no docstring; calls http_class, create, add Side effects: none apparent. Verdict: ok.
- `_Watched.do_open.make.watched` (serve/engine/image_source.py:366-369) — `def watched(*a, **k)`; no docstring; calls create, add Side effects: none apparent. Verdict: ok.
- `_read_response` (serve/engine/image_source.py:383-395) — `def _read_response(r, limit: int)`; The response's bytes up to the cap. Side effects: raises. Verdict: ok.
- `_read_local_url` (serve/engine/image_source.py:398-413) — `def _read_local_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind=IMAGE)`; no docstring; calls Request, _WatchedHTTP, _WatchedHTTPS, open, _read_response, _local_failed Side effects: file I/O, raises. Verdict: see F17.
- `_resolve` (serve/engine/image_source.py:416-419) — `def _resolve(host: str, port: int)`; The name's addresses, each once, in the resolver's order. Side effects: network. Verdict: ok.
- `_connect` (serve/engine/image_source.py:422-432) — `def _connect(ip: str, port: int, timeout: float)`; A TCP connection to exactly this address; no name lookup happens here. Side effects: network, raises. Verdict: ok.
- `_tls_context` (serve/engine/image_source.py:435-436) — `def _tls_context()`; no docstring; calls create_default_context Side effects: none apparent. Verdict: ok.
- `_PinnedConnection.__init__` (serve/engine/image_source.py:443-446) — `def __init__(self, host: str, port: int, addresses: list[str], tls: ssl.SSLContext | None, timeout: float, watch: _Watch)`; no docstring; calls __init__, super Side effects: mutates self. Verdict: ok.
- `_PinnedConnection.connect` (serve/engine/image_source.py:448-467) — `def connect(self)`; no docstring; calls OSError, monotonic, add, TimeoutError, _connect, wrap_socket Side effects: mutates self, network, raises. Verdict: ok.
- `_PinnedHandler.__init__` (serve/engine/image_source.py:471-473) — `def __init__(self, host: str, port: int, addresses: list[str], watch: _Watch)`; no docstring; calls __init__, super Side effects: mutates self. Verdict: ok.
- `_PinnedHandler._pinned` (serve/engine/image_source.py:475-477) — `def _pinned(self, req, tls)`; no docstring; calls do_open, _PinnedConnection Side effects: none apparent. Verdict: ok.
- `_PinnedHandler.http_open` (serve/engine/image_source.py:479-480) — `def http_open(self, req)`; no docstring; calls _pinned Side effects: none apparent. Verdict: ok.
- `_PinnedHandler.https_open` (serve/engine/image_source.py:482-483) — `def https_open(self, req)`; no docstring; calls _pinned, _tls_context Side effects: none apparent. Verdict: ok.
- `_read_allowed_url` (serve/engine/image_source.py:489-541) — `def _read_allowed_url(source: str, allowed: ImageSources, watch: _Watch, kind: Kind=IMAGE)`; A URL a remote request names: exactly an allowed host and port. Side effects: file I/O, network, raises. Verdict: see F45.
- `_bounded` (serve/engine/image_source.py:545-570) — `def _bounded(read, allowed: ImageSources, source: str, kind: Kind=IMAGE)`; `read(watch)` with a deadline, whatever blocks it. Side effects: threading, raises. Verdict: see F09.
- `_bounded.run` (serve/engine/image_source.py:552-558) — `def run()`; no docstring; calls put, close, read Side effects: none apparent. Verdict: ok.
- `load_image` (serve/engine/image_source.py:573-589) — `def load_image(source, allowed: ImageSources | None=None, kind: Kind=IMAGE)`; One request image's (or, with VIDEO, video's) bytes, under the policy; no policy is the remote one with nothing allowed. Side effects: raises. Verdict: ok.

## serve/engine/lifeline.py (10 functions, 170 lines)

- `_Anchor.__init__` (serve/engine/lifeline.py:41-43) — `def __init__(self)`; no docstring; calls Queue, start, Thread Side effects: threading. Verdict: ok.
- `_Anchor._run` (serve/engine/lifeline.py:45-51) — `def _run(self)`; no docstring; calls get, set_result, fn, set_exception Side effects: none apparent. Verdict: ok.
- `_Anchor.call` (serve/engine/lifeline.py:53-56) — `def call(self, fn)`; no docstring; calls Future, put, result Side effects: none apparent. Verdict: ok.
- `_the_anchor` (serve/engine/lifeline.py:63-68) — `def _the_anchor()`; no docstring; calls _Anchor Side effects: mutates global. Verdict: ok.
- `_child_setup` (serve/engine/lifeline.py:71-81) — `def _child_setup(parent: int, then=None)`; The child's preexec function: its own process group, and (Linux) SIGKILL when the starting thread ends. Side effects: none apparent. Verdict: ok.
- `_child_setup.run` (serve/engine/lifeline.py:73-80) — `def run()`; no docstring; calls setpgid, _prctl, then, int, getppid, kill Side effects: none apparent. Verdict: ok.
- `_contain` (serve/engine/lifeline.py:88-123) — `def _contain(child: subprocess.Popen)`; Windows: put the child in the kill-on-close job. Side effects: mutates global, subprocess. Verdict: ok.
- `_remember` (serve/engine/lifeline.py:130-134) — `def _remember(child: subprocess.Popen)`; no docstring; calls append, poll Side effects: subprocess. Verdict: ok.
- `popen` (serve/engine/lifeline.py:137-145) — `def popen(args, **kw)`; ``subprocess.Popen(args, **kw)`` for a process that must not outlive the server. Side effects: subprocess. Verdict: see F21.
- `reap` (serve/engine/lifeline.py:148-170) — `def reap(grace: float=5.0)`; End every process started through ``popen`` that still runs: terminate, then kill after ``grace`` seconds each. Side effects: subprocess. Verdict: see F20.

## serve/engine/mock.py (5 functions, 82 lines)

- `Engine.generate` (serve/engine/mock.py:15-16) — `def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event, embeddings=None, session: str | None=None)`; no docstring; pure/local computation Side effects: threading. Verdict: ok.
- `MockEngine.__init__` (serve/engine/mock.py:22-35) — `def __init__(self, tokenizer, script: str | list[str], max_context: int=32768, delay_s: float=0.0, batch: int=0, route=None)`; no docstring; calls encode, Condition, AdmissionQueue, isinstance Side effects: mutates self, threading. Verdict: see F26.
- `MockEngine.queue_depth` (serve/engine/mock.py:37-39) — `def queue_depth(self)`; no docstring; calls len Side effects: none apparent. Verdict: ok.
- `MockEngine.generate` (serve/engine/mock.py:41-62) — `def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None)`; no docstring; calls join, _run, max, leave, notify_all, wait Side effects: mutates self, generator. Verdict: ok.
- `MockEngine._run` (serve/engine/mock.py:64-82) — `def _run(self, ids, max_new, sampling, cancel, embeddings=None)`; no docstring; calls isinstance, append, list, ids, is_set, dict Side effects: mutates self, generator. Verdict: ok.

## serve/engine/modelfile.py (8 functions, 140 lines)

- `cache_root` (serve/engine/modelfile.py:26-27) — `def cache_root()`; no docstring; calls home Side effects: none apparent. Verdict: ok.
- `cache_dir` (serve/engine/modelfile.py:30-32) — `def cache_dir(mf: ModelFile)`; One cache directory per model, named by the meta section's sha256 prefix. Side effects: none apparent. Verdict: ok.
- `with_conversation_dir` (serve/engine/modelfile.py:35-41) — `def with_conversation_dir(words: list[str], cdir: Path)`; `words` plus the default conversation directory (inside the model cache folder `cdir`) when the disk budget is above zero and no directory is named. Side effects: none apparent. Verdict: ok.
- `_short` (serve/engine/modelfile.py:44-53) — `def _short(v)`; A GGUF float32 as the shortest decimal that is the same float32 (0.949999988079071 -> 0.95). Side effects: none apparent. Verdict: ok.
- `sampling_defaults` (serve/engine/modelfile.py:56-59) — `def sampling_defaults(meta: dict)`; The model's sampling defaults: the general.sampling.* keys of meta.gguf_kv, by request field. Side effects: none apparent. Verdict: ok.
- `tokenizer_files` (serve/engine/modelfile.py:65-69) — `def tokenizer_files(mf: ModelFile)`; The `tokenizer/*` sections the server reads, by file name (those a pack lacks are absent). Side effects: raises. Verdict: ok.
- `vision_config` (serve/engine/modelfile.py:72-84) — `def vision_config(mf: ModelFile, engine_bin: str, sidecar: bool=True, vision_exe: str | None=None)`; The vision sidecar's config, which names the model file (the sidecar opens `vision/mmproj` inside it); ValueError names what is missing. Side effects: raises. Verdict: ok.
- `model_config` (serve/engine/modelfile.py:99-140) — `def model_config(spec: ModelSpec, engine_bin: str)`; The engine settings a model implies; its `engine_words` follow its arguments as given (the engine's parser lets a later flag win), its `vision` adds the sidecar or, "dynamic", the in-engine encoder (ValueError if it c... Side effects: file I/O, raises. Verdict: see F27.

## serve/engine/process.py (105 functions, 2402 lines)

- `WakeEvent.__init__` (serve/engine/process.py:79-82) — `def __init__(self)`; no docstring; calls __init__, Lock, super Side effects: mutates self, threading. Verdict: ok.
- `WakeEvent.add_callback` (serve/engine/process.py:84-90) — `def add_callback(self, fn)`; no docstring; calls is_set, fn, append Side effects: none apparent. Verdict: ok.
- `WakeEvent.remove_callback` (serve/engine/process.py:92-97) — `def remove_callback(self, fn)`; no docstring; calls remove Side effects: none apparent. Verdict: ok.
- `WakeEvent.set` (serve/engine/process.py:99-108) — `def set(self)`; no docstring; calls set, list, clear, fn, super Side effects: none apparent. Verdict: ok.
- `_attach_wake` (serve/engine/process.py:111-117) — `def _attach_wake(ev, q: queue.Queue)`; If `ev` supports callbacks, push _WAKE to `q` when `ev` is set; returns a detach callable. Side effects: none apparent. Verdict: ok.
- `conversation_facts` (serve/engine/process.py:153-164) — `def conversation_facts(line: str)`; The facts of a `CONV` line (`CONV parked=N bytes=N evictions=N refused=N[ restored=N restored_ms=X][ disk_*]`): the cache's figures after a park or, with restored and restored_ms, after a restore; the disk tier's own ... Side effects: none apparent. Verdict: ok.
- `engine_line` (serve/engine/process.py:167-169) — `def engine_line(line: str)`; Drop the ` ` a text-mode stream puts before a line's final ` `; the line keeps its ` `. Side effects: none apparent. Verdict: ok.
- `info_facts` (serve/engine/process.py:172-178) — `def info_facts(line: str)`; The key=value facts of an `INFO` line, integers as ints. Side effects: none apparent. Verdict: ok.
- `info_kv_rooms` (serve/engine/process.py:181-189) — `def info_kv_rooms(line: str)`; (target, bytes, tokens) of each `kv_room=<target>:<bytes>:<tokens>` word of an `INFO` line. Side effects: none apparent. Verdict: ok.
- `relay_auto_flags` (serve/engine/process.py:197-206) — `def relay_auto_flags(line: str)`; Print the engine's auto-picked flags as a server line; False when the line is not that line. Side effects: prints. Verdict: ok.
- `log_unparsed` (serve/engine/process.py:215-223) — `def log_unparsed(line: str, log)`; Write an engine stdout line the server does not parse to the engine log, as it came. Side effects: none apparent. Verdict: ok.
- `frame_pipes` (serve/engine/process.py:226-235) — `def frame_pipes(proc, stderr_pipe: bool)`; Frame a child's pipes on ` ` alone, both directions: the text-mode default for a pipe writes ` ` on Windows, and ends a line at a ` ` that belongs to the line rather than ending it. Side effects: subprocess. Verdict: ok.
- `pump_lines` (serve/engine/process.py:238-250) — `def pump_lines(stream, sink)`; Pass each line of a child's pipe to `sink` until it closes. Side effects: none apparent. Verdict: ok.
- `stamped_writer` (serve/engine/process.py:253-261) — `def stamped_writer(log)`; The sink that writes each engine stderr line to `log` after the local time it arrived, `MM-DD HH:MM:SS `. Side effects: none apparent. Verdict: ok.
- `stamped_writer.write` (serve/engine/process.py:255-260) — `def write(line: str)`; no docstring; calls write, flush, strftime Side effects: none apparent. Verdict: ok.
- `_number` (serve/engine/process.py:268-269) — `def _number(v)`; no docstring; calls isinstance, isfinite Side effects: none apparent. Verdict: ok.
- `request_err` (serve/engine/process.py:279-286) — `def request_err(err: str, shown: str | None=None)`; The exception for a request's ERR text, raised with `shown` when given: ValueError when the request caused it, else EngineError. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.last` (serve/engine/process.py:303-309) — `def last(self)`; no docstring; calls get, setdefault, local, hasattr Side effects: threading. Verdict: ok.
- `ProcessEngine.last` (serve/engine/process.py:312-316) — `def last(self, value)`; no docstring; calls setdefault, local Side effects: mutates self, threading. Verdict: ok.
- `ProcessEngine.window_stats` (serve/engine/process.py:321-323) — `def window_stats(self)`; no docstring; calls setdefault, local, getattr Side effects: threading. Verdict: ok.
- `ProcessEngine._count_window` (serve/engine/process.py:325-327) — `def _count_window(self, tokens: int)`; no docstring; calls setdefault, local, getattr Side effects: threading. Verdict: ok.
- `ProcessEngine._reset_windows` (serve/engine/process.py:329-331) — `def _reset_windows(self)`; no docstring; calls setdefault, local Side effects: threading. Verdict: ok.
- `ProcessEngine.read_ms` (serve/engine/process.py:335-338) — `def read_ms(self)`; no docstring; calls get, getattr, setdefault, local Side effects: threading. Verdict: ok.
- `ProcessEngine.read_ms` (serve/engine/process.py:341-344) — `def read_ms(self, value: float)`; no docstring; calls setdefault, local Side effects: mutates self, threading. Verdict: ok.
- `ProcessEngine.prompt_progress` (serve/engine/process.py:348-349) — `def prompt_progress(self)`; no docstring; calls dict, getattr, setdefault, local Side effects: threading. Verdict: ok.
- `ProcessEngine._note_read` (serve/engine/process.py:351-361) — `def _note_read(self, f: list[str])`; A `PP`/`PL <position> <total> <ms> <tok/s>` line: this thread's read, as well as `progress`. Side effects: mutates self, threading. Verdict: ok.
- `ProcessEngine._note_resume` (serve/engine/process.py:363-370) — `def _note_resume(self, line: str)`; A `RESUME <n>` line: the prompt tokens this request does not read again. Side effects: threading. Verdict: ok.
- `ProcessEngine._reset_read` (serve/engine/process.py:372-373) — `def _reset_read(self)`; no docstring; calls setdefault, local Side effects: threading. Verdict: ok.
- `ProcessEngine.__init__` (serve/engine/process.py:375-584) — `def __init__(self, engine_bin: str, args: list[str], cwd: str | None=None, log: str | None=None, env: dict | None=None, lazy: bool=False)`; no docstring; calls int, Event, frame_pipes, Queue, Thread, start Side effects: mutates self, subprocess, threading, file I/O, engine pipe write, prints, raises. Verdict: see F05, F06, F46.
- `ProcessEngine._note_load` (serve/engine/process.py:586-587) — `def _note_load(self, status: dict)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `ProcessEngine._ready_pump` (serve/engine/process.py:590-605) — `def _ready_pump(proc, out: queue.Queue, log=None)`; The engine's first lines up to READY, for a read that can time out; None when its output closed first. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._pump` (serve/engine/process.py:607-677) — `def _pump(self)`; no docstring; calls put, engine_line, log_unparsed, startswith, monotonic, strip Side effects: mutates self. Verdict: see F18.
- `ProcessEngine._rotate_log` (serve/engine/process.py:694-699) — `def _rotate_log(path: str, max_bytes: int=10 << 20)`; no docstring; calls getsize, replace Side effects: file I/O. Verdict: ok.
- `ProcessEngine._format_exit_status` (serve/engine/process.py:702-715) — `def _format_exit_status(cls, rc: int | None)`; Human-readable exit status, decoding POSIX signals and Windows NTSTATUS crash codes. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._died` (serve/engine/process.py:717-718) — `def _died(self)`; no docstring; calls EngineDied, death_note Side effects: none apparent. Verdict: ok.
- `ProcessEngine.death_note` (serve/engine/process.py:720-765) — `def death_note(self)`; What is known of why the engine ended: its exit code or signal and its last error line, never a guess. Side effects: subprocess, file I/O. Verdict: ok.
- `ProcessEngine.alive` (serve/engine/process.py:767-769) — `def alive(self)`; no docstring; calls getattr, poll Side effects: none apparent. Verdict: ok.
- `ProcessEngine.exit_code` (serve/engine/process.py:771-777) — `def exit_code(self)`; no docstring; calls wait Side effects: subprocess. Verdict: ok.
- `ProcessEngine.unload` (serve/engine/process.py:779-782) — `def unload(self)`; Release GPU/RAM between requests, retaining the spawn config for automatic reloading. Side effects: mutates self. Verdict: ok.
- `ProcessEngine.discard` (serve/engine/process.py:784-795) — `def discard(self)`; End the engine without giving a sleeping one its GPU state back: the VRAM it left is in use by another model, so it is killed where it sleeps and its RAM-only conversations are lost. Side effects: mutates self, subprocess. Verdict: ok.
- `ProcessEngine.held_mib` (serve/engine/process.py:797-806) — `def held_mib(self)`; The RAM this engine's process holds besides file-backed pages: anonymous and shared memory from /proc/PID/status; None where that is unreadable. Side effects: file I/O. Verdict: ok.
- `ProcessEngine.restart` (serve/engine/process.py:810-843) — `def restart(self, tries: int=3)`; Start the engine again after it died; a start that exits before READY is retried. Side effects: mutates self, subprocess, prints, raises. Verdict: see F41.
- `ProcessEngine._parse_done` (serve/engine/process.py:845-863) — `def _parse_done(self, line)`; no docstring; calls split, getattr, float, int, len, update Side effects: mutates self. Verdict: ok.
- `ProcessEngine._echo_request` (serve/engine/process.py:865-873) — `def _echo_request(self)`; --request-lines: one stdout line for the request the last DONE ended. Side effects: prints. Verdict: ok.
- `ProcessEngine.vram` (serve/engine/process.py:875-878) — `def vram(self, reserve_mib: int | None, timeout: float=120.0)`; Resize the expert cache to leave `reserve_mib` free (None: the starting reserve); returns the engine's figures. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.can_sleep` (serve/engine/process.py:880-881) — `def can_sleep(self)`; no docstring; calls available Side effects: none apparent. Verdict: ok.
- `ProcessEngine.sleep` (serve/engine/process.py:883-900) — `def sleep(self, ram_check=None, timeout: float=120.0)`; SLEEP: the engine gives its expert cache's VRAM back (its experts stay in RAM), then the driver moves the rest of its GPU state to host memory and releases the VRAM. Side effects: mutates self, raises. Verdict: see F08.
- `ProcessEngine.wake` (serve/engine/process.py:902-924) — `def wake(self, timeout: float=120.0, vram_check=None)`; The driver puts the GPU state back, then WAKE refills the expert cache from RAM. Side effects: mutates self, raises. Verdict: ok.
- `ProcessEngine.eos_ids` (serve/engine/process.py:926-928) — `def eos_ids(self)`; The ids the engine ends a reply on (INFO eos_ids=a,b). Side effects: none apparent. Verdict: ok.
- `ProcessEngine._vram_command` (serve/engine/process.py:930-962) — `def _vram_command(self, command: str, timeout: float)`; Send a VRAM, SLEEP or WAKE command and read its VRAM line. Side effects: mutates self, engine pipe write, raises. Verdict: see F07.
- `ProcessEngine.trace` (serve/engine/process.py:964-998) — `def trace(self, timeout: float=15.0)`; TRACE: a flight recorder dump (--trace-ring), {"path": the file}. Side effects: engine pipe write, raises. Verdict: ok.
- `ProcessEngine.encode_images` (serve/engine/process.py:1002-1006) — `def encode_images(self, jobs: list, timeout: float | None=None, *, register: bool=False)`; ENC: the engine's in-process image encoder reads each (image file, output file) of `jobs` and answers one `OK <n> <nx> <ny> <ms>` line per image. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.encode_video` (serve/engine/process.py:1008-1011) — `def encode_video(self, video, out, words: str='', timeout: float | None=None)`; ENCV: the engine's in-process encoder reads the video file and writes one record per group to `out`; its `OK <groups> <nx> <ny> <ms> <time,...>` line. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._retire` (serve/engine/process.py:1013-1025) — `def _retire(self, why: str)`; End the engine after an encode timeout: a late reply leaves the command stream unsafe to reuse, so the next request restarts a fresh one; the child is stopped now, not left holding the VRAM the restart needs. Side effects: mutates self, subprocess. Verdict: ok.
- `ProcessEngine._encode` (serve/engine/process.py:1027-1062) — `def _encode(self, command: str, replies: int, what: str, timeout: float | None)`; no docstring; calls alive, EngineDied, _take_control, _send, Event, monotonic Side effects: threading, engine pipe write, raises. Verdict: ok.
- `ProcessEngine.sampling_keys` (serve/engine/process.py:1065-1143) — `def sampling_keys(sampling: dict)`; The GEN line's sampling keys, each value as sent (the handler refused what is out of range, config.checked_sampling); a field left out is not sent. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.projection_key` (serve/engine/process.py:1146-1149) — `def projection_key(sampling: dict)`; `cvec=0|1` key for the speed-projection control vector (ignored by engines without one). Side effects: none apparent. Verdict: ok.
- `ProcessEngine._send` (serve/engine/process.py:1151-1158) — `def _send(self, text: str, *, target=None)`; no docstring; calls write, flush, _died Side effects: engine pipe write, raises. Verdict: see F02.
- `ProcessEngine._batch_timeout` (serve/engine/process.py:1160-1167) — `def _batch_timeout(self, proc, what: str)`; Retire the process whose reply timed out, even if another request is restarting the engine. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._control` (serve/engine/process.py:1169-1274) — `def _control(self, cancel, on_token, stop_when=None, idle=None, stop_soon=None, prompt_len=0)`; Read the control lines of a GEN/BGEN, yielding None as heartbeat and False per token (on_token gets the id). Side effects: mutates self, engine pipe write, raises, generator. Verdict: ok.
- `ProcessEngine._drain_control` (serve/engine/process.py:1276-1299) — `def _drain_control(self, until: str | tuple[str, ...], born: int | None=None)`; Drain through the reply, retiring the child if the control stream goes quiet before its terminator. Side effects: raises. Verdict: ok.
- `ProcessEngine._release_slot_when_done` (serve/engine/process.py:1301-1373) — `def _release_slot_when_done(self, slot: int, prompt_size: int | None=None, wait_s: float=0.0, cancel=None, born: int | None=None)`; BSTOP a slot whose consumer left and free it at BDONE. Side effects: mutates self, threading, engine pipe write. Verdict: ok.
- `ProcessEngine._release_slot_when_done.drain` (serve/engine/process.py:1319-1345) — `def drain(end, stop_ev=None)`; no docstring; calls monotonic, min, startswith, getattr, is_set, get Side effects: none apparent. Verdict: ok.
- `ProcessEngine._release_slot_when_done.free` (serve/engine/process.py:1347-1360) — `def free(fields)`; no docstring; calls bool, _hold, notify_all, getattr, _note_bdone, int Side effects: mutates self. Verdict: ok.
- `ProcessEngine._release_slot_when_done.wait` (serve/engine/process.py:1369-1371) — `def wait()`; no docstring; calls drain, free, float Side effects: none apparent. Verdict: ok.
- `ProcessEngine._note_bdone` (serve/engine/process.py:1375-1378) — `def _note_bdone(self, slot: int, f: list[str])`; Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent). Side effects: mutates self. Verdict: ok.
- `ProcessEngine._bdone_last` (serve/engine/process.py:1380-1393) — `def _bdone_last(self, f: list[str])`; This thread's `last` after a BDONE: finish, decode ms and the request's own draft counts and windows (optional trailing accepted, offered, windows; without them they are unknown, never an earlier run's). Side effects: mutates self. Verdict: ok.
- `ProcessEngine._carry_drafts` (serve/engine/process.py:1395-1415) — `def _carry_drafts(self, carry: list[int], final: bool)`; Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run just read adds to `carry`; at the request's last run `carry` joins its counts. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._note_live` (serve/engine/process.py:1417-1425) — `def _note_live(self, line: str)`; A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk. Side effects: mutates self. Verdict: ok.
- `ProcessEngine._note_first_reused` (serve/engine/process.py:1427-1432) — `def _note_first_reused(self, first: list, last0)`; Keep the reused-prefix count of the request's first engine run: later runs of the same request (solo, then a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an earlier cache. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._carry_run` (serve/engine/process.py:1434-1447) — `def _carry_run(self, carry: list[int], first: list, last0, final: bool)`; After an engine run: carry the draft counts and, at the request's last run, report the first run's reuse and the prompt-read time of all its runs (a later run only re-reads the token the slot lacks). Side effects: none apparent. Verdict: ok.
- `ProcessEngine._take_control` (serve/engine/process.py:1453-1495) — `def _take_control(self, cancel, plen: int, after_epoch: int | None=None)`; Wait for the control lines, yielding None heartbeats; False when cancelled. Side effects: mutates self, raises, generator. Verdict: see F40.
- `ProcessEngine._release_control` (serve/engine/process.py:1497-1501) — `def _release_control(self)`; no docstring; calls release, max, notify_all, getattr Side effects: mutates self. Verdict: ok.
- `ProcessEngine._may_go_solo` (serve/engine/process.py:1507-1517) — `def _may_go_solo(self, left: int, times: int, embeddings)`; Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1; never on a continuous engine, whose lone slot runs the solo window where it is). Side effects: none apparent. Verdict: ok.
- `ProcessEngine._shorter_waiting` (serve/engine/process.py:1519-1524) — `def _shorter_waiting(self, plen: int, free: int=1)`; A waiting prompt under half this length is worth giving way to, when `free` slots are free (the one it will run in, and the one the read waits in if it holds none yet). Side effects: none apparent. Verdict: ok.
- `ProcessEngine.generate_batched` (serve/engine/process.py:1526-1550) — `def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None, pin_session=False)`; --batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo when left alone. Side effects: mutates self, engine pipe write, raises, generator. Verdict: ok.
- `ProcessEngine._generate_batched` (serve/engine/process.py:1552-1982) — `def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session=False)`; no docstring; calls sampling_keys, int, arrive, _take_control, attach, _hold_prompt Side effects: mutates self, engine pipe write, raises, generator. Verdict: ok.
- `ProcessEngine._generate_batched.attach` (serve/engine/process.py:1562-1571) — `def attach(match: bool=True)`; no docstring; calls _hold_prompt, update, list, _meet Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.gen_keys` (serve/engine/process.py:1573-1574) — `def gen_keys()`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.can_yield` (serve/engine/process.py:1576-1577) — `def can_yield()`; no docstring; calls get Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.size` (serve/engine/process.py:1579-1580) — `def size()`; no docstring; calls len Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.ref` (serve/engine/process.py:1582-1583) — `def ref()`; no docstring; calls join, str, int Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.meets` (serve/engine/process.py:1585-1586) — `def meets()`; no docstring; calls enumerate, zip Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.note` (serve/engine/process.py:1588-1589) — `def note(slot: int)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.others` (serve/engine/process.py:1643-1645) — `def others()`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `ProcessEngine._generate_batched.ask_yield` (serve/engine/process.py:1799-1804) — `def ask_yield()`; no docstring; calls can_yield, _shorter_waiting, _send, size Side effects: engine pipe write. Verdict: ok.
- `ProcessEngine._hold` (serve/engine/process.py:1984-1990) — `def _hold(self, slot: int, count: int, *, cancelled: bool=False)`; `slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale). Side effects: mutates self. Verdict: ok.
- `ProcessEngine._solo_kept` (serve/engine/process.py:1992-1998) — `def _solo_kept(self, slot, run_size: int, gen: list[int], *, cancelled: bool=False)`; A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but the last) there. Side effects: mutates self. Verdict: ok.
- `ProcessEngine._hold_prompt` (serve/engine/process.py:2000-2036) — `def _hold_prompt(self, ids, embeddings)`; Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one). Side effects: engine pipe write, raises. Verdict: ok.
- `ProcessEngine._meet` (serve/engine/process.py:2038-2056) — `def _meet(self, handle: int, born: int)`; Per slot, the tokens of the held prompt its idle conversation covers (the engine's matching); the caller holds the control lines. Side effects: mutates self, engine pipe write, raises. Verdict: ok.
- `ProcessEngine.queue_depth` (serve/engine/process.py:2058-2061) — `def queue_depth(self)`; Requests waiting for the engine or a free slot. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.pick_slot` (serve/engine/process.py:2063-2115) — `def pick_slot(self, meet: list[int], size: int, session: str | None=None, pin_session: bool=False)`; A free slot for a prompt of `size` tokens (caller holds slot_cv; `meet`: the tokens of it each slot's idle conversation covers, as the engine matched them): one of this session's own slots whose conversation this prom... Side effects: none apparent. Verdict: ok.
- `ProcessEngine.pick_slot.is_cancelled` (serve/engine/process.py:2083-2084) — `def is_cancelled(b)`; no docstring; calls bool, len Side effects: none apparent. Verdict: ok.
- `ProcessEngine.pick_slot.held_prefix` (serve/engine/process.py:2086-2090) — `def held_prefix(b)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `ProcessEngine.pick_slot.shared_head` (serve/engine/process.py:2092-2096) — `def shared_head(b)`; no docstring; calls is_cancelled Side effects: none apparent. Verdict: ok.
- `ProcessEngine.pick_slot.best` (serve/engine/process.py:2098-2105) — `def best(pool: list[int])`; no docstring; calls max, min, held_prefix, shared_head, is_cancelled Side effects: none apparent. Verdict: ok.
- `ProcessEngine.claim_slot` (serve/engine/process.py:2117-2123) — `def claim_slot(self, slot: int, session: str | None)`; Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner. Side effects: mutates self, threading. Verdict: ok.
- `ProcessEngine.slot_view` (serve/engine/process.py:2125-2132) — `def slot_view(self)`; Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the next turn. Side effects: none apparent. Verdict: ok.
- `ProcessEngine.generate` (serve/engine/process.py:2134-2153) — `def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None, pin_session=False)`; Yield token ids, and None as a 10 s heartbeat while the engine is quiet. Side effects: raises, generator. Verdict: see F42.
- `ProcessEngine._generate_once` (serve/engine/process.py:2155-2306) — `def _generate_once(self, ids, max_new, sampling, cancel, embeddings, session, stop_soon, pin_session)`; no docstring; calls getattr, _reset_read, float, _attach_wake, alive, EngineDied Side effects: mutates self, engine pipe write, raises, generator. Verdict: ok.
- `ProcessEngine._silent` (serve/engine/process.py:2308-2312) — `def _silent(self, what: str)`; Kill an engine that lost step with the server so the next request restarts it. Side effects: none apparent. Verdict: ok.
- `ProcessEngine._mark_silent` (serve/engine/process.py:2314-2316) — `def _mark_silent(self)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `ProcessEngine._kill_silent` (serve/engine/process.py:2319-2324) — `def _kill_silent(proc)`; no docstring; calls kill, wait Side effects: subprocess. Verdict: ok.
- `ProcessEngine.reap` (serve/engine/process.py:2326-2333) — `def reap(self)`; Close the child of an engine that already ended (a retirement, a stall, a crash): it may still be releasing GPU/RAM, and the load path's free-VRAM check would otherwise blame another program and keep rejecting the res... Side effects: mutates self. Verdict: ok.
- `ProcessEngine.close` (serve/engine/process.py:2335-2402) — `def close(self)`; End the engine: QUIT, then terminate, then kill, 20 s each; EngineStuck if it still runs. Side effects: mutates self, subprocess, engine pipe write, raises. Verdict: ok.

## serve/engine/progress.py (45 functions, 588 lines)

- `start_failure_hint` (serve/engine/progress.py:19-34) — `def start_failure_hint(log: str | None, offset: int)`; Advice when the start failed because the MTP draft head did not fit the free VRAM; "" for other failures. Side effects: file I/O. Verdict: see F14.
- `start_last_line` (serve/engine/progress.py:37-55) — `def start_last_line(log: str | None, offset: int)`; The last meaningful log line of this start, without its prefix; "" when none. Side effects: file I/O. Verdict: ok.
- `LoadBars.__init__` (serve/engine/progress.py:83-100) — `def __init__(self, out=None, gpus=None)`; no docstring; calls RLock, list, isatty Side effects: mutates self, threading. Verdict: ok.
- `LoadBars.key` (serve/engine/progress.py:102-106) — `def key(self, target: str)`; A part's name in a console line: `cuda<N>` as nvidia-smi numbers it, any other as the engine names it. Side effects: none apparent. Verdict: ok.
- `LoadBars._part` (serve/engine/progress.py:109-110) — `def _part(done: int, total: int)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `LoadBars.label` (serve/engine/progress.py:112-123) — `def label(self, target: str, staged: bool=True)`; A row's name: the weights' row says where the engine places now and that destination's own part so far (`staged`, on a terminal), as v0.4.1's stages read. Side effects: none apparent. Verdict: ok.
- `LoadBars.set_share` (serve/engine/progress.py:125-141) — `def set_share(self, target: str, done: int, total: int)`; `done` of `total` bytes of the engine's plan land in `target` (`basalt load: share`): the label's part on a terminal; off one, a line once its last byte lands. Side effects: mutates self, prints. Verdict: ok.
- `LoadBars.split` (serve/engine/progress.py:143-157) — `def split(self, done: int)`; The plan's split of `done` bytes by destination: `cuda0=12.5GiB ram=64.3GiB`, each part rounded to a tenth so the parts add up to the total as printed; "" when the engine announced none. Side effects: none apparent. Verdict: ok.
- `LoadBars.set_stages` (serve/engine/progress.py:159-162) — `def set_stages(self, targets: list[str])`; Where the engine will place, in order (`basalt load: stages <target>...`): the label is as wide as the longest. Side effects: mutates self. Verdict: ok.
- `LoadBars.set_into` (serve/engine/progress.py:164-172) — `def set_into(self, target: str)`; The engine places into `target` from now on (`basalt load: into <target>`): the weights' row takes it as its label on a terminal. Side effects: mutates self. Verdict: ok.
- `LoadBars._row` (serve/engine/progress.py:174-179) — `def _row(self, target: str)`; no docstring; calls setdefault Side effects: none apparent. Verdict: ok.
- `LoadBars._still_for` (serve/engine/progress.py:181-186) — `def _still_for(self, t: dict)`; s of no new line that ends this row's stretch of movement: at least STILL, and for a row the engine reads out less often than that, STALL times its own line interval. Side effects: none apparent. Verdict: ok.
- `LoadBars._sample` (serve/engine/progress.py:188-208) — `def _sample(self, t: dict, before: int, now: float)`; Record the row's bytes as read at `now`; `before` is what it held until this line. Side effects: none apparent. Verdict: ok.
- `LoadBars._rate` (serve/engine/progress.py:210-230) — `def _rate(self, t: dict, now: float)`; no docstring; calls _still_for Side effects: none apparent. Verdict: ok.
- `LoadBars._beat_rate` (serve/engine/progress.py:232-240) — `def _beat_rate(self, have: int, now: float, beat: tuple[float, int] | None)`; A busy heartbeat's fallback: the mean over the stretch since that beat last read this row out. Side effects: none apparent. Verdict: ok.
- `LoadBars.done` (serve/engine/progress.py:242-243) — `def done(self)`; no docstring; calls get Side effects: none apparent. Verdict: ok.
- `LoadBars._bar` (serve/engine/progress.py:246-249) — `def _bar(done: int, total: int, width: int)`; no docstring; calls int, min Side effects: none apparent. Verdict: ok.
- `LoadBars._rows` (serve/engine/progress.py:251-274) — `def _rows(self, bar: int=WIDTH, beat: tuple[float, dict] | None=None)`; (target, row) per started row, oldest start first, with bars `bar` wide. Side effects: none apparent. Verdict: ok.
- `LoadBars.progress` (serve/engine/progress.py:276-281) — `def progress(self)`; The load so far: {"percent": int | None, "gib": GiB placed}, of the one total the engine announced. Side effects: none apparent. Verdict: ok.
- `LoadBars.lines` (serve/engine/progress.py:283-284) — `def lines(self)`; no docstring; calls _rows Side effects: none apparent. Verdict: ok.
- `LoadBars.moved_lines` (serve/engine/progress.py:286-296) — `def moved_lines(self)`; Rows for the heartbeat off a terminal: only the rows whose bytes moved since the previous call; the first call shows every row. Side effects: mutates self. Verdict: ok.
- `LoadBars._fitted` (serve/engine/progress.py:298-310) — `def _fitted(self)`; The rows within the terminal width: shorter bars first, then without the rate, then cut. Side effects: none apparent. Verdict: ok.
- `LoadBars.refresh` (serve/engine/progress.py:312-317) — `def refresh(self)`; Redraw the bars when time alone changed them (a rate that ended). Side effects: none apparent. Verdict: ok.
- `LoadBars._erase` (serve/engine/progress.py:319-322) — `def _erase(self)`; no docstring; calls write Side effects: mutates self. Verdict: ok.
- `LoadBars._draw` (serve/engine/progress.py:324-331) — `def _draw(self)`; no docstring; calls flush, _fitted, len, write Side effects: mutates self. Verdict: ok.
- `LoadBars.say` (serve/engine/progress.py:333-338) — `def say(self, text: str)`; A line printed above the bars. Side effects: prints. Verdict: ok.
- `LoadBars.set_kv` (serve/engine/progress.py:340-341) — `def set_kv(self, target: str, nbytes: int, tokens: int, kind: str='')`; no docstring; calls append Side effects: none apparent. Verdict: ok.
- `LoadBars.set_kv_room` (serve/engine/progress.py:343-346) — `def set_kv_room(self, target: str, nbytes: int, tokens: int)`; The engine's word at READY for a state that grows: the VRAM it can still take on the device, and the tokens its sessions hold together then. Side effects: mutates self. Verdict: ok.
- `LoadBars.kv_lines` (serve/engine/progress.py:348-379) — `def kv_lines(self)`; One line per device: all the session state backed there (solo, batch slots, draft K/V). Side effects: none apparent. Verdict: ok.
- `LoadBars.set_total` (serve/engine/progress.py:381-383) — `def set_total(self, total: int)`; The bytes the whole start places. Side effects: mutates self. Verdict: ok.
- `LoadBars.update` (serve/engine/progress.py:385-401) — `def update(self, target: str, done: int, total: int)`; `done` of `total` bytes of `target` (the weights: every byte of the start). Side effects: mutates self. Verdict: ok.
- `LoadBars.finish` (serve/engine/progress.py:403-419) — `def finish(self)`; The engine is up: replace the bars with the result line. Side effects: none apparent. Verdict: ok.
- `server_line` (serve/engine/progress.py:425-431) — `def server_line(text: str)`; Print a `[server]` line; while load bars are on screen it goes above them, so they are redrawn in place. Side effects: prints. Verdict: see F28.
- `load_progress` (serve/engine/progress.py:434-442) — `def load_progress(line: str)`; (target, done, total) from an engine `basalt load: weights <done> <total>` line, else None. Side effects: none apparent. Verdict: ok.
- `load_kv` (serve/engine/progress.py:445-455) — `def load_kv(line: str)`; (target, bytes, tokens, kind) from an engine `basalt load: kv [slot|draft ]<target> <bytes> <tokens>` line (kind "" for the solo session), else None. Side effects: none apparent. Verdict: ok.
- `load_planning` (serve/engine/progress.py:458-460) — `def load_planning(line: str)`; Whether an engine line is `basalt load: planning`: the start is deciding where everything goes. Side effects: none apparent. Verdict: ok.
- `load_stages` (serve/engine/progress.py:470-473) — `def load_stages(line: str)`; The targets of an engine `basalt load: stages <target>, ...` line, in order, else None. Side effects: none apparent. Verdict: ok.
- `load_share` (serve/engine/progress.py:476-479) — `def load_share(line: str)`; (target, done, total) from an engine `basalt load: share <target> <done> <total>` line, else None. Side effects: none apparent. Verdict: ok.
- `load_into` (serve/engine/progress.py:482-485) — `def load_into(line: str)`; Where the engine places now from a `basalt load: into <target>` line (one of the stages), else None. Side effects: none apparent. Verdict: ok.
- `load_total` (serve/engine/progress.py:488-493) — `def load_total(line: str)`; The bytes of the whole start from an engine `basalt load: total <bytes>` line, else None. Side effects: none apparent. Verdict: ok.
- `engine_warning` (serve/engine/progress.py:496-499) — `def engine_warning(line: str)`; The text of an engine warning line, else None. Side effects: none apparent. Verdict: ok.
- `engine_ram_floor` (serve/engine/progress.py:502-507) — `def engine_ram_floor(line: str)`; The text after `RAM floor ` of an engine `basalt generate: RAM floor ...` line, else None. Side effects: none apparent. Verdict: ok.
- `engine_error` (serve/engine/progress.py:510-513) — `def engine_error(line: str)`; The text of an engine error line, else None. Side effects: none apparent. Verdict: ok.
- `start_errors` (serve/engine/progress.py:516-526) — `def start_errors(log: str | None, offset: int)`; The engine's error lines this start wrote to its log. Side effects: file I/O. Verdict: ok.
- `narrate_start` (serve/engine/progress.py:529-588) — `def narrate_start(log_path: str, offset: int, done: threading.Event, heartbeat=20.0, out=None, gpus=None, on_progress=None, kv_rooms=None)`; Show load progress and warnings from the engine log, with a heartbeat while idle. Side effects: mutates global, threading, file I/O, prints. Verdict: ok.

## serve/engine/slots.py (12 functions, 78 lines)

- `Waiter.__init__` (serve/engine/slots.py:10-12) — `def __init__(self, ticket: int, pinned_session: str | None)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `RoomWaiter.__init__` (serve/engine/slots.py:19-20) — `def __init__(self, arrival: int)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `AdmissionQueue.__init__` (serve/engine/slots.py:26-28) — `def __init__(self)`; no docstring; calls count Side effects: mutates self. Verdict: ok.
- `AdmissionQueue.join` (serve/engine/slots.py:30-33) — `def join(self, pinned_session: str | None=None)`; no docstring; calls Waiter, append, next Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.leave` (serve/engine/slots.py:35-37) — `def leave(self, w: Waiter)`; no docstring; calls remove Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.may_go` (serve/engine/slots.py:39-44) — `def may_go(self, w: Waiter, busy_sessions: Set[str]=frozenset())`; Waiters pinned to a busy session keep their place without blocking free slots. Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.arrive` (serve/engine/slots.py:46-48) — `def arrive(self)`; A request's place for KV room, fixed for its life: older requests are served first. Side effects: none apparent. Verdict: ok.
- `AdmissionQueue._room_enter` (serve/engine/slots.py:50-53) — `def _room_enter(self, w: RoomWaiter)`; no docstring; calls append, sort Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.room_may_ask` (serve/engine/slots.py:55-61) — `def room_may_ask(self, w: RoomWaiter, ends: int, idle: bool)`; Whether `w` may ask the engine for room now. Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.room_refused` (serve/engine/slots.py:63-66) — `def room_refused(self, w: RoomWaiter, ends: int)`; The engine had no room for `w`: it keeps its place and asks again after the next slot end. Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.room_leave` (serve/engine/slots.py:68-75) — `def room_leave(self, w: RoomWaiter)`; `w` was admitted, or gave up; the next oldest asks at once. Side effects: none apparent. Verdict: ok.
- `AdmissionQueue.__len__` (serve/engine/slots.py:77-78) — `def __len__(self)`; no docstring; calls len Side effects: none apparent. Verdict: ok.

## serve/engine/suspend.py (4 functions, 75 lines)

- `_driver` (serve/engine/suspend.py:19-42) — `def _driver()`; The CUDA driver with the checkpoint entry points, initialized once; None when absent. Side effects: mutates global. Verdict: ok.
- `available` (serve/engine/suspend.py:45-46) — `def available()`; no docstring; calls _driver Side effects: none apparent. Verdict: ok.
- `suspend` (serve/engine/suspend.py:49-61) — `def suspend(pid: int)`; Lock `pid` and move its GPU state to host memory; None on success, else why not (the process runs on). Side effects: none apparent. Verdict: ok.
- `resume` (serve/engine/suspend.py:64-75) — `def resume(pid: int)`; Put `pid`'s GPU state back and unlock it; None on success, else why not. Side effects: none apparent. Verdict: see F22.

## serve/engine/vision.py (64 functions, 968 lines)

- `_unlink_quietly` (serve/engine/vision.py:40-45) — `def _unlink_quietly(path: Path)`; Drop a scratch file; on Windows the encoder can still hold it open, and a request must not fail for that. Side effects: file I/O. Verdict: ok.
- `model_plan` (serve/engine/vision.py:48-69) — `def model_plan(engine_bin: str, path: str, value, words: list[str], mode=None, share=None)`; The engine's choice for the gpu, gpu-mode and gpu-share settings (`basalt --gpu-plan`) for a model with its flags: the cards, main first, as "devices" (their CUDA_VISIBLE_DEVICES spelling) and "cards", the "mode" and ... Side effects: subprocess, raises. Verdict: see F30.
- `flag_refused` (serve/engine/vision.py:72-79) — `def flag_refused(engine_bin: str, path: str, group: list[str])`; Whether the model in the file `path` has no such flag; `group` is the flag and its values. Side effects: subprocess. Verdict: ok.
- `_labeled_dir` (serve/engine/vision.py:82-113) — `def _labeled_dir()`; A temp directory a Low-integrity process may write, or None if the call is refused: a process started from an image labeled Low runs at Low and cannot write the Medium dir this server creates (No-Write-Up), failing ev... Side effects: none apparent. Verdict: ok.
- `_runs_low` (serve/engine/vision.py:116-153) — `def _runs_low(exe)`; Whether the process started from `exe` runs at Low integrity: the only case where the scratch dir this Medium server creates is closed to the encoder by No-Write-Up. Side effects: none apparent. Verdict: ok.
- `_vision_dir` (serve/engine/vision.py:156-164) — `def _vision_dir(exe=None)`; The encoder's scratch directory: images in, embeddings out, shared with the encoder process by path. Side effects: none apparent. Verdict: ok.
- `video_rows` (serve/engine/vision.py:174-177) — `def video_rows(line: str)`; A video reply's `OK <groups> <nx> <ny> <ms> <time,...>` as VideoRows. Side effects: none apparent. Verdict: ok.
- `MediaManifest.__init__` (serve/engine/vision.py:183-185) — `def __init__(self, path: Path, blobs: list[bytes], invalidate)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `MediaManifest.__fspath__` (serve/engine/vision.py:187-188) — `def __fspath__(self)`; no docstring; calls fspath Side effects: none apparent. Verdict: ok.
- `MediaManifest.__str__` (serve/engine/vision.py:190-191) — `def __str__(self)`; no docstring; calls str Side effects: none apparent. Verdict: ok.
- `MediaManifest.legacy_path` (serve/engine/vision.py:193-198) — `def legacy_path(self)`; no docstring; calls invalidate, open, write Side effects: file I/O. Verdict: ok.
- `Vision.__init__` (serve/engine/vision.py:207-237) — `def __init__(self, cfg: dict, log=None, env: dict | None=None, start: bool=True, owns_log: bool=False)`; `start` false: down until the service restarts it, as an unloaded encoder is. Side effects: mutates self, threading, file I/O, raises. Verdict: ok.
- `Vision._init_workdir` (serve/engine/vision.py:239-243) — `def _init_workdir(self, exe)`; no docstring; calls Lock, _vision_dir Side effects: mutates self, threading. Verdict: ok.
- `Vision._ensure_workdir` (serve/engine/vision.py:245-251) — `def _ensure_workdir(self)`; no docstring; calls ValueError, is_dir, _vision_dir Side effects: mutates self, raises. Verdict: ok.
- `Vision._close_workdir` (serve/engine/vision.py:253-257) — `def _close_workdir(self)`; no docstring; calls clear, rmtree, getattr Side effects: mutates self, file I/O. Verdict: ok.
- `Vision._cleanup_proc` (serve/engine/vision.py:259-284) — `def _cleanup_proc(self, proc=None)`; Kill, reap, and close the pipes of a sidecar child process. Side effects: mutates self, subprocess. Verdict: ok.
- `Vision._start` (serve/engine/vision.py:286-305) — `def _start(self)`; no docstring; calls time, popen, frame_pipes, _readline, startswith, strip Side effects: mutates self, subprocess, raises. Verdict: ok.
- `Vision._readline` (serve/engine/vision.py:307-327) — `def _readline(self, timeout: float, what: str)`; One line from the encoder, waiting at most `timeout` s. Side effects: threading, raises. Verdict: see F24.
- `Vision._readline.read` (serve/engine/vision.py:313-317) — `def read()`; no docstring; calls put, readline Side effects: none apparent. Verdict: ok.
- `Vision.alive` (serve/engine/vision.py:331-332) — `def alive(self)`; no docstring; calls poll Side effects: none apparent. Verdict: ok.
- `Vision.video_state` (serve/engine/vision.py:334-336) — `def video_state(self)`; Whether the encoder reads video ("on ..." / "off <reason>"); None before it has said. Side effects: none apparent. Verdict: ok.
- `Vision.read_video` (serve/engine/vision.py:338-340) — `def read_video(self, source, allowed: ImageSources | None=None)`; A video's bytes, read under the request's policy (VIDEO_MAX_BYTES at most). Side effects: none apparent. Verdict: ok.
- `Vision.unload` (serve/engine/vision.py:342-345) — `def unload(self)`; Stop the encoder; encoded images stay cached on disk. Side effects: mutates self. Verdict: ok.
- `Vision.restart` (serve/engine/vision.py:347-350) — `def restart(self)`; Start the encoder again, keeping the cache. Side effects: none apparent. Verdict: ok.
- `Vision.read` (serve/engine/vision.py:352-385) — `def read(self, sources: list, allowed: ImageSources | None=None)`; The request's images, read under its policy and normalized, each source once. Side effects: raises. Verdict: see F04.
- `Vision._exif_rotated` (serve/engine/vision.py:388-397) — `def _exif_rotated(data: bytes)`; A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder ignores the tag. Side effects: file I/O. Verdict: ok.
- `Vision.normalize` (serve/engine/vision.py:400-409) — `def normalize(data: bytes)`; Formats the decoder reads pass through; others are converted to PNG. Side effects: none apparent. Verdict: ok.
- `Vision._converted` (serve/engine/vision.py:412-447) — `def _converted(data: bytes)`; The image through Pillow, as a PNG. Side effects: file I/O, raises. Verdict: ok.
- `Vision.encode` (serve/engine/vision.py:449-461) — `def encode(self, images: list[bytes])`; Encode a request's images (from read) into one embeddings file; return it and each image's token count. Side effects: mutates self. Verdict: ok.
- `Vision.encode_media` (serve/engine/vision.py:463-483) — `def encode_media(self, jobs: list)`; Encode a request's images and videos, (kind, bytes, video options) in prompt order, into one embeddings file; return it and per item an image's token count or a video's VideoRows. Side effects: mutates self. Verdict: ok.
- `Vision._combine` (serve/engine/vision.py:485-512) — `def _combine(self, parts)`; no docstring; calls getattr, _ensure_workdir, all, MediaManifest, open, _unlink_quietly Side effects: file I/O, raises. Verdict: ok.
- `Vision._combine.invalidate` (serve/engine/vision.py:504-510) — `def invalidate()`; no docstring; calls set, list, items Side effects: none apparent. Verdict: ok.
- `Vision._encode_video` (serve/engine/vision.py:514-539) — `def _encode_video(self, data: bytes, opts: dict, pins: list[str])`; One video through ENCV, cached by its bytes and the sampling asked for. Side effects: mutates self, file I/O, raises. Verdict: see F01.
- `Vision._encv` (serve/engine/vision.py:541-562) — `def _encv(self, video: Path, out: Path, words: str)`; One ENCV round trip with the sidecar: its `OK <groups> ...` or `ERR ...` line. Side effects: mutates self, engine pipe write, raises. Verdict: ok.
- `Vision._pin` (serve/engine/vision.py:564-568) — `def _pin(self, key: str, pins: list[str])`; no docstring; calls append, get, pop Side effects: mutates self. Verdict: ok.
- `Vision._encode_pinned` (serve/engine/vision.py:570-571) — `def _encode_pinned(self, images: list[bytes], pins: list[str])`; no docstring; calls _encode_one Side effects: none apparent. Verdict: ok.
- `Vision._encode_one` (serve/engine/vision.py:573-608) — `def _encode_one(self, data: bytes, pins: list[str])`; no docstring; calls getattr, hexdigest, get, normalize, _pin, _read_verified Side effects: file I/O, raises. Verdict: see F03.
- `Vision._enc` (serve/engine/vision.py:610-631) — `def _enc(self, img: Path, out: Path)`; One ENC round trip with the sidecar: its `OK <n> ...` or `ERR ...` line. Side effects: mutates self, engine pipe write, raises. Verdict: ok.
- `Vision._remember` (serve/engine/vision.py:633-642) — `def _remember(self, key: str, out: Path, n: int)`; Publish an encoder's answer: read and digest its bytes ONCE, and hand them back, so the request that published them sends the very bytes it verified rather than trusting a later read of a Low-writable file. Side effects: mutates self, file I/O. Verdict: see F23.
- `Vision._read_verified` (serve/engine/vision.py:644-669) — `def _read_verified(self, key: str)`; A cache hit as the verified bytes the request will send, or None to fall through to a re-encode. Side effects: file I/O. Verdict: ok.
- `Vision._forget` (serve/engine/vision.py:671-680) — `def _forget(self, key: str)`; Drop a cache entry and its file when provenance fails. Side effects: mutates self, file I/O. Verdict: ok.
- `Vision._evict` (serve/engine/vision.py:682-691) — `def _evict(self)`; no docstring; calls pop, _unlink_quietly, getattr Side effects: mutates self, file I/O. Verdict: ok.
- `Vision._quit` (serve/engine/vision.py:693-705) — `def _quit(self)`; no docstring; calls _cleanup_proc, poll, write, flush, close, wait Side effects: engine pipe write. Verdict: ok.
- `Vision.close` (serve/engine/vision.py:707-716) — `def close(self)`; Shutdown: the encoder quits, and its work folder goes with the embeddings cached in it. Side effects: mutates self. Verdict: ok.
- `EngineVision.__init__` (serve/engine/vision.py:724-738) — `def __init__(self, cfg: dict)`; no docstring; calls _init_workdir, Lock, bool, get Side effects: mutates self, threading. Verdict: ok.
- `EngineVision.attach` (serve/engine/vision.py:740-743) — `def attach(self, engine)`; no docstring; calls clear Side effects: mutates self. Verdict: ok.
- `EngineVision.video_state` (serve/engine/vision.py:745-747) — `def video_state(self)`; Whether the engine's encoder reads video, from its start lines; None before the engine has run. Side effects: none apparent. Verdict: ok.
- `EngineVision._encv` (serve/engine/vision.py:749-751) — `def _encv(self, video: Path, out: Path, words: str)`; ENCV over the engine's own pipe: the engine borrows its slots once for the video's groups. Side effects: none apparent. Verdict: ok.
- `EngineVision.alive` (serve/engine/vision.py:753-754) — `def alive(self)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `EngineVision.unload` (serve/engine/vision.py:756-757) — `def unload(self)`; The engine unloads itself; encoded images stay cached on disk. Side effects: none apparent. Verdict: ok.
- `EngineVision.restart` (serve/engine/vision.py:759-760) — `def restart(self)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `EngineVision.close` (serve/engine/vision.py:762-764) — `def close(self)`; Shutdown: the work folder goes with the embeddings cached in it. Side effects: none apparent. Verdict: ok.
- `EngineVision._encode_pinned` (serve/engine/vision.py:766-824) — `def _encode_pinned(self, images: list[bytes], pins: list[str])`; Every image not cached yet goes to the engine in one ENC, so it borrows its slots once. Side effects: mutates self, file I/O. Verdict: ok.
- `gpu_text` (serve/engine/vision.py:827-833) — `def gpu_text(value)`; A gpu setting as the engine reads it: "" (unset) or the text; a config may give a number or a list of them. Side effects: none apparent. Verdict: ok.
- `check_gpu` (serve/engine/vision.py:839-871) — `def check_gpu(value, mode=None, share=None)`; ValueError with the engine's text unless gpu, gpu-mode and gpu-share read as settings. Side effects: raises. Verdict: ok.
- `gpu_list` (serve/engine/vision.py:874-880) — `def gpu_list(cfg: dict)`; The cards the engine runs on, main first, as CUDA_VISIBLE_DEVICES names them (nvidia-smi numbers, or a UUID where the environment gave one); [] when none was chosen (the mock engine). Side effects: none apparent. Verdict: ok.
- `gpus_in_play` (serve/engine/vision.py:883-888) — `def gpus_in_play(cfg: dict, args: list[str] | None=None)`; The nvidia-smi numbers of the GPUs the engine uses, its main card first; [0] if none. Side effects: none apparent. Verdict: ok.
- `engine_args` (serve/engine/vision.py:891-893) — `def engine_args(cfg: dict)`; The engine arguments the model file carries. Side effects: none apparent. Verdict: ok.
- `child_env` (serve/engine/vision.py:896-904) — `def child_env(cfg: dict)`; The engine environment: only the --gpu cards are visible. Side effects: none apparent. Verdict: ok.
- `vision_mode` (serve/engine/vision.py:911-921) — `def vision_mode(value)`; The --vision setting: one of VISION_MODES (None: "off") or a GPU number as a string (the sidecar's own card); booleans and anything else are a ValueError. Side effects: raises. Verdict: ok.
- `vision_card` (serve/engine/vision.py:924-927) — `def vision_card(mode)`; The GPU number a vision mode names (the sidecar's own card); None for off, dynamic and cpu. Side effects: none apparent. Verdict: ok.
- `vision_env` (serve/engine/vision.py:930-940) — `def vision_env(env: dict, mode)`; The encoder process's environment: a GPU-numbered vision mode runs the sidecar on that card alone; the other modes inherit the engine's environment. Side effects: none apparent. Verdict: ok.
- `gpu_card_name` (serve/engine/vision.py:943-955) — `def gpu_card_name(index: int)`; A card's name from nvidia-smi or AMD sysfs; None if unavailable. Side effects: subprocess. Verdict: ok.
- `vision_item` (serve/engine/vision.py:958-968) — `def vision_item(vision: dict | None, cfg: dict)`; The startup item for image input: where the encoder runs; None when it is off. Side effects: none apparent. Verdict: ok.

## serve/models/__init__.py (11 functions, 154 lines)

- `chat_protocol` (serve/models/__init__.py:14-17) — `def chat_protocol(kv: dict)`; The protocol a pack's chat is written in, from its gguf_kv: CHAT_PROTOCOL_KEY, else the one its pre-tokenizer implies (a pack converted without the key: Qwen4's tokenizer is only Qwen4's). Side effects: none apparent. Verdict: ok.
- `Dialect.control_mark` (serve/models/__init__.py:49-51) — `def control_mark(self, tag: str)`; The mark the Detokenizer writes for `tag`, one of `marked_controls`. Side effects: none apparent. Verdict: ok.
- `Dialect.template_kwargs` (serve/models/__init__.py:53-60) — `def template_kwargs(self, kwargs: dict)`; The frontend's template kwargs as this model's template names them: `preserve_reasoning` (keep earlier turns' thinking in the prompt) becomes the template's own switch. Side effects: none apparent. Verdict: ok.
- `Dialect.effort_level` (serve/models/__init__.py:62-66) — `def effort_level(self, level)`; The frontend's reasoning level (low, medium, high, max or a number) as this model's template takes it. Side effects: raises. Verdict: see F37.
- `Dialect.supported_efforts` (serve/models/__init__.py:68-84) — `def supported_efforts(self)`; The reasoning effort tiers a client may name for this model, as /v1/models lists them in `reasoning.supported_efforts`: the frontend tiers the template takes a level for, highest first as OpenRouter's /models lists th... Side effects: none apparent. Verdict: ok.
- `Dialect.template` (serve/models/__init__.py:86-89) — `def template(self, source: str)`; The prompt renderer: an object with `render(messages, tools=, add_generation_prompt=, **kwargs)` and `source`. Side effects: raises. Verdict: ok.
- `Dialect.parser` (serve/models/__init__.py:91-94) — `def parser(self, thinking: bool, tools: list[dict] | None, stream_tools: bool=True)`; An incremental output parser: `feed(text)` and `finish()` return events; `state` and `buf` tell the server where it is. Side effects: raises. Verdict: ok.
- `Dialect.literal_tags` (serve/models/__init__.py:96-99) — `def literal_tags(self, controls)`; Texts that stay plain text inside a message, with the private-use mark standing for each while the prompt is rendered. Side effects: raises. Verdict: ok.
- `Dialect.video_text` (serve/models/__init__.py:101-104) — `def video_text(self, times: list[float], rows: int)`; The prompt text for a video in place of video_marker: per two-frame group its time (seconds) and its run of `rows` video pads. Side effects: raises. Verdict: ok.
- `Dialect.forced_opening` (serve/models/__init__.py:106-108) — `def forced_opening(self, name: str | None)`; The text that opens a call to tool `name` (None: any tool), for a forced tool choice. Side effects: raises. Verdict: ok.
- `dialect_for` (serve/models/__init__.py:111-154) — `def dialect_for(arch: str | None, template: str | None=None, protocol: str | None=None)`; The dialect of a model file's architecture; None (no file: the mock engine) is the plain chat-template one. Side effects: raises. Verdict: ok.

## serve/models/deepseek41.py (16 functions, 274 lines)

- `DeepseekTemplate.render` (serve/models/deepseek41.py:42-59) — `def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True, reasoning_effort=None, drop_thinking=True, **_)`; no docstring; calls get, encode_messages, dict, rfind, insert, len Side effects: none apparent. Verdict: ok.
- `_value` (serve/models/deepseek41.py:62-68) — `def _value(text: str, is_string: bool)`; no docstring; calls loads Side effects: none apparent. Verdict: ok.
- `DeepseekParser.__init__` (serve/models/deepseek41.py:75-84) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `DeepseekParser._args` (serve/models/deepseek41.py:87-89) — `def _args(self, out: list, piece: str)`; no docstring; calls append, Event Side effects: none apparent. Verdict: ok.
- `DeepseekParser._end_call` (serve/models/deepseek41.py:91-94) — `def _end_call(self, out: list)`; no docstring; calls _args, append, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `DeepseekParser._reasoning` (serve/models/deepseek41.py:97-115) — `def _reasoning(self, out: list)`; Advance reasoning; True when the state changed. Side effects: mutates self. Verdict: ok.
- `DeepseekParser._content` (serve/models/deepseek41.py:117-129) — `def _content(self, out: list)`; no docstring; calls find, hold_back, rstrip, len, append, Event Side effects: mutates self. Verdict: ok.
- `DeepseekParser._call` (serve/models/deepseek41.py:132-199) — `def _call(self, out: list)`; Advance inside the call block; True when more may follow in the buffer. Side effects: mutates self. Verdict: ok.
- `DeepseekParser.feed` (serve/models/deepseek41.py:202-213) — `def feed(self, delta: str)`; no docstring; calls _reasoning, _content, _call Side effects: mutates self. Verdict: ok.
- `DeepseekParser.finish` (serve/models/deepseek41.py:215-234) — `def finish(self)`; End of generation: flush what is held. Side effects: mutates self. Verdict: ok.
- `DeepSeek41.effort_level` (serve/models/deepseek41.py:245-246) — `def effort_level(self, level)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `DeepSeek41.template_kwargs` (serve/models/deepseek41.py:248-253) — `def template_kwargs(self, kwargs)`; no docstring; calls dict, pop Side effects: none apparent. Verdict: ok.
- `DeepSeek41.template` (serve/models/deepseek41.py:262-263) — `def template(self, source)`; no docstring; calls DeepseekTemplate Side effects: none apparent. Verdict: ok.
- `DeepSeek41.parser` (serve/models/deepseek41.py:265-266) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls DeepseekParser Side effects: none apparent. Verdict: ok.
- `DeepSeek41.literal_tags` (serve/models/deepseek41.py:268-270) — `def literal_tags(self, controls)`; no docstring; calls dict, literal_tags, sorted, items, len Side effects: none apparent. Verdict: ok.
- `DeepSeek41.forced_opening` (serve/models/deepseek41.py:272-274) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/deepseek41_encoding.py (27 functions, 956 lines)

- `to_json` (serve/models/deepseek41_encoding.py:78-83) — `def to_json(value: Any)`; Serialize a value to JSON string. Side effects: none apparent. Verdict: ok.
- `tools_from_openai_format` (serve/models/deepseek41_encoding.py:86-100) — `def tools_from_openai_format(tools)`; Extract function definitions with namespace-qualified names. Side effects: none apparent. Verdict: ok.
- `_split_tool_name` (serve/models/deepseek41_encoding.py:103-116) — `def _split_tool_name(name: str, namespace: Optional[str]=None)`; Split a qualified name and validate any explicit namespace. Side effects: raises. Verdict: ok.
- `_tool_name_for_encoding` (serve/models/deepseek41_encoding.py:119-124) — `def _tool_name_for_encoding(tool: Dict[str, Any])`; no docstring; calls get, isinstance, _split_tool_name Side effects: none apparent. Verdict: ok.
- `tool_calls_from_openai_format` (serve/models/deepseek41_encoding.py:127-139) — `def tool_calls_from_openai_format(tool_calls)`; Convert OpenAI-format tool calls to internal format. Side effects: none apparent. Verdict: ok.
- `tool_calls_to_openai_format` (serve/models/deepseek41_encoding.py:142-156) — `def tool_calls_to_openai_format(tool_calls)`; Convert internal tool calls to OpenAI format. Side effects: none apparent. Verdict: ok.
- `decode_dsml_to_arguments` (serve/models/deepseek41_encoding.py:159-180) — `def decode_dsml_to_arguments(tool_name: str, tool_args: Dict[str, Tuple[str, str]])`; Decode DSML parameters back to a tool call dict. Side effects: none apparent. Verdict: ok.
- `decode_dsml_to_arguments._decode_value` (serve/models/deepseek41_encoding.py:170-173) — `def _decode_value(key: str, value: str, string: str)`; no docstring; calls to_json Side effects: none apparent. Verdict: ok.
- `merge_tool_messages` (serve/models/deepseek41_encoding.py:187-233) — `def merge_tool_messages(messages: List[Dict[str, Any]])`; Merge tool messages into the preceding user message using content_blocks format. Side effects: none apparent. Verdict: ok.
- `sort_tool_results_by_call_order` (serve/models/deepseek41_encoding.py:236-269) — `def sort_tool_results_by_call_order(messages: List[Dict[str, Any]])`; Sort tool_result blocks within user messages by the order of tool_calls in the preceding assistant message. Side effects: none apparent. Verdict: see F34.
- `parse_tagged_text` (serve/models/deepseek41_encoding.py:276-300) — `def parse_tagged_text(text: str)`; Convert ``<image>path</image>`` text into standard content blocks. Side effects: raises. Verdict: ok.
- `_is_image_block` (serve/models/deepseek41_encoding.py:303-305) — `def _is_image_block(block: Dict[str, Any])`; Return whether a content block is an OpenAI/Anthropic/internal image. Side effects: none apparent. Verdict: ok.
- `_extract_image` (serve/models/deepseek41_encoding.py:308-323) — `def _extract_image(block: Dict[str, Any])`; Normalize a supported image block into an internal image record. Side effects: raises. Verdict: ok.
- `_process_image_blocks` (serve/models/deepseek41_encoding.py:326-355) — `def _process_image_blocks(blocks: List[Any], image_placeholder: str=IMAGE_PLACEHOLDER)`; Replace image blocks and collect their records in one ordered traversal. Side effects: raises. Verdict: ok.
- `_validate_no_image_sp_tokens` (serve/models/deepseek41_encoding.py:358-370) — `def _validate_no_image_sp_tokens(msg: Dict[str, Any])`; Reject user-supplied image placeholder tokens in textual fields. Side effects: raises. Verdict: ok.
- `process_image_messages` (serve/models/deepseek41_encoding.py:373-399) — `def process_image_messages(messages: List[Dict[str, Any]])`; Normalize image blocks and return their records in prompt order. Side effects: none apparent. Verdict: ok.
- `_read_until_stop` (serve/models/deepseek41_encoding.py:402-423) — `def _read_until_stop(index: int, text: str, stop: List[str])`; Read text from index until one of the stop strings is found. Side effects: none apparent. Verdict: ok.
- `render_reasoning_effort` (serve/models/deepseek41_encoding.py:459-476) — `def render_reasoning_effort(index: int, thinking_mode: str, effort: Union[str, int, None])`; Render the V4.1 numeric reasoning effort prefix (thinking mode, index 0 only). Side effects: raises. Verdict: ok.
- `render_tools` (serve/models/deepseek41_encoding.py:511-523) — `def render_tools(tools: List[Dict[str, Union[str, Dict[str, Any]]]])`; Render tool schemas into the V4.1 system prompt format. Side effects: none apparent. Verdict: ok.
- `encode_arguments_to_dsml` (serve/models/deepseek41_encoding.py:526-557) — `def encode_arguments_to_dsml(tool_call: Dict[str, Any])`; Encode tool call arguments into V4.1 DSML parameter format. Side effects: none apparent. Verdict: ok.
- `find_last_user_index` (serve/models/deepseek41_encoding.py:564-584) — `def find_last_user_index(messages: List[Dict[str, Any]])`; Find the index of the last user message. Side effects: none apparent. Verdict: ok.
- `render_message` (serve/models/deepseek41_encoding.py:587-747) — `def render_message(index: int, messages: List[Dict[str, Any]], thinking_mode: str, drop_thinking: bool=True, reasoning_effort: Union[str, int, None]=None)`; Render a single message at the given index into its V4.1 encoded string form. Side effects: raises. Verdict: ok.
- `_drop_thinking_messages` (serve/models/deepseek41_encoding.py:754-772) — `def _drop_thinking_messages(messages: List[Dict[str, Any]])`; Drop reasoning_content and non-essential messages before the last user message. Side effects: none apparent. Verdict: ok.
- `_encode_messages_text` (serve/models/deepseek41_encoding.py:775-812) — `def _encode_messages_text(messages: List[Dict[str, Any]], thinking_mode: str, context: Optional[List[Dict[str, Any]]]=None, drop_thinking: bool=True, add_default_bos_token: bool=True, reasoning_effort: Union[str, int, None]=None)`; Encode preprocessed (text-only) messages into the V4.1 prompt format. Side effects: none apparent. Verdict: ok.
- `encode_messages` (serve/models/deepseek41_encoding.py:815-849) — `def encode_messages(messages: List[Dict[str, Any]], thinking_mode: str, context: Optional[List[Dict[str, Any]]]=None, drop_thinking: bool=True, add_default_bos_token: bool=True, reasoning_effort: Union[str, int, None]=None, return_multi_modal_data: bool=False)`; Encode text or multimodal messages into the DeepSeek-V4.1 prompt format. Side effects: none apparent. Verdict: ok.
- `parse_tool_calls` (serve/models/deepseek41_encoding.py:856-909) — `def parse_tool_calls(index: int, text: str)`; Parse V4.1 DSML tool calls from text starting at the given index. Side effects: raises. Verdict: ok.
- `parse_message_from_completion_text` (serve/models/deepseek41_encoding.py:912-956) — `def parse_message_from_completion_text(text: str, thinking_mode: str)`; Parse a model completion text into a structured assistant message (V4.1 format). Side effects: none apparent. Verdict: ok.

## serve/models/ernie55.py (17 functions, 420 lines)

- `_json` (serve/models/ernie55.py:53-54) — `def _json(value, sort_keys: bool=True)`; no docstring; calls dumps Side effects: none apparent. Verdict: ok.
- `_content_text` (serve/models/ernie55.py:57-66) — `def _content_text(content)`; no docstring; calls isinstance, join, append, get, str Side effects: none apparent. Verdict: ok.
- `_head_prefix` (serve/models/ernie55.py:69-85) — `def _head_prefix(s: str, start: str)`; True when `s` may still grow into `<start name="...">`. Side effects: none apparent. Verdict: ok.
- `Ernie55Template.render` (serve/models/ernie55.py:93-210) — `def render(self, messages, tools=None, add_generation_prompt: bool=True, enable_thinking: bool=True, reasoning_effort: str | None=None, preserve_thinking: bool=True, parallel_tool_calls: bool=True, sort_keys: bool=True, **_)`; no docstring; calls append, extend, enumerate, len, strip, join Side effects: raises. Verdict: see F10, F36.
- `Ernie55Parser.__init__` (serve/models/ernie55.py:220-230) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls get, _tool_properties, isinstance Side effects: mutates self. Verdict: ok.
- `Ernie55Parser._args` (serve/models/ernie55.py:232-234) — `def _args(self, out: list, piece: str)`; no docstring; calls append, Event Side effects: none apparent. Verdict: ok.
- `Ernie55Parser._end_call` (serve/models/ernie55.py:236-239) — `def _end_call(self, out: list)`; no docstring; calls _args, append, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `Ernie55Parser._reasoning` (serve/models/ernie55.py:241-257) — `def _reasoning(self, out: list)`; no docstring; calls hold_back, min, len, append, Event, find Side effects: mutates self. Verdict: ok.
- `Ernie55Parser._content` (serve/models/ernie55.py:259-275) — `def _content(self, out: list)`; no docstring; calls hold_back, min, len, append, Event, find Side effects: mutates self. Verdict: ok.
- `Ernie55Parser._call` (serve/models/ernie55.py:277-352) — `def _call(self, out: list)`; no docstring; calls find, hold_back, lstrip, startswith, match, _args Side effects: mutates self. Verdict: ok.
- `Ernie55Parser.feed` (serve/models/ernie55.py:354-365) — `def feed(self, delta: str)`; no docstring; calls _reasoning, _content, _call Side effects: mutates self. Verdict: ok.
- `Ernie55Parser.finish` (serve/models/ernie55.py:367-384) — `def finish(self)`; no docstring; calls _args, append, Event, dumps, _decode_param Side effects: mutates self. Verdict: ok.
- `Ernie55.effort_level` (serve/models/ernie55.py:402-405) — `def effort_level(self, level)`; no docstring; calls isinstance, ValueError Side effects: raises. Verdict: ok.
- `Ernie55.template` (serve/models/ernie55.py:407-408) — `def template(self, source)`; no docstring; calls Ernie55Template Side effects: none apparent. Verdict: ok.
- `Ernie55.parser` (serve/models/ernie55.py:410-411) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Ernie55Parser Side effects: none apparent. Verdict: ok.
- `Ernie55.literal_tags` (serve/models/ernie55.py:413-416) — `def literal_tags(self, controls)`; no docstring; calls dict, chr, literal_tags, sorted, enumerate, items Side effects: none apparent. Verdict: ok.
- `Ernie55.forced_opening` (serve/models/ernie55.py:418-420) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/gemma4.py (21 functions, 428 lines)

- `_colon` (serve/models/gemma4.py:41-49) — `def _colon(s: str, i: int)`; The index of the `:` ending the bare key at `s[i:]`, or None while it may still arrive; a key holds none of the structure characters, so one before the colon is a ValueError. Side effects: raises. Verdict: ok.
- `_value` (serve/models/gemma4.py:52-117) — `def _value(s: str, i: int)`; (value, end) of the value written at `s[i:]`, or None while the text may still grow into one. Side effects: raises. Verdict: see F11.
- `Gemma4Parser.__init__` (serve/models/gemma4.py:126-136) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls bool Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._args` (serve/models/gemma4.py:139-141) — `def _args(self, out: list, piece: str)`; no docstring; calls append, Event Side effects: none apparent. Verdict: ok.
- `Gemma4Parser._put` (serve/models/gemma4.py:143-148) — `def _put(self, out: list, value)`; Writes the pending key and `value` into the arguments. Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._close` (serve/models/gemma4.py:150-155) — `def _close(self, out: list)`; The call's arguments closed into valid JSON; no "tool_call" follows. Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._reasoning` (serve/models/gemma4.py:158-175) — `def _reasoning(self, out: list)`; no docstring; calls find, hold_back, startswith, len, append, Event Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._content` (serve/models/gemma4.py:177-201) — `def _content(self, out: list)`; no docstring; calls min, startswith, append, hold_back, Event, len Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._begin` (serve/models/gemma4.py:204-209) — `def _begin(self, out: list, name: str)`; no docstring; calls ToolCall, _args, append, Event Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._end` (serve/models/gemma4.py:211-214) — `def _end(self, out: list)`; no docstring; calls _args, append, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `Gemma4Parser._call` (serve/models/gemma4.py:216-320) — `def _call(self, out: list)`; Advance inside a call; True when more may follow in the buffer. Side effects: mutates self. Verdict: ok.
- `Gemma4Parser.feed` (serve/models/gemma4.py:323-334) — `def feed(self, delta: str)`; no docstring; calls _reasoning, _content, _call Side effects: mutates self. Verdict: ok.
- `Gemma4Parser.finish` (serve/models/gemma4.py:336-353) — `def finish(self)`; End of generation: flush what is held. Side effects: mutates self. Verdict: ok.
- `_Renderer.__init__` (serve/models/gemma4.py:366-368) — `def __init__(self, source: str)`; no docstring; calls ChatTemplate Side effects: mutates self. Verdict: ok.
- `_Renderer.render` (serve/models/gemma4.py:370-385) — `def render(self, messages, tools=None, add_generation_prompt=True, **kwargs)`; no docstring; calls render, replace, append, get, dict, len Side effects: none apparent. Verdict: ok.
- `Gemma4.effort_level` (serve/models/gemma4.py:401-405) — `def effort_level(self, level)`; The frontend's level as the model takes it: every level thinks, `none` is the thinking switch's. Side effects: raises. Verdict: ok.
- `Gemma4.template_kwargs` (serve/models/gemma4.py:407-414) — `def template_kwargs(self, kwargs)`; The template's thinking switch, on unless the request turned it off (the template's own default is off); it has no levels. Side effects: none apparent. Verdict: ok.
- `Gemma4.template` (serve/models/gemma4.py:416-417) — `def template(self, source)`; no docstring; calls _Renderer Side effects: none apparent. Verdict: ok.
- `Gemma4.parser` (serve/models/gemma4.py:419-420) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Gemma4Parser Side effects: none apparent. Verdict: ok.
- `Gemma4.literal_tags` (serve/models/gemma4.py:422-425) — `def literal_tags(self, controls)`; no docstring; calls dict, chr, literal_tags, sorted, enumerate, items Side effects: none apparent. Verdict: ok.
- `Gemma4.forced_opening` (serve/models/gemma4.py:427-428) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/glm5next.py (20 functions, 271 lines)

- `GlmParser.__init__` (serve/models/glm5next.py:41-52) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls get, _tool_properties Side effects: mutates self. Verdict: ok.
- `GlmParser._text` (serve/models/glm5next.py:55-58) — `def _text(self, out: list, kind: str, upto: int)`; no docstring; calls append, Event Side effects: mutates self. Verdict: ok.
- `GlmParser._emit` (serve/models/glm5next.py:60-64) — `def _emit(self, out: list, upto: int)`; Report buf[:upto] as the current state's text. Side effects: mutates self. Verdict: ok.
- `GlmParser._start` (serve/models/glm5next.py:66-69) — `def _start(self, out: list)`; The call as it begins: the client gets its index before the argument pieces stream into it. Side effects: none apparent. Verdict: ok.
- `GlmParser._frag` (serve/models/glm5next.py:71-77) — `def _frag(self, out: list, name: str, value)`; One argument as a piece of the JSON object the client is streamed: the pieces of a call join into it. Side effects: mutates self. Verdict: ok.
- `GlmParser._commit` (serve/models/glm5next.py:79-91) — `def _commit(self, out: list)`; Close the current argument: a string stays as written, anything else the schema's type reads it as. Side effects: mutates self. Verdict: see F38.
- `GlmParser._end_call` (serve/models/glm5next.py:93-99) — `def _end_call(self, out: list)`; no docstring; calls append, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `GlmParser._drop_open` (serve/models/glm5next.py:102-108) — `def _drop_open(self)`; A model that starts with the `<think>` the prompt already opened: not reasoning text. Side effects: mutates self. Verdict: ok.
- `GlmParser._reasoning` (serve/models/glm5next.py:110-121) — `def _reasoning(self, out: list)`; Advance reasoning; True when the state changed and the buffer is worth looking at again. Side effects: mutates self. Verdict: ok.
- `GlmParser._content` (serve/models/glm5next.py:123-145) — `def _content(self, out: list)`; no docstring; calls hold_back, _emit, lstrip, find, rstrip, append Side effects: mutates self. Verdict: ok.
- `GlmParser._call` (serve/models/glm5next.py:148-197) — `def _call(self, out: list)`; Advance inside a call: the name, then each parameter between its own pair of markers, then the call's own end. Side effects: mutates self. Verdict: ok.
- `GlmParser.feed` (serve/models/glm5next.py:200-206) — `def feed(self, delta: str)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `GlmParser.finish` (serve/models/glm5next.py:208-219) — `def finish(self)`; End of generation: flush what is held. Side effects: mutates self. Verdict: ok.
- `Glm5Next.effort_level` (serve/models/glm5next.py:240-245) — `def effort_level(self, level)`; The frontend's level as this template names it: it knows only `low` and `high`, `max` is its own default, and a numbered budget splits the way the frontend's automatic effort does. Side effects: none apparent. Verdict: ok.
- `Glm5Next.template_kwargs` (serve/models/glm5next.py:247-252) — `def template_kwargs(self, kwargs: dict)`; no docstring; calls dict, pop Side effects: none apparent. Verdict: ok.
- `Glm5Next.template` (serve/models/glm5next.py:254-255) — `def template(self, source)`; no docstring; calls ChatTemplate Side effects: none apparent. Verdict: ok.
- `Glm5Next.parser` (serve/models/glm5next.py:257-258) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls GlmParser Side effects: none apparent. Verdict: ok.
- `Glm5Next.literal_tags` (serve/models/glm5next.py:260-261) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `Glm5Next.video_text` (serve/models/glm5next.py:263-265) — `def video_text(self, times, rows)`; no docstring; calls join Side effects: none apparent. Verdict: ok.
- `Glm5Next.forced_opening` (serve/models/glm5next.py:267-271) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/hy4flash.py (19 functions, 299 lines)

- `suffix_of` (serve/models/hy4flash.py:22-27) — `def suffix_of(source: str)`; The token suffix a template names (its HYTK variable). Side effects: raises. Verdict: ok.
- `Tags.__init__` (serve/models/hy4flash.py:33-43) — `def __init__(self, suffix: str)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `Tags.all` (serve/models/hy4flash.py:45-46) — `def all(self)`; no docstring; calls items, vars Side effects: none apparent. Verdict: ok.
- `Hy4Parser.__init__` (serve/models/hy4flash.py:53-64) — `def __init__(self, tags: Tags, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls get, _tool_properties Side effects: mutates self. Verdict: ok.
- `Hy4Parser._args` (serve/models/hy4flash.py:67-69) — `def _args(self, out: list, piece: str)`; no docstring; calls append, Event Side effects: none apparent. Verdict: ok.
- `Hy4Parser._end_call` (serve/models/hy4flash.py:71-74) — `def _end_call(self, out: list)`; no docstring; calls _args, append, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `Hy4Parser._reasoning` (serve/models/hy4flash.py:77-95) — `def _reasoning(self, out: list)`; Advance reasoning; True when the state changed. Side effects: mutates self. Verdict: ok.
- `Hy4Parser._content` (serve/models/hy4flash.py:97-108) — `def _content(self, out: list)`; no docstring; calls find, hold_back, len, append, Event Side effects: mutates self. Verdict: ok.
- `Hy4Parser._call` (serve/models/hy4flash.py:111-212) — `def _call(self, out: list)`; Advance inside the call block; True when more may follow in the buffer. Side effects: mutates self. Verdict: ok.
- `Hy4Parser.feed` (serve/models/hy4flash.py:215-226) — `def feed(self, delta: str)`; no docstring; calls _reasoning, _content, _call Side effects: mutates self. Verdict: ok.
- `Hy4Parser.finish` (serve/models/hy4flash.py:228-248) — `def finish(self)`; End of generation: flush what is held. Side effects: mutates self. Verdict: ok.
- `Hy4Flash.__init__` (serve/models/hy4flash.py:260-262) — `def __init__(self, suffix: str=OFFICIAL_SUFFIX)`; no docstring; calls Tags, _tokens Side effects: mutates self. Verdict: ok.
- `Hy4Flash._tokens` (serve/models/hy4flash.py:264-268) — `def _tokens(self)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `Hy4Flash.effort_level` (serve/models/hy4flash.py:270-275) — `def effort_level(self, level)`; The frontend's level as the template takes it: `no_think` is the thinking switch's, `max` is its own, and every other level is `high`. Side effects: raises. Verdict: ok.
- `Hy4Flash.template_kwargs` (serve/models/hy4flash.py:277-283) — `def template_kwargs(self, kwargs)`; no docstring; calls dict, pop Side effects: none apparent. Verdict: ok.
- `Hy4Flash.template` (serve/models/hy4flash.py:285-288) — `def template(self, source)`; no docstring; calls Tags, _tokens, ChatTemplate, suffix_of Side effects: mutates self. Verdict: see F32.
- `Hy4Flash.parser` (serve/models/hy4flash.py:290-291) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Hy4Parser Side effects: none apparent. Verdict: ok.
- `Hy4Flash.literal_tags` (serve/models/hy4flash.py:293-296) — `def literal_tags(self, controls)`; no docstring; calls dict, chr, literal_tags, sorted, enumerate, items Side effects: none apparent. Verdict: ok.
- `Hy4Flash.forced_opening` (serve/models/hy4flash.py:298-299) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/inkling2.py (37 functions, 650 lines)

- `_Blocks.__init__` (serve/models/inkling2.py:40-51) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls bool, JsonPrefix Side effects: mutates self. Verdict: ok.
- `_Blocks._text` (serve/models/inkling2.py:54-72) — `def _text(self, out: list, kind: str)`; no docstring; calls find, min, hold_back, len, append, Event Side effects: mutates self. Verdict: ok.
- `_Blocks._between` (serve/models/inkling2.py:74-112) — `def _between(self, out: list)`; no docstring; calls startswith, _open_call, any, min, hold_back, len Side effects: mutates self. Verdict: ok.
- `_Blocks._name` (serve/models/inkling2.py:115-129) — `def _name(self, out: list)`; no docstring; calls find, min, _open_call, strip, append, Event Side effects: mutates self. Verdict: ok.
- `_Blocks._open_call` (serve/models/inkling2.py:131-139) — `def _open_call(self, out: list, name: str)`; no docstring; calls ToolCall, _start, append, JsonPrefix, Event Side effects: mutates self. Verdict: ok.
- `_Blocks._start` (serve/models/inkling2.py:141-156) — `def _start(self, out: list)`; Sends "tool_start" once the call has a name: its header's, or the one its JSON opens with. Side effects: mutates self. Verdict: ok.
- `_Blocks._args_text` (serve/models/inkling2.py:158-165) — `def _args_text(self)`; The arguments' JSON text read so far, once the `{"name":...,"args":` prefix has passed. Side effects: mutates self. Verdict: see F33.
- `_Blocks._stream_args` (serve/models/inkling2.py:167-178) — `def _stream_args(self, out: list)`; Streams the arguments up to where they can be closed into valid JSON (the call object's own closing brace and the whitespace around the arguments stay out). Side effects: mutates self. Verdict: ok.
- `_Blocks._call` (serve/models/inkling2.py:180-198) — `def _call(self, out: list)`; no docstring; calls find, _start, _stream_args, _end_call, hold_back, append Side effects: mutates self. Verdict: see F39.
- `_Blocks._end_call` (serve/models/inkling2.py:200-222) — `def _end_call(self, out: list)`; no docstring; calls append, loads, get, isinstance, Event, ToolCall Side effects: mutates self. Verdict: ok.
- `_Blocks._whole` (serve/models/inkling2.py:224-231) — `def _whole(self)`; The call's JSON parses whole: a name and an object of arguments. Side effects: none apparent. Verdict: ok.
- `_Blocks.feed` (serve/models/inkling2.py:234-247) — `def feed(self, delta: str)`; no docstring; calls _between, _text, _name, _call Side effects: mutates self. Verdict: ok.
- `_Blocks.finish` (serve/models/inkling2.py:249-275) — `def finish(self)`; End of generation: flush what is held. Side effects: mutates self. Verdict: ok.
- `_open_tag` (serve/models/inkling2.py:292-299) — `def _open_tag(rest: str, pattern, head: str)`; (match, None) when `rest` starts with the tag; (None, MORE) while it may still arrive; (None, NO). Side effects: none apparent. Verdict: ok.
- `_skip` (serve/models/inkling2.py:302-304) — `def _skip(s: str, pos: int)`; `pos` moved past the whitespace there. Side effects: none apparent. Verdict: ok.
- `_json_whole` (serve/models/inkling2.py:307-315) — `def _json_whole(s: str)`; The JSON value at the start of `s`: (value, end) once it is whole, (None, MORE) while more text may complete it, (None, NO) when it is not JSON. Side effects: none apparent. Verdict: ok.
- `_json_may_grow` (serve/models/inkling2.py:318-335) — `def _json_may_grow(s: str)`; Whether `s` (JSON that does not parse yet) may still become JSON: a string or a bracket is still open. Side effects: none apparent. Verdict: ok.
- `_json_call` (serve/models/inkling2.py:338-351) — `def _json_call(s: str, tools: dict, final: bool)`; The call written as a JSON object at the start of `s`: {"name": <tool>, "arguments"|"args": {...}}, the form the model writes in the answer text when it does not open a call block. Side effects: none apparent. Verdict: ok.
- `_function_wait` (serve/models/inkling2.py:354-358) — `def _function_wait(rest: str)`; NO when `rest` cannot open a <functions.name>, MORE while it may still arrive. Side effects: none apparent. Verdict: ok.
- `_params` (serve/models/inkling2.py:361-388) — `def _params(s: str, pos: int, close: str, final: bool)`; The <parameter name=...> values up to `close` (which is consumed): (params, pos), or (MORE,)/(NO,) as parse_xml returns. Side effects: none apparent. Verdict: ok.
- `parse_xml` (serve/models/inkling2.py:391-455) — `def parse_xml(s: str, tools: dict, final: bool)`; The calls written at the start of `s` (which begins with an opener): ("call", [(name, params or args)], consumed), (MORE,) when the text may still grow into one, or (NO,). Side effects: none apparent. Verdict: ok.
- `_XmlCalls.__init__` (serve/models/inkling2.py:461-468) — `def __init__(self, tools: dict, stream_tools: bool)`; no docstring; calls _reset_track Side effects: mutates self. Verdict: ok.
- `_XmlCalls._call` (serve/models/inkling2.py:470-490) — `def _call(self, name: str, params)`; no docstring; calls isinstance, ToolCall, _tool_properties, get, Event, dumps Side effects: none apparent. Verdict: ok.
- `_XmlCalls.push` (serve/models/inkling2.py:492-546) — `def push(self, text: str, final: bool=False)`; no docstring; calls lstrip, parse_xml, _reset_track, content, append, min Side effects: mutates self. Verdict: ok.
- `_XmlCalls.push.content` (serve/models/inkling2.py:499-501) — `def content(t)`; no docstring; calls append, Event, _track Side effects: none apparent. Verdict: ok.
- `Inkling2Parser.__init__` (serve/models/inkling2.py:554-557) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls __init__, get, _XmlCalls, super, isinstance Side effects: mutates self. Verdict: ok.
- `Inkling2Parser._through` (serve/models/inkling2.py:559-571) — `def _through(self, events: list[Event], final: bool=False)`; no docstring; calls push, append Side effects: none apparent. Verdict: ok.
- `Inkling2Parser.feed` (serve/models/inkling2.py:573-574) — `def feed(self, delta: str)`; no docstring; calls _through, feed, super Side effects: none apparent. Verdict: ok.
- `Inkling2Parser.finish` (serve/models/inkling2.py:576-577) — `def finish(self)`; no docstring; calls _through, finish, super Side effects: none apparent. Verdict: ok.
- `_Renderer.__init__` (serve/models/inkling2.py:585-587) — `def __init__(self, source: str)`; no docstring; calls ChatTemplate Side effects: mutates self. Verdict: ok.
- `_Renderer.render` (serve/models/inkling2.py:589-601) — `def render(self, messages, tools=None, add_generation_prompt=True, **kwargs)`; no docstring; calls render, append, get, len, dict Side effects: none apparent. Verdict: ok.
- `Inkling2.effort_level` (serve/models/inkling2.py:622-627) — `def effort_level(self, level)`; The frontend's level as the template takes it: the level names are the template's own; a number from 1 to 100 is that many hundredths, at most 0.99. Side effects: none apparent. Verdict: ok.
- `Inkling2.template_kwargs` (serve/models/inkling2.py:629-634) — `def template_kwargs(self, kwargs)`; no docstring; calls dict, pop Side effects: none apparent. Verdict: ok.
- `Inkling2.template` (serve/models/inkling2.py:636-637) — `def template(self, source)`; no docstring; calls _Renderer Side effects: none apparent. Verdict: ok.
- `Inkling2.parser` (serve/models/inkling2.py:639-640) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Inkling2Parser Side effects: none apparent. Verdict: ok.
- `Inkling2.literal_tags` (serve/models/inkling2.py:642-645) — `def literal_tags(self, controls)`; no docstring; calls dict, chr, literal_tags, sorted, enumerate, items Side effects: none apparent. Verdict: ok.
- `Inkling2.forced_opening` (serve/models/inkling2.py:647-650) — `def forced_opening(self, name)`; no docstring; calls dumps Side effects: none apparent. Verdict: ok.

## serve/models/llama_qwen3.py (5 functions, 35 lines)

- `LlamaQwen3.template` (serve/models/llama_qwen3.py:22-23) — `def template(self, source)`; no docstring; calls ChatTemplate Side effects: none apparent. Verdict: ok.
- `LlamaQwen3.parser` (serve/models/llama_qwen3.py:25-26) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls OutputParser Side effects: none apparent. Verdict: ok.
- `LlamaQwen3.literal_tags` (serve/models/llama_qwen3.py:28-29) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `LlamaQwen3.video_text` (serve/models/llama_qwen3.py:31-32) — `def video_text(self, times, rows)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `LlamaQwen3.forced_opening` (serve/models/llama_qwen3.py:34-35) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/mistral5.py (14 functions, 151 lines)

- `_text` (serve/models/mistral5.py:20-26) — `def _text(content)`; no docstring; calls isinstance, any, join, TemplateRequestError, get Side effects: raises. Verdict: ok.
- `Mistral5Template.render` (serve/models/mistral5.py:34-35) — `def render(self, messages, tools=None, **kwargs)`; no docstring; calls render_spans Side effects: none apparent. Verdict: ok.
- `Mistral5Template.render_spans` (serve/models/mistral5.py:37-92) — `def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None, preserve_thinking=True, **_)`; no docstring; calls emit, groupby, any, TemplateRequestError, append, join Side effects: raises. Verdict: see F31.
- `Mistral5Template.render_spans.emit` (serve/models/mistral5.py:49-58) — `def emit(text: str, data: bool=False)`; no docstring; calls append, len Side effects: none apparent. Verdict: ok.
- `Mistral5Parser.__init__` (serve/models/mistral5.py:99-100) — `def __init__(self)`; no docstring; pure/local computation Side effects: mutates self. Verdict: ok.
- `Mistral5Parser.feed` (serve/models/mistral5.py:102-115) — `def feed(self, text: str)`; no docstring; calls groupby, append, Event, values, join Side effects: mutates self. Verdict: ok.
- `Mistral5Parser.finish` (serve/models/mistral5.py:117-118) — `def finish(self)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `Mistral5.effort_level` (serve/models/mistral5.py:130-133) — `def effort_level(self, level)`; no docstring; calls ValueError Side effects: raises. Verdict: ok.
- `Mistral5.supported_efforts` (serve/models/mistral5.py:135-136) — `def supported_efforts(self)`; no docstring; calls list Side effects: none apparent. Verdict: ok.
- `Mistral5.template` (serve/models/mistral5.py:138-139) — `def template(self, source)`; no docstring; calls Mistral5Template Side effects: none apparent. Verdict: ok.
- `Mistral5.control_mark` (serve/models/mistral5.py:141-142) — `def control_mark(self, tag)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `Mistral5.parser` (serve/models/mistral5.py:144-145) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Mistral5Parser Side effects: none apparent. Verdict: ok.
- `Mistral5.literal_tags` (serve/models/mistral5.py:147-148) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `Mistral5.forced_opening` (serve/models/mistral5.py:150-151) — `def forced_opening(self, name)`; no docstring; calls ValueError Side effects: raises. Verdict: ok.

## serve/models/museglimmer.py (27 functions, 385 lines)

- `_is_word` (serve/models/museglimmer.py:62-63) — `def _is_word(ch: str)`; no docstring; calls isascii, isalnum Side effects: none apparent. Verdict: ok.
- `_find_bare_header` (serve/models/museglimmer.py:66-76) — `def _find_bare_header(buf: str, after: int)`; Start index of the earliest bare header at/after `after` whose `to=...<|message|>` core is at most `_BARE_HEADER_MAX` characters (matching `_bare_tail`'s incremental lookback contract), or -1. Side effects: none apparent. Verdict: ok.
- `_bare_tail` (serve/models/museglimmer.py:79-108) — `def _bare_tail(buf: str, prev_word: bool=False)`; How many characters at the end of `buf` may still grow into a bare header of at most `_BARE_HEADER_MAX` core characters (held back while they stream; bounded so `self.buf` never grows past `_BARE_HEADER_MAX`). Side effects: none apparent. Verdict: ok.
- `_unattr` (serve/models/museglimmer.py:111-114) — `def _unattr(s: str)`; A name as the template's esc_attr wrote it, back to its text. Side effects: none apparent. Verdict: ok.
- `parse_calls` (serve/models/museglimmer.py:117-131) — `def parse_calls(body: str, tools: dict)`; The calls of a tool message's body: [(name, arguments)], or None when it holds no whole invoke. Side effects: none apparent. Verdict: ok.
- `GlimmerParser.__init__` (serve/models/museglimmer.py:140-146) — `def __init__(self, thinking: bool=True, tools: list[dict] | None=None, stream_tools: bool=True)`; no docstring; calls get, isinstance Side effects: mutates self. Verdict: ok.
- `GlimmerParser._header` (serve/models/museglimmer.py:148-174) — `def _header(self, out: list)`; no docstring; calls startswith, find, strip, min, len, split Side effects: mutates self. Verdict: ok.
- `GlimmerParser._end` (serve/models/museglimmer.py:176-188) — `def _end(self)`; Where the current message ends: (index, marker length), or (-1, 0) while it goes on. Side effects: none apparent. Verdict: ok.
- `GlimmerParser._text` (serve/models/museglimmer.py:190-204) — `def _text(self, out: list)`; no docstring; calls _end, _bare_tail, len, append, _is_word, Event Side effects: mutates self. Verdict: ok.
- `GlimmerParser._emit_calls` (serve/models/museglimmer.py:206-217) — `def _emit_calls(self, out: list, body: str)`; no docstring; calls parse_calls, ToolCall, append, Event, dumps Side effects: none apparent. Verdict: ok.
- `GlimmerParser._call` (serve/models/museglimmer.py:219-225) — `def _call(self, out: list)`; no docstring; calls _end, _emit_calls, replace Side effects: mutates self. Verdict: ok.
- `GlimmerParser.feed` (serve/models/museglimmer.py:227-238) — `def feed(self, delta: str)`; no docstring; calls _header, _call, _text Side effects: mutates self. Verdict: ok.
- `GlimmerParser.finish` (serve/models/museglimmer.py:240-258) — `def finish(self)`; End of generation: the message in flight ends here. Side effects: mutates self. Verdict: ok.
- `image_ids` (serve/models/museglimmer.py:261-265) — `def image_ids(tok, pad: int, rows: int)`; One picture as MuseGlimmerProcessor writes it in place of the template's <|patch|>: <|image_start|>, a <|patch|> per row, <|image_end|>. Side effects: none apparent. Verdict: ok.
- `video_text` (serve/models/museglimmer.py:268-272) — `def video_text(times: list[float], rows: int)`; One video in place of the template's <|video|>: <|vid_start|>, per two-frame group "Time: {t:.1f}s" and a <|video|> per row, the groups joined by <|vid_frame_separator|>, then <|vid_end|>. Side effects: none apparent. Verdict: ok.
- `_Renderer.__init__` (serve/models/museglimmer.py:281-283) — `def __init__(self, source: str)`; no docstring; calls ChatTemplate Side effects: mutates self. Verdict: ok.
- `_Renderer.render` (serve/models/museglimmer.py:285-311) — `def render(self, messages, tools=None, add_generation_prompt=True, **kwargs)`; no docstring; calls setdefault, render, append, get, strftime, dict Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.effort_level` (serve/models/museglimmer.py:335-344) — `def effort_level(self, level)`; The frontend's level as the template takes it: low, medium and high are its own, max is its xhigh; a number is the level of the nearest reasoning strength (8, 32, 256, 512). Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.template_kwargs` (serve/models/museglimmer.py:346-352) — `def template_kwargs(self, kwargs)`; The template has no switch that turns the reasoning off: off is its lowest strength. Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.format_kwargs` (serve/models/museglimmer.py:354-357) — `def format_kwargs(self, response_format)`; A json_schema format goes to the template, which states its schema in the system message. Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.template` (serve/models/museglimmer.py:359-360) — `def template(self, source)`; no docstring; calls _Renderer Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.image_ids` (serve/models/museglimmer.py:362-363) — `def image_ids(self, tok, pad, rows)`; no docstring; calls image_ids Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.video_text` (serve/models/museglimmer.py:365-366) — `def video_text(self, times, rows)`; no docstring; calls video_text Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.control_mark` (serve/models/museglimmer.py:368-369) — `def control_mark(self, tag)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.parser` (serve/models/museglimmer.py:371-372) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls GlimmerParser Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.literal_tags` (serve/models/museglimmer.py:374-379) — `def literal_tags(self, controls)`; no docstring; calls dict, chr, literal_tags, sorted, enumerate, items Side effects: none apparent. Verdict: ok.
- `MuseGlimmer.forced_opening` (serve/models/museglimmer.py:381-385) — `def forced_opening(self, name)`; After the prompt's (or a closed reasoning's) `<|start|>assistant`: the header of a message to the tool. Side effects: none apparent. Verdict: ok.

## serve/models/nemotron_h.py (6 functions, 86 lines)

- `NemotronHTemplate.render` (serve/models/nemotron_h.py:16-54) — `def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=True, preserve_thinking=True, **_)`; no docstring; calls join, append, get, isinstance, dumps, loads Side effects: none apparent. Verdict: ok.
- `NemotronH.template` (serve/models/nemotron_h.py:71-74) — `def template(self, source)`; no docstring; calls NemotronHTemplate, strip, ChatTemplate Side effects: none apparent. Verdict: ok.
- `NemotronH.parser` (serve/models/nemotron_h.py:76-77) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls OutputParser Side effects: none apparent. Verdict: ok.
- `NemotronH.literal_tags` (serve/models/nemotron_h.py:79-80) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `NemotronH.video_text` (serve/models/nemotron_h.py:82-83) — `def video_text(self, times, rows)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `NemotronH.forced_opening` (serve/models/nemotron_h.py:85-86) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/qwen.py (5 functions, 39 lines)

- `Qwen.template` (serve/models/qwen.py:24-25) — `def template(self, source)`; no docstring; calls ChatTemplate Side effects: none apparent. Verdict: ok.
- `Qwen.parser` (serve/models/qwen.py:27-28) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls OutputParser Side effects: none apparent. Verdict: ok.
- `Qwen.literal_tags` (serve/models/qwen.py:30-31) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `Qwen.video_text` (serve/models/qwen.py:33-36) — `def video_text(self, times, rows)`; no docstring; calls join Side effects: none apparent. Verdict: ok.
- `Qwen.forced_opening` (serve/models/qwen.py:38-39) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/qwen3_moe.py (5 functions, 35 lines)

- `Qwen3Moe.template` (serve/models/qwen3_moe.py:22-23) — `def template(self, source)`; no docstring; calls ChatTemplate Side effects: none apparent. Verdict: ok.
- `Qwen3Moe.parser` (serve/models/qwen3_moe.py:25-26) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls OutputParser Side effects: none apparent. Verdict: ok.
- `Qwen3Moe.literal_tags` (serve/models/qwen3_moe.py:28-29) — `def literal_tags(self, controls)`; no docstring; calls literal_tags Side effects: none apparent. Verdict: ok.
- `Qwen3Moe.video_text` (serve/models/qwen3_moe.py:31-32) — `def video_text(self, times, rows)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `Qwen3Moe.forced_opening` (serve/models/qwen3_moe.py:34-35) — `def forced_opening(self, name)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.

## serve/models/qwen4.py (12 functions, 143 lines)

- `Qwen4Template.__init__` (serve/models/qwen4.py:29-30) — `def __init__(self)`; no docstring; calls Qwen4ChatEncoder Side effects: mutates self. Verdict: ok.
- `Qwen4Template.render` (serve/models/qwen4.py:32-33) — `def render(self, messages, tools=None, **kwargs)`; no docstring; calls render_spans Side effects: none apparent. Verdict: ok.
- `Qwen4Template.render_spans` (serve/models/qwen4.py:35-58) — `def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None, preserve_thinking=True, **_)`; (prompt, plain, cuts): the encoder's segments joined, the character spans of its data segments (control-token text there is text) and the offsets between segments. Side effects: raises. Verdict: ok.
- `_as_text` (serve/models/qwen4.py:61-75) — `def _as_text(v)`; `v` (a string, or the JSON of one, or a call's arguments) with each mark back as its tag's text. Side effects: none apparent. Verdict: ok.
- `_event_text` (serve/models/qwen4.py:78-85) — `def _event_text(e: frontend.Event)`; The event as the client reads it: a control token the reply holds as text (a `<tool_call>` inside the thinking, a call that does not parse) is its tag's text. Side effects: none apparent. Verdict: ok.
- `Qwen4Parser.feed` (serve/models/qwen4.py:102-103) — `def feed(self, delta: str, *, final: bool=False)`; no docstring; calls _event_text, feed, super Side effects: none apparent. Verdict: ok.
- `Qwen4Parser.finish` (serve/models/qwen4.py:105-106) — `def finish(self)`; no docstring; calls _event_text, finish, super Side effects: none apparent. Verdict: ok.
- `Qwen4.template` (serve/models/qwen4.py:120-121) — `def template(self, source)`; no docstring; calls Qwen4Template Side effects: none apparent. Verdict: ok.
- `Qwen4.video_text` (serve/models/qwen4.py:123-125) — `def video_text(self, times, rows)`; no docstring; calls video_text, super Side effects: none apparent. Verdict: ok.
- `Qwen4.parser` (serve/models/qwen4.py:127-128) — `def parser(self, thinking, tools, stream_tools=True)`; no docstring; calls Qwen4Parser Side effects: none apparent. Verdict: ok.
- `Qwen4.effort_level` (serve/models/qwen4.py:130-134) — `def effort_level(self, level)`; The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is high, its default. Side effects: raises. Verdict: ok.
- `is_qwen4_template` (serve/models/qwen4.py:137-143) — `def is_qwen4_template(source: str)`; A template that writes thinking off as `<think></think>` (Qwen3.5's writes it with newlines): Qwen4's. Side effects: none apparent. Verdict: ok.

## serve/models/qwen4_encoding.py (21 functions, 618 lines)

- `EncodeSegment.__repr__` (serve/models/qwen4_encoding.py:58-61) — `def __repr__(self)`; no docstring; pure/local computation Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder.__init__` (serve/models/qwen4_encoding.py:96-102) — `def __init__(self)`; no docstring; pure/local computation Side effects: mutates self, raises. Verdict: ok.
- `Qwen4ChatEncoder.normalize_thinking_controls` (serve/models/qwen4_encoding.py:105-131) — `def normalize_thinking_controls(cls, enable_thinking: bool | None=None, reasoning_effort: ReasoningEffortType='high')`; Validate and normalize the thinking control values. Side effects: raises. Verdict: ok.
- `Qwen4ChatEncoder.normalize_messages` (serve/models/qwen4_encoding.py:133-187) — `def normalize_messages(self, messages: list[dict], *, preserve_thinking: bool | None=True)`; Return the message view shared by rendering and media extraction. Side effects: raises. Verdict: see F35.
- `Qwen4ChatEncoder.encode` (serve/models/qwen4_encoding.py:189-252) — `def encode(self, messages: list[dict], tools: list[dict] | None=None, *, add_generation_prompt: bool=False, enable_thinking: bool | None=None, reasoning_effort: ReasoningEffortType=None, preserve_thinking: bool | None=True)`; Build the segment list for a whole conversation. Side effects: raises. Verdict: ok.
- `Qwen4ChatEncoder._sp` (serve/models/qwen4_encoding.py:254-260) — `def _sp(self, segs, text, tag, trainable=False)`; scaffolding (special tokens recognized). Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._dt` (serve/models/qwen4_encoding.py:262-268) — `def _dt(self, segs, text, tag, trainable=False)`; data (special tokens NOT recognized -> anti-injection). Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._render_system` (serve/models/qwen4_encoding.py:270-281) — `def _render_system(self, segs, m, tools_norm)`; no docstring; calls _sp, get, _render_content, extend, any, _render_tools_block Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._render_user` (serve/models/qwen4_encoding.py:283-286) — `def _render_user(self, segs, m)`; no docstring; calls _sp, _render_content, get Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._render_tool` (serve/models/qwen4_encoding.py:288-292) — `def _render_tool(self, segs, m)`; no docstring; calls _sp, _render_content, get Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._render_assistant` (serve/models/qwen4_encoding.py:294-354) — `def _render_assistant(self, segs, m, *, thinking_off=False)`; no docstring; calls _sp, get, _render_content, reversed, strip, _dt Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._tool_call_segments` (serve/models/qwen4_encoding.py:356-383) — `def _tool_call_segments(self, tc: dict, *, trainable: bool)`; no docstring; calls _tc_fields, _normalize_arguments, append, extend, EncodeSegment, join Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._tool_call_id_index` (serve/models/qwen4_encoding.py:386-411) — `def _tool_call_id_index(tool_calls: Any)`; Map opaque call ids to rendered position and function name. Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._reorder_tool_results` (serve/models/qwen4_encoding.py:413-462) — `def _reorder_tool_results(self, messages: list[dict])`; Reorder each run of consecutive ``tool`` messages to match the preceding assistant's ``tool_calls`` order, matched by ``tool_call_id == tool_calls[].id`` (explicit tool_call_id association). Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._tc_fields` (serve/models/qwen4_encoding.py:465-469) — `def _tc_fields(tc: dict)`; no docstring; calls isinstance, get Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._normalize_arguments` (serve/models/qwen4_encoding.py:471-506) — `def _normalize_arguments(self, arguments: Any)`; Normalize arguments -> ordered list of (key, value). Side effects: raises. Verdict: ok.
- `Qwen4ChatEncoder._as_text` (serve/models/qwen4_encoding.py:509-512) — `def _as_text(v: Any)`; no docstring; calls isinstance, dumps Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._reasoning_to_text` (serve/models/qwen4_encoding.py:515-539) — `def _reasoning_to_text(cls, reasoning: Any)`; Collapse ``reasoning_content`` to the inner text of the think block. Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._render_tools_block` (serve/models/qwen4_encoding.py:541-570) — `def _render_tools_block(self, segs, tools_norm: list[dict])`; no docstring; calls _sp, _dt, dumps Side effects: none apparent. Verdict: ok.
- `Qwen4ChatEncoder._normalize_tools` (serve/models/qwen4_encoding.py:573-586) — `def _normalize_tools(tools)`; no docstring; calls isinstance, append, get, ValueError Side effects: raises. Verdict: ok.
- `Qwen4ChatEncoder._render_content` (serve/models/qwen4_encoding.py:589-618) — `def _render_content(self, segs, content, tag, *, trainable)`; no docstring; calls isinstance, _dt, _as_text, get, _sp, ValueError Side effects: raises. Verdict: ok.

## Coverage

Reviewed 581/581 functions across 28 files (serve/engine 318 in 12 files, serve/models 263 in 16 files). Unread functions: none. Every function above was read in full; trivial accessors/delegates are listed individually with one-line verdicts rather than grouped away.

