# Batch 1a — serve core: line-by-line review

Scope: subsystems `serve` (545 functions), `serve/api` (121) and `serve/util` (111) from `docs/codegraph/functions.jsonl` — 777 functions in 38 files. Every function body was read line by line in source. Static review only; no repo code was run. Prior findings in the root `SECURITY-REVIEW.md` are cross-referenced, not repeated. Findings with quoted evidence are in `serve-core-findings.md`; issue notes below point at them.

Checkout note: the working tree was on branch `bot/muse/codegraph-security-review`, not `dev`; the review covers the files as checked out. The branch was not switched (read-only assignment).

## serve/api/anthropic.py (6 functions)

- Collector assumes deltas follow a block and only finalizes tool JSON on the last block (anthropic.py:122-183); internal-invariant risk only, events are server-generated.
- Unknown event kind raises KeyError (anthropic.py:68-102 area) — same internal-invariant caveat.

| Function (lines) | What it does |
|---|---|
| `anthropic_error` (17-20) | A request error in the Messages API's format. |
| `anthropic_events` (23-119) | Generator translating svc.run() events into Anthropic Messages SSE event dicts (message/block lifecycle, usage, stop reason); yields (name, dict) or None pings. |
| `anthropic_events.start` (27-30) | Opens the next content block (text/thinking/tool_use) and returns its message_start/content_block_start events. |
| `anthropic_events.close` (43-44) | Closes the open content block if any; returns content_block_stop events. |
| `anthropic_events.delta` (46-52) | Wraps a delta payload as a content_block_delta event for the open block, opening one of `channel` first if needed. |
| `anthropic_collect` (122-183) | Folds anthropic_events() output into one non-streaming Messages response dict (content blocks, usage, stop reason). |

## serve/api/audio.py (7 functions)

- Voice allowlists defined at audio.py:20-22 are never enforced; any non-empty voice reaches the hook or the fallback prompt (audio.py:80-82,134). See findings.
- collect_speech joins hook output with no size cap; wav_header does not validate field ranges before struct.pack (audio.py:27-52).

| Function (lines) | What it does |
|---|---|
| `wav_header` (27-52) | Build a 44-byte little-endian RIFF/WAVE header (use 0xFFFFFFFF for streaming). |
| `pcm16_from_floats` (55-69) | Convert normalized float samples in [-1, 1] to little-endian signed 16-bit PCM. |
| `parse_speech_request` (72-119) | Validate and normalize an OpenAI /v1/audio/speech request body. |
| `_synthesize_pcm_chunks` (122-155) | Yield raw PCM16 byte chunks from the service/engine or a fallback token-driven frame. |
| `collect_speech` (158-163) | Synthesize a complete audio payload (WAV with exact data size, or raw PCM16). |
| `iter_speech_stream` (166-170) | Yield streaming audio bytes (streaming WAV header + PCM chunks, or raw PCM chunks). |
| `iter_speech_sse` (173-188) | Yield OpenAI speech SSE event dicts (`speech.audio.delta` and `speech.audio.done`). |

## serve/api/documents.py (32 functions)

- PDF cache is entry-counted (32), not byte-budgeted (documents.py:31-36,220-230). See findings.
- sources() thread-local policy is not nest-safe: an inner exit clears the outer policy (documents.py:75-82).
- Document name/context/body are interpolated into the <document> frame without escaping closing tags (documents.py:537-547): document content can break the frame. Inherent to ingestion; noted, low.
- Office XML cumulative/part caps exist; shared-strings/row/cell counts are bounded mainly by the XML size cap (documents.py:386-436).

| Function (lines) | What it does |
|---|---|
| `is_document` (49-50) | True when a content part is a document part (type document/input_file/file). |
| `has_document` (53-54) | True when any part of message content is a document part. |
| `expand_documents` (57-71) | `content` with each document part replaced by its text and image items, in place. |
| `sources` (75-82) | While a request is turned into messages: a document named by URL or path is read under `allowed`, the policy its images get. |
| `_fetch` (85-92) | Fetches document bytes for a source (URL/path/base64) under the request's image-source policy; raises ValueError when refused. |
| `_given` (95-96) | Coerces a possibly-None metadata value to a stripped string ('' when absent/non-string). |
| `_url_name` (99-108) | The file name a URL or a path ends in (either separator). |
| `_document_items` (112-129) | Extracts (name, context, source-or-text) items from an OpenAI-style document/file content part. |
| `_anthropic` (132-177) | Extracts (name, context, source-or-text) items from an Anthropic document content block (base64/text/url source). |
| `_data_url` (180-195) | file_data as (media type, bytes): a data: URL, or bare base64 as some clients send it. |
| `_b64` (198-206) | Base64-decodes `value` (data-URL aware) with a size cap; ValueError naming `what` on bad input. |
| `_read` (210-248) | A document's items; `want` (a Basalt extension: "1-5,8") names the PDF pages to read, None all of them. |
| `_read_pdf` (251-295) | (pages, the pages read as named or None for all, items) for a PDF: a text item per run of text pages and an image item per page read as its image. |
| `_page_list` (298-325) | The 0-based pages `want` names ("3", "1-5", "1-5,8", or a number), in order without repeats, and the 1-based ranges as text; None names every page. |
| `_scan_of` (328-356) | The largest embedded image of a page as a data: URL, or None when it has fewer than `min_pixels`. |
| `_office_kind` (367-383) | Sniffs an Office zip's kind (docx/xlsx/pptx) from its member names; None when not one. |
| `_read_office` (386-413) | (text, the frame's count attribute) of a Word, PowerPoint or Excel file. |
| `_xml` (416-436) | Reads and XML-parses one zip member under cumulative size caps tracked in `state`; returns the ElementTree root. |
| `_resolve_ooxml_target` (439-446) | Resolve an OOXML relationship Target against `base` (handling ./, ../, leading /, and backslashes). |
| `_targets` (449-460) | (name, part path) of the slides or sheets `main` lists, in its order, through its relationships. |
| `_text_of_node` (463-464) | Concatenated text of all `tag` descendants of an XML node. |
| `_paragraphs` (467-468) | Joins an XML document's paragraphs (p_tag/t_tag) into plain text, one paragraph per line. |
| `_docx` (471-492) | Plain text of a DOCX body: paragraphs and table cells in document order. |
| `_docx.para` (472-481) | One DOCX paragraph's text, with tabs/breaks and hyperlink runs inlined. |
| `_column` (495-500) | The 0-based column of a cell reference ("C7" is 2), -1 without one. |
| `_sheet` (503-522) | Plain text of one XLSX sheet: rows of tab-joined cell values, shared strings resolved. |
| `_clean` (526-529) | Normalizes extracted text: strips control characters and collapses excess blank lines/spacing. |
| `_quoted` (532-534) | A client-given name as one quoted line. |
| `_header` (537-540) | The <document> frame header line: name, page count, context and how it was read. |
| `_wrap` (543-547) | Wraps extracted document body text in its <document>...</document> frame with header. |
| `_framed` (550-562) | A PDF's cached page items inside its document frame. |
| `_text_item` (565-566) | A text content-part dict {type: text, text} for a document frame. |

## serve/api/embeddings.py (5 functions)

- dimensions has no upper bound and the fallback allocates [0.0]*dim per input (embeddings.py:50-53,64,90-91). See findings.
- Input count and total text length are bounded only by the global payload cap; hook result count is not checked against input count.

| Function (lines) | What it does |
|---|---|
| `l2_normalize` (13-19) | L2-normalize a float vector; zero vectors remain zero. |
| `encode_base64_f32` (22-25) | Pack a float vector as little-endian float32 and base64-encode it. |
| `parse_embeddings_request` (28-59) | Validate and normalize an OpenAI /v1/embeddings request body. |
| `_fallback_embed` (62-74) | Deterministic token-ID projection fallback when the engine has no native embed() hook. |
| `compute_embeddings` (77-117) | Tokenize `parsed['inputs']`, compute L2-normalized embeddings, and format OpenAI response. |

## serve/api/grammar.py (6 functions)

- Recursive _strict over client tools/schema can raise RecursionError; the POST dispatcher maps it to 400 (handler.py:1082-1087), so impact is a refused request, not a crash.

| Function (lines) | What it does |
|---|---|
| `_strict` (20-26) | True when a tool list (any API shape, namespaces included) or a schema spec has strict: true. |
| `_as_function` (29-32) | A tool in the OpenAI function-object shape. |
| `grammar_spec` (35-65) | The `grammar` value for a request, or None. |
| `unenforced` (68-71) | True when response_format asks for JSON output but the request would get no grammar key. |
| `engine_key` (74-79) | The engine protocol's ` grammar=<JSON>`: compact, ASCII, no space (the line is split at spaces). |
| `gprompt_key` (82-84) | The engine protocol's ` gprompt=<N>` when generated or forced tokens already follow the prompt. |

## serve/api/images.py (5 functions)

- guidance_scale accepts NaN/Infinity (only < 0.0 is checked, images.py:81-83); seed and prompt length unbounded.
- No Service.generate_image exists anywhere in serve/, so the route always 400s after validation (images.py:126-128). See findings (dead code).

| Function (lines) | What it does |
|---|---|
| `parse_image_size` (31-47) | Parse an OpenAI `size` string such as '1024x1024' into (width, height). |
| `validate_images_request` (50-95) | Validate an OpenAI `/v1/images/generations` JSON body; raises ValueError (HTTP 400) on bad input. |
| `encode_png_rgb_bytes` (98-120) | Encode raw interleaved RGB uint8 bytes [height, width, 3] into a PNG byte buffer. |
| `encode_png_rgb_bytes._chunk` (114-116) | One PNG chunk: length + tag + payload + CRC32. |
| `handle_images_generation` (123-157) | Execute `/v1/images/generations` against `svc` and return OpenAI-formatted JSON. |

## serve/api/logit_bias.py (3 functions)

| Function (lines) | What it does |
|---|---|
| `normalize` (11-33) | The request's `logit_bias` as {token id: bias}; ValueError naming the problem otherwise. |
| `engine_key` (36-41) | The engine protocol's ` logit_bias=id:value,...` (sorted by id), or nothing. |
| `checked` (44-57) | The request's bias, refused when this engine cannot apply it. |

## serve/api/logprobs.py (12 functions)

- Engine-supplied logprob alternatives are unbounded and NaN/Infinity floats pass through to JSON output (logprobs.py:36-63); see invalid-JSON finding.
- Channels.pending can grow while the parser emits no showing event (logprobs.py:89-159).

| Function (lines) | What it does |
|---|---|
| `checked` (18-28) | The alternatives a Chat Completions request asks for (0..20), or None for no logprobs; ValueError if bad. |
| `engine_key` (31-33) | The engine protocol's ` logprobs=K`, or nothing. |
| `parse_line` (36-45) | `<id> <lp> [<id>:<lp> ...]` (a P line after its tag, a BP line after its slot); None if malformed. |
| `token` (48-54) | `tid` as a Token carrying its P line when the line is for this id, else the plain id. |
| `entry` (57-63) | OpenAI's logprobs entry for pick `t`: token text, logprob, UTF-8 bytes and the likeliest alternatives. |
| `entry.one` (59-61) | One logprob alternative dict {token, logprob, bytes} for token id `tid`. |
| `logprobs_part` (66-73) | The `logprobs` object: the answer's tokens (OpenAI's `content`), then the thinking's and each tool call's tokens when there are any. |
| `Channels.__init__` (89-90) | Inits channel state: thinking flag, pending entries, open tool-call index. |
| `Channels._drop_tag` (92-100) | Drop held pieces of a split closing tag from pending; keep any earlier real text (e.g. whitespace). |
| `Channels.token` (102-134) | A token fed to the parser (`entry` None: one the server wrote itself), the parser's state before and after it and its events: the entries whose channel is now known, as (channel, entry, call index or None). |
| `Channels.finish` (136-147) | The parser's last events: the entries still waiting go with them, else with the last call or the answer. |
| `Channels._flush` (149-159) | Flushes pending logprob entries as (channel, entry, index) tuples when the channel changes or at finish. |

## serve/api/logs.py (1 functions)

- SSE log stream capped at 8 clients; limit capped 1-500, `after` unbounded but harmless.

| Function (lines) | What it does |
|---|---|
| `stream_logs` (7-50) | SSE stream of log lines after the client's last id (capped clients); restores socket timeout on exit. |

## serve/api/openai.py (9 functions)

- openai_collect assumes every chunk has choices[0] (openai.py:175-222); a usage-only chunk with empty choices would IndexError if ever collected. Internal invariant today.

| Function (lines) | What it does |
|---|---|
| `checked_return_progress` (17-23) | llama.cpp's `return_progress`: true sends `prompt_progress` with the chunks of the prompt read; ValueError (a 400 before streaming) for anything but a boolean. |
| `checked_n` (26-31) | `n`: this server answers one choice per request (the engine generates one sequence), so anything but 1 is a 400 before streaming rather than a silently shorter reply. |
| `checked_stream_options` (34-49) | `stream_options.include_usage`: True when the stream ends with OpenAI's usage-only chunk. |
| `finish_reason` (52-55) | `finish` (Service.run's done reason) as an OpenAI `finish_reason`: "length" is the token cap or the context room, and a stop, a cancel, an engine error and a client that left all read "stop", the only word OpenAI has. |
| `openai_chunks` (58-164) | Generator translating svc.run() events into OpenAI chat-completion chunk dicts (content/reasoning/tool deltas, usage, finish); yields dicts or None pings. |
| `openai_chunks.chunk` (70-78) | Builds one chat.completion.chunk dict wrapping `delta` and optional finish_reason. |
| `openai_chunks.progress_chunk` (83-97) | llama.cpp's way: a chunk with an empty assistant delta that carries `prompt_progress`; None when it says nothing new. |
| `_is_json` (167-172) | True when `text` parses as a JSON object/array (for json_object finish checks). |
| `openai_collect` (175-222) | Folds openai_chunks() output into one non-streaming chat completion dict (message, tool calls, usage). |

## serve/api/responses.py (32 functions)

- Assembler.snapshot() deep-copies the whole growing response and is called for created/in-progress events (responses.py:486-491). See findings.
- Duplicate tool names overwrite the name map while both tools stay offered; unknown string tool types are silently skipped as hosted tools.
- encrypted_content is unauthenticated base64: a client can forge its own replayed reasoning text (own conversation only). Info.

| Function (lines) | What it does |
|---|---|
| `ResponsesError.__init__` (42-44) | Stores message/param/code/status/kind for a Responses API error. |
| `ResponsesError.body` (46-47) | The error response body dict for this ResponsesError. |
| `error_body` (50-51) | Builds a Responses API error body dict from message/kind/param/code. |
| `new_id` (54-55) | A random id with `prefix` (uuid hex suffix). |
| `_content` (59-110) | A message's (or a tool output's) content -> the template's form: a string, or text and image parts. |
| `_reasoning_text` (113-137) | The thinking of a reasoning item: reasoning_text content, else our own encrypted_content. |
| `_arguments` (140-152) | A function_call's arguments as the mapping the template renders; non-object arguments are kept as text. |
| `_tool_output` (155-161) | Validates a function_call_output item and returns (call_id, output text); ResponsesError on bad shape. |
| `input_messages` (164-262) | `instructions` + `input` -> the chat template's messages. |
| `input_messages.turn` (182-189) | Appends a message turn (role + content parts) to the converted message list. |
| `_order_tool_results` (265-286) | Reorder each run of tool messages to match the preceding assistant turn's calls, then drop the private ids. |
| `request_tools` (289-355) | -> (template tools or None, {template name: (namespace, name, kind)}, names of hosted tools left out). |
| `request_tools.add` (296-325) | Registers one Responses tool (function/namespace/custom) into the chat tool list and name map, validating shape. |
| `allowed_tool_choice` (358-385) | Resolve a Responses allowlist against the tools this server can offer. |
| `text_format` (388-408) | `text.format` -> the chat path's response_format (None: plain text). |
| `check_request` (411-430) | What this stateless server cannot do, refused before anything runs. |
| `requested_logprobs` (433-440) | The alternatives a response's output text carries (`top_logprobs`, 0..20) when `include` names message.output_text.logprobs, else None; a bad top_logprobs is refused. |
| `template_kwargs` (443-448) | Template kwargs from a Responses request (reasoning effort, text format hints). |
| `Assembler.__init__` (455-478) | Inits the Responses stream assembler: response skeleton, output items, tool-name map, counters. |
| `Assembler.event` (481-484) | Builds one Responses SSE event dict with sequence number and type. |
| `Assembler.snapshot` (486-487) | Deep copy of the whole in-progress response object (see findings: quadratic on long streams). |
| `Assembler.start` (489-491) | response.created + response.in_progress events with a full snapshot each. |
| `Assembler.in_progress` (493-495) | A keep-alive event; SSE comments would not reset a client's idle timer. |
| `Assembler._open` (497-510) | Opens an output item (message/reasoning/function_call): added + part-added events. |
| `Assembler.index` (513-514) | Index of the current (last) output item. |
| `Assembler.close` (516-554) | Closes the open output item: done events for part and item, final text/arguments assembled. |
| `Assembler.logprob` (556-564) | A generated token's logprobs (Service.run's "logprobs" event): the answer's and the thinking's ride their next text delta, a call's go on its item when it closes. |
| `Assembler.feed` (566-627) | Feeds one parser Event (reasoning/content/tool) into the assembler; returns Responses SSE events. |
| `Assembler._call_item` (629-639) | The function_call output item dict for a completed tool-call event. |
| `Assembler.finish` (641-675) | Close open items, then complete the response or mark a cut-off reply incomplete. |
| `Assembler.failed` (677-684) | response.failed: an error after the stream started (the HTTP status is already sent). |
| `collect` (687-693) | The non-streaming answer: the latest response object in `events` (None if none was emitted). |

## serve/api/structured.py (3 functions)

- Recursive check_refs can raise RecursionError on deeply nested client schema; mapped to 400 by the POST dispatcher (handler.py:1082-1087).

| Function (lines) | What it does |
|---|---|
| `check_format` (5-39) | True for a JSON response format (json_object or json_schema), False for plain text. |
| `check_format.check_refs` (29-37) | Recursively checks a JSON schema's $ref values resolve inside the schema; ValueError on a dangling ref (RecursionError on pathological nesting, caught as 400 by the handler). |
| `anthropic_format` (42-59) | The chat path's response_format for an Anthropic request's `output_config.format` (or the older top-level `output_format`), or None for plain text. |

## serve/config.py (37 functions)

- Several numeric options lack bounds (idle-sleep/idle-unload/min-free-vram-mib, config.py:723-756). See findings.
- Duplicate JSON keys and duplicate normalized keys (max-running vs max_running) silently last-win/append (config.py:196-259).
- checked_sampling prints a warning on every request carrying non-default rep_pen_slope (config.py:493-495): client-triggerable log spam. See findings.
- Error messages embed full client values with !r; a huge value makes a huge error/log line.
- Engine flag names from config are not syntactically validated; check_engine_flags treats any value word starting '--' as a flag, falsely rejecting legitimate values.

| Function (lines) | What it does |
|---|---|
| `engine_flags_of` (33-44) | The long flags the engine binary accepts, as it lists them itself (`--list-flags`, which touches no GPU); None when it cannot be run. |
| `server_options` (47-50) | {name: action} of the server's own options (names without the dashes), apart from --config and --help. |
| `grammar_words` (53-57) | The engine words that make grammar enforcement available: `--grammar on` whenever the engine binary has the flag (a request's grammar key enforces; the server option only decides which requests carry one), so an engine without it still starts. |
| `split_engine_extras` (60-73) | The unknown command-line words, which go to the engine as typed: it parses its own flags and their values. |
| `engine_words` (80-98) | The engine words for one config entry: a switch is true (the flag) or false (nothing), a string or number is one value, and a flag that takes several values (`ENGINE_VALUE_FORMS`) is a list of exactly that many. |
| `option_words` (118-157) | The command-line words of one server option from a config file, so every command-line check applies. |
| `config_name` (160-161) | Normalizes a config key to its canonical dashed lowercase form. |
| `config_dir` (164-167) | The directory a config file's relative paths resolve against: where the file is named, not where a symlink's target lives. |
| `read_config` (170-193) | The file's object, of this format and version; ValueError for anything else. |
| `load_config_file` (196-259) | A --config JSON file {"version": 2, "server": {...}, "engine": {...}, "models": [{...}]}. |
| `model_settings` (262-288) | parse_settings() for each model the server runs: the --config file's entries, else the command line's one. |
| `parse_settings` (291-317) | (args, argv, file_words, cli_words): parsed options, their source words and the engine words from each. |
| `check_engine_flags` (320-327) | ValueError naming the first flag (a word starting with `--`) the engine rejects; value words are not names (unchecked when the binary is unreadable). |
| `engine_groups` (330-338) | `words` as [flag, value, ...] groups, each starting at a word that begins with `--`. |
| `engine_item` (347-352) | One engine flag with its values as `name=value`; a switch is its bare name. |
| `start_items` (355-369) | The engine words from --config and the command line as key=value items for a model's startup line, a flag given twice shown once with the value that wins. |
| `slots_text` (372-374) | The startup slot line: the slots and the context each one can reach (the KV pool) or holds (--no-kv-pool). |
| `with_spec` (377-379) | A model's items with `spec=N` the window the engine will run (its --gpu-plan answer), not the flag as given. |
| `shared_line` (382-387) | The items every model shares, with the idle sleep when all of several models sleep after the same time; and whether it took the sleep (the models then do not say it each). |
| `model_line` (390-392) | A model's startup line: its name padded to the column of the longest name, then its items. |
| `_num` (395-401) | True when `v` is a finite int/float (not bool). |
| `_whole` (404-409) | True when `v` is a whole number (int, or float with integral value; not bool). |
| `more_samplers_on` (453-459) | The MORE_SAMPLERS names the request (or a defaults dict) switches on, in MORE_SAMPLERS order; [] when none. |
| `checked_sampling` (462-495) | A request's sampling fields against SAMPLING_KEYS (the model file's rules): ValueError naming the first one out of range, so the request gets a 400 before streaming; a field left out or null takes the defaults. |
| `sampling_defaults_from_config` (498-519) | The model file's sampling defaults (its GGUF metadata's general.sampling.* keys, serve/engine/modelfile.py): defaults for fields a request omits (temperature, top_p, top_k, min_p, presence/repetition/frequency penalties, penalty_last_n, seed). |
| `sampling_option` (522-534) | argparse type for the launch option of one sampling key: the model file's check on the typed value. |
| `sampling_option.parse` (526-533) | argparse type for one sampling option: parses 'key=value' text into a typed value. |
| `sampling_items` (542-545) | The effective sampling defaults as items, leaving out those that change nothing. |
| `vision_setting` (548-553) | argparse type: one of the --vision modes. |
| `image_url_host` (556-562) | argparse type: HOST or HOST:PORT an image URL from another machine may name. |
| `port_number` (565-573) | argparse type: a TCP port, 0..65535 (0: one the system picks). |
| `running_count` (576-584) | argparse type: a whole number of request slots, 1..RUNNING_MAX. |
| `budget_count` (587-595) | argparse type: a token count, a whole number >= 0 (0: none). |
| `answer_room` (598-608) | argparse type: auto, or a whole number of tokens >= 0 (0: none). |
| `cost_rate` (611-619) | argparse type: a per-million-token price in USD, a finite number >= 0. |
| `video_tokens` (622-630) | argparse type: a video's token budget, a whole number from 64 to 262144. |
| `build_parser` (633-802) | Builds the full argparse parser for the server CLI (all --options; see findings on missing numeric bounds). |

## serve/docs_api.py (12 functions)

- Symlinked .md files are indexed and searchable even when they point outside docs/ (docs_api.py:63-68), while read() confines by resolve. See findings.
- _load holds the index lock while reading/building the whole index; stamp is path+mtime only, so same-mtime edits can serve stale (docs_api.py:108-152).
- Search query term count unbounded; a short prefix term expands over much of the vocabulary (docs_api.py:154-204).

| Function (lines) | What it does |
|---|---|
| `query_terms` (34-39) | The words of a query, lower-cased and stemmed, filler words dropped (all of them kept if nothing else is left). |
| `_stem` (42-46) | Crude suffix stemmer for search terms (ing/ies/es/ed/s); 'bodies' -> 'bod', not 'body'. |
| `DocsError.__init__` (50-52) | Stores HTTP status and message for a docs API error. |
| `_files` (55-71) | Lists (relative path, full path, mtime_ns) of every .md file under base; symlinked files are followed, symlinked dirs are not. |
| `_files.walk` (58-68) | Recursive scandir walk collecting .md files, skipping SKIP dirs at the top level. |
| `split_sections` (74-94) | Every heading's section as {level, heading, body, start, end}: the body runs to the next heading of any level, `start` to `end` (lines) to the next of the same or a higher one. |
| `DocsIndex.__init__` (98-103) | Inits the docs index for `base` (default: repo docs/): lock, stamp, empty sections/index. |
| `DocsIndex.available` (105-106) | True when the docs directory exists. |
| `DocsIndex._load` (108-152) | Rebuilds the section index if the file stamp changed; returns (sections, index) — holds the lock while reading files. |
| `DocsIndex.search` (154-204) | Ranked full-text search over doc sections for `query`; returns result dicts with snippets. |
| `DocsIndex.read` (206-229) | Reads one doc file (path confined to base after resolve) or one named section of it. |
| `_snippet` (232-240) | A short excerpt of `body` around the first search-term hit. |

## serve/frontend.py (93 functions)

- Jinja ImmutableSandboxedEnvironment, but rendering has no timeout or output-size cap; client messages/tools drive the work (frontend.py:54-71).
- Global stable tool-order cache retains up to 64 tuples of client tool names across clients (frontend.py:578-637). See findings.
- _tool_properties returns a non-dict `properties` value as-is; callers then .get() on it (frontend.py:1141-1147). See findings.
- _parts_of silently drops unknown/non-dict content parts; conversion accepts arbitrary non-empty roles and empty message lists (frontend.py:217-253,678-837).
- OutputParser._scan_tail += delta can grow quadratically while a call header streams without '>' (frontend.py:1847-1848). Info.

| Function (lines) | What it does |
|---|---|
| `_Generation.parse` (38-41) | Parses the generation-prompt tail of a rendered template into (prefix, suffix) around the answer slot. |
| `_Generation._body` (43-44) | The template body with the generation prompt applied, for the caller's render. |
| `ChatTemplate.from_file` (51-52) | Loads a ChatTemplate from a Jinja file path. |
| `ChatTemplate.__init__` (54-66) | Compiles the Jinja chat template in an ImmutableSandboxedEnvironment with raise_exception/tojson helpers. |
| `ChatTemplate.__init__.raise_exception` (55-56) | Jinja helper: raises ValueError with `message` from inside a template. |
| `ChatTemplate.__init__.tojson` (58-59) | Jinja tojson filter: json.dumps with the given formatting options. |
| `ChatTemplate.render` (68-71) | Renders messages/tools through the chat template to the prompt string (no output cap; see findings). |
| `TextParts.__new__` (80-83) | str subclass carrying its source text parts alongside the joined string. |
| `_text_of` (86-102) | Plain text of message content (string, or text parts joined); non-text parts dropped. |
| `effort_kwargs` (115-127) | A client's reasoning effort as template kwargs; unknown values are a 400. |
| `budget_effort` (130-137) | A thinking budget in tokens (Anthropic's budget_tokens, llama.cpp's reasoning_budget) -> a level: up to 2048 low, up to 8192 medium, else high. |
| `llama_budget` (140-152) | llama.cpp's reasoning_budget as template kwargs: 0 is thinking off, -1 (any negative) is unbounded, which asks for the model's highest effort, N > 0 is a token budget, and names a level as Anthropic's budget does. |
| `preserve_kwargs` (155-161) | llama.cpp's chat_template_kwargs.preserve_reasoning: keep earlier turns' thinking in the prompt. |
| `_has_image` (164-166) | True when message content holds an image part. |
| `_image_source` (169-179) | An image part's source as a data: URL, http(s) URL or local path (OpenAI, Responses and Anthropic shapes). |
| `_video_source` (182-202) | A video part's source as a data: URL, http(s) URL or local path: OpenAI's video_url (a string or {"url"}), llama.cpp's input_video ({"url"} or {"data", "format"}), the Responses API's input_video with a video_url string, and the Anthropic-style video block (a "source" of type base64 or url, as an im |
| `_video_item` (205-214) | The template's video item: its source and the sampling the part asks for (on the part or in video_url). |
| `_parts_of` (217-241) | The one form of message and tool result content in every API: a string without images or videos, else its list of text, image and video items. |
| `images_of` (244-247) | The image sources of the conversation in prompt order. |
| `media_of` (250-253) | The image and video items of the conversation in prompt order, each with the role of its message. |
| `literal_tags` (271-275) | LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer. |
| `_common_prefix` (278-285) | Longest common prefix of a list of words (trie building). |
| `_trie_regex` (288-313) | Compile a prefix-factored regex matching any non-empty literal in `words`. |
| `_trie_regex.emit` (297-311) | Emits the regex fragment for one trie node of literal tags. |
| `_can_single_pass` (316-348) | True when single-pass regex substitution is guaranteed identical to sequential str.replace for `items`. |
| `_chars_regex` (351-369) | Build a compact character-class regex with contiguous codepoint ranges for single-char marks. |
| `_tag_matcher` (373-379) | Compiled regex matching any literal tag, longest first, from (tag, mark) items. |
| `_unmark_matcher` (383-390) | Compiled regex matching the private-use marks, for unmarking. |
| `_matcher_for` (397-398) | Cached (mark, unmark) regex pair for a literal-tag dict. |
| `_mark_with` (401-411) | Replaces literal control-tag text in `text` with private-use marks so it tokenizes as plain text. |
| `_mark` (414-416) | Marks literal tags in `text` using the default LITERAL_TAGS set. |
| `_mark_deep_with` (419-426) | Deep-marks literal tags in every string inside a nested dict/list structure (keys unmarked). |
| `_mark_deep` (429-431) | Deep-marks with the default LITERAL_TAGS set. |
| `_is_source` (434-437) | An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is neither scanned nor marked. |
| `_has_tag_with` (440-447) | True when any string in the nested structure contains a literal tag (or its mark prefix). |
| `_has_tag` (450-454) | Deep tag check with the default LITERAL_TAGS set. |
| `_keep_tool_result_wrap` (460-490) | A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by exactly that pair; only the text inside is marked. |
| `_keep_tool_result_wrap.wrapped` (467-469) | True when `text` already carries the tool-result wrapper. |
| `_keep_tool_result_wrap.wrap` (471-476) | Wraps tool-result text in the dialect's wrapper, first/last aware. |
| `mark_think_literals` (493-531) | (messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come back when there are none. |
| `unmark_think_literals` (537-554) | The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text. |
| `_late_system_to_user` (557-560) | Turn system messages after the first into user messages in place; the template allows system only first, and merging would change the prompt start and lose the cache. |
| `_object_list` (563-575) | A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a ValueError naming `name`. |
| `stable_tool_order` (583-613) | Put `tools` in the order their names were first seen, so a client that lists the same tools in another order keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole conversation). |
| `_tool_list` (616-637) | A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None); anything else is a ValueError, no value is no tools. |
| `_order_chat_tool_results` (640-661) | Restore a complete, unambiguous run of tool results to its assistant's call order. |
| `_checked_tool_call` (664-675) | Validate a tool call's function name and normalize non-dict arguments for Jinja templates. |
| `openai_to_messages` (678-744) | OpenAI Chat Completions -> (template messages, template tools, template kwargs). |
| `pin_billing_stamp` (750-771) | Pin Claude Code's per-request billing stamp to f's. |
| `anthropic_to_messages` (774-837) | Anthropic Messages -> (template messages, tools, kwargs). |
| `_tail` (872-874) | The end of `text` that may still be the start of `tag`: its last len(tag) - 1 characters. |
| `_full_close_end` (877-884) | For the `</parameter>` at `at`: the index just past the `</function>` and `</tool_call>` (`close`) that follow it (whitespace between), or -1 when the three are not all there. |
| `_closes_again` (887-900) | The output after a whole `</parameter></function></tool_call>`: True when it reaches another whole close before any `<tool_call>` opens. |
| `_param_end_info` (903-943) | Like param_end, also returning whether a -2 result can only resolve on a future tag (<tool_call>, </tool_call>, or </parameter>; `opener` and `close` as the text spells the call's tags) or final=True. |
| `param_end` (946-950) | Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close inside its value. -1: none yet; -2: candidate awaiting more output. |
| `call_end` (953-985) | Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete. |
| `tool_choice_of` (988-1012) | A client's `tool_choice` in any API's shape -> ("auto" \| "none" \| "required" \| "named", name). |
| `forced_call` (1015-1035) | `tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None). "none" offers no tools. |
| `_is_string_choice_union` (1038-1060) | Match schema.cpp's finite string choices that can be written as raw tool text. |
| `_text_kinds` (1063-1093) | (text, null) for a parameter schema: whether the grammar lets the model write it as raw text (an all-string enum, finite string choices, type "string", a type list naming "string", or a union of plain strings and null), and whether null is one of its types. |
| `_decode_param` (1096-1105) | A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only where null is a type), else JSON-decoded when it parses (text when it does not). |
| `_deref` (1108-1125) | Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve. |
| `_union_variants` (1128-1138) | The object variants of a oneOf/anyOf union, nested unions flattened. |
| `_tool_properties` (1141-1169) | A tool's parameter schemas by name. |
| `parse_tool_call` (1172-1200) | `<function=NAME>...</function>` -> ToolCall. |
| `_hold_prefixes` (1204-1211) | Proper non-empty prefixes of `tags`, grouped by their last character and ordered longest first. |
| `hold_back` (1214-1227) | Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds back until it knows whether a tag follows. |
| `JsonPrefix.__init__` (1240-1248) | Inits the streaming-JSON prefix tracker (stack, state, safe length, closer). |
| `JsonPrefix._mark` (1250-1252) | Records a safe cut point: prefix length and the closer text that would complete the JSON. |
| `JsonPrefix._after_value` (1254-1256) | Marks a completed value: state to after/end and records the safe point. |
| `JsonPrefix.feed` (1258-1353) | Feeds streamed JSON text, advancing the state machine and safe cut point; invalid input sets state 'bad'. |
| `CodeTracker._reset_track` (1367-1375) | Forget the current line and the open spans; `keep_fence`: the fence the text is inside still holds, so the answer's fence lines pair up as the model wrote them. |
| `CodeTracker._snap` (1377-1379) | Snapshot tuple of the code-tracker's state (fence, line, runs, flags, quote count). |
| `CodeTracker._restore` (1381-1383) | Restores a _snap() tuple into the tracker. |
| `CodeTracker._track` (1385-1442) | Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of backticks the current paragraph holds, whether the run that opened the last one ended its line, and the unescaped double quotes of the finished lines. |
| `CodeTracker._backtick_runs` (1445-1455) | How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one. |
| `CodeTracker._in_indented_block` (1457-1459) | The current line is part of an indented code block: four spaces or a tab, after a blank line or another such line. |
| `CodeTracker._in_code` (1461-1470) | The text so far leaves the next character inside a code fence, an indented code block, or inline code. |
| `ends_in_a_quote` (1472-1496) | The answer so far ends just inside a quote the model opened: one quote character whose count on its line is odd. |
| `OutputParser.__init__` (1502-1515) | Inits the output parser: state (reasoning/content), tool schemas by name, streaming flag, code/scan state. |
| `OutputParser._reset_scan` (1533-1550) | Resets the streamed tool-call scanner (position, state, declared params, tails). |
| `OutputParser.buf` (1553-1557) | The call-body buffer, joining accumulated delta parts on first read. |
| `OutputParser.buf` (1560-1573) | Sets the call-body buffer and recomputes end-tag/param tail bookkeeping. |
| `OutputParser._scan` (1575-1732) | Advance the streaming view of the call body. |
| `OutputParser._scan.args` (1581-1583) | Appends a tool_args event fragment for the call being streamed. |
| `OutputParser._close_scan` (1734-1747) | Close the JSON of a streamed call that ended without a clean </function>. |
| `OutputParser._reasoning` (1749-1755) | A reasoning event for text going out; remembers its last characters for the mention check, and tracks its fences and inline spans: the thinking's own code decides whether a call opener in it is a quotation. |
| `OutputParser._quoted_think_end` (1757-1798) | Whether the `</think>` at self.buf[i] is the model mentioning the tag while it thinks: inside a pair of quotes, right after a quote that opens a quotation, or after a typed `\n` with a quote just before it, where the model writes about the tag and the real end is elsewhere. |
| `OutputParser._hold` (1800-1801) | hold_back() for this parser's tags: suffix length that may be a partial tag. |
| `OutputParser._call_end` (1803-1807) | Where the open call's body ends in self.buf (at its close tag); -1: not yet. |
| `OutputParser._open_call` (1809-1817) | Enter the call whose opening tag is at self.buf[i]. |
| `OutputParser.feed` (1819-1990) | Feeds a model-text delta; returns parser Events (reasoning/content/tool_start/tool_args/tool_call), holding partial tags. |
| `OutputParser.finish` (1992-2015) | End of generation: flush what is held (an unterminated call becomes content; an announced one is left unfinished with no "tool_call"). |

## serve/handler.py (87 functions)

- No API-key rate limit/delay/lockout (handler.py:672-680); wrong Bearer blocks x-api-key fallback. See findings.
- Body framing: duplicate Content-Length not rejected, int() accepts +5/whitespace/Unicode digits/1_0, Transfer-Encoding only checks the last token (handler.py:398-477). See findings.
- ThreadingHTTPServer with no handler-thread cap (handler.py:1947-1996); refusal drain can hold a thread up to DRAIN_S (handler.py:335-343).
- /health and /api/extra/version answer without a key even when one is set (handler.py:774-793,820-821). See findings.
- stream is truthiness-checked: the string "false" streams (handler.py:1405,1416 and siblings).
- Tokenize/detokenize/apply-template/count-tokens take no router turn and do not load the model (handler.py:1860-1894). See findings.
- Session id is client-chosen and unbounded (header limits aside): any authorized client can collide with another session (handler.py:352-361).
- Static /web/ and /fonts/ follow symlinks inside those dirs and read the whole file per request (handler.py:685-715); encoded traversal is inert (no percent-decoding, slash/backslash rejected).
- Disconnect watcher recv()s and discards post-request bytes to detect hang-up (handler.py:549-604): pipelined bytes are consumed. HTTP/1.0 default makes this mostly moot.
- Completions/Kobold streaming catches ClientGone but not plain OSError on write, unlike chat/Anthropic paths.
- _own_page + --allowed-host * + no key: a DNS-rebound page's Origin host equals its Host, so control routes can pass (handler.py:1184-1199). See findings.
- /api/salty/config filters only top-level key names; nested values/paths/commands are returned to authorized callers (handler.py:1280-1281). See findings.

| Function (lines) | What it does |
|---|---|
| `unimplemented_family` (80-83) | The OpenAI family `path` belongs to that this server does not implement, or None. |
| `BadBody.__init__` (122-124) | Stores HTTP status and message for a malformed/oversized request body. |
| `request_path` (127-130) | The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone. |
| `_wire` (133-136) | `obj` as the JSON a client is sent. |
| `_size_text` (139-140) | Human size text for a byte count (e.g. '256 MiB'). |
| `_parse_transcriptions_request` (145-233) | Parse multipart/form-data or JSON base64 input for /v1/audio/transcriptions. |
| `_checked_max_tokens` (236-249) | Validate max_completion_tokens / max_tokens (int, not bool; None/0/-1 = rest of context). |
| `_readable` (252-257) | The sockets of `socks` with something to read. |
| `_hung_up` (260-263) | Whether a readable socket whose request is fully read is at its end. |
| `_clean_log_token` (266-269) | Strip ASCII control characters and bound length before printing an untrusted identifier. |
| `_ChunkedWriter.__init__` (275-277) | Wraps the raw wfile for HTTP chunked transfer encoding. |
| `_ChunkedWriter.write` (279-283) | Writes one chunk (size line + data + CRLF); returns bytes written. |
| `_ChunkedWriter.flush` (285-286) | Flushes the underlying raw stream. |
| `_ChunkedWriter.finish_chunks` (288-292) | Writes the terminating 0 chunk once. |
| `starting_guard` (295-302) | A route that needs a model the server has not registered yet answers 503 with Retry-After. |
| `starting_guard.guarded` (297-301) | Decorator wrapper: ServerStarting from a route becomes a 503 + Retry-After reply. |
| `make_handler` (305-1944) | Builds the Handler class bound to a Router (closure over router/shared); defines every route method. |
| `make_handler.Handler.finish` (323-333) | Ends the response: finishes chunked SSE, then drains an unread request body (bounded). |
| `make_handler.Handler._drop_body` (335-343) | Drains/discards an unread body after refusing, up to the drain deadline, so the client sees the refusal. |
| `make_handler.Handler._session_id` (352-361) | The conversation this request belongs to, or None when it names no session (admission is prompt-only). |
| `make_handler.Handler._pin_session` (363-365) | Per-request opt-in (`x-session-conversations: 1`): keep this session pinned to a single slot. |
| `make_handler.Handler.log_message` (367-368) | Suppresses BaseHTTPRequestHandler's default stderr access log. |
| `make_handler.Handler.end_headers` (370-374) | A chat response names its request id. |
| `make_handler.Handler._open_live` (376-379) | Register this request under its response id (and the client's x-client-request-id) for answer now. |
| `make_handler.Handler.parse_request` (381-396) | Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot. |
| `make_handler.Handler._chunked` (398-401) | The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112). |
| `make_handler.Handler._read` (403-410) | rfile.read with the stalled client named: the handler's timeout (HTTP_BODY_S) turns a connection that stopped arriving into a 408 and gives the thread back, instead of holding it for the life of the server. |
| `make_handler.Handler._readline` (412-418) | rfile.readline under the same deadline. |
| `make_handler.Handler._read_chunked` (420-455) | Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it. |
| `make_handler.Handler._body` (457-477) | The request body, chunked or by Content-Length, at most `limit` (default shared.max_payload) bytes. |
| `make_handler.Handler._is_json_content_type` (479-480) | True when Content-Type is application/json (parameters ignored). |
| `make_handler.Handler._foreign_page` (482-499) | Without an API key, refuse a /v1 or RAW_PATHS POST from another site's page: its Origin must be allowed (no Origin is fine) and, with one, the body must be JSON. |
| `make_handler.Handler._image_access` (501-504) | What this request may name as an image, from its own connection. |
| `make_handler.Handler._client_cancel` (506-511) | The event set when this request's client hangs up, watched from the first call. |
| `make_handler.Handler._take_turn` (513-547) | Wait for this request's model to be loaded and its turn to come, which may take a swap. |
| `make_handler.Handler._watch_client` (549-604) | Cancel the request when its client hangs up. |
| `make_handler.Handler._watch_client.watch` (554-602) | Watcher thread body: sets cancel when the client socket hangs up or sends post-request bytes; socketpair wakeup on done. |
| `make_handler.Handler._watch_client.watch.wake` (559-563) | Wakes the watcher select via the socketpair. |
| `make_handler.Handler._cors` (606-626) | CORS headers, only for /v1/* and a listed origin. |
| `make_handler.Handler.do_OPTIONS` (628-633) | CORS preflight: 204 with CORS headers when the origin is allowed. |
| `make_handler.Handler._stream_error` (635-646) | An error after the stream's headers went out (a request that waited for a swap), in the API's own form. |
| `make_handler.Handler._starting` (648-649) | 503 'starting' reply with Retry-After for a not-yet-registered model. |
| `make_handler.Handler._json` (651-666) | Sends a JSON reply (Anthropic error shape on /v1/messages, stream-error frame if SSE already open); records to monitor. |
| `make_handler.Handler._died` (668-670) | An engine error's message; the restart hint applies while the server runs. |
| `make_handler.Handler._authorized` (672-680) | API-key check (Bearer or x-api-key, constant-time); sends 401 and returns False on mismatch. No rate limit (see findings). |
| `make_handler.Handler.do_GET` (683-851) | GET routing: static web/fonts, health, metrics, monitor, logs/state streams, models, props, slots, status, docs/config. |
| `make_handler.Handler.do_POST` (854-1101) | POST routing: auth, foreign-page and own-page guards, control routes, then per-API generation/tokenize routes; maps exceptions to status codes. |
| `make_handler.Handler._end_request` (1103-1112) | End-of-request cleanup: monitor finish, router turn leave, watcher stop, live entry close. |
| `make_handler.Handler._props` (1114-1147) | llama.cpp /props: model, context, sampling defaults and template for the shown/named model. |
| `make_handler.Handler._control_body` (1149-1182) | Read the unused body before replying so the client sees no TCP reset. |
| `make_handler.Handler._own_page` (1184-1199) | Require a JSON body and no foreign Origin, so another site's page cannot control the model. |
| `make_handler.Handler._logs` (1201-1214) | GET /api/logs?after=<id>&limit=<n>: the newest lines after that id, and the newest id. |
| `make_handler.Handler._logs.number` (1205-1209) | Integer query parameter with default, clamped at 0; default on parse failure. |
| `make_handler.Handler._sse` (1216-1235) | Opens the SSE response (chunked on HTTP/1.1, close-delimited otherwise); idempotent per request. |
| `make_handler.Handler._unknown_model` (1237-1248) | 404 for a name that serves nothing, or no name where several models are configured, in the shape of the API called. |
| `make_handler.Handler._one_model` (1250-1258) | OpenAI's model retrieve (GET /v1/models/{id}): the row the list has for this id, else OpenAI's 404. |
| `make_handler.Handler._salty` (1260-1281) | The read-only routes of the console chat's tools: the docs (search, read) and the loaded model's config entry. |
| `make_handler.Handler._unsupported` (1283-1288) | The 501 for an OpenAI family this server does not implement, naming what it does serve. |
| `make_handler.Handler._audio_speech` (1290-1335) | POST /v1/audio/speech: validates, takes a turn, streams or returns synthesized audio. |
| `make_handler.Handler._audio_transcriptions` (1337-1380) | POST /v1/audio/transcriptions: validates upload, takes a turn, returns transcript JSON/text. |
| `make_handler.Handler._embeddings` (1382-1386) | POST /v1/embeddings: takes a turn, loads, returns compute_embeddings() JSON. |
| `make_handler.Handler._openai` (1388-1435) | POST /v1/chat/completions: converts, validates, takes a turn, streams chunks or collects one completion. |
| `make_handler.Handler._responses` (1437-1529) | POST /v1/responses (serve/api/responses.py); after the stream starts, errors are response.failed. |
| `make_handler.Handler._responses.events` (1449-1465) | Generator of Responses SSE events for this request (assembler over svc.run()). |
| `make_handler.Handler._responses.send` (1501-1502) | Writes one Responses SSE event frame and flushes. |
| `make_handler.Handler._responses_failed` (1531-1537) | Sends the Responses failed/incomplete terminal events after a mid-stream error. |
| `make_handler.Handler._responses_prepare` (1539-1609) | Validates a Responses request and prepares (messages, tools, ids, thinking, max_new) for generation. |
| `make_handler.Handler._request_grammar` (1611-1631) | The request's own `grammar` (GBNF text) or `grammar_schema` (a JSON schema) as the engine's grammar request, its `think` left to the caller; None when the request has neither. |
| `make_handler.Handler._explicit_grammar` (1633-1642) | A chat request's grammar for the engine: its own `grammar` / `grammar_schema` when it has one, in place of what its response format asks for; else `own`, the grammar its tools and response format ask for (Service.grammar_for). |
| `make_handler.Handler._sampling_from_raw` (1644-1681) | The raw APIs' sampling fields into the engine's sampling dict; checked_sampling validates it. |
| `make_handler.Handler._completions` (1683-1783) | OpenAI's POST /v1/completions: the raw prompt continues as the model writes it - no chat template, no thinking, no tools. |
| `make_handler.Handler._completions.pieces` (1729-1739) | Generator of raw completion text pieces (svc.run_raw) with keep-alive pings. |
| `make_handler.Handler._completions.chunk` (1741-1744) | One text_completion chunk dict wrapping a piece/finish. |
| `make_handler.Handler._kobold_generate` (1785-1858) | KoboldCpp's POST /api/v1/generate (sync) and /api/extra/generate/stream (SSE): the horde worker's text API. |
| `make_handler.Handler._kobold_generate.kept_stop` (1826-1828) | The stop string the text keeps: koboldcpp leaves it in only with trim_stop false. |
| `make_handler.Handler._kobold_generate.collect` (1830-1838) | Collects Kobold generate output into one result dict. |
| `make_handler.Handler._tokenize` (1860-1868) | llama.cpp's /tokenize: the model's token ids for `content`, special-token text read as its token unless `parse_special` is false. |
| `make_handler.Handler._detokenize` (1870-1879) | llama.cpp's /detokenize: the text of `tokens`, a list of the model's token ids. |
| `make_handler.Handler._apply_template` (1881-1887) | llama.cpp's /apply-template: render the chat template for `messages` (and optional `tools`, `reasoning_effort`, `chat_template_kwargs`, etc.) without generating or taking a slot. |
| `make_handler.Handler._count_tokens` (1889-1894) | Anthropic's token count: the rendered, tokenized prompt, without running the model. |
| `make_handler.Handler._anthropic` (1896-1942) | POST /v1/messages: converts, validates, takes a turn, streams Anthropic events or collects one message. |
| `Server.__init__` (1954-1960) | ThreadingHTTPServer with IPv6 family selection for colon hosts and a log-stop event. |
| `Server.server_bind` (1962-1965) | Binds, setting SO_EXCLUSIVEADDRUSE on Windows first. |
| `Server.shutdown` (1967-1971) | Stops UI-state stream then shuts the server down (serve_forever loop). |
| `Server.server_close` (1973-1979) | Closes the listening socket, UI state and telemetry sampler. |
| `Server.handle_error` (1981-1983) | Suppresses tracebacks for client hang-ups; default handling otherwise. |
| `serve` (1986-1996) | Creates the HTTP server for a Service/Router, starts serve_forever on a daemon thread, returns it. |

## serve/live.py (8 functions)

- Duplicate live request id overwrites the previous entry (live.py:49-53); answer-now is by client-chosen session/request id with no per-client ownership beyond shared auth.

| Function (lines) | What it does |
|---|---|
| `LiveRequest.__init__` (17-23) | Inits a live request: id, session, client id, state, answer_now event, thinking flag. |
| `AnswerNowRefused.__init__` (29-31) | Stores status/code/message/state for a refused answer-now. |
| `AnswerNowRefused.body` (33-38) | Error body dict for a refused answer-now. |
| `LiveRequests.__init__` (44-47) | Inits the live-request registry: lock, live map, finished-id ring. |
| `LiveRequests.open` (49-53) | Registers a running request under rid (overwrites any same-id entry; see findings). |
| `LiveRequests.close` (55-65) | Marks a request finished, removes it from live (identity-checked), remembers its ids in the finished ring. |
| `LiveRequests._find` (67-81) | The live request named by its id (Basalt's or the client's x-client-request-id), else the session's newest. |
| `LiveRequests.answer_now` (83-96) | Ask a request to end its thinking and answer; the reply names its state. |

## serve/monitor.py (27 functions)

- begin() JSON-dumps the entire request before truncating (monitor.py:133-138). See findings.
- finish() may copy svc.last_timings belonging to another concurrent request; capture assumes string content/reasoning/arguments.
- Records hold full input/output/reasoning; with no API key, anyone who can reach the API can read them (prior review's optional-auth finding covers the boundary).

| Function (lines) | What it does |
|---|---|
| `_truncate` (23-24) | Truncates a string to the monitor cap; returns (text, was_cut). |
| `_TextBuf.__init__` (35-37) | Inits a capped text buffer with optional starting text. |
| `_TextBuf.append` (39-50) | Appends text up to the cap; returns True when truncation begins/continues. |
| `_TextBuf.reset` (52-56) | Replaces buffer content (capped); returns (text, was_cut). |
| `_TextBuf.text` (58-65) | Current buffered text (joined parts). |
| `_line` (68-71) | A description cut to one bounded line. |
| `_schema_type` (74-88) | Short type summary of a JSON-schema node for the monitor's tool list (recursive). |
| `_offered` (91-111) | The request's tools as [{name, description, params: [{name, type, required, description}]}], bounded. |
| `_argument_text` (114-120) | Display text for a tool-call argument value (JSON for non-strings, capped). |
| `Monitor.__init__` (126-130) | Inits the monitor: service backref, record ring, thread-local trace, shared status lock. |
| `Monitor.begin` (133-157) | Starts a monitor record for a request: dumps the whole request JSON, then truncates (see findings). |
| `Monitor.clear` (159-167) | Forget the finished requests; those still running stay until they finish. |
| `Monitor._bufs` (170-179) | The record's text buffers, rebuilding them from stored text when absent. |
| `Monitor._flush` (182-192) | Materialize buffered stream chunks into `record`; lock held. |
| `Monitor.finish` (194-214) | Close this request's record; safe to call more than once. |
| `Monitor.capture` (217-235) | Yield the API's chunks unchanged while recording them; `api` is "openai", "anthropic" or "responses". |
| `Monitor._call` (237-262) | Fold one tool-call fragment into the record's call for `slot` (the API's index or item id); lock held. |
| `Monitor._eat` (264-330) | Folds one streamed item (event/chunk) into the record's output/reasoning/tool-call buffers. |
| `Monitor.json` (332-361) | The handler's JSON reply for the request in flight, if any: raw body, status, usage and errors. |
| `Monitor._replied_calls` (364-378) | (id, name, arguments) of the tool calls in a finished reply of any of the three APIs. |
| `Monitor._summary` (382-388) | Summary dict of a record for the monitor list (no bodies). |
| `Monitor._detail` (391-418) | Detail dict of a record including input/output/reasoning/response bodies. |
| `Monitor.summary` (420-422) | Public summary() under the monitor lock. |
| `Monitor.detail` (424-426) | Public detail() under the monitor lock. |
| `Monitor.snapshot` (428-437) | This model's records, newest first; with an id, that one record in full, or None. |
| `clear` (440-442) | Clear every configured model's finished requests; the count left are those still in flight. |
| `gather` (445-456) | The monitor's answer over every configured model: one list, newest first, each record naming its model. |

## serve/parking.py (11 functions)

- ModelCache.add does not itself enforce the budget and clamps negative MiB to 0; enforcement is the caller's job (router._park). held_mib/take raise KeyError for absent keys.

| Function (lines) | What it does |
|---|---|
| `ModelCache.__init__` (14-18) | Inits the parked-model cache with a MiB budget and empty LRU map. |
| `ModelCache.__contains__` (20-21) | True when `key` is parked in the cache. |
| `ModelCache.__len__` (23-24) | Number of parked models. |
| `ModelCache.total_mib` (26-27) | Total MiB held by parked models. |
| `ModelCache.held_mib` (29-30) | MiB held by one parked model (KeyError when absent). |
| `ModelCache.keys` (32-34) | The parked models, least recently used first. |
| `ModelCache.eviction_for` (36-47) | The models to evict, least recently used first, so that `need_mib` more fits the budget; [] when it fits as it is; None when it cannot fit even with the cache empty. |
| `ModelCache.add` (49-52) | `key` is parked now, holding `mib`; it is the most recently used. |
| `ModelCache.take` (54-56) | `key` leaves the cache (woken or evicted); the MiB it held. |
| `ModelCache.over_budget` (58-67) | The models to evict, least recently used first, when the parked total exceeds the budget (a model held more than was estimated). |
| `ModelCache.short_of_ram` (69-74) | The model to evict when the machine's available RAM is under `floor_mib`: the least recently used one. |

## serve/prometheus.py (15 functions)

- Histogram/PromStats have no internal locking, but record (service.py:2319) and snapshot (service.py:1214) both run under status_lock; finish labels are internal constants. No finding.
- Rendering: duplicate model names produce duplicate series; _esc does not escape carriage returns; wants_prometheus admits NaN q-values (prometheus.py:107-129). Low.

| Function (lines) | What it does |
|---|---|
| `Histogram.__init__` (21-25) | Inits a histogram: bucket bounds, zero counts, sum, total. |
| `Histogram.observe` (27-35) | Records one observation into buckets/sum/count (no internal lock; callers hold status_lock). |
| `Histogram.snapshot` (37-38) | (buckets, counts copy, sum, count) snapshot tuple. |
| `PromStats.__init__` (44-50) | Inits Prometheus stats: latency histograms, finish/draft counters. |
| `PromStats.record` (52-66) | Records one finished request: TTFT/duration/decode histograms, finish reason, draft counts. |
| `PromStats.snapshot` (68-76) | Dict snapshot of all histograms and counters for rendering. |
| `wants_prometheus` (79-104) | True when the request asks for Prometheus text format via ?format=prometheus or Accept header. |
| `_esc` (107-108) | Escapes a Prometheus label value (backslash, quote, newline; not carriage return). |
| `_labels` (111-114) | Renders label pairs as {k="v",...} or '' when empty. |
| `_num` (117-129) | Formats a metric value (int/float, +Inf/NaN spellings) for exposition text. |
| `_Builder.__init__` (135-138) | Inits the exposition-text builder (seen metric families, lines). |
| `_Builder.add` (140-145) | Adds one sample line, emitting HELP/TYPE once per metric family. |
| `_Builder.add_histogram` (147-158) | Adds a histogram family: bucket lines, sum and count. |
| `_Builder.render` (160-167) | Joins the built exposition text. |
| `render_prometheus` (170-412) | Render one or more `(metrics_dict, prom_stats_snapshot)` pairs in Prometheus 0.0.4 text format. |

## serve/prompt.py (18 functions)

- PromptText.ids() returns the mutable cached list (prompt.py:50-58). See findings.
- __len__ is an estimate before engine counting; primed can hold unbounded events while waiting for the count (prompt.py:139-170).

| Function (lines) | What it does |
|---|---|
| `room_error` (16-19) | ValueError for a prompt that leaves no room in the context. |
| `overflow_error` (22-29) | ValueError for prompt + requested output exceeding the context. |
| `kv_room_error` (32-34) | `message` is the engine's: the prompt's tokens and the KV pool's reason. |
| `PromptText.__init__` (38-48) | Inits a text prompt: tokenizer, text, plain spans, tail, clip flag, cuts; count unset. |
| `PromptText.ids` (50-58) | Token ids of the prompt, tokenizing once and caching (returns the mutable cached list; see findings). |
| `PromptText.__len__` (60-63) | Prompt length: exact once counted by the engine, else a character-based estimate. |
| `PromptText.__add__` (65-66) | PromptText + token-id list: a new id list (prompt ids then other). |
| `PromptText._byte_offsets` (68-82) | Character offsets of the body (normalized like slice bounds) -> their byte offsets in the UTF-8 text. |
| `PromptText.byte_spans` (84-89) | The plain spans as byte offsets into the UTF-8 text. |
| `PromptText.byte_cuts` (91-94) | The cuts as ascending byte offsets into the UTF-8 text. |
| `PromptText.header_words` (96-100) | The ` plain=a:b,...` and ` cut=c,...` words of the engine's PROMPT and GENT lines (empty when none). |
| `PromptText.set_counted` (102-103) | Records the engine-counted prompt length and settled output cap. |
| `PromptText.settle` (105-116) | The answer cap for a prompt of `n` tokens counted by the engine, as the engine itself settles a text prompt: cut to the room the context leaves when clipping, else a ValueError when it does not fit. |
| `PromptText.resolve` (118-121) | (ids, max_new) for an engine that takes ids: the answer cap the engine would have settled on. |
| `PromptText.explain` (123-136) | The engine's ERR text in the server's words, as the id path would have raised it: a coded context error (the engine's own fields) becomes the API's message, any other error is shown as the engine worded it. |
| `tokens_known` (139-141) | False for a text prompt the engine has not counted yet. |
| `primed` (144-170) | `events` (a generator) advanced until the engine has counted a text prompt, so an error the count finds (a prompt over the context) is raised before a stream's headers go out, as it was when the server counted the tokens. |
| `primed.replay` (162-169) | Replays primed generator items, re-raising a stored exception at its position. |

## serve/router.py (50 functions)

- Queue is unbounded; _grant_batch grants every queued turn for the current model at once (router.py:549-554). See findings.
- Worker loop has no exception guard and a dead worker is never restarted (router.py:498-501,562-589). See findings.
- stop() waits indefinitely for sleep control; one svc.stop() exception can abort stopping the rest (router.py:317-342).
- Pool unload can evict parked replicas before discovering another is busy: a failed unload is partially destructive (router.py:390-464).
- start_guard() can spawn multiple guard threads; guard loop has no exception recovery (router.py:711-717).

| Function (lines) | What it does |
|---|---|
| `prefix_length` (38-51) | Find the shared prefix, ignoring short incidental matches. |
| `gib` (54-55) | Formats MiB as a GiB string with one decimal. |
| `Turn.__init__` (62-65) | Inits a router turn: service, holds flag, generation/session/prefix, state, replica, error. |
| `load_failure` (68-73) | The error a waiting request gets for a failed load: the kind the API maps to its status, naming the model. |
| `Router.__init__` (77-107) | `cache_mib` is the model cache's budget (0: off); `ram_floor_mib` the available RAM under which the least recently used parked model is ended. |
| `Router.replicas_for` (109-110) | Replica services for a pooled model, else [svc]. |
| `Router.load` (112-114) | Loads a service through the router (turn-aware). |
| `Router.front` (117-121) | The first model, shown while none is loaded; ServerStarting before one is registered. |
| `Router.multi` (124-125) | True when more than one model is registered. |
| `Router.registering` (128-129) | True while startup registration is still running. |
| `Router.starting_text` (131-133) | Human 'starting' text for 503 replies during registration. |
| `Router.add_service` (135-147) | Register the model of slot `index`: from now on requests are served by it. |
| `Router.set_cache` (149-152) | The model cache of a router whose models came after its start. |
| `Router.await_model` (154-163) | Hold a request for `name` until that model is registered, at most REGISTER_WAIT_S: ServerStarting (a 503 with Retry-After) when it is not by then, ModelUnavailable when its checks failed. |
| `Router.service_for` (165-174) | The service answering to `name`: a listed name or a model file's name. |
| `Router.shown` (176-180) | The status routes show a swap target, an externally held model, the current model, or the first. |
| `Router.models` (182-188) | What /v1/models lists: every configured model, loaded or not; while the server registers them, the ones not registered yet (or refused) come from the config alone. |
| `Router._row` (190-203) | One /v1/models row for a service (status, context, pool/parked state). |
| `Router.starting_frame` (205-208) | What the page shows before any model is registered: the configured models and how far their checks are. |
| `Router.swap_status` (210-217) | The swap under way, for /metrics and /health. |
| `Router.metrics` (219-243) | Include the router queue for the console or only this model's turns for its Prometheus series. |
| `Router.prom_snapshot` (245-268) | Prometheus snapshot for `svc`, summing engine-scoped counters across pooled replicas. |
| `Router.join` (270-286) | Take a turn for a model. |
| `Router.preload` (288-295) | Load `svc` through the queue, with no request behind it. |
| `Router.wait` (297-303) | Whether `turn` is granted after up to `timeout` seconds; raises the load's error when it failed. |
| `Router.leave` (305-315) | The request ended, or left while queued. |
| `Router.stop` (317-342) | Shutdown: the waiting requests get an error and no swap starts. |
| `Router.sleep_control` (344-388) | An external owner takes or returns the GPU between turns; no swap or request may overlap. |
| `Router.unload` (390-435) | Unload `svc`: evict a parked model without waking it; else stop its engine and clear `current`. |
| `Router._unload_pool` (437-464) | Unloads a pooled model's replicas (parked first), reporting busy/not-loaded outcome. |
| `Router.vram` (466-477) | POST /v1/vram: the reserve is the machine's, so a model loaded later applies it too. |
| `Router.trace` (479-481) | POST /v1/trace: the shown model's flight recorder dump. |
| `Router.start_telemetry` (483-491) | One hardware sampler over the cards of every model; the speeds are the shown model's. |
| `Router.stop_telemetry` (493-496) | Stops the telemetry sampler if running. |
| `Router._start_worker` (498-501) | Starts the router worker thread if none exists (never restarts a dead one; see findings). |
| `Router._grant` (503-534) | Grants a turn: picks replica by load/session/prefix affinity, marks GRANTED, counts running. |
| `Router._grant.affinity` (512-514) | Affinity score of a replica for the turn's prompt prefix: (matched length, -in_flight). |
| `Router._affinity_takes` (536-542) | Whether the replica a session or a prompt head prefers takes the turn from the least loaded one. |
| `Router._replica_slots` (544-547) | The slots a replica generates at once, as its engine reports them; one until it says otherwise. |
| `Router._grant_batch` (549-554) | Every queued request for `svc` goes now. |
| `Router._fail_batch` (556-560) | Fails every queued turn for a service with `error` and wakes waiters. |
| `Router._run` (562-589) | Router worker loop: grants current-model batches, swaps models when idle; no exception guard (see findings). |
| `Router._swap` (591-640) | End `old` (park it, with a cache), start `new` (wake it, when parked); the failure, or None. |
| `Router._park` (642-682) | Leave `svc` asleep in RAM if its state fits the cache and the RAM; else end it, saying why. |
| `Router._park.fits` (646-656) | RAM-fit check for parking: refusal reason or None, recording why for the log line. |
| `Router._evict` (684-692) | End a parked model: the books first, then its engine. |
| `Router.prune` (694-700) | Forget parked models whose engine ended by itself. |
| `Router.guard_once` (702-709) | One look at the RAM: the least recently used parked model is ended when what is available is under the floor. |
| `Router.start_guard` (711-717) | Keep the machine's RAM above the floor while models are parked. |
| `Router.start_guard.loop` (713-716) | Park-guard thread loop: periodic guard_once() until stopping; no exception guard. |

## serve/security.py (17 functions)

- exposed_without_key recognizes only exact localhost/127.0.0.1/::1 (security.py:9,21-23): 127.0.0.2 or [::1] bind still warns as exposed. Low.
- host_name accepts bare multi-colon values without IPv6 validation and oversized/Unicode-digit ports (security.py:80-93).
- Any non-HTTP(S) Origin scheme is allowed (security.py:159-175): deliberate (websites cannot send those), but extension/custom-scheme origins are trusted by construction. Info.
- origins_of does not fully validate host/port/userinfo in origins; exact matching limits impact (security.py:224-243).
- key_matches is constant-time per candidate encoding; length leakage is inherent (security.py:48-58).

| Function (lines) | What it does |
|---|---|
| `exposed_without_key` (21-23) | True when the server listens beyond this PC without an API key. |
| `api_key_of` (26-32) | The key as a client can send it. |
| `api_key_from_file` (35-45) | The key in the first line of `path`. |
| `key_matches` (48-58) | `given` is a header's value as http.server read it, each byte one character. |
| `lan_addresses` (61-77) | This PC's non-loopback, non-link-local IPv4 addresses. |
| `host_name` (80-93) | The lowercase name of a Host header or origin host[:port] ("[::1]:8095" -> "::1"); "" when malformed. |
| `is_ip` (96-101) | True when `name` parses as an IP address. |
| `_name_in` (104-106) | `name` is one of `names`, or below an entry that starts with a dot (".example.com"). |
| `allowed_hosts_of` (109-127) | The --allowed-host names: host names, "*" or ".example.com" (it and below). |
| `host_names_for` (130-146) | Every non-IP name this server answers to: localhost, the bind address, allowed hosts, trusted origins' hosts and, when listening beyond this PC, its name and LAN addresses (the Origin check trusts no IP). |
| `host_allowed` (149-156) | DNS-rebinding check: only known names pass, since a rebinding page carries its own site's name in Host. |
| `origin_allowed` (159-175) | Whether an Origin may use the model without an API key: this server's own page, a known name on any port, or a listed origin. |
| `peer_of` (178-183) | The socket peer's address as text; "" when there is none. |
| `loopback_peer` (186-192) | 127.0.0.0/8, ::1 or an IPv4-mapped ::ffff:127.x; anything else, this machine's LAN address too, is not. |
| `_loopback_host` (195-198) | A Host value only a client of this machine sends. |
| `remote_reason` (201-221) | "" when a request is provably from this machine, else why not. |
| `origins_of` (224-243) | An origin or list of origins (scheme://host[:port], no path); "*" only when `wildcard`; a bad entry raises. |

## serve/server.py (33 functions)

- api_key_from_file's unstripped line is normalized by api_key_of (server.py:590-603); empty-key and payload-cap checks present (server.py:581-588).
- A non-ModelError during register() aborts the whole start, and already-built replicas (vision sidecars) are not closed (server.py:704-742,777-783). See findings.
- Shutdown never calls httpd.server_close(); closers run sequentially with no timeout, and the 10 s hard-exit timer starts only after main() returns (server.py:813-839).
- tokenizer_of does not validate vocab indices (negative/huge/duplicate ids) (server.py:296-308); model pack is operator-supplied. Low.
- check_models compares conversation folders as strings: same folder via different paths/symlinks is not detected (server.py:487-492).
- open_when_ready can miss a first load that finished before it was installed (server.py:107-123,764-765). Info.

| Function (lines) | What it does |
|---|---|
| `fail` (72-75) | Print a startup error and exit with status 2. |
| `warn_tight_ram` (78-89) | Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib). |
| `grammar_entry` (92-96) | (on, origin) for the startup line when the command line or the config file set grammar; None for the default. |
| `url_host` (99-104) | Format a bind host for an http:// URL: map wildcard addresses to loopback and bracket IPv6 literals. |
| `open_when_ready` (107-123) | Open the page once, after the first weights load; at once when no load is under way (mock, lazy). |
| `open_when_ready.loaded` (117-122) | on_loaded hook: chains the previous hook, opens the browser once after first load. |
| `model_file_problems` (126-149) | One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the engine is given: relative ones are already resolved against the config file). |
| `pool_plans` (152-167) | Resolve each replica as a single-GPU engine, including CUDA visibility and model flag validation. |
| `replica_configs` (170-187) | Give each replica its own CUDA view, engine log and disk conversation cache. |
| `pack_model` (190-192) | Whether the model is a pack the engine loads (the scripted engine of a config file reads no model files). |
| `check_settings` (195-215) | What one configured model's settings alone say, with no engine and no file read; fail() for what stops the start. |
| `plan_of` (218-228) | The engine's gpu plan for a model (see model_plan), or the ValueError it gave; None for a model with no engine to ask. |
| `check_model` (231-285) | What one configured model's file and flags imply, by the engine's own rules and without loading anything: its `plan` (plan_of) is the engine's answer. |
| `merge_lines` (291-293) | The merges of a model file's merges.txt, one per line; a file written with CRLF reads like one written with LF. |
| `tokenizer_of` (296-308) | The tokenizer the files describe: the byte one for none. |
| `drop_sidecar_vision` (311-317) | Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the request loads first anyway. |
| `engine_echo` (320-342) | The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's report) in the server window once the engine is ready; what it wrote while loading is the load bars' business. |
| `engine_echo.echo_engine_line` (326-340) | Engine-log tail callback: echoes warning/error lines (and error blocks) to the server window once ready. |
| `debug_gap_words` (345-350) | The engine words --debug adds to turn the engine's decode-gap warnings on: none when the engine does not know the flag or the model's own args already carry one. |
| `debug_trace_words` (353-358) | The engine words --debug adds to turn the engine's flight recorder on: none when the engine does not know the flag or the model's own args already carry one. |
| `build_model` (361-473) | The Service of one checked model, unloaded. |
| `check_models` (476-492) | Refuse aliases that answer for two entries, and one conversation folder shared by two: each model's chats keep their own budget. |
| `check_model_cache` (499-511) | The model cache's setting against the options and the number of models; fail() for one that cannot work. |
| `model_cache_plan` (514-529) | The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when off. |
| `_use_utf8_streams` (532-538) | Reconfigures stdout/stderr to UTF-8 with replacement, best effort. |
| `main` (541-830) | Server entry point: parse config/CLI, validate, bind, register models in background, serve until signal/boot failure, shut down. |
| `main.announcer` (646-668) | Builds the per-model on_loaded announcer (slot table once, weights/video lines). |
| `main.announcer.announce` (649-667) | After every weights load: the slot table once, then the weights line (no URL). |
| `main.register` (672-765) | Check each model with the engine and put its Service on the router, in the config's order. |
| `main.refuse` (767-770) | Marks a model slot failed with `why` and prints the refusal. |
| `main.give_up` (772-775) | Aborts startup registration with `why` (registry fatal). |
| `main.register_guarded` (777-783) | register() wrapper: any crash becomes a startup abort with traceback. |
| `main.on_sigterm` (787-789) | SIGTERM handler: raises KeyboardInterrupt once so shutdown takes the Ctrl+C path. |

## serve/service.py (117 functions)

- before_load shell hook at service.py:498-504 is the prior review's medium finding; not repeated.
- run() finally does accounting + totals disk write + print under status_lock; an accounting exception leaves busy/live_reqs wedged (service.py:2285-2366). See findings.
- GpuBusy/wake messages embed other processes' command-line words via vram.holders (service.py:518-521,824-826). See findings.
- Images are fully read into RAM before the waiting-bytes budget is checked (service.py:1504-1526). See findings.
- answer_budget prints on every capped request (service.py:431-432): log spam, merged with the config.py finding.
- run_raw never records Prometheus stats, unlike run() (service.py:2319 vs 2570-2632); queue/accounting logic is duplicated between them. Info.
- raw_ids accumulates every generated id unconditionally, though only --debug reads it (service.py:1750,2354-2355). Info.
- Concurrent vram() calls: the first caller can be handed the second caller's result (service.py:555-581). Low.
- start_idle_sleep loop never checks stopping and only catches EngineDied (service.py:938-944).
- load_totals accepts bool/NaN pricing values from the totals file (service.py:335-337). Low.
- metrics() merges engine info wholesale into the reply (service.py:1191-1197): whatever the engine reports (paths included) goes to authorized callers. Info.

| Function (lines) | What it does |
|---|---|
| `meminfo_mib` (37-46) | A field of /proc/meminfo in MiB; None where there is no such file. |
| `available_ram_mib` (49-51) | MemAvailable, in MiB. |
| `Outcome.__new__` (96-99) | str subclass carrying refusal reason/fields alongside the status word. |
| `RamShort.__init__` (105-108) | Inits RamShort with free/state/keep MiB fields and message. |
| `Service.model_entry` (120-139) | This model's row in /v1/models: the OpenAI model object, plus what clients read from it — the context as `context_length` beside `meta.n_ctx`, and the effort tiers the dialect takes as `reasoning`. |
| `Service.tok` (142-145) | The tokenizer, building the Lazy on first use. |
| `Service.tok` (148-149) | Sets the tokenizer and clears derived literals/stop-ids/marks caches. |
| `Service.marks` (152-163) | Control token id -> the mark the Detokenizer writes for it: the dialect's tags its reply parser reads by id. |
| `Service.as_written` (165-170) | `text` as the reply parser reads the model's tokens of it (control tokens as their marks). |
| `Service.stop_ids` (173-177) | The token ids that end a reply. |
| `Service.stop_ids` (180-181) | Sets the cached stop-token id set. |
| `Service.template` (184-187) | The chat template, building the Lazy on first use. |
| `Service.template` (190-191) | Sets the chat template. |
| `Service.literals` (194-198) | Control texts that stay text inside a message. |
| `Service.literals` (201-202) | Sets the cached literal-tag dict. |
| `Service.served_names` (204-210) | The model names a request may use: the one /v1/models lists, and the model file's own name. |
| `Service.__init__` (212-293) | Inits a Service: engine, tokenizer/template (maybe Lazy), dialect, sampling/grammar options, locks, status, monitor, prom, totals, GPU-sharing knobs. |
| `Service.share_model_state` (295-301) | Share request bookkeeping across replicas of one model. |
| `Service.loaded` (303-304) | True when the engine is running (or has no alive() to ask). |
| `Service.load_totals` (308-337) | Read saved lifetime counters and pricing on startup. |
| `Service._save_totals` (339-356) | Write the lifetime counters to disk after a request finishes. |
| `Service.reasoning_budget` (358-379) | The request's thinking budget in tokens, or None (0 or less: none); ValueError for a non-integer. |
| `Service.with_defaults` (381-391) | The request's sampling with the server's defaults in the fields it leaves out. |
| `Service.answer_reserve` (393-401) | The tokens of a thinking reply's cap `max_new` kept for its answer (0: none). |
| `Service.wrap_up_cost` (403-406) | The tokens of the wrap-up the server writes when thinking reaches its budget. |
| `Service.wrap_up_fits` (408-411) | Whether a cap `max_new` holds the wrap-up past its answer's reserve; a smaller cap closes the thinking with the bare close. |
| `Service.answer_budget` (413-434) | Limit thinking to leave answer space; an explicit non-positive request budget opts out. |
| `Service._vision_down` (436-437) | True when a vision encoder exists but its process is down. |
| `Service.free_vram_mib` (439-441) | Free VRAM on the first GPU from NVML or AMD sysfs; None when unreadable (nothing is then refused). |
| `Service.stop` (443-445) | Shutdown has begun: a request still in flight no longer restarts the engine. |
| `Service.load_progress` (447-451) | The running load: {"kind": "weights" \| "wake", and for weights "percent", "gib"} from the engine's log, else None. |
| `Service.start_load` (453-466) | Load the model in the background at start. |
| `Service.start_load.run` (456-464) | Background startup-load thread body: load(), keep boot_error, clear booting/loading. |
| `Service.ensure_loaded` (468-487) | Start the engine if it is not running, after the before_load hook and VRAM check. |
| `Service._ensure_loaded` (489-553) | Loads/wakes the engine under the fifo: before_load hook, VRAM check, vision restart, engine restart, reserve reapply. |
| `Service.vram` (555-581) | POST /v1/vram: keep `reserve_mib` of VRAM free (None: the starting reserve). |
| `Service._apply_vram` (583-641) | Apply the queued resize if the turn and the control lines come free within `wait` seconds and no request runs; None otherwise. |
| `Service._apply_vram.take` (586-587) | Acquires a lock with the apply wait (non-blocking when wait is 0). |
| `Service._vram_worker` (643-663) | Apply queued resizes at the first gap: the running requests finish, new ones wait (see `_vram_gate`). |
| `Service._vram_gate` (665-676) | A request waits here while a resize is queued, with keep-alives; False when it was cancelled. |
| `Service.vram_state` (678-682) | The queued and the last applied resize, for /v1/status. |
| `Service.trace` (684-689) | POST /v1/trace: a flight recorder dump of the running engine (--trace-ring), also while a request decodes. |
| `Service._say_died` (691-699) | Print the server-window line for an engine that ended mid-request. |
| `Service.require_more_samplers` (701-705) | A sampler --more-samplers did not turn on is refused rather than served without it. |
| `Service.require_grammar` (707-711) | A JSON response format the engine would not enforce is refused rather than silently served as free text. |
| `Service.grammar_for` (713-717) | The engine request's `grammar` value (api.grammar.grammar_spec); None when the engine cannot take it. |
| `Service.load` (719-726) | Start the engine if unloaded (POST /load and every generation request); may raise GpuBusy. |
| `Service.wait_load` (728-731) | Hold the caller until a running load or wake ends, on the same fifo as a request; raises the load's error. |
| `Service.swap_out` (733-740) | End the engine for another model's turn: no request runs (the router drained them). |
| `Service.park` (742-748) | End this model's turn by sleeping its engine, state kept in RAM, its sidecar encoder (if any) ended; see `sleep` for the answers. |
| `Service._gpu_state_mib` (750-753) | The GPU memory this engine's process holds: what the driver moves into RAM when it sleeps. |
| `Service.park_need_mib` (755-758) | The RAM this engine would hold asleep, before it sleeps: its own memory and its GPU state. |
| `Service.held_mib` (760-763) | The RAM a sleeping engine holds: its process's own memory, which by then includes the GPU state the driver moved there. |
| `Service.park_refusal` (765-774) | Why this engine may not be held asleep (RAM): the sleep's own margin, and the RAM floor once its state is in RAM; None when it may. |
| `Service.evict` (776-781) | End a parked engine without waking it: its VRAM is another model's now. |
| `Service._wake` (783-804) | Wake a sleeping engine (caller holds fifo). |
| `Service._wake_vram_check` (808-827) | Whether the VRAM a sleeping engine's state needs is free again on each card; None if so (or unknown), else who holds it. |
| `Service.sleep` (832-885) | Put the engine to sleep between requests: its VRAM released, its process and RAM state kept, the next request wakes it unless `external` holds it until POST /wake. |
| `Service.wake` (887-901) | Explicitly reclaim the GPU. |
| `Service._sleep_fits` (903-915) | Whether the GPU memory the engine still holds fits in RAM with the margin left; None if so, else why not (a RamShort carrying the numbers). |
| `Service.used_vram_mib` (917-925) | VRAM in use on the engine's GPUs from NVML or AMD sysfs (every process on them); None when unreadable. |
| `Service.start_idle_sleep` (927-945) | Put the model to sleep after idle_sleep_s; `announce` prints the line, naming `name` when given. |
| `Service.start_idle_sleep.loop` (938-944) | Idle-sleep thread loop: periodic sleep(idle_for=...) checks; only EngineDied is caught. |
| `Service.unload` (947-976) | Stop the engine between requests: "unloaded", "not loaded", "busy" or "unsupported". |
| `Service.start_idle_unload` (978-994) | Unload the model after idle_unload_s; `unloader(idle_for=...)` defaults to `self.unload`. |
| `Service.start_idle_unload.loop` (985-993) | Idle-unload thread loop: periodic unload checks until stopping; EngineStuck retried. |
| `Service.telemetry_extra` (996-999) | This model's speeds, for the hardware sampler behind GET /metrics. |
| `Service._tok_s` (1001-1010) | tok/s over the last RATE_WINDOW_S (summed over parallel requests); 0.0 when idle. |
| `Service._rate_of` (1013-1021) | Windowed tok/s from a status dict + rate samples; 0 when not decoding. |
| `Service._tok_s_mean` (1023-1028) | Mean tok/s since the first token. |
| `Service._prefill_tok_s_mean` (1030-1035) | Engine-reported mean over newly read tokens, excluding the cached prefix. |
| `Service.slot_stats` (1037-1046) | Request slots: how many exist, how many requests run in them, and how many wait for one. |
| `Service._engine_slots` (1048-1052) | The engine's own slots (ProcessEngine.slot_view), when it has one per row; None otherwise. |
| `Service.slot_table` (1054-1138) | Per-slot rows and the waiting requests. |
| `Service.prompt_progress` (1140-1153) | llama.cpp's `prompt_progress` for the request this thread runs: {total, cache, processed, time_ms}, where `processed` counts the cached prefix too; None before the engine has said anything of the read (or when it has no such figures). |
| `Service.metrics` (1155-1210) | GET /metrics: engine facts, live state, recent requests, hardware and speed history. |
| `Service.prom_snapshot` (1212-1222) | Thread-safe snapshot of Prometheus counters and latency histograms. |
| `Service._drop_stale_best` (1224-1229) | A best is a fact about the engine that produced it: a restarted engine (another model, other flags, a crash) starts its own. |
| `Service._note_best` (1231-1245) | Keep finished request `r` as the best decode or prefill when it is the fastest big enough one. |
| `Service.scheduler` (1247-1254) | The requests that run, wait for admission and sit preempted (their cells in RAM until the KV pool has room). |
| `Service.v1_status` (1256-1301) | GET /v1/status: model, context, APIs, activity and last timings, for clients that poll status. |
| `Service.v1_status.scaled` (1266-1267) | Scales a telemetry value by unit and rounds; None for non-numbers. |
| `Service.template_args` (1303-1308) | The request's template kwargs as the model's template takes them. |
| `Service.render_prompt` (1310-1325) | Render the template. |
| `Service.render_text` (1327-1340) | (prompt, plain, cuts): the rendered prompt, the character spans in it where special-token text stays plain text, and the offsets where tokenizing starts afresh. |
| `Service.thinking_on` (1342-1348) | Whether the reply may open a thinking block. |
| `Service.minimal_off` (1350-1354) | `minimal` as thinking off, for a template without that level. |
| `Service.thinking_kwargs` (1356-1362) | The request's template kwargs, with the server's default effort when it names no effort and no thinking switch (a request's budget already named a level); `minimal` is thinking off for a template without that level. |
| `Service.encode_prompt` (1364-1374) | The rendered, tokenized prompt (see render_text). |
| `Service._splice_videos` (1376-1396) | Each of the template's video markers replaced by its video's text, in order; the plain spans and cuts after each move with it. |
| `Service._splice_videos.moved` (1394-1395) | Shifts a prompt offset by video-splice growth before it. |
| `Service.video_on` (1398-1403) | Video input works: image input is on, the model reads video and its encoder found FFmpeg. |
| `Service._check_videos` (1405-1423) | Refuse, before anything is read, a request whose videos cannot reach the prompt; the sampling a part asks for must be in range. |
| `Service._video_state_check` (1425-1429) | Refuse the video when the encoder process reads none (no FFmpeg found); the reason is its own. |
| `Service.prepare` (1431-1444) | Return (ids, thinking, max_new); an unset or non-positive max_new means the rest of the context. |
| `Service._prepare_text` (1446-1463) | The text path: the engine tokenizes, so the server sends the rendered prompt as it is and settles the answer cap with the engine (clip: cut to the room the context leaves). |
| `Service._check_images` (1465-1472) | Refuse, before rendering, a request whose images cannot reach the prompt. |
| `Service._prepare` (1474-1494) | prepare() core: media checks/encode, text or id prompt path, image expansion, context fit. |
| `Service._encode_media` (1496-1551) | The request's images and videos read and encoded into one embeddings file in prompt order (self.embeddings.path); per item its result: an image's token count, a video's VideoRows. |
| `Service._expand_images` (1553-1571) | Each image's pad expanded to one per image token; a pad not after <\|vision_start\|> is message text. |
| `Service._fit` (1573-1592) | (ids, thinking, max_new) with the answer cap settled against the context. |
| `Service._note` (1594-1621) | Per-token status note under status_lock: generated count, phase, tail, first-token time, rate sample. |
| `Service._slot_of` (1623-1631) | The slot a running request holds, as the slot table shows it (the lowest free one, kept to its end). |
| `Service.live_line` (1633-1652) | One line for every request that is generating; None when none is. |
| `Service._progress` (1654-1680) | Print progress while a request runs: its prompt read, then the shared live line. |
| `Service.run` (1682-2387) | Yield ("event", Event) as text arrives, ("ping", None) as heartbeat, then ("done", {...}). |
| `Service.run.cut` (1713-1730) | The events with the answer text cut at a stop string. |
| `Service.run.closing` (2183-2187) | Token ids for a thinking close (+ forced call opening) in block/non-block dialects. |
| `Service.run_raw` (2390-2642) | The raw-completion path (/v1/completions, /api/v1/generate): `text` is the model's prompt as sent - no template, no thinking, no tool parsing; what the model writes is what the client gets. |
| `Service._note_text` (2644-2652) | The raw path's per-piece status note (run() notes parsed events; there are none here). |
| `prompt_tokens_seen` (2655-2660) | Prompt tokens a request got through: all, unless the DONE line shows a cancel mid-read (reused + read). |
| `slot_tag` (2670-2672) | A slot as the console names it: s1, s2, ... |
| `spill_of` (2675-2678) | The experts only the file holds, from the engine's INFO words: {experts, total, bytes}, None when none are. |
| `done_line` (2681-2709) | The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate, drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share. |
| `request_timings` (2712-2728) | A request's `timings` in llama.cpp's names from the engine's DONE figures; None without an engine clock. |
| `_refuse_images` (2731-2734) | A request refused for its images: the client gets the 400, the log says why. |
| `_debug_req` (2737-2749) | --debug: one compact line per request. |

## serve/startup.py (11 functions)

- Registry wait can return 'starting' with a slot even when done is set, if a slot remains starting; placeholder/status read slot fields without consistently holding the condition lock. Unverified — needs a registration-race test.

| Function (lines) | What it does |
|---|---|
| `Shared.__init__` (24-36) | Inits settings shared by all models: logs, api key, payload cap, origins/hosts, image sources, config entries. |
| `Slot.answers_to` (49-50) | True when this registry slot answers to `name` (alias or file name). |
| `Registry.__init__` (54-59) | `entries`: (name, model file name[, configured max_context]) of each configured model, in order. |
| `Registry.slot_for` (61-66) | The slot answering to `name`, or None. |
| `Registry.ready` (68-72) | Marks a slot ready with its Service and wakes waiters. |
| `Registry.failed` (74-77) | Marks a slot failed with `why` and wakes waiters. |
| `Registry.finish` (79-82) | Marks registration finished and wakes waiters. |
| `Registry.abort` (84-88) | Marks registration fatally aborted with `why` and wakes waiters. |
| `Registry.wait` (90-105) | Wait for the slot that answers to `name` to leave `starting`; a name no slot has yet, or none, waits for them all (the real name of a model without an alias is known only once its file is read). |
| `Registry.status` (107-112) | Where the registration stands, for /v1/status and the page. |
| `Registry.placeholder` (114-122) | A model row of /v1/models for a slot with no Service: straight from the config, with its state. |

## serve/totals.py (9 functions)

- Load accepts negative counts; deeply nested JSON raises RecursionError uncaught; write is atomic but not fsynced, and temp-file permissions become the totals file's (totals.py:42-137).
- totals_with_cost mutates the passed dict despite a 'copy' docstring.

| Function (lines) | What it does |
|---|---|
| `totals_path_of` (21-30) | Where the lifetime counters live: --totals-file, else '<config>.totals.json' next to the config. 'none' or 'off' disables persistence. |
| `totals_path_for_model` (33-39) | With several models each keeps its own file: the model's name lowercased, with only letters, digits and dots kept ('Qwen 3.8 FN' -> '<config>.totals.qwen3.8fn.json'). |
| `totals_load_file` (42-52) | Read a saved totals file. |
| `_finite_number` (55-61) | True when `v` is a finite non-bool number. |
| `totals_add_saved` (64-75) | Add a saved file's counts into the live totals dict. |
| `totals_write_file` (78-99) | Write the totals to a file atomically (via a temp file in the same directory). |
| `totals_reset_file` (102-110) | Close a costing window: move the current file to .prev.json and return its path, or None if there is nothing to reset. |
| `totals_cost` (113-124) | The prices applied to the counts, in US dollars. |
| `totals_with_cost` (127-137) | Add the prices and computed cost to a copy of totals for the /metrics response. |

## serve/util/adlx.py (19 functions)

- ADLX DLL loaded by bare name amdadlx64.dll (adlx.py:22,265) despite System32 comments: Windows search-order hijack if the app/current dir is writable by a less-trusted party. See findings.
- Vtable/object pointers dereferenced without null checks; GPU count from the driver is unbounded (adlx.py:62-100,228-297). Faulty driver runtime can crash the process.

| Function (lines) | What it does |
|---|---|
| `_method` (62-66) | The function in `slot` of the ADLX object at address `obj`, typed as (this, *args) -> result. |
| `_call_str` (69-73) | A method returning a borrowed C string as (this, const char**), or None. |
| `_call_u32` (76-80) | A method returning an adlx_uint out-parameter as (this, adlx_uint*), or None. |
| `_call_i32` (83-87) | A method returning an adlx_int out-parameter as (this, adlx_int*), or None. |
| `_call_double` (90-94) | A method returning an adlx_double out-parameter as (this, adlx_double*), or None. |
| `_release` (97-100) | Drop one reference to an ADLX object (IADLXInterface::Release, slot 1). |
| `_Card.__init__` (106-111) | Inits one ADLX card record: gpu handle, name, bus, total VRAM, supported flag. |
| `_Runtime.__init__` (117-141) | Inits the ADLX runtime wrapper: system/mapping interfaces, card list built lazily. |
| `_Runtime._read_card` (143-158) | Reads one GPU's name/bus/VRAM via ADLX vtables into a _Card. |
| `_Runtime._supported` (160-180) | Which current-metric calls this GPU backs; all assumed when the support query fails. |
| `_Runtime.read` (182-215) | Reads one card's live usage/temperature/power/clocks via ADLX performance monitoring. |
| `_proc` (218-225) | A DLL export typed for ctypes, or None when the runtime has no such export. |
| `_init_runtime` (228-249) | Initialize ADLX from a loaded library and enumerate its GPUs; None when unavailable. |
| `_get_runtime` (257-268) | The process's ADLX session, initialized once; None when the DLL is absent or init fails. |
| `AdlxGpu.__init__` (278-282) | Inits an ADLX GPU reader for `index` (runtime injectable for tests). |
| `AdlxGpu.ok` (284-285) | True when ADLX initialized and the card exists. |
| `AdlxGpu.name` (287-288) | The card's name, or None. |
| `AdlxGpu.bus_id` (290-291) | The card's bus id, or None. |
| `AdlxGpu.read` (293-297) | Live reading dict for the card, or None when unavailable. |

## serve/util/config_json.py (1 functions)

- Comment stripping handles // outside strings and escaped quotes; block comments unsupported; duplicate keys last-win via json.loads; file read fully into memory.

| Function (lines) | What it does |
|---|---|
| `load_config_json` (5-30) | Reads a config file, strips // comments outside strings, json.loads it (duplicate keys last-win). |

## serve/util/console.py (1 functions)

| Function (lines) | What it does |
|---|---|
| `tagged` (10-12) | A startup line: the label padded to a column, then the text. |

## serve/util/lazy.py (3 functions)

- Factory failure retries on next get() (no failure caching); a re-entrant factory deadlocks (lazy.py:11-18). Info.

| Function (lines) | What it does |
|---|---|
| `Lazy.__init__` (8-9) | Inits a Lazy with its factory; value unbuilt. |
| `Lazy.get` (11-18) | Returns the value, building it once under a lock (factory failure retries next call; re-entrancy deadlocks). |
| `Lazy.built` (21-22) | True once the value has been built. |

## serve/util/logbuf.py (14 functions)

- TeeStream/ColorStream/tail_file accumulate partial lines without a cap (logbuf.py:74-82,114-128,141-172). See findings.
- tail_file can busy-loop if size says data exists but read returns 0 after a truncation race; rotation to a same-size/larger inode is not detected; non-OSError from on_line kills the tail thread.

| Function (lines) | What it does |
|---|---|
| `LogBuffer.__init__` (22-28) | Inits the ring buffer: capacity, lines, last id, lock, instance id. |
| `LogBuffer.add` (30-42) | Add each non-empty line of `text` (ANSI codes removed, long lines cut) from source `src`. |
| `LogBuffer.since` (44-49) | Return (the newest `limit` lines above `after_id`, oldest first; the newest id). |
| `LogBuffer.snapshot` (51-63) | Stream cursor: page forward without skipping lines; detect restarts and ring overflow. |
| `TeeStream.__init__` (69-72) | Inits a tee stream: wrapped stream, log buffer, source tag, partial line, lock. |
| `TeeStream.write` (74-82) | Writes through and adds each complete line to the buffer (partial line held, uncapped). |
| `TeeStream.__getattr__` (84-85) | Delegates unknown attributes to the wrapped stream. |
| `ColorStream.wrap` (96-101) | Wraps a stream in ColorStream when it is a TTY and NO_COLOR is unset; else returns it as-is. |
| `ColorStream.__init__` (103-107) | Inits the coloring stream: wrapped stream, partial line, lock, level reader. |
| `ColorStream.paint` (109-112) | Paints a line red/yellow by its log level, else unchanged. |
| `ColorStream.write` (114-128) | Buffers to complete lines, paints and writes them; redraw text passes through at once. |
| `ColorStream.flush` (130-135) | Flushes any partial line unpainted, then the wrapped stream. |
| `ColorStream.__getattr__` (137-138) | Delegates unknown attributes to the wrapped stream. |
| `tail_file` (141-172) | Follow a file from its end, adding complete lines to the buffer; waits for a missing file and rereads a shrunk one from the start. |

## serve/util/loglevel.py (5 functions)

| Function (lines) | What it does |
|---|---|
| `unstamp` (29-32) | The line without the time the server put before it in engine.log; a line without one comes back as it is. |
| `engine_line` (41-50) | The parts of an engine log line, or None when the line is not one. |
| `server_level` (53-56) | The level a `[server] ` line states, or None when the line is not a server line. |
| `LevelReader.__init__` (62-63) | Inits the level reader (no carried state). |
| `LevelReader.read` (65-81) | Classifies one log line as ERR/WARN/INFO by its markers. |

## serve/util/parallel.py (1 functions)

- Thread count is CPU-capped; pool.map preserves order and the context manager waits for all work even after an exception in iteration order.

| Function (lines) | What it does |
|---|---|
| `parallel_map` (8-14) | [fn(x) for x in items], run on at most as many threads as there are CPUs; the results keep the order of `items`, and the first exception (in that order) is raised once all have finished. |

## serve/util/telemetry.py (41 functions)

- Sampler _loop has no exception guard (telemetry.py:574-577). See findings.
- _AmdSysfs read/name/bus_id can raise TypeError when dev is None, against the 'never raise' docstring; callers usually gate on ok() (telemetry.py:275-406).
- Bare-name library loading and rocm-smi via PATH (telemetry.py:30-63,259-272): operator-trust assumption, same family as the ADLX finding.
- _rocm_smi_names cache is not lock-protected and caches failure forever.
- extra() can overwrite core sample keys; record() assumes s['gpus'] is a list of dicts (telemetry.py:560-572).

| Function (lines) | What it does |
|---|---|
| `_load_nvml` (30-63) | Load and initialize the NVML shared library once per process; None when unavailable. |
| `_Nvml.__init__` (77-90) | Inits an NVML reader for GPU `index`: loads the library, gets the device handle. |
| `_Nvml.ok` (97-98) | True when NVML loaded and the device handle is valid. |
| `_Nvml.bus_id` (100-109) | The card's PCI address as "domain:bus:device.0" in hex, what the engine's facts name it by. |
| `_Nvml._ull` (111-116) | Calls an NVML function returning an unsigned long long via byref; None on error. |
| `_Nvml.throttle` (118-125) | Why the clocks are held down now, in words ("" when nothing holds them; None when NVML cannot say). |
| `_Nvml._uint` (127-132) | Calls an NVML function returning an unsigned int via byref; None on error. |
| `_Nvml.name` (134-141) | GPU name from NVML, or None. |
| `_Nvml.driver_version` (143-150) | Driver version string from NVML, or None. |
| `_Nvml.cuda_version` (152-161) | The newest CUDA the driver supports, as "13.3". |
| `_Nvml.read` (163-203) | Live NVML reading: memory, utilization, temperature, power, clocks; None fields when unreadable. |
| `_amd_cards` (216-236) | AMD GPUs as DRM device dirs, in PCI-address order (the order rocm-smi numbers a homogeneous fleet). |
| `_parse_rocm_smi` (244-256) | {pci_bus: card_name} from `rocm-smi --showproductname --showbus` output. |
| `_rocm_smi_names` (259-272) | The cached {pci_bus: card_name}; empty when rocm-smi is absent or fails. |
| `_AmdSysfs.__init__` (281-293) | Inits an AMD sysfs reader for GPU `index` under the DRM root; dev may be None. |
| `_AmdSysfs.ok` (295-296) | True when a matching AMD device directory was found. |
| `_AmdSysfs._read` (298-303) | Reads and scales one sysfs file; None on any failure. |
| `_AmdSysfs._gts` (305-311) | '32.0 GT/s PCIe' → 32.0 (the link speed in GT/s); None when missing or unreadable. |
| `_AmdSysfs._gen` (313-315) | '32.0 GT/s PCIe' → 5; None when the file is missing or unreadable. |
| `_AmdSysfs._is_pci_addr` (318-320) | True for a PCI device address like '0000:08:00.0' (domain:bus:device.function). |
| `_AmdSysfs._pci_cur_link` (322-325) | (link speed in GT/s, lane width) for one PCI address from sysfs; (None, None) if unreadable. |
| `_AmdSysfs._pci_parent` (327-333) | The parent PCI address (bridge / root port) one level up the sysfs tree, or None. |
| `_AmdSysfs._pcie_effective` (335-356) | The PCIe link the card actually runs at, end-to-end. |
| `_AmdSysfs.bus_id` (358-363) | The card's PCI address ('0000:08:00.0'), what the engine's facts name it by. |
| `_AmdSysfs.name` (365-379) | The marketing name for THIS card's bus (rocm-smi cached once); the PCI device ID as fallback. |
| `_AmdSysfs.read` (381-406) | Live AMD sysfs reading dict (memory, busy, temp, power, clocks). |
| `gpu_reader` (409-414) | The card's readings: NVML on NVIDIA; ADLX on Windows AMD; the amdgpu sysfs on Linux AMD. |
| `_cpu_name` (418-427) | CPU model name from /proc/cpuinfo or platform, cached. |
| `_CpuRamFallback.__init__` (433-434) | Inits the no-psutil CPU/RAM fallback reader. |
| `_CpuRamFallback._times` (436-442) | Cumulative CPU times from /proc/stat for utilization deltas. |
| `_CpuRamFallback.cpu` (444-449) | CPU utilization percent since the last call (fallback reader). |
| `_CpuRamFallback.ram` (452-460) | RAM used/total from /proc/meminfo (fallback reader). |
| `_r2` (470-471) | Rounds a value to 2 decimals; None passes through. |
| `Telemetry.__init__` (475-505) | `extra()` returns the server's own speeds, recorded each second. |
| `Telemetry.stop` (507-509) | End the sampling thread; the readings taken so far stay readable. |
| `Telemetry.stopped` (511-512) | True when the sampler thread has been stopped. |
| `Telemetry._disk` (514-528) | Disk read MB/s since the last call; None without psutil or on the first call. |
| `Telemetry.sample` (530-558) | Builds one telemetry sample: CPU, RAM, GPUs, disk, plus extra() fields. |
| `Telemetry.record` (560-572) | Make sample `s` the current reading and add it to the history. |
| `Telemetry._loop` (574-577) | Sampler thread loop: sample+record every second; no exception guard (see findings). |
| `Telemetry.snapshot` (579-589) | Snapshot dict {now, history, static} under the lock (nested now/static shallow). |

## serve/util/text.py (11 functions)

- stop_sequences count and stop-string length unbounded on the Anthropic path; StopMatcher scans all stops per chunk (text.py:89-134). See findings.
- Fallback Detokenizer re-decodes all accumulated ids per push: quadratic time/memory (text.py:57-83). See findings.
- ByteTokenizer.decode raises on negative/out-of-range ids; detokenize route checks t >= 0 but not the vocab bound (handler.py:1873-1878 catches IndexError/KeyError).

| Function (lines) | What it does |
|---|---|
| `ByteTokenizer.control_tokens` (18-19) | No control tokens: empty dict. |
| `ByteTokenizer.encode` (21-34) | Byte-level encode: UTF-8 bytes as ids, plain spans/cuts honored trivially. |
| `ByteTokenizer.decode` (36-40) | Byte-level decode of ids to text (raises on out-of-range ids). |
| `control_literals` (43-49) | The tokenizer's control tokens: the special literals it reads as tokens only when asked to parse them. |
| `Detokenizer.__init__` (57-60) | Inits a Detokenizer: tokenizer, control marks, incremental decoder or fallback id list. |
| `Detokenizer.pending` (62-66) | A character is split across the tokens so far: its first bytes are held. |
| `Detokenizer.push` (68-83) | Feeds one token id, returns newly decodable text (fallback path re-decodes all ids; see findings). |
| `stop_strings` (89-105) | The request's stop strings (OpenAI `stop` or Anthropic `stop_sequences`), empties dropped; ValueError if bad. |
| `StopMatcher.__init__` (111-112) | Inits a StopMatcher with its stop strings, held tail and hit state. |
| `StopMatcher.push` (114-134) | Return the text safe to send; after a match self.hit is the stop string and nothing more comes. |
| `StopMatcher.flush` (136-138) | Returns and clears the held tail (text that never completed a stop string). |

## serve/util/ui_state.py (6 functions)

- Worker bumps version about once a second even when unchanged, waking stream clients; exception path retries every 0.1 s with no backoff (ui_state.py:39-59). Low.
- SSE state stream capped at 8 clients; socket timeout restored on exit.

| Function (lines) | What it does |
|---|---|
| `UIState.__init__` (8-15) | Inits UI state for a router: version, lock/condition, worker thread slot. |
| `UIState.start` (17-21) | Starts the UI-state worker thread once. |
| `UIState._key` (23-37) | A comparable key of the UI-visible state (models, loading, busy, queue). |
| `UIState._run` (39-59) | Worker loop: bumps version and notifies streamers about once a second (see findings). |
| `UIState.close` (61-67) | Stops the worker and wakes streamers. |
| `stream_state` (70-101) | SSE stream of UI state changes for one client (capped clients); restores socket timeout. |

## serve/util/vram.py (9 functions)

- One _ProcInfo struct serves both NVML v3 and v2 calls; fixed 64-entry buffer with no retry on insufficient-size (vram.py:10-44). See findings (unverified ABI).
- holders() includes the first three words of other processes' command lines (vram.py:15-22,123-132). See findings.
- free_mib/used_mib return None on NVML failure without trying the AMD sysfs fallback (vram.py:88-120).

| Function (lines) | What it does |
|---|---|
| `_command` (15-22) | The first words of a process's command line, else its pid alone. |
| `processes` (28-44) | (pid, bytes of memory or None when NVML cannot read it) of the compute processes on GPU `index`; [] when NVML cannot say. |
| `gpu_count` (47-52) | The GPUs NVML has, by trying indices (the reader has no count call of its own). |
| `process_by_gpu` (55-67) | The memory process `pid` holds on each GPU, in MiB ({gpu: MiB}, the GPUs it is on); None when NVML does not list the process anywhere or cannot read its memory (a container, Windows): the caller must not take that for zero. |
| `process_mib` (70-73) | The memory process `pid` holds across `gpus` in MiB; None as for process_by_gpu. |
| `_amd_mem_bytes` (76-85) | (total_bytes, used_bytes) for AMD GPU `index` from sysfs; None when unavailable. |
| `free_mib` (88-103) | Free memory on GPU `index` in MiB from NVML or AMD sysfs; None when unreadable. |
| `used_mib` (106-120) | Used memory on GPU `index` in MiB from NVML or AMD sysfs; None when unreadable. |
| `holders` (123-132) | The processes holding GPU memory, as "pid 123 (python -m ...) 20.0 GiB on GPU 0; ..."; "" when none is listed. |

## Coverage

Functions reviewed: 777 / 777. Files reviewed: 38. Functions not read: none.
