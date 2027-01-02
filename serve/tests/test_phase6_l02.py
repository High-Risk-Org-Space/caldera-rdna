"""Phase 6 lane L02 falsifiers: serve-engine-models mediums F01-F14, both directions where feasible."""
import base64
import contextlib
import io
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.engine import image_source, vision
from serve.engine.console import parse_cards, parse_l3, parse_xslot
from serve.engine.process import (EngineDied, EngineStartError, ProcessEngine, bounded_lines, protocol_word)
from serve.engine.progress import narrate_start, start_errors, start_failure_hint
from serve.engine.vision import Vision, check_protocol_path, video_words
from serve.frontend import check_tool_name, openai_to_messages
from serve.models.gemma4 import CALL, CALL_END, Gemma4Parser


def fake_engine(script: str):
    """(ProcessEngine, cleanup) running `script` as the engine child."""
    d = tempfile.TemporaryDirectory()
    path, log = Path(d.name) / "fake.py", Path(d.name) / "engine.log"
    path.write_text(script, encoding="utf-8")
    real = subprocess.Popen
    patch = mock.patch.object(subprocess, "Popen",
                              lambda cmd, **kw: real([sys.executable, str(path), *cmd[1:]], **kw))
    patch.start()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            engine = ProcessEngine("basalt", [], log=str(log))
    except BaseException:
        patch.stop()
        d.cleanup()
        raise

    def cleanup():
        engine.close()
        patch.stop()
        d.cleanup()
    return engine, cleanup


class VideoAndPaths(unittest.TestCase):
    def test_video_words_allowlist(self):
        self.assertEqual(video_words({"fps": 2, "max_frames": 8}), "fps=2 max_frames=8")
        for bad in ({"fps": "2\nQUIT"}, {"evil": 1}, {"fps": 0}, {"fps": 61}, {"max_frames": 3},
                    {"fps": True}, {"fps": float("inf")}, {"max_tokens": 0}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                video_words(bad)

    def test_protocol_paths(self):
        self.assertEqual(check_protocol_path("/tmp/a-b_c.png"), "/tmp/a-b_c.png")
        self.assertEqual(protocol_word("x.png", "a path"), "x.png")
        for bad in ("/tmp/a b.png", "/tmp/a\nQUIT", ""):
            with self.assertRaises(ValueError):
                check_protocol_path(bad)
            with self.assertRaises(ValueError):
                protocol_word(bad, "a path")

    def test_encode_video_words_validated_before_send(self):
        engine = object.__new__(ProcessEngine)
        engine._encode = lambda *a: ["OK"]
        self.assertEqual(engine.encode_video("v.mp4", "o.bin", "fps=2"), "OK")
        for words in ("fps=2\nQUIT", "evil=1\nQUIT", "fps=abc", "fps"):
            with self.assertRaises(ValueError, msg=words):
                engine.encode_video("v.mp4", "o.bin", words)
        with self.assertRaises(ValueError):
            engine.encode_video("a b.mp4", "o.bin", "fps=2")
        with self.assertRaises(ValueError):
            engine.encode_images([("a b.png", "o.bin")])


class SendGuard(unittest.TestCase):
    def test_send_refuses_a_second_line(self):
        engine = object.__new__(ProcessEngine)
        writes = []
        engine.proc = mock.Mock()
        engine.proc.stdin.write = writes.append
        engine.proc.stdin.flush = lambda: None
        engine.wlock = threading.Lock()
        engine._send("VRAM")
        self.assertEqual(writes, ["VRAM\n"])
        for bad in ("VRAM\nQUIT", "VRAM\rQUIT"):
            with self.assertRaises(ValueError):
                engine._send(bad)
        self.assertEqual(writes, ["VRAM\n"])


class VisionLockAndRead(unittest.TestCase):
    def sidecar(self, enc):
        v = Vision.__new__(Vision)
        v._init_workdir("basalt-vision")
        v.lock, v.cache, v.cache_bytes, v.pinned, v.videos = threading.Lock(), {}, 0, {}, {}
        v.raw_keys, v.media_cache = {}, False
        v._verified_blobs, v._media_handles = {}, {}
        v._enc = enc
        return v

    def test_encode_does_not_hold_the_cache_lock(self):
        started, release = threading.Event(), threading.Event()

        def enc(img, out):
            started.set()
            release.wait(10)
            out.write_bytes(b"sve")
            return "OK 7 2 2 5"
        v = self.sidecar(enc)
        done = []
        t = threading.Thread(target=lambda: done.append(v.encode([b"\x89PNG\r\n\x1a\nx"])), daemon=True)
        t.start()
        self.assertTrue(started.wait(5))
        self.assertTrue(v.lock.acquire(timeout=2), "cache lock held across the encode")
        v.lock.release()
        release.set()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(done[0][1], [7])

    def test_read_counts_a_repeat_per_occurrence(self):
        v = self.sidecar(lambda img, out: "OK 7 2 2 5")
        src = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * 100).decode()
        with mock.patch.object(vision, "IMAGE_REQUEST_BYTES", 150):
            self.assertEqual(len(v.read([src])), 1)          # one copy fits
            with self.assertRaises(ValueError):              # two copies do not
                v.read([src, src])


class StartGuards(unittest.TestCase):
    def start_expect_failure(self, script):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path, log = Path(d.name) / "fake.py", Path(d.name) / "engine.log"
        path.write_text(script, encoding="utf-8")
        real = subprocess.Popen
        procs = []

        def popen(cmd, **kw):
            p = real([sys.executable, str(path), *cmd[1:]], **kw)
            procs.append(p)
            return p
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(subprocess, "Popen", popen):
            with self.assertRaises(EngineStartError):
                ProcessEngine("basalt", [], log=str(log))
        deadline = time.monotonic() + 5
        while procs[0].poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertIsNotNone(procs[0].poll(), "the malformed start leaked a running engine")

    def test_bare_ready_is_a_failed_start_not_a_leak(self):
        self.start_expect_failure("import time\nprint('READY', flush=True)\ntime.sleep(60)\n")

    def test_huge_info_digits_are_a_failed_start(self):
        self.start_expect_failure(
            "import time\nprint('INFO x=' + '9' * 5000, flush=True)\nprint('READY 4096', flush=True)\ntime.sleep(60)\n")

    def test_batch_slots_out_of_range_is_a_failed_start(self):
        self.start_expect_failure(
            "import time\nprint('INFO batch_slots=99999', flush=True)\nprint('READY 4096', flush=True)\ntime.sleep(60)\n")
        self.start_expect_failure(
            "import time\nprint('INFO batch_slots=-3', flush=True)\nprint('READY 4096', flush=True)\ntime.sleep(60)\n")

    def test_bounded_lines_caps_one_line(self):
        stream = io.StringIO("x" * 50 + "\nshort\n")
        with mock.patch("serve.engine.process.LINE_BYTES_MAX", 10):
            lines = list(bounded_lines(stream))
        self.assertEqual(lines[0], "x" * 10 + "\n")
        self.assertEqual(lines[1], "short\n")

    def test_queues_are_bounded(self):
        engine, cleanup = fake_engine(
            "print('INFO batch_slots=2', flush=True)\nprint('READY 4096 stop', flush=True)\n"
            "import sys\nfor line in sys.stdin:\n    if line.startswith('QUIT'): break\n")
        self.addCleanup(cleanup)
        for q in (engine.lines, engine.prompt_q, engine.trace_q, engine.reply_q, *engine.slot_q):
            self.assertGreater(q.maxsize, 0)


class ReplyRouting(unittest.TestCase):
    def test_vram_reply_does_not_eat_a_generation_line(self):
        engine, cleanup = fake_engine(
            "print('READY 4096 stop', flush=True)\nimport sys\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('VRAM'):\n"
            "        print('T 65', flush=True)\n"
            "        print('VRAM expert_slots=3 vram_free_mib=100', flush=True)\n"
            "    elif line.startswith('QUIT'): break\n")
        self.addCleanup(cleanup)
        out = engine._vram_command("VRAM", timeout=5)
        self.assertEqual(out["expert_slots"], 3)
        self.assertEqual(engine.lines.get(timeout=2), "T 65\n")   # still there for its request

    def test_enc_reply_does_not_eat_a_generation_line(self):
        engine, cleanup = fake_engine(
            "print('READY 4096 stop', flush=True)\nimport sys\n"
            "for line in sys.stdin:\n"
            "    if line.startswith('ENC'):\n"
            "        print('T 66', flush=True)\n"
            "        print('ENC OK 7 2 2 5', flush=True)\n"
            "    elif line.startswith('QUIT'): break\n")
        self.addCleanup(cleanup)
        self.assertEqual(engine.encode_images([("a.png", "o.bin")]), ["OK 7 2 2 5"])
        self.assertEqual(engine.lines.get(timeout=2), "T 66\n")


class SleepWake(unittest.TestCase):
    def bare(self):
        engine = object.__new__(ProcessEngine)
        engine.sleep_lock = threading.RLock()
        engine.asleep, engine.parked, engine.ended = False, None, False
        engine.silent_note = None
        engine.proc = mock.Mock(pid=1234)
        engine.commands = []
        return engine

    def test_ram_check_failure_attempts_wake(self):
        engine = self.bare()
        engine._vram_command = lambda cmd, timeout=120.0: engine.commands.append(cmd) or {}
        with self.assertRaises(RuntimeError):
            engine.sleep(ram_check=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual(engine.commands, ["SLEEP", "WAKE"])
        self.assertFalse(engine.asleep)

    def test_wake_engine_died_retires_the_engine(self):
        engine = self.bare()
        engine.asleep = True
        engine._vram_command = mock.Mock(side_effect=EngineDied("gone"))
        with mock.patch("serve.engine.process.suspend") as suspend:
            suspend.resume.return_value = None
            with self.assertRaises(EngineDied):
                engine.wake()
        self.assertTrue(engine.ended)
        self.assertFalse(engine.asleep)
        engine.proc.kill.assert_called()


class BoundedReads(unittest.TestCase):
    def test_saturated_reads_refuse_instead_of_spawning(self):
        allowed = image_source.ImageSources()
        self.assertEqual(image_source._bounded(lambda watch: b"ok", allowed, "x"), b"ok")
        held = [image_source._BOUNDED_READS.acquire(timeout=1)
                for _ in range(image_source.BOUNDED_READS_MAX)]
        self.assertTrue(all(held))
        try:
            with mock.patch.object(image_source, "IMAGE_READ_S", 0.05):
                with self.assertRaises(image_source.ImageRefused):
                    image_source._bounded(lambda watch: b"never", allowed, "x")
        finally:
            for _ in held:
                image_source._BOUNDED_READS.release()


class ToolNames(unittest.TestCase):
    def test_structural_names_refused_legit_names_pass(self):
        for good in ("get_weather", "mcp.server/tool-1", "ns:tool.v2"):
            self.assertEqual(check_tool_name(good), good)
        for bad in ('x"><invoke', "a b", "a<b", "a=b", "a'b", "", "x" * 257):
            with self.assertRaises(ValueError, msg=repr(bad)):
                check_tool_name(bad)

    def test_tool_list_and_call_history_validated(self):
        req = {"messages": [{"role": "user", "content": "hi"}],
               "tools": [{"type": "function", "function": {"name": 'x"><invoke', "parameters": {}}}]}
        with self.assertRaises(ValueError):
            openai_to_messages(req)
        req["tools"] = [{"type": "function", "function": {
            "name": "ok", "parameters": {"type": "object", "properties": {"a b": {"type": "string"}}}}}]
        with self.assertRaises(ValueError):
            openai_to_messages(req)
        req = {"messages": [{"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "ok", "arguments": '{"a b": 1}'}}]}]}
        with self.assertRaises(ValueError):
            openai_to_messages(req)
        req["messages"][0]["tool_calls"][0]["function"]["arguments"] = '{"city": "x"}'
        messages, _, _ = openai_to_messages(req)
        self.assertEqual(messages[0]["tool_calls"][0]["function"]["name"], "ok")


class GemmaValues(unittest.TestCase):
    def parse(self, args):
        p = Gemma4Parser(thinking=False, tools=[{"name": "f", "parameters": {}}], stream_tools=True)
        return p.feed(f"{CALL}call:f{{{args}}}{CALL_END}") + p.finish()

    def test_deep_nesting_and_infinity_refused(self):
        from serve.models.gemma4 import _value
        with self.assertRaises(ValueError):
            _value("[" * 200 + "1" + "]" * 200, 0)
        with self.assertRaises(ValueError):
            _value("1e999}", 0)
        # through the parser: no RecursionError, no Infinity in the emitted JSON
        for args in ("a:" + "[" * 200 + "1" + "]" * 200, "a:1e999"):
            events = self.parse(args)
            self.assertNotIn("Infinity", "".join(getattr(e, "text", "") or "" for e in events))
        events = self.parse("a:[1,[2,3]],b:1.5")
        text = "".join(getattr(e, "text", "") or "" for e in events)
        self.assertNotIn("Infinity", text)


class ConsoleParsers(unittest.TestCase):
    def test_xslot_arity_and_ranges(self):
        self.assertIsNotNone(parse_xslot("XSLOT 2 10 25 80 100 20 3 9/10,5/9"))
        for bad in ("XSLOT 2 10 25 80 100 20 3 1/2/3", "XSLOT 2 10 25 80 100 20 3 5",
                    "XSLOT -1 10 25 80 100 20 3 -", "XSLOT 99999 10 25 80 100 20 3 -",
                    "XSLOT 2 -10 25 80 100 20 3 -", "XSLOT 2 10 25 80 100 20 3 -1/5"):
            self.assertIsNone(parse_xslot(bad), bad)

    def test_l3_range_capped_and_cards_validated(self):
        self.assertEqual(parse_l3("0-2,8;3-4"), [[0, 1, 2, 8], [3, 4]])
        groups = parse_l3("0-999999999")
        self.assertLessEqual(sum(len(g) for g in groups), 8192)
        self.assertEqual(parse_l3("5-2"), [])
        cards = parse_cards("0000:01:00.0/9052/52.1/23869/512;0000:02:00.0/-1/52.1/23869/512;"
                            "0000:03:00.0/1/nan/1/1;/1/2/3/4")
        self.assertEqual(len(cards), 1)


class ProgressBounds(unittest.TestCase):
    def test_tail_reads_are_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("x" * (2 << 20) + "\nthe draft head does not fit in VRAM\n", encoding="utf-8")
            self.assertTrue(start_failure_hint(str(log), 0))
            log.write_text("y" * (2 << 20) + "\n", encoding="utf-8")
            self.assertEqual(start_errors(str(log), 0), [])

    def test_narrator_survives_truncation(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("z" * 5000 + "\n", encoding="utf-8")
            done = threading.Event()
            out = io.StringIO()
            t = threading.Thread(target=narrate_start, args=(str(log), 0, done),
                                 kwargs={"heartbeat": 60, "out": out}, daemon=True)
            t.start()
            time.sleep(0.3)
            log.write_text("short\n", encoding="utf-8")       # truncated under the narrator's pos
            time.sleep(0.3)
            done.set()
            t.join(5)
            self.assertFalse(t.is_alive())


if __name__ == "__main__":
    unittest.main()
