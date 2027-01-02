"""Phase 6 lane L01 falsifiers: serve-core mediums 2-11, each in both directions where feasible."""
from __future__ import annotations

import http.client
import json
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from serve import handler as handler_mod
from serve import router as router_mod
from serve import service as service_mod
from serve.api import documents
from serve.engine.errors import GpuBusy, ModelBusy
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import Server, _check_tokenizer_size, serve
from serve.monitor import CHARS, Monitor, _bounded_json
from serve.router import FAILED, GRANTED, WAITING, Router
from serve.security import AuthThrottle
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")


def make_service(reply="</think>\n\nok"):
    tok = ByteTokenizer()
    return Service(MockEngine(tok, reply, max_context=4096), tok, TEMPLATE)


class HttpBase(unittest.TestCase):
    def setUp(self):
        self.svc = make_service()
        self.httpd = None

    def start(self, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def req(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = dict(headers or {})
        if host is not None:
            h["Host"] = host
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        try:
            c.request(method, path, body=data, headers=h)
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw, dict(r.getheaders())
        finally:
            c.close()


class AuthThrottleTest(HttpBase):
    def test_throttle_bounds_guessing_and_success_clears(self):
        t = AuthThrottle(limit=3, window_s=60)
        for i in range(3):
            self.assertEqual(t.retry_after("1.2.3.4", now=100 + i), 0)
            t.record_failure("1.2.3.4", now=100 + i)
        self.assertGreater(t.retry_after("1.2.3.4", now=103), 0)
        self.assertEqual(t.retry_after("5.6.7.8", now=103), 0)          # other peers unaffected
        self.assertEqual(t.retry_after("1.2.3.4", now=161), 0)          # window slides
        t.record_failure("1.2.3.4", now=200)
        t.record_success("1.2.3.4")
        self.assertEqual(t.retry_after("1.2.3.4", now=200), 0)

    def test_wrong_bearer_falls_back_to_x_api_key(self):
        self.start(api_key="sekrit")
        code, _, _ = self.req("GET", "/status",
                              headers={"Authorization": "Bearer wrong", "x-api-key": "sekrit"})
        self.assertEqual(code, 200)
        code, _, _ = self.req("GET", "/status", headers={"Authorization": "Bearer wrong"})
        self.assertEqual(code, 401)

    def test_peer_is_refused_after_the_limit(self):
        self.start(api_key="sekrit")
        with mock.patch.object(handler_mod, "AuthThrottle",
                               lambda: AuthThrottle(limit=2, window_s=60)):
            pass  # the throttle is built in make_handler; patching after start cannot reach it
        # drive the real limit through the unit above; here only the 429 shape via a fresh server
        self.httpd.shutdown(); self.httpd.server_close(); self.httpd = None
        with mock.patch.object(handler_mod, "AuthThrottle", lambda: AuthThrottle(limit=2, window_s=60)):
            self.start(api_key="sekrit")
            for _ in range(2):
                self.assertEqual(self.req("GET", "/status", headers={"x-api-key": "no"})[0], 401)
            code, body, headers = self.req("GET", "/status", headers={"x-api-key": "sekrit"})
            self.assertEqual(code, 429)
            self.assertIn("Retry-After", headers)


class OwnPageRebindingTest(HttpBase):
    def test_wildcard_host_does_not_pass_a_rebound_control_route(self):
        self.start(allowed_hosts=["*"])
        evil = f"evil.example.com:{self.port}"
        code, _, _ = self.req("POST", "/api/monitor/clear", {},
                              {"Content-Type": "application/json", "Origin": f"http://{evil}"}, host=evil)
        self.assertEqual(code, 403)
        # the server's own page (a known name) still works under the same wildcard
        own = f"127.0.0.1:{self.port}"
        code, _, _ = self.req("POST", "/api/monitor/clear", {},
                              {"Content-Type": "application/json", "Origin": f"http://{own}"}, host=own)
        self.assertEqual(code, 200)


class MonitorBoundedTest(unittest.TestCase):
    def test_dump_stops_at_the_cap(self):
        text, cut = _bounded_json({"messages": [{"content": "x" * (CHARS * 3)}]})
        self.assertTrue(cut)
        self.assertEqual(len(text), CHARS)
        text, cut = _bounded_json({"a": 1})
        self.assertEqual((text, cut), ('{\n  "a": 1\n}', False))

    def test_begin_records_a_bounded_input(self):
        svc = mock.Mock(status_lock=threading.Lock(), model="m", live_reqs={})
        rec = Monitor(svc).begin("/v1/chat/completions", {"messages": ["y" * (CHARS + 10)]})
        self.assertTrue(rec["input_truncated"])
        self.assertEqual(len(rec["input"]), CHARS)


class _StubSvc:
    def __init__(self, model, batch=0):
        self.model = model
        self.engine = mock.Mock(batch=batch)
        self.external_sleep = False

    def stop(self):
        pass


class RouterTest(unittest.TestCase):
    def test_worker_recovers_from_a_bookkeeping_failure(self):
        a, b = _StubSvc("A"), _StubSvc("B")
        router = Router([a, b])
        router._swap = lambda old, new, waiting: None
        real_grant = router._grant_batch
        calls = []

        def flaky(svc):
            calls.append(svc)
            if len(calls) == 1:
                raise RuntimeError("affinity bookkeeping exploded")
            return real_grant(svc)
        router._grant_batch = flaky
        turn = router.join(b, generation=True)
        with self.assertRaises(Exception):
            router.wait(turn, 5)
        self.assertEqual(turn.state, FAILED)
        self.assertIsNone(router.swap)
        turn2 = router.join(b, generation=True)          # the worker is alive and grants the next
        self.assertTrue(router.wait(turn2, 5))
        self.assertEqual(turn2.state, GRANTED)
        router.leave(turn2)
        router.stop()

    def test_queue_is_bounded_and_grants_are_slot_capped(self):
        svc = _StubSvc("A", batch=1)
        router = Router([svc])
        with mock.patch.object(router_mod, "QUEUE_MAX", 2), mock.patch.object(router_mod, "ADMISSION_ALLOWANCE", 0):
            t1 = router.join(svc, generation=True)
            self.assertEqual(t1.state, GRANTED)
            t2 = router.join(svc, generation=True)       # slots full: waits instead of all-at-once
            t3 = router.join(svc, generation=True)
            self.assertEqual((t2.state, t3.state), (WAITING, WAITING))
            t4 = router.join(svc, generation=True)       # queue full: refused, not queued
            self.assertEqual(t4.state, FAILED)
            self.assertIsInstance(t4.error, GpuBusy)
            router.leave(t1)
            self.assertTrue(router.wait(t2, 5))          # the next slot goes to the queue head
            self.assertEqual(t3.state, WAITING)
            router.leave(t2)
            self.assertTrue(router.wait(t3, 5))
            router.leave(t3)
        router.stop()


class HandlerThreadsTest(unittest.TestCase):
    def test_saturated_server_refuses_with_503_instead_of_a_thread(self):
        httpd = Server(("127.0.0.1", 0), handler_mod.BaseHTTPRequestHandler)
        try:
            for _ in range(httpd.handler_threads_max):
                self.assertTrue(httpd._handler_slots.acquire(blocking=False))
            sent = []
            request = mock.Mock()
            request.sendall.side_effect = sent.append
            with mock.patch.object(Server, "shutdown_request") as shutdown:
                httpd.process_request(request, ("127.0.0.1", 1))
            self.assertIn(b"503", sent[0])
            shutdown.assert_called_once()
        finally:
            httpd.server_close()


class DocumentsCacheTest(unittest.TestCase):
    def setUp(self):
        documents._cache.clear()
        documents._inflight.clear()

    def tearDown(self):
        documents._cache.clear()
        documents._inflight.clear()

    def test_byte_budget_evicts_and_oversize_is_not_kept(self):
        def fake_read(data, name, want):
            return (1, None, ({"type": "text", "text": "x" * 100},))
        with mock.patch.object(documents, "_read_pdf", fake_read), \
                mock.patch.object(documents, "_CACHE_BYTES", 250):
            for i in range(4):
                documents._cached_pdf(f"k{i}", b"", "a.pdf", None)
            self.assertLessEqual(sum(s for s, _ in documents._cache.values()), 250)
            self.assertEqual(len(documents._cache), 2)
            documents._cached_pdf("big", b"", "a.pdf", None)
        with mock.patch.object(documents, "_read_pdf",
                               lambda d, n, w: (1, None, ({"type": "text", "text": "x" * 300},))), \
                mock.patch.object(documents, "_CACHE_BYTES", 250):
            documents._cached_pdf("oversize", b"", "a.pdf", None)
            self.assertNotIn("oversize", documents._cache)

    def test_concurrent_same_document_parses_once(self):
        calls = []

        def slow_read(data, name, want):
            calls.append(1)
            time.sleep(0.2)
            return (1, None, ({"type": "text", "text": "hi"},))
        results = []
        with mock.patch.object(documents, "_read_pdf", slow_read):
            threads = [threading.Thread(
                target=lambda: results.append(documents._cached_pdf("same", b"", "a.pdf", None)))
                for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(5)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 4)


class TokenizerRoutesTest(HttpBase):
    def test_size_check_both_directions(self):
        _check_tokenizer_size({"messages": [{"content": "hi"}]})
        with self.assertRaises(ValueError):
            _check_tokenizer_size({"messages": [{"content": "x" * (handler_mod.TOKENIZER_TEXT_MAX + 1)}]})

    def test_tokenize_cap_and_normal_path(self):
        self.start()
        code, body, _ = self.req("POST", "/tokenize", {"content": "hi"},
                                 {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertIn("tokens", body)
        code, _, _ = self.req("POST", "/tokenize",
                              {"content": "x" * (handler_mod.TOKENIZER_TEXT_MAX + 1)},
                              {"Content-Type": "application/json"})
        self.assertEqual(code, 400)
        code, _, _ = self.req("POST", "/detokenize",
                              {"tokens": [1] * (handler_mod.TOKENIZER_TOKENS_MAX + 1)},
                              {"Content-Type": "application/json"})
        self.assertEqual(code, 400)


class MediaReservationTest(unittest.TestCase):
    def test_budget_refuses_before_reading_the_rest(self):
        svc = make_service()
        yielded = []

        def read(images, access):
            for i in range(3):
                yielded.append(i)
                yield bytes([i + 1]) * 100
        svc.vision = mock.Mock(read=read, mode="test")
        svc.vision.in_engine = False
        media = [{"type": "image", "source": str(i)} for i in range(3)]
        with mock.patch.object(service_mod, "IMAGE_WAITING_BYTES", 150):
            with self.assertRaises(ModelBusy):
                svc._encode_media(media, ["0", "1", "2"], [], None)
        self.assertEqual(yielded, [0, 1])                # the third image was never read
        self.assertEqual(svc.images_waiting, 0)          # the reservation was released

    def test_item_count_cap(self):
        svc = make_service()
        svc.vision = mock.Mock(mode="test")
        svc.vision.in_engine = False
        media = [{"type": "image", "source": "x"}] * (service_mod.MEDIA_ITEMS_MAX + 1)
        with self.assertRaises(ValueError):
            svc._encode_media(media, ["x"] * len(media), [], None)


class AccountingTest(HttpBase):
    def test_accounting_failure_does_not_wedge_status(self):
        self.start()
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        with mock.patch.object(self.svc, "_note_best", side_effect=RuntimeError("books exploded")):
            code, _, _ = self.req("POST", "/v1/chat/completions", body,
                                  {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertFalse(self.svc.status.get("busy"))
        self.assertEqual(self.svc.live_reqs, {})

    def test_totals_write_runs_without_the_status_lock(self):
        self.start()
        locked = []
        real_write = self.svc._write_totals

        def spy(snap):
            locked.append(self.svc.status_lock.locked())
            return real_write(snap)
        body = {"model": "basalt", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
        with mock.patch.object(self.svc, "_write_totals", spy):
            code, _, _ = self.req("POST", "/v1/chat/completions", body,
                                  {"Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertEqual(locked, [False])


if __name__ == "__main__":
    unittest.main()
