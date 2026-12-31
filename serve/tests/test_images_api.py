"""Unit tests for the OpenAI /v1/images/generations endpoint (tests-serve F-03).

The engine is mocked: a generate_image hook on the service returns raw RGB,
PNG bytes, a b64_json dict or a string, and the endpoint's validation, error
shape, auth and foreign-Origin behaviour are pinned over HTTP.
"""
from __future__ import annotations

import base64
import http.client
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.images import encode_png_rgb_bytes, handle_images_generation, validate_images_request  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

TEMPLATE = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class ImagesApiTest(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MockEngine(self.tok, "hello images", max_context=4096)
        self.svc = Service(self.engine, self.tok, TEMPLATE)
        self.calls = []

        def generate_image(**kw):
            self.calls.append(kw)
            return [bytes([200, 30, 30]) * (kw["width"] * kw["height"]) for _ in range(kw["n"])]

        self.svc.generate_image = generate_image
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

    def post(self, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("POST", "/v1/images/generations", body=json.dumps(body).encode(),
                         headers={"Content-Type": "application/json", **(headers or {})})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def test_happy_path_defaults_and_explicit_fields(self):
        self.start()
        status, raw = self.post({"model": "basalt", "prompt": "a red square", "size": "64x64", "n": 2})
        self.assertEqual(status, 200, raw)
        res = json.loads(raw)
        self.assertIsInstance(res["created"], int)
        self.assertEqual(len(res["data"]), 2)
        for item in res["data"]:
            self.assertTrue(base64.b64decode(item["b64_json"]).startswith(PNG_MAGIC))
        self.assertEqual(self.calls, [{"prompt": "a red square", "n": 2, "width": 64, "height": 64,
                                       "steps": 8, "seed": None, "guidance_scale": 0.0}])

        status, raw = self.post({"model": "basalt", "prompt": "p", "size": "128x64", "steps": 20,
                                 "seed": 7, "guidance_scale": 3.5, "response_format": "b64_json"})
        self.assertEqual(status, 200, raw)
        self.assertEqual(self.calls[-1], {"prompt": "p", "n": 1, "width": 128, "height": 64,
                                          "steps": 20, "seed": 7, "guidance_scale": 3.5})

    def test_validation_refusals_are_400_and_never_generate(self):
        self.start()
        bad = [
            {"model": "basalt"},                                            # no prompt
            {"model": "basalt", "prompt": "  "},                            # blank prompt
            {"model": "basalt", "prompt": 3},                               # prompt not a string
            {"model": "basalt", "prompt": "p", "n": 0},
            {"model": "basalt", "prompt": "p", "n": 5},
            {"model": "basalt", "prompt": "p", "n": True},
            {"model": "basalt", "prompt": "p", "n": "2"},
            {"model": "basalt", "prompt": "p", "size": "1024"},             # no WxH
            {"model": "basalt", "prompt": "p", "size": "63x64"},            # below the minimum
            {"model": "basalt", "prompt": "p", "size": "2049x64"},          # past the maximum
            {"model": "basalt", "prompt": "p", "size": "100x64"},           # not a multiple of 16
            {"model": "basalt", "prompt": "p", "size": 1024},               # size not a string
            {"model": "basalt", "prompt": "p", "response_format": "url"},   # only b64_json
            {"model": "basalt", "prompt": "p", "steps": 0},
            {"model": "basalt", "prompt": "p", "steps": 101},
            {"model": "basalt", "prompt": "p", "steps": True},
            {"model": "basalt", "prompt": "p", "seed": "7"},
            {"model": "basalt", "prompt": "p", "seed": True},
            {"model": "basalt", "prompt": "p", "guidance_scale": -1},
            {"model": "basalt", "prompt": "p", "guidance_scale": "high"},
        ]
        for payload in bad:
            with self.subTest(payload=payload):
                status, raw = self.post(payload)
                self.assertEqual(status, 400, raw)
                err = json.loads(raw)["error"]
                self.assertEqual(err["type"], "invalid_request_error")
                self.assertTrue(err["message"])
        self.assertEqual(self.calls, [])

    def test_get_is_405(self):
        self.start()
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            conn.request("GET", "/v1/images/generations")
            resp = conn.getresponse()
            self.assertEqual(resp.status, 405)
            resp.read()
        finally:
            conn.close()

    def test_no_image_engine_is_a_clean_400(self):
        del self.svc.generate_image
        self.start()
        status, raw = self.post({"model": "basalt", "prompt": "p", "size": "64x64"})
        self.assertEqual(status, 400, raw)
        self.assertIn("does not support image generation", json.loads(raw)["error"]["message"])

    def test_key_set_401_and_foreign_origin_403(self):
        self.start(api_key="test-key")
        body = {"model": "basalt", "prompt": "p", "size": "64x64"}
        self.assertEqual(self.post(body)[0], 401)
        self.assertEqual(self.post(body, {"Authorization": "Bearer wrong"})[0], 401)
        self.assertEqual(self.post(body, {"Authorization": "Bearer test-key"})[0], 200)

    def test_foreign_origin_without_key_403(self):
        self.start()
        body = {"model": "basalt", "prompt": "p", "size": "64x64"}
        status, _ = self.post(body, {"Origin": "http://evil.example.com"})
        self.assertEqual(status, 403)
        self.assertEqual(self.calls, [])
        status, _ = self.post(body, {"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(status, 200)

    def test_engine_output_shapes(self):
        png = encode_png_rgb_bytes(bytes(64 * 64 * 3), 64, 64)
        self.assertTrue(png.startswith(PNG_MAGIC))
        cases = [
            ([{"b64_json": "AAAA"}], "AAAA"),
            ([png], base64.b64encode(png).decode()),
            (["BBBB"], "BBBB"),
            ([bytearray(png)], base64.b64encode(png).decode()),
        ]
        for images, want in cases:
            with self.subTest(images=type(images[0]).__name__):
                svc = type("S", (), {"generate_image": staticmethod(lambda **kw: images)})()
                out = handle_images_generation(svc, {"prompt": "p", "size": "64x64"})
                self.assertEqual(out["data"], [{"b64_json": want}])
        # raw RGB of the wrong length and an unsupported output type both fail loudly
        svc = type("S", (), {"generate_image": staticmethod(lambda **kw: [b"\x00" * 10])})()
        with self.assertRaises(ValueError):
            handle_images_generation(svc, {"prompt": "p", "size": "64x64"})
        svc = type("S", (), {"generate_image": staticmethod(lambda **kw: [object()])})()
        with self.assertRaises(TypeError):
            handle_images_generation(svc, {"prompt": "p", "size": "64x64"})
        with self.assertRaises(ValueError):
            validate_images_request(["not", "an", "object"])
        with self.assertRaises(ValueError):
            validate_images_request({"model": 3, "prompt": "p"})


if __name__ == "__main__":
    unittest.main()
