"""Tests for mtp_fetch.py against a fake checkpoint behind a mocked urlopen: range checks, sha256 verification and refetch,
inventory revisions.

    python -m unittest discover -s tools/convert -p test_mtp_fetch.py"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "convert"))
import mtp_fetch as M  # noqa: E402


def shard(tensors):
    """A safetensors file: [u64 header length][JSON header][data]."""
    header, data = {}, b""
    for name, blob in tensors:
        header[name] = {"dtype": "BF16", "shape": [len(blob) // 2], "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    return struct.pack("<Q", len(h)) + h + data


A, B, X = bytes(range(64)), bytes(range(100, 164)) * 2, b"\x07" * 48
FILES = {"model-1.safetensors": shard([("model.x", X), ("mtp.a", A)]), "model-2.safetensors": shard([("mtp.b", B)])}
INDEX = json.dumps({"weight_map": {"model.x": "model-1.safetensors", "mtp.a": "model-1.safetensors",
                                   "mtp.b": "model-2.safetensors"}}).encode()
HASHES = {"mtp.a": hashlib.sha256(A).hexdigest(), "mtp.b": hashlib.sha256(B).hexdigest()}


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Mirror:
    """urlopen for the fake checkpoint. `ignore_range`: answer 200 with the whole file (`cut`: cut to length);
    `wrong`: flip these tensors' bytes."""

    def __init__(self, ignore_range=False, cut=False, wrong=()):
        self.ignore_range, self.cut, self.wrong, self.ranges = ignore_range, cut, set(wrong), []

    def __call__(self, req, timeout=None):
        name = req.full_url.rsplit("/", 1)[1]
        body = INDEX if name == "model.safetensors.index.json" else FILES[name]
        rng = req.get_header("Range")
        if rng is None:
            return Response(body, 200, {"Content-Length": str(len(body))})
        a, b = map(int, rng.split("=")[1].split("-"))
        self.ranges.append((name, a, b))
        if self.ignore_range:
            return Response(body[:b - a + 1] if self.cut else body, 200, {})
        part = body[a:b + 1]
        if any(t in self.wrong and self.span(name, t) == (a, b) for t in ("mtp.a", "mtp.b")):
            part = bytes(x ^ 0xFF for x in part)
        return Response(part, 206, {"Content-Range": "bytes %d-%d/%d" % (a, b, len(body))})

    @staticmethod
    def span(name, tensor):
        raw = FILES[name]
        n = struct.unpack("<Q", raw[:8])[0]
        meta = json.loads(raw[8:8 + n]).get(tensor)
        return (8 + n + meta["data_offsets"][0], 8 + n + meta["data_offsets"][1] - 1) if meta else None


class FetchCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.patches = [mock.patch.object(M, "SHA256", HASHES), mock.patch.object(M.time, "sleep", lambda s: None),
                        mock.patch.object(M, "REPO", M.PINNED)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fetch(self, mirror):
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            M.fetch(str(self.out), None)
        return err.getvalue()

    def tensor(self, name):
        return (self.out / "tensors" / (name + ".bin")).read_bytes()


class Ranges(FetchCase):
    def test_check_range(self):
        M.check_range(206, "bytes 10-19/100", 10, 19)
        for status, cr in ((200, None), (200, "bytes 10-19/100"), (206, "bytes 0-9/100"), (206, None)):
            with self.subTest(status=status, cr=cr), self.assertRaises(IOError):
                M.check_range(status, cr, 10, 19)

    def test_a_mirror_that_ignores_range_is_refused(self):
        for cut in (False, True):                 # the whole file, or cut to the asked length (such a proxy)
            with self.subTest(cut=cut), mock.patch.object(M.urllib.request, "urlopen", Mirror(True, cut)), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(IOError, "not honoured"):
                M.get(M.REPO + "model-1.safetensors", 8, 15)

    def test_fetch_from_an_honest_mirror(self):
        self.fetch(Mirror())
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)
        self.assertEqual(M.verify(str(self.out)), [])

    def test_wrong_bytes_are_fetched_again_once_then_refused(self):
        self.fetch(Mirror())
        bad = bytes(len(A))                       # an install a bad mirror corrupted: right size, wrong bytes
        (self.out / "tensors" / "mtp.a.bin").write_bytes(bad)
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        err = self.fetch(Mirror())                # fetch runs again: the bad one is fetched again
        self.assertIn("mtp.a: wrong bytes", err)
        self.assertEqual(self.tensor("mtp.a"), A)
        self.assertEqual(M.verify(str(self.out)), [])
        os.remove(self.out / "tensors" / "mtp.b.bin")
        with self.assertRaises(SystemExit) as cm:
            self.fetch(Mirror(wrong={"mtp.b"}))     # a source that keeps sending wrong data
        self.assertIn("is not the checkpoint's", str(cm.exception))
        self.assertFalse((self.out / "tensors" / "mtp.b.bin").exists())

    def test_an_inventory_from_another_revision_is_read_again(self):
        self.fetch(Mirror())
        inv = json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))
        inv["repo"] = "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"
        for r in inv["tensors"]:
            r["start"] += 1                        # that revision's ranges: not this one's
            r["end"] += 1
        (self.out / "mtp-inventory.json").write_text(json.dumps(inv), encoding="utf-8")
        (self.out / "tensors" / "mtp.b.bin").write_bytes(B[:10])     # half a tensor from that revision
        mirror = Mirror()
        self.fetch(mirror)
        self.assertEqual(json.loads((self.out / "mtp-inventory.json").read_text(encoding="utf-8"))["repo"], M.REPO)
        self.assertEqual((self.tensor("mtp.a"), self.tensor("mtp.b")), (A, B))
        fetched = [r for r in mirror.ranges if r[2] - r[1] + 1 in (len(A), len(B))]
        self.assertEqual(fetched, [("model-2.safetensors",) + Mirror.span("model-2.safetensors", "mtp.b")],
                         "mtp.a was right and is kept; mtp.b is fetched whole")

    def test_verify_hashes_every_time_and_nothing_checked_is_distinct(self):
        # F-07: a size/mtime stamp must not stand in for hashing, and
        # "nothing checked" must not read as verified.
        self.fetch(Mirror())
        self.assertEqual(M.verify_status(str(self.out)), ("ok", []))
        victim = self.out / "tensors" / "mtp.a.bin"
        st = victim.stat()
        corrupted = bytearray(victim.read_bytes()); corrupted[0] ^= 0xFF
        victim.write_bytes(bytes(corrupted))                       # same size...
        os.utime(victim, ns=(st.st_atime_ns, st.st_mtime_ns))      # ...and same mtime
        self.assertEqual(M.verify(str(self.out)), ["mtp.a"])
        with mock.patch.object(M, "REPO", "https://huggingface.co/Qwen/Qwen3.8-Flash-Next/resolve/main/"):
            self.assertEqual(M.verify_status(str(self.out)), ("nothing-checked", []))
        self.assertEqual(M.verify_status(str(self.out / "nothing")), ("nothing-checked", []))

    def test_pinned_404_fails_closed_without_allow_unpinned(self):
        # F-05: falling back to main drops every hash check.
        import urllib.error
        def gone(req, timeout=None):
            raise urllib.error.HTTPError(req.full_url, 404, "gone", {}, None)
        with mock.patch.object(M.urllib.request, "urlopen", gone):
            with self.assertRaises(SystemExit):
                M.resolve_repo()
            self.assertEqual(M.REPO, M.PINNED)
            with mock.patch.object(M, "ALLOW_UNPINNED", True), \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                M.resolve_repo()
            self.assertIn("/resolve/main/", M.REPO)
            self.assertIn("NO hash verification", err.getvalue())

    def test_remote_names_and_shards_cannot_escape(self):
        # F-04: tensor names become local filenames, shard names become URLs.
        for name in ("mtp/../escape", "mtp/../../x", "mtp/a b", "mtp/a\nb"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                M.path_guard.safe_tensor_name(name)
        for shard in ("../../etc/passwd", "/abs.safetensors", "C:\\x", "a/../../b", "x?y=1"):
            with self.subTest(shard=shard), self.assertRaises(ValueError):
                M.path_guard.safe_url_relative(shard)
        with self.assertRaises(IOError):       # bytes != shape x dtype size
            M.check_row(dict(name="mtp.a", shard="m.safetensors", dtype="BF16",
                             shape=[10], start=0, end=3, bytes=4))

    def test_only_preserves_existing_manifest_entries(self):
        mirror = Mirror()
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            M.fetch(str(self.out), "mtp.a")
            M.fetch(str(self.out), "mtp.b")
        manifest = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest}, HASHES)
        with mock.patch.object(M.urllib.request, "urlopen", mirror), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            M.fetch(str(self.out), "mtp.a")
        manifest2 = json.loads((self.out / "mtp-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual({r["name"]: r["sha256"] for r in manifest2}, HASHES)


class Pinned(unittest.TestCase):
    def test_every_tensor_has_a_hash(self):
        self.assertEqual(len(M.SHA256), 31)
        for name, h in M.SHA256.items():
            self.assertTrue(name.startswith("mtp."))
            self.assertRegex(h, "^[0-9a-f]{64}$")
        self.assertIn(M.PINNED_REVISION, M.PINNED)


if __name__ == "__main__":
    unittest.main()
