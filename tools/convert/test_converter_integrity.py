"""Converter integrity falsifiers (FINDINGS theme 7; batch2 F-01/F-02/F-09, B-01/B-03).

A crafted checkpoint must not read or delete files outside its own
directory, execute its own code by default, or silently corrupt pack
offsets via duplicate mapped names. Legitimate fixtures still convert.

    python -m unittest discover -s tools/convert -p test_converter_integrity.py
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import path_guard  # noqa: E402

BAD_NAMES = ["../victim.safetensors", "../../victim", "/abs/path.safetensors",
             "C:\\victim.safetensors", "C:/victim.safetensors", "\\\\host\\share\\x",
             "sub/../../victim", "a\\b.safetensors", "", ".", "..", "a//b", "x\x00y", None, 7]


def write_safetensors(path, tensors):
    """tensors: {name: (dtype, shape, bytes)} -> a minimal safetensors file."""
    header, data = {}, b""
    for name, (dtype, shape, blob) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(data), len(data) + len(blob)]}
        data += blob
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + data)


class PathGuard(unittest.TestCase):
    def test_traversal_names_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "ckpt"
            base.mkdir()
            for name in BAD_NAMES:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    path_guard.contained_path(base, name)

    def test_legitimate_and_subdir_names_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "ckpt"
            (base / "tensors").mkdir(parents=True)
            self.assertEqual(path_guard.contained_path(base, "model-1.safetensors"),
                             base / "model-1.safetensors")
            self.assertEqual(path_guard.contained_path(base, "tensors/x.safetensors"),
                             base / "tensors" / "x.safetensors")

    def test_symlink_escape_rejected_and_target_not_deleted(self):
        with tempfile.TemporaryDirectory() as td:
            base, victim = pathlib.Path(td) / "ckpt", pathlib.Path(td) / "victim"
            base.mkdir()
            victim.write_text("keep me")
            (base / "shard.safetensors").symlink_to(victim)
            with self.assertRaises(ValueError):
                path_guard.contained_path(base, "shard.safetensors")
            with self.assertRaises(ValueError):
                path_guard.guarded_unlink(base, "shard.safetensors")
            self.assertTrue(victim.exists())

    def test_guarded_unlink_deletes_inside_file_only(self):
        with tempfile.TemporaryDirectory() as td:
            base = pathlib.Path(td) / "ckpt"
            base.mkdir()
            (base / "shard.safetensors").write_bytes(b"x")
            path_guard.guarded_unlink(base, "shard.safetensors")
            self.assertFalse((base / "shard.safetensors").exists())
            path_guard.guarded_unlink(base, "missing.safetensors")   # missing is fine
            with self.assertRaises(ValueError):
                path_guard.guarded_unlink(base, "../victim")


class DeepseekStreamDelete(unittest.TestCase):
    """F-01: weight_map traversal + --stream-shards release() deletion."""

    def _ckpt(self, td, shard_name):
        ck = pathlib.Path(td) / "ckpt"
        ck.mkdir()
        (ck / "config.json").write_text("{}")
        (ck / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": shard_name}}))
        return ck

    def test_traversal_rejected_and_victim_survives(self):
        import checkpoint_deepseek41 as D
        import model_sections as S
        with tempfile.TemporaryDirectory() as td:
            victim = pathlib.Path(td) / "victim.safetensors"
            write_safetensors(victim, {"w": ("BF16", [2], b"\x00\x00\x00\x00")})
            ck = self._ckpt(td, "../victim.safetensors")
            with self.assertRaises(S.ConvertError):
                D.Shards(ck, stream=True, record=lambda p: {})
            self.assertTrue(victim.exists(), "traversed file must not be deleted or read")

    def test_legitimate_shard_reads_and_releases(self):
        import checkpoint_deepseek41 as D
        with tempfile.TemporaryDirectory() as td:
            ck = self._ckpt(td, "model-1.safetensors")
            write_safetensors(ck / "model-1.safetensors", {"w": ("BF16", [2], b"\x00\x00\x00\x00")})
            shards = D.Shards(ck, stream=True, record=lambda p: {})
            path, off, dtype, shape, nbytes = shards.t("w")
            self.assertEqual((dtype, shape, nbytes), ("BF16", [2], 4))
            shards.release("model-1.safetensors")
            self.assertFalse((ck / "model-1.safetensors").exists())


class DiscoverTraversal(unittest.TestCase):
    """F-01/B-03 across the lightweight discoverers and the glm indexer."""

    def _dir_with_index(self, td, shard_name):
        d = pathlib.Path(td) / "ckpt"
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": shard_name}}))
        write_safetensors(pathlib.Path(td) / "victim.safetensors",
                          {"w": ("BF16", [1], b"\x00\x00")})
        return d

    def test_flux_kokoro_tts_reject_traversal(self):
        import flux, kokoro, qwen3_tts
        cases = [(flux.discover_safetensors_sources, flux.FluxConvertError),
                 (kokoro.discover_kokoro_sources, kokoro.KokoroConvertError),
                 (qwen3_tts.discover_qwen3_tts_sources, qwen3_tts.Qwen3TtsConvertError)]
        for discover, err in cases:
            with tempfile.TemporaryDirectory() as td:
                d = self._dir_with_index(td, "../victim.safetensors")
                with self.subTest(discover=discover.__module__), self.assertRaises(err):
                    discover(d)

    def test_flux_legitimate_index_discovers_shard(self):
        import flux
        with tempfile.TemporaryDirectory() as td:
            d = self._dir_with_index(td, "model-1.safetensors")
            write_safetensors(d / "model-1.safetensors", {"w": ("BF16", [1], b"\x00\x00")})
            shards, _ = flux.discover_safetensors_sources(d)
            self.assertEqual(shards, [d / "model-1.safetensors"])

    def test_glm_indexer_rejects_traversal(self):
        import checkpoint_glm5next as G
        import model_sections as S
        with tempfile.TemporaryDirectory() as td:
            d = self._dir_with_index(td, "../victim.safetensors")
            with self.assertRaises(S.ConvertError):
                G._index_safetensors(d, {"../victim.safetensors"})

    def test_verify_reader_rejects_traversal(self):
        import verify_museglimmer_stq as V
        with tempfile.TemporaryDirectory() as td:
            d = self._dir_with_index(td, "../victim.safetensors")
            with self.assertRaises(V.VerifyError):
                V._SafetensorsReader(d)


class MtpManifest(unittest.TestCase):
    """F-02: manifest file traversal and index-line injection."""

    def _src(self, td, entries):
        src = pathlib.Path(td) / "mtp"
        src.mkdir()
        (src / "mtp-manifest.json").write_text(json.dumps(entries))
        return src

    def test_traversal_and_newline_name_rejected(self):
        import model_sections as S
        experts = [{"name": n, "file": "tensors/x.bin", "shape": [1], "sha256": "0" * 64}
                   for n in S.MTP_EXPERTS]
        with tempfile.TemporaryDirectory() as td:
            bad = experts + [{"name": "mtp.a", "file": "../../victim", "shape": [1],
                              "sha256": "0" * 64}]
            with self.assertRaises(S.ConvertError):
                S.Mtp(self._src(td, bad))
        with tempfile.TemporaryDirectory() as td:
            bad = experts + [{"name": "mtp.a\ninjected 1 2 3", "file": "tensors/x.bin",
                              "shape": [1], "sha256": "0" * 64}]
            with self.assertRaises(S.ConvertError):
                S.Mtp(self._src(td, bad))


class TrustRemoteCode(unittest.TestCase):
    """F-09: checkpoint code is never executed unless explicitly opted in."""

    def test_default_off_opt_in_explicit(self):
        import qwen4_expert_stats as Q
        base = ["--model", "m", "--data", "d", "--out", "o"]
        self.assertFalse(Q.parse_args(base).trust_remote_code)
        self.assertTrue(Q.parse_args(base + ["--trust-remote-code"]).trust_remote_code)

    def test_no_hardcoded_true_in_converter(self):
        for py in HERE.glob("*.py"):
            if py.name.startswith("test_"):
                continue
            self.assertNotIn("trust_remote_code=True", py.read_text(),
                             f"{py.name} hardcodes trust_remote_code=True")

    def test_quality_suite_needs_explicit_opt_in(self):
        # Same mechanism in tools/quality_suite: a checkpoint whose config claims
        # qwen4 must not get its code executed without --trust-remote-code.
        qs = HERE.parent / "quality_suite"
        for name in ("gen.py", "extract.py"):
            text = (qs / name).read_text()
            self.assertIn('"--trust-remote-code"', text, f"{name} has no explicit opt-in flag")
            self.assertNotIn("trust_remote_code=True", text, f"{name} hardcodes trust_remote_code=True")
            self.assertNotIn('trust_remote_code=FAMILY == "qwen4"', text,
                             f"{name} auto-enables trust_remote_code for qwen4")
            self.assertNotIn("trust_remote_code=QWEN4", text,
                             f"{name} auto-enables trust_remote_code for qwen4")


@unittest.skipUnless(
    __import__("importlib").util.find_spec("safetensors"),
    "safetensors not installed (CI installs requirements-test.txt)")
class ZimageDuplicateAlias(unittest.TestCase):
    """B-01: both x_emb aliases in one checkpoint must refuse, not shift offsets;
    a legitimate single-alias fixture still converts."""

    def _hf(self, td, dit_tensors):
        hf = pathlib.Path(td) / "hf"
        (hf / "transformer").mkdir(parents=True)
        (hf / "vae").mkdir(parents=True)
        (hf / "model_index.json").write_text("{}")
        (hf / "transformer" / "config.json").write_text("{}")
        (hf / "vae" / "config.json").write_text("{}")
        write_safetensors(hf / "transformer" / "model.safetensors", dit_tensors)
        write_safetensors(hf / "vae" / "model.safetensors",
                          {"decoder.conv_in.weight": ("F32", [2, 2], b"\x00" * 16)})
        return hf

    def test_duplicate_alias_refused(self):
        import model_sections as S
        import zimage
        tensors = {"all_x_embedder.2-1.weight": ("F32", [2, 2], b"\x01" * 16),
                   "x_embedder.proj.weight": ("F32", [2, 2], b"\x02" * 16),
                   "cap_embedder.0.weight": ("F32", [2], b"\x03" * 8)}
        with tempfile.TemporaryDirectory() as td:
            hf = self._hf(td, tensors)
            with self.assertRaises(S.ConvertError):
                zimage.convert_zimage(hf, pathlib.Path(td) / "out.basalt", None, False, False)

    def test_legitimate_fixture_converts(self):
        import zimage
        tensors = {"all_x_embedder.2-1.weight": ("F32", [2, 2], b"\x01" * 16),
                   "cap_embedder.0.weight": ("F32", [2], b"\x03" * 8)}
        with tempfile.TemporaryDirectory() as td:
            hf = self._hf(td, tensors)
            out = pathlib.Path(td) / "out.basalt"
            zimage.convert_zimage(hf, out, None, False, False)
            self.assertTrue(out.is_file() and out.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
