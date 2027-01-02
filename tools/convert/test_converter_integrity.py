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
                          {"decoder.conv_in.weight": ("F32", [2, 2], b"\x00" * 16),
                           "decoder.conv_out.weight": ("F32", [2, 2], b"\x00" * 16),
                           "encoder.conv_in.weight": ("F32", [2, 2], b"\x00" * 16)})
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

    def test_unmapped_dit_tensor_refused(self):
        import model_sections as S
        import zimage
        tensors = {"all_x_embedder.2-1.weight": ("F32", [2, 2], b"\x01" * 16),
                   "mystery.weight": ("F32", [2], b"\x03" * 8)}
        with tempfile.TemporaryDirectory() as td:
            hf = self._hf(td, tensors)
            with self.assertRaises(S.ConvertError):
                zimage.convert_zimage(hf, pathlib.Path(td) / "out.basalt", None, False, False)

    def test_legitimate_fixture_converts(self):
        import zimage
        tensors = {"all_x_embedder.2-1.weight": ("F32", [2, 2], b"\x01" * 16),
                   "all_final_layer.2-1.linear.weight": ("F32", [2, 2], b"\x04" * 16),
                   "cap_embedder.0.weight": ("F32", [2], b"\x03" * 8)}
        with tempfile.TemporaryDirectory() as td:
            hf = self._hf(td, tensors)
            out = pathlib.Path(td) / "out.basalt"
            zimage.convert_zimage(hf, out, None, False, False)
            self.assertTrue(out.is_file() and out.stat().st_size > 0)


class SafetensorsExtents(unittest.TestCase):
    """F-03: shape/dtype tied to byte extent in the central reader and the flux-family readers."""

    def _file(self, td, header, data=b"\x00" * 64):
        p = pathlib.Path(td) / "m.safetensors"
        h = json.dumps(header).encode()
        p.write_bytes(struct.pack("<Q", len(h)) + h + data)
        return p

    def test_good_header_passes_bad_extents_refused(self):
        import model_sections as S
        good = {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]},
                "s": {"dtype": "F32", "shape": [], "data_offsets": [8, 12]}}
        with tempfile.TemporaryDirectory() as td:
            head, base = S.read_safetensors_header(self._file(td, good))
            self.assertEqual(set(head), {"w", "s"})
            bads = [
                {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 6]}},      # short extent
                {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [-8, 0]}},     # negative
                {"w": {"dtype": "BF16", "shape": [-1], "data_offsets": [0, 0]}},        # bad shape
                {"w": {"dtype": "BF16", "shape": [True], "data_offsets": [0, 2]}},      # bool shape
                {"w": {"dtype": "ZZZ", "shape": [1], "data_offsets": [0, 2]}},          # unknown dtype
                {"w": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]},
                 "v": {"dtype": "BF16", "shape": [2], "data_offsets": [2, 6]}},         # overlap
                {"w": {"dtype": "BF16", "shape": [100], "data_offsets": [0, 200]}},     # past EOF
            ]
            for bad in bads:
                with self.subTest(bad=bad), self.assertRaises(S.ConvertError):
                    S.read_safetensors_header(self._file(td, bad))

    def test_flux_family_readers_validate(self):
        import flux, kokoro, qwen3_tts
        bad = {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 6]}}
        good = {"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}
        for mod, err in ((flux, flux.FluxConvertError), (kokoro, kokoro.KokoroConvertError),
                         (qwen3_tts, qwen3_tts.Qwen3TtsConvertError)):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(err):
                    mod.read_safetensors_header(self._file(td, bad))
                hdr, _ = mod.read_safetensors_header(self._file(td, good))
                self.assertIn("w", hdr)


class Fp4qValidation(unittest.TestCase):
    """F-08: dimensions/scale validated before ctypes (no GPU needed to refuse)."""

    def test_bad_dimensions_refused_good_shape_reaches_loader(self):
        import numpy as np
        import fp4q_cuda
        u = np.zeros(32, dtype=np.uint16)
        for rows, cols, gs in ((2, 15, 1.0), (0, 16, 1.0), (2, 32, 0.0), (2, 16, float("nan")),
                               (3, 16, 1.0), (2, 16, -1.0)):
            with self.subTest(rows=rows, cols=cols, gs=gs), self.assertRaises(ValueError):
                fp4q_cuda.rows_bf16(u, rows, cols, gs)
        # valid shape: no library/GPU here -> None (CPU fallback), never a crash
        self.assertIsNone(fp4q_cuda.rows_bf16(u, 2, 16, 1.0))


class UnmappedRefusal(unittest.TestCase):
    """F-13/B-02: unmapped tensors refuse; explicit drops pass."""

    def test_refuse_unmapped(self):
        import model_sections as S
        S.refuse_unmapped([], what="x")
        S.refuse_unmapped(["encoder.conv.weight"], allowed=("encoder.",), what="x")
        with self.assertRaises(S.ConvertError):
            S.refuse_unmapped(["mystery.weight"], what="x")
        with self.assertRaises(S.ConvertError):
            S.refuse_unmapped(["encoder2.weight"], allowed=("encoder.",), what="x")

    def test_nemotron_duplicate_shard_tensor_refused(self):
        import model_sections as S
        import nemotron_h
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            write_safetensors(d / "a.safetensors", {"w": ("BF16", [1], b"\x00\x00")})
            write_safetensors(d / "b.safetensors", {"w": ("BF16", [1], b"\x00\x00")})
            with self.assertRaises(S.ConvertError):
                nemotron_h._load_hf_tensors(d)


class StqRates(unittest.TestCase):
    """B-09: rate/window checked, no wrap to a wrong codebook row."""

    def test_pair_and_spec1_bounds(self):
        import numpy as np
        import stq
        cw = np.zeros(4, dtype=np.uint32)
        self.assertEqual(stq.pair_decode(cw, 24).shape, (4, 2))
        for n in (22, 23, 66, 0, -24):
            with self.assertRaises(stq.StqError, msg=str(n)):
                stq.pair_decode(cw, n)
        self.assertEqual(stq.spec1_decode(cw, 16, 15).shape, (4,))
        for n, w in ((14, 15), (16, 14), (16, 17), (15, 16)):
            with self.assertRaises(stq.StqError, msg=f"{n}/{w}"):
                stq.spec1_decode(cw, n, w)


class Qwen4SpecValidation(unittest.TestCase):
    """B-08: positivity/finiteness/type checks before any division."""

    def _cfg(self, **kw):
        cfg = {"model_type": "qwen4_moe", "rope_theta": 10000.0}
        cfg.update(kw)
        return cfg

    def test_good_config_and_bad_configs(self):
        import qwen4moe_spec as Q
        spec = Q.Spec.from_text_config(self._cfg())
        self.assertEqual(spec.layers, 40)
        bads = [
            {"hidden_size": 0}, {"hidden_size": True}, {"num_hidden_layers": -1},
            {"num_attention_heads": 0}, {"indexer_compress_ratio": 0},
            {"rms_norm_eps": float("nan")}, {"rope_theta": float("inf")},
            {"layer_types": "linear_attention"}, {"ple_layer_ids": [1, 1]},
            {"ple_layer_ids": "1"}, {"split_ngram_parts": 0},
            {"partial_rotary_factor": 0.3}, {"vocab_size": 0},
            {"num_experts": 0}, {"ngram_size": 1},
        ]
        for bad in bads:
            with self.subTest(bad=bad), self.assertRaises(Q.SpecError):
                Q.Spec.from_text_config(self._cfg(**bad))
        with self.assertRaises(Q.SpecError):
            spec.is_qsa(-1)
        with self.assertRaises(Q.SpecError):
            spec.mixer_tensors("attention")


class VerifyPackParsers(unittest.TestCase):
    """B-06/B-07: malformed layout/index are problems, not crashes or overwrites."""

    def test_layout(self):
        import verify_pack as V
        layers, n, total, per = V.parse_layout(
            b"# experts (n_expert 2, total 100)\n0 1 2 0 50 1\n1 1 2 50 50 1\n")
        self.assertEqual((len(layers), n, total, per), (2, 2, 100, {}))
        layers, n, total, per = V.parse_layout(
            b"# experts v8 (n_expert 2, total 100)\n0 10 11 0 50 10\ne 0 0 10 11 10 25\ne 0 1 10 11 10 25\n")
        self.assertEqual(len(per), 2)
        for bad in (b"", b"no header\n", b"# (n_expert 2, total 100)\n0 1 2\n",
                    b"# (n_expert 2, total 100)\n0 1 2 0 50\n0 1 2 50 50\n",
                    b"# (n_expert 2, total 100)\n0 1 2 -5 50\n",
                    b"# (n_expert 2, total 100)\ne 0 0 1 2\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                V.parse_layout(bad)

    def test_index(self):
        import verify_pack as V
        idx = V.parse_index(b"# dense index\nw 0 2 0 16\n")
        self.assertIn("w", idx)
        for bad in (b"w 0 2\n", b"w 0 2 0 16\nw 0 2 16 16\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                V.parse_index(bad)


class StqPackGuards(unittest.TestCase):
    """B-10/B-11: router margin, bias presence, slice bounds/overlap, geometry."""

    def test_router_margin_and_bias_vl(self):
        import numpy as np
        import stq_pack
        with tempfile.TemporaryDirectory() as td:
            trunk = pathlib.Path(td) / "trunk.safetensors"
            w = np.eye(2, dtype=np.float32)
            write_safetensors(trunk, {
                "layers.0.ffn.gate.weight": ("F32", [2, 2], w.tobytes()),
                "layers.0.ffn.gate.bias": ("F32", [2], np.zeros(2, np.float32).tobytes())})
            perm, cos, _ = stq_pack.match_router(w, np.zeros(2, np.float32), None, trunk, 0)
            self.assertEqual(perm.tolist(), [0, 1])
            # base bias_vl present, trunk has none: refuse instead of skipping
            with self.assertRaises(ValueError):
                stq_pack.match_router(w, np.zeros(2, np.float32), np.zeros(2, np.float32), trunk, 0)
            # identical router rows: ambiguous
            same = np.ones((2, 2), dtype=np.float32)
            write_safetensors(trunk, {
                "layers.0.ffn.gate.weight": ("F32", [2, 2], same.tobytes()),
                "layers.0.ffn.gate.bias": ("F32", [2], np.zeros(2, np.float32).tobytes())})
            with self.assertRaises(ValueError):
                stq_pack.match_router(same, np.zeros(2, np.float32), None, trunk, 0)

    def test_parse_layer_geometry_and_missing(self):
        import stq_pack
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "layer.safetensors"
            write_safetensors(p, {"w": ("F32", [1], b"\x00" * 4)})
            with self.assertRaises(ValueError):
                stq_pack.parse_stq_layer(p, 0, 0, 128, 128)
            with self.assertRaises(ValueError):
                stq_pack.parse_stq_layer(p, 0, 1, 128, 128)


if __name__ == "__main__":
    unittest.main()
