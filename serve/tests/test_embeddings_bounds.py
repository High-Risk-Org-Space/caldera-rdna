"""Embeddings request bounds: one request cannot force an attacker-sized allocation.

dimensions is capped at 8192, inputs at 1024, and inputs x dimensions at
1,048,576 values; engine-hook output is checked for vector count and size.
The caps are safety caps, not measured product limits.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.embeddings import compute_embeddings, parse_embeddings_request  # noqa: E402


class _Tok:
    def encode(self, text, parse_special=True):
        return [1, 2]


class _WrongCountService:
    tok = _Tok()
    model = "m"

    def embed(self, tokenized, dimensions=None):
        return [[0.1] * 4]  # one vector however many inputs


class _OversizedVectorService(_WrongCountService):
    def embed(self, tokenized, dimensions=None):
        return [[0.1] * 8193]


class EmbeddingsBounds(unittest.TestCase):
    def test_huge_dimensions_rejected_before_allocation(self):
        with self.assertRaises(ValueError):
            parse_embeddings_request({"input": "x", "dimensions": 1_000_000_000})

    def test_dimensions_above_cap_rejected(self):
        with self.assertRaises(ValueError):
            parse_embeddings_request({"input": "x", "dimensions": 8193})

    def test_too_many_inputs_rejected(self):
        with self.assertRaises(ValueError):
            parse_embeddings_request({"input": ["x"] * 1025})

    def test_total_values_bound_rejected(self):
        with self.assertRaises(ValueError):
            parse_embeddings_request({"input": ["x"] * 129, "dimensions": 8192})

    def test_boundary_dimensions_accepted(self):
        parsed = parse_embeddings_request({"input": "x", "dimensions": 8192})
        self.assertEqual(parsed["dimensions"], 8192)

    def test_boundary_total_values_accepted(self):
        parsed = parse_embeddings_request({"input": ["x"] * 128, "dimensions": 8192})
        self.assertEqual(len(parsed["inputs"]), 128)

    def test_hook_wrong_vector_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "1 vectors for 2 inputs"):
            compute_embeddings(
                _WrongCountService(), parse_embeddings_request({"input": ["a", "b"]})
            )

    def test_hook_oversized_vector_rejected(self):
        with self.assertRaises(ValueError):
            compute_embeddings(
                _OversizedVectorService(), parse_embeddings_request({"input": "a"})
            )


if __name__ == "__main__":
    unittest.main()
