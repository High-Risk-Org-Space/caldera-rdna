"""Request GBNF bounds: one request's grammar cannot force unbounded native stack or allocation.

The native parser recurses once per nested group and expands {m,n} by copying the repeated item, so the
request text is capped at 64 KiB, 256 nested groups, 4096 rules and an estimated 1,048,576 expanded rule
elements. The caps are safety caps, not measured product limits; legitimate grammars sit far below them.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.api.grammar import (MAX_GBNF_BYTES, MAX_GBNF_DEPTH, MAX_GBNF_EXPANDED, MAX_GBNF_RULES,  # noqa: E402
                               check_gbnf)
from serve.tests.test_raw_api import RawApi  # noqa: E402

LEGITIMATE = (
    'root ::= "yes" | "no"',
    # a JSON-shaped grammar with groups, classes, repetitions and comments
    'root ::= "{" ws pair ("," ws pair)* ws "}"\n'
    'pair ::= string ws ":" ws value\n'
    'value ::= string | [0-9]+ | "true" | "false" | "null"  # scalars only\n'
    'string ::= "\\"" [^"\\\\]* "\\""\n'
    'ws ::= [ \\t\\n]*',
    'root ::= ("a"{0,2000})?',          # the native parser's own large-repetition case
    'root ::= "((((not groups))))" [(] [)]',   # parens in a literal and classes are not nesting
    "root ::= # ((( comment parens are not nesting\n \"a\"",
)


class GbnfBounds(unittest.TestCase):
    def test_legitimate_grammars_pass(self):
        for grammar in LEGITIMATE:
            with self.subTest(grammar=grammar[:40]):
                check_gbnf(grammar)

    def test_deeply_nested_groups_rejected(self):
        with self.assertRaisesRegex(ValueError, "nest deeper"):
            check_gbnf('root ::= ' + '(' * 1000 + '"a"' + ')' * 1000)
        with self.assertRaises(ValueError):   # 100k nesting is refused too (byte cap first)
            check_gbnf('root ::= ' + '(' * 100000 + '"a"' + ')' * 100000)

    def test_depth_boundary(self):
        check_gbnf('root ::= ' + '(' * MAX_GBNF_DEPTH + '"a"' + ')' * MAX_GBNF_DEPTH)
        with self.assertRaisesRegex(ValueError, "nest deeper"):
            check_gbnf('root ::= ' + '(' * (MAX_GBNF_DEPTH + 1) + '"a"' + ')' * (MAX_GBNF_DEPTH + 1))

    def test_long_literal_repetition_expansion_rejected(self):
        # 100k characters x {2000} is ~200M rule elements in the native parser
        with self.assertRaisesRegex(ValueError, "larger than|expands past"):
            check_gbnf('root ::= "' + 'a' * 100000 + '"{2000}')

    def test_expansion_estimate_rejects_under_the_byte_cap(self):
        # 600 characters x {2000} = 1.2M estimated elements, in a grammar well under the byte cap
        grammar = 'root ::= "' + 'a' * 600 + '"{2000}'
        self.assertLess(len(grammar), MAX_GBNF_BYTES)
        with self.assertRaisesRegex(ValueError, "expands past"):
            check_gbnf(grammar)

    def test_group_and_class_expansion_counted(self):
        with self.assertRaisesRegex(ValueError, "expands past"):
            check_gbnf('root ::= ("' + 'a' * 600 + '" [0-9a-z]){2000}')

    def test_expansion_boundary_accepted(self):
        check_gbnf('root ::= "' + 'a' * (MAX_GBNF_EXPANDED // 2000) + '"{2000}')

    def test_oversized_text_rejected(self):
        with self.assertRaisesRegex(ValueError, "larger than"):
            check_gbnf('root ::= "' + 'a' * MAX_GBNF_BYTES + '"')

    def test_too_many_rules_rejected(self):
        grammar = 'root ::= r0\n' + ''.join(f'r{i} ::= "a"\n' for i in range(MAX_GBNF_RULES))
        with self.assertRaisesRegex(ValueError, "more than .* rules"):
            check_gbnf(grammar)

    def test_malformed_under_the_caps_passes_to_the_engine_error(self):
        check_gbnf('root ::= "unterminated')
        check_gbnf('not a grammar at all')


class GbnfBoundsEndpoint(RawApi):
    def test_a_deep_grammar_is_a_400_and_a_legitimate_one_is_served(self):
        deep = 'root ::= ' + '(' * 1000 + '"a"' + ')' * 1000
        status, text = self.post("/v1/completions", {"prompt": "Hi", "max_tokens": 8, "grammar": deep})
        self.assertEqual(status, 400, text)
        self.assertIn("nest deeper", text)
        status, text = self.post("/v1/completions",
                                 {"prompt": "Hi", "max_tokens": 8, "grammar": 'root ::= "yes" | "no"'})
        self.assertEqual(status, 200, text)

    def test_an_expanding_grammar_is_a_400(self):
        grammar = 'root ::= "' + 'a' * 600 + '"{2000}'
        status, text = self.post("/v1/completions", {"prompt": "Hi", "max_tokens": 8, "grammar": grammar})
        self.assertEqual(status, 400, text)
        self.assertIn("expands past", text)


if __name__ == "__main__":
    unittest.main()
