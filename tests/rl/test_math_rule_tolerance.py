"""``judge_symbolic`` with a tolerance compares answers as exact fractions.

Before, both answers were converted to ``float`` first, so an integer longer than about 309 digits raised
``OverflowError`` instead of being scored.
"""

import unittest

from xtuner.v1.rl.judger.math_rule import judge_symbolic


class TestSymbolicTolerance(unittest.TestCase):
    def test_long_integer_is_scored_as_wrong(self):
        for digits in (308, 309, 1000, 4000):
            with self.subTest(digits=digits):
                result = judge_symbolic(rf"\boxed{{{'9' * digits}}}", "2", error="1e-1")
                self.assertFalse(result.correct)
                self.assertEqual(result.detail, "tolerance")

    def test_long_integer_matches_itself(self):
        answer = "9" * 400
        self.assertTrue(judge_symbolic(rf"\boxed{{{answer}}}", answer, error="1e-1").correct)

    def test_answers_inside_and_outside_the_tolerance(self):
        for answer, correct in (("2.05", True), ("1.95", True), ("2.1", True), ("1.9", True), ("2.11", False)):
            with self.subTest(answer=answer):
                self.assertEqual(judge_symbolic(rf"\boxed{{{answer}}}", "2", error="1e-1").correct, correct)

    def test_tolerance_written_as_a_decimal_or_fraction(self):
        self.assertTrue(judge_symbolic(r"\boxed{2.05}", "2", error="0.1").correct)
        self.assertTrue(judge_symbolic(r"\boxed{\frac{41}{20}}", "2", error="1/10").correct)

    def test_unreadable_tolerance_falls_back_to_exact_comparison(self):
        self.assertTrue(judge_symbolic(r"\boxed{2}", "2", error="abc").correct)
        self.assertFalse(judge_symbolic(r"\boxed{2.05}", "2", error="abc").correct)
        self.assertFalse(judge_symbolic(r"\boxed{2.05}", "2", error="1/0").correct)


if __name__ == "__main__":
    unittest.main()
