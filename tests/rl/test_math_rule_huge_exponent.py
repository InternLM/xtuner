"""MathRuleJudger must answer quickly when an answer has a huge exponent.

Before the guard in ``_to_fraction`` and ``_sympy_equal``, these inputs built the whole number and did not return.
"""

import time
import unittest

from xtuner.v1.rl.judger.math_rule import judge_latex, judge_symbolic


def _has_latex_parser() -> bool:
    try:
        from sympy.parsing.latex import parse_latex

        parse_latex("1")
    except Exception:
        return False
    return True


class TestHugeExponent(unittest.TestCase):
    def assert_quick_wrong(self, judge, response, ground_truth, **kwargs):
        start = time.monotonic()
        result = judge(response, ground_truth, **kwargs)
        self.assertLess(time.monotonic() - start, 10)
        self.assertFalse(result.correct)

    def test_latex_huge_power_of_ten_is_wrong(self):
        self.assert_quick_wrong(judge_latex, r"\boxed{10^{9999999999}}", "2")

    def test_latex_huge_negative_power_of_ten_is_wrong(self):
        self.assert_quick_wrong(judge_latex, r"\boxed{10^{-9999999999}}", "0")

    def test_latex_scientific_notation_with_huge_exponent_is_wrong(self):
        self.assert_quick_wrong(judge_latex, r"\boxed{3\times10^{9999999999}}", "3")

    def test_latex_power_tower_is_wrong(self):
        self.assert_quick_wrong(judge_latex, r"\boxed{9^{9^{9^9}}}", "2")

    def test_symbolic_huge_power_is_wrong(self):
        self.assert_quick_wrong(judge_symbolic, r"\boxed{10^{9999999999}}", "2")
        self.assert_quick_wrong(judge_symbolic, r"\boxed{10^{9999999999}}", "2", error="1e-1")

    def test_ordinary_powers_still_match(self):
        self.assertTrue(judge_latex(r"\boxed{10^{3}}", "1000").correct)
        self.assertTrue(judge_latex(r"\boxed{3\times10^4}", "30000").correct)
        self.assertTrue(judge_latex(r"\boxed{1e9999}", "1e9999").correct)

    @unittest.skipUnless(_has_latex_parser(), "sympy LaTeX parsing needs antlr4-python3-runtime")
    def test_ordinary_power_still_matches_through_sympy(self):
        self.assertTrue(judge_symbolic(r"\boxed{2^{10}}", "1024").correct)


if __name__ == "__main__":
    unittest.main()
