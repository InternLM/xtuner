"""数学规则判分器的公开行为测试。

- TestSignedFraction: 带前导符号的 LaTeX 分数
    - test_latex_negative_fraction_matches_equivalent_forms
    - test_symbolic_tolerance_with_negative_fraction
    - test_integer_negative_fraction
    - test_sign_mismatch_stays_incorrect
"""

import unittest

from xtuner.v1.rl.judger.math_rule import judge_integer, judge_latex, judge_symbolic


class TestSignedFraction(unittest.TestCase):
    """``-\\frac{a}{b}`` 与其等价写法按数值比较。"""

    def test_latex_negative_fraction_matches_equivalent_forms(self):
        # 负分数参考答案与 -1/2、-0.5、\frac{-1}{2} 等价写法均判为正确
        for answer in ("-1/2", "-0.5", r"\frac{-1}{2}", r"-\dfrac{1}{2}", r"-\frac12"):
            with self.subTest(answer=answer):
                result = judge_latex(rf"\boxed{{{answer}}}", r"-\frac{1}{2}")
                self.assertTrue(result.correct, result)
                self.assertEqual(result.status, "ok")

    def test_symbolic_tolerance_with_negative_fraction(self):
        # 带容差的符号判分也能解析负分数参考答案
        result = judge_symbolic(r"\boxed{-0.33}", r"-\frac{1}{3}", error="1e-2")
        self.assertTrue(result.correct, result)
        self.assertEqual(result.detail, "tolerance")

    def test_integer_negative_fraction(self):
        # 整数判分接受可整除的负分数写法
        result = judge_integer(r"\boxed{-\frac{10}{2}}", "-5")
        self.assertTrue(result.correct, result)

    def test_sign_mismatch_stays_incorrect(self):
        # 符号相反的答案仍判为错误
        self.assertFalse(judge_latex(r"\boxed{\frac{1}{2}}", r"-\frac{1}{2}").correct)
        self.assertFalse(judge_latex(r"\boxed{-\frac{1}{2}}", "0.5").correct)
        self.assertFalse(judge_integer(r"\boxed{-\frac{10}{2}}", "5").correct)


if __name__ == "__main__":
    unittest.main()
