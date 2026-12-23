"""数学规则判分器的公开行为测试。

- TestMultiAnswer: 多答案集合的拆分与匹配
    - test_tuple_answers_compare_whole_tuples
    - test_tuple_answers_accept_any_order
    - test_plain_multi_answer_still_splits
"""

import unittest

from xtuner.v1.rl.judger.math_rule import judge_symbolic


class TestMultiAnswer(unittest.TestCase):
    """``is_multiple_answer`` 只在顶层分隔符处拆分答案。"""

    def test_tuple_answers_compare_whole_tuples(self):
        # 坐标分量被打乱的错误元组集合不能判为正确
        for answer in ("(1,4), (3,2)", "(1,1), (2,2)"):
            with self.subTest(answer=answer):
                result = judge_symbolic(rf"\boxed{{{answer}}}", "(1,2), (3,4)", is_multiple_answer=True)
                self.assertFalse(result.correct, result)
        result = judge_symbolic(r"\boxed{(1,1), (2,2)}", "(1,2), (2,1)", is_multiple_answer=True)
        self.assertFalse(result.correct, result)
        result = judge_symbolic(r"\boxed{[1,4], [3,2]}", "[1,2], [3,4]", is_multiple_answer=True)
        self.assertFalse(result.correct, result)

    def test_tuple_answers_accept_any_order(self):
        # 元组集合整体顺序不同仍判为正确
        result = judge_symbolic(r"\boxed{(3, 4), (1, 2)}", "(1,2), (3,4)", is_multiple_answer=True)
        self.assertTrue(result.correct, result)
        self.assertEqual(result.detail, "multi-answer")

    def test_plain_multi_answer_still_splits(self):
        # 普通逗号分隔的多答案保持无序匹配
        result = judge_symbolic(r"\boxed{3, \frac{1}{2}, -2}", r"-2, \frac12, 3", is_multiple_answer=True)
        self.assertTrue(result.correct, result)


if __name__ == "__main__":
    unittest.main()
