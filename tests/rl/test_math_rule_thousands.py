"""数学规则判分器的数字分组测试。

- TestThousandsSeparators
    - test_separate_answers_are_not_one_integer
    - test_grouped_numbers_keep_their_value
    - test_scalar_comparison_rejects_partial_answers
    - test_multiple_answers_can_still_be_reordered
"""

from xtuner.v1.rl.judger.math_rule import judge_integer, judge_latex, judge_symbolic


class TestThousandsSeparators:
    """单个数字只接受合法的千分位逗号。"""

    def test_separate_answers_are_not_one_integer(self):
        # 多个答案或错误分组不能拼成一个正确答案。
        for answer, label in [("1, 2", "12"), ("1,2,3", "123"), ("12,34", "1234")]:
            result = judge_integer(rf"\boxed{{{answer}}}", label)
            assert not result.correct, result
            assert result.status == "parse_error"

    def test_grouped_numbers_keep_their_value(self):
        # 保留负数、小数和分数中合法的千分位分组。
        assert judge_integer(r"\boxed{-1,234,567.0}", "-1234567").correct
        assert judge_integer(r"\boxed{\frac{1,200}{3}}", "400").correct

    def test_scalar_comparison_rejects_partial_answers(self):
        # 不能拼接多个答案，也不能退回符号解析后只比较第一个答案。
        for judge in (judge_latex, judge_symbolic):
            assert not judge(r"\boxed{1, 2}", "12").correct
            assert not judge(r"\boxed{1, 2}", "1").correct
            assert judge(r"\boxed{1,234.5}", "1234.5").correct

    def test_multiple_answers_can_still_be_reordered(self):
        # 多答案模式仍然逐个比较，不要求顺序一致。
        assert judge_symbolic(r"\boxed{2, 1}", "1,2", is_multiple_answer=True).correct
