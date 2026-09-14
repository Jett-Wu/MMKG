"""问答评测器自身的单元测试（T-098）。

评测器要跑真实 LLM，不能进 CI；但**断言逻辑**必须被测——否则"评测通过"可能只是
断言写错了（本轮就踩过：把多个备选写成了多个必须满足的组，导致明明答对却判失败）。
这里用构造好的回答文本验证 check() 的判定。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qa_eval  # noqa: E402


def result(text: str, error: str | None = None) -> dict:
    return {"text": text, "meta": {}, "error": error, "stages": []}


class QaEvalCheckTests(unittest.TestCase):
    def test_all_must_present_passes(self) -> None:
        case = {"must": ["ZPT-98"], "must_not": ["未收录"]}
        self.assertEqual(qa_eval.check(case, result("主要武器是ZPT-98型滑膛炮。")), [])

    def test_missing_must_reported(self) -> None:
        case = {"must": ["ZPT-98"]}
        reasons = qa_eval.check(case, result("主要武器是滑膛炮。"))
        self.assertTrue(any("ZPT-98" in reason for reason in reasons))

    def test_any_group_is_one_of_many(self) -> None:
        """any 的每个内层列表是"至少命中一个"，多个备选写在同一组里。"""
        case = {"any": [["154", "187", "百余"]]}
        self.assertEqual(qa_eval.check(case, result("共187个候选。")), [])
        self.assertEqual(qa_eval.check(case, result("共百余个。")), [])
        self.assertTrue(qa_eval.check(case, result("共14个。")))

    def test_multiple_any_groups_all_required(self) -> None:
        case = {"any": [["甲"], ["乙"]]}
        self.assertEqual(qa_eval.check(case, result("甲和乙")), [])
        self.assertTrue(qa_eval.check(case, result("只有甲")))

    def test_must_not_and_citation_and_length(self) -> None:
        case = {"must_not": ["未收录"], "cite": True, "max_chars": 10}
        reasons = qa_eval.check(case, result("图谱未收录该内容，且这句话很长超过十个字。"))
        joined = " ".join(reasons)
        self.assertIn("禁止内容", joined)
        self.assertIn("引用", joined)
        self.assertIn("超长", joined)
        # 引用了就不该因引用失败
        ok = qa_eval.check({"cite": True}, result("结论如下。\n\n主要来源：[2]"))
        self.assertEqual(ok, [])

    def test_empty_answer_and_link_error(self) -> None:
        self.assertIn("空回答", " ".join(qa_eval.check({}, result(""))))
        self.assertIn("链路错误", " ".join(
            qa_eval.check({}, result("答案", error="LLM请求失败"))))

    def test_case_set_is_wellformed(self) -> None:
        """用例集自身要合法：有题目、有考点、断言非空。"""
        self.assertGreaterEqual(len(qa_eval.CASES), 10)
        for case in qa_eval.CASES:
            self.assertTrue(case.get("q"), case)
            self.assertTrue(case.get("why"), case)
            self.assertTrue(case.get("must") or case.get("any")
                            or case.get("must_not"), case)


if __name__ == "__main__":
    unittest.main()
