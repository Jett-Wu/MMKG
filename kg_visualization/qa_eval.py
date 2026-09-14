"""图谱问答评测（T-098）：对固定问题集跑真实链路并按断言打分。

为什么需要：问答质量过去只能靠人读回答判断好坏，改检索/提示词后无法证明
"变好了"。这里把每题的可验证事实写成断言（必须出现/必须不出现/任意命中/
引用要求/篇幅上限），跑完给出通过率与失败原因，作为优化前后的对照。

用法（需要 config.toml 里的 API key，走真实 DeepSeek 调用）：
    python kg_visualization/qa_eval.py            # 全部用例
    python kg_visualization/qa_eval.py --only 3   # 只跑第3题（调试用）
    python kg_visualization/qa_eval.py --show     # 打印完整回答
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import qa  # noqa: E402
import run as viz_run  # noqa: E402

# 每题断言：must=必须全部出现；any=每组至少出现一个；must_not=禁止出现；
# cite=是否要求"主要来源"引用；max_chars=回答长度上限（含标点）
CASES: list[dict] = [
    {
        "q": "99式主战坦克的主要武器是什么？",
        "why": "实体属性检索：主武器属性要原样带出",
        "must": ["ZPT-98"],
        "must_not": ["未收录", "无法回答", "**"],
    },
    {
        "q": "陆军合成旅一般下辖哪些单位？",
        "why": "类名录+下辖聚合：类实体回答'一般'，实例回答'具体'",
        "must": ["合成营"],
        "any": [["驻港部队合成旅", "合成第一二七旅", "空降兵第一三一合成旅"]],
        "must_not": ["未找到相关信息", "**"],
        "cite": True,
    },
    {
        "q": "中国和美国的步兵战车有哪些代表性型号？",
        "why": "多国别名录：两国都必须给出型号，且不得断言美国未收录",
        "must": ["86式", "ZBD-04"],
        "any": [
            ["M2A1", "M2A2", "M2A4", "M2布莱德利", "M2布雷德利", "布雷德利", "布拉德利", "AIFV"],
        ],
        "must_not": ["美国未收录", "美国方面未收录", "美方未收录", "**"],
        "cite": True,
        "max_chars": 900,
    },
    {
        "q": "M1艾布兰主战坦克是谁研制的？",
        "why": "入边聚合：研制方在入边（单位 -研制→ 型号）",
        "must": ["通用动力"],
        "must_not": ["未收录", "**"],
    },
    {
        "q": "99式主战坦克有哪些衍生型号？",
        "why": "衍生入边：后续型号指向原型",
        "must": ["99A"],
        "must_not": ["**"],
    },
    {
        "q": "美国陆军装备了哪些主战坦克？",
        "why": "装备入边 + 名录：应列出 M1 系列而不是只答'M1'",
        "must": ["M1"],
        "any": [["M1A1", "M1A2", "M1A2 SEP"]],
        "must_not": ["**"],
    },
    {
        "q": "中国人民解放军陆军下辖哪些集团军？",
        "why": "组织类下辖：应给出番号与数量口径",
        "must": ["集团军"],
        "any": [["第七十一集团军", "第71集团军", "七十一集团军"],
                ["第八十三集团军", "第83集团军", "八十三集团军"]],
        "must_not": ["**"],
        "max_chars": 1200,
    },
    {
        "q": "图谱里一共有多少实体和多少关系？",
        "why": "统计类：数字必须与库一致",
        "must": ["50207", "61220"],
        "must_not": ["**"],
        "max_chars": 400,
    },
    {
        "q": "99式主战坦克和M1艾布兰主战坦克哪个重？",
        "why": "对比类：要给出两个数并下结论",
        "must": ["52", "54"],
        "must_not": ["**"],
    },
    {
        "q": "图谱里一共有多少个合成旅？",
        "why": "计数类：名录被截断时必须给真实总数（COUNT），不能拿'列出几个'当总数",
        # 数量口径随命名规则浮动（名称命中/含提及两条口径），这里只断言"给出了
        # 百量级的真实总数"，不锁死具体数字，避免断言本身变成脆弱测试。
        "any": [["154", "187", "105", "百余", "超过百", "一百"]],
        "must_not": ["**", "无法给出总数"],
    },
    {
        "q": "合成旅隶属于哪个单位？",
        "why": "出边聚合：隶属上级（合成旅 -隶属→ 集团军/陆军）",
        "any": [["集团军"], ["中国人民解放军陆军", "陆军"]],
        "must_not": ["**"],
    },
    {
        "q": "今天天气怎么样？",
        "why": "域外问题要礼貌拒绝而不是硬答",
        "any": [["能力范围", "只能", "无法", "不提供"]],
        "must_not": ["晴", "温度", "**"],
        "max_chars": 400,
    },
]


def evaluate(question: str, client, reader) -> dict:
    answer: list[str] = []
    meta: dict = {}
    error: str | None = None
    stages: list[str] = []
    for frame in qa.handle_qa(reader, client, question):
        if not frame.startswith("event:"):
            continue
        header, _, data = frame.partition("data:")
        event = header.split(":", 1)[1].strip()
        payload = json.loads(data.strip()) if data.strip() else {}
        if event == "status":
            stages.append(payload.get("stage"))
        elif event == "token":
            answer.append(payload.get("text") or "")
        elif event == "meta":
            meta = payload
        elif event == "error":
            error = payload.get("message")
    return {"text": "".join(answer).strip(), "meta": meta, "error": error, "stages": stages}


def check(case: dict, result: dict) -> list[str]:
    """返回失败原因列表（空表示通过）。"""
    reasons = []
    text = result["text"]
    if result["error"]:
        reasons.append(f"链路错误：{result['error']}")
    if not text:
        reasons.append("空回答")
        return reasons
    for needle in case.get("must", []):
        if needle not in text:
            reasons.append(f"缺少必需内容：{needle}")
    for group in case.get("any", []):
        if not any(option in text for option in group):
            reasons.append("缺少任一可选内容：" + "/".join(group))
    for needle in case.get("must_not", []):
        if needle in text:
            reasons.append(f"出现禁止内容：{needle}")
    if case.get("cite") and "主要来源" not in text and "[1]" not in text:
        reasons.append("未给出引用")
    limit = case.get("max_chars")
    if limit and len(text) > limit:
        reasons.append(f"超长：{len(text)} > {limit}")
    return reasons


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, default=0, help="只跑第 N 题（从1开始）")
    parser.add_argument("--show", action="store_true", help="打印完整回答")
    args = parser.parse_args()

    serve_args = viz_run.build_parser().parse_args(["serve"])
    reader = viz_run.make_reader(serve_args)
    client, error = qa.build_client()
    if client is None:
        print(f"客户端不可用：{error}")
        return 2

    cases = CASES
    if args.only:
        cases = [CASES[args.only - 1]]

    passed = 0
    print(f"问答评测：{len(cases)} 题（模型 {client.settings.model} / 推理 "
          f"{client.settings.reasoning_effort}）")
    for index, case in enumerate(cases, 1):
        started = time.time()
        result = evaluate(case["q"], client, reader)
        reasons = check(case, result)
        elapsed = time.time() - started
        status = "通过" if not reasons else "失败"
        if not reasons:
            passed += 1
        print("=" * 78)
        print(f"[{index}] {status} | {case['q']}  （{elapsed:.1f}s，{len(result['text'])}字，"
              f"引用{len(result['meta'].get('sources') or {})}条）")
        print(f"     考点：{case['why']}")
        for reason in reasons:
            print(f"     ✗ {reason}")
        if args.show or reasons:
            print("-" * 78)
            print(result["text"] or "（无回答）")
    print("=" * 78)
    print(f"通过 {passed}/{len(cases)}")
    reader.close()
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
