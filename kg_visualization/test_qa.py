from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import qa
from qa import (
    MAX_QUESTION_CHARS, QaError, DeepSeekQaClient, build_client, handle_qa,
    load_prompt_sections, resolve_markers, retrieve_context, sse_frame,
)
from server import parse_qa_request
from test_visualization import FixtureMixin, make_fixture_kg


class FakeQaClient:
    def __init__(self, recognized=None, stream_items=None,
                 raise_on_json=None, raise_mid=False):
        self.recognized = recognized or {"mentions": [], "intent": "其他"}
        self.stream_items = stream_items or []
        self.raise_on_json = raise_on_json
        self.raise_mid = raise_mid
        self.json_calls: list[str] = []
        self.stream_calls: list[str] = []
        # handle_qa 会把模型与推理档写进首个 status 帧（T-081），假客户端同样要有 settings
        self.settings = qa.QaLlmSettings(
            base_url="https://api.deepseek.com", model="deepseek-flash",
            api_key_env="DEEPSEEK_API_KEY", timeout_seconds=180, max_retries=3,
            temperature=0, reasoning_effort="max",
        )

    def chat_json(self, system: str, user: str) -> dict:
        self.json_calls.append(user)
        if self.raise_on_json:
            raise QaError(self.raise_on_json)
        return self.recognized

    def stream_chat(self, system: str, user: str):
        self.stream_calls.append(user)
        for item in self.stream_items:
            yield item
        if self.raise_mid:
            raise QaError("回答中途失败")
        yield ("usage", {"prompt_tokens": 10, "completion_tokens": 20})


def parse_frames(frames: list[str]) -> list[tuple[str, dict]]:
    events = []
    for frame in frames:
        lines = frame.strip().split("\n")
        event = lines[0][len("event: "):]
        data = json.loads(lines[1][len("data: "):])
        events.append((event, data))
    return events


class QaPromptTests(unittest.TestCase):
    def test_sections_and_compliance(self) -> None:
        sections = load_prompt_sections()
        self.assertIn("问答实体识别", sections)
        self.assertIn("图谱问答", sections)
        recognize = sections["问答实体识别"]
        self.assertIn("mentions", recognize)
        self.assertIn("intent", recognize)
        # T-096：检索计划多了"类别关键词"与"想要的方面"
        self.assertIn("classes", recognize)
        self.assertIn("ask", recognize)
        answer = sections["图谱问答"]
        self.assertIn("图谱资料", answer)
        self.assertIn("不得编造", answer)
        self.assertIn("官方口径与立场", answer)
        self.assertIn("【实体名】", answer)
        self.assertIn("[n]", answer)
        # T-096：纯文本要求与名录类问题的作答规则
        self.assertIn("纯文本", answer)
        self.assertIn("同类名录", answer)
        self.assertIn("主要来源", answer)


class QaRetrievalTests(FixtureMixin, unittest.TestCase):
    def test_retrieve_context(self) -> None:
        retrieved = retrieve_context(
            self.reader, ["99式主战坦克", "北方工业", "不存在实体"])
        context = retrieved["context"]
        self.assertIn("99式主战坦克", context)
        self.assertIn("主炮：125毫米滑膛炮", context)          # attributes
        self.assertIn("第三代主战坦克。", context)              # description
        # T-096：关系改为按类型+方向分组
        self.assertIn("【关系·99式主战坦克】", context)
        self.assertIn("研制（研制本实体的单位）：中国兵器工业集团", context)
        self.assertIn("【来源列表】", context)
        self.assertIn("[1]", context)
        self.assertIn("【未匹配提及】不存在实体", context)
        self.assertEqual(set(retrieved["matched"]), {10, 20})
        self.assertEqual(retrieved["unmatched"], ["不存在实体"])

    def test_context_includes_stats_only_when_asked(self) -> None:
        """背景统计只在统计类问题或什么都没匹配到时给，避免模型拿统计数字凑答案。"""
        plain = retrieve_context(self.reader, ["99式主战坦克"])
        self.assertNotIn("【背景统计】", plain["context"])
        stats = retrieve_context(self.reader, [], ask="统计")
        self.assertIn("【背景统计】", stats["context"])
        empty = retrieve_context(self.reader, ["完全不存在的实体名"])
        self.assertIn("【背景统计】", empty["context"])

    def test_class_scope_expansion_covers_both_countries(self) -> None:
        """识别器只给了一个国别时，检索侧要按问题补齐（T-096 实测模型输出不稳定）。"""
        question = "中国和美国的步兵战车有哪些代表性型号？"
        expanded = qa._expand_class_scopes(
            [{"keyword": "步兵战车", "country": "中国"}], question)
        scopes = {(item["keyword"], item["country"]) for item in expanded}
        self.assertEqual(scopes, {("步兵战车", "中国"), ("步兵战车", "美国")})
        # 问题没提国别时不臆造
        single = qa._expand_class_scopes([{"keyword": "步兵战车"}], "步兵战车有哪些型号？")
        self.assertEqual({item["country"] for item in single}, {""})

    def test_class_members_prefers_name_and_attributes(self) -> None:
        """类名录检索：名称命中（强）优先，简介弱命中受类型前缀约束（T-096）。

        fixture 里的实体命名规则：99式主战坦克/99A式主战坦克（名字含"主战坦克"，
        但国别都是中国），北方工业的简介提到"主战坦克"（弱命中）。
        """
        members = self.reader.class_members("主战坦克", limit=10)
        names = [member["name"] for member in members]
        self.assertIn("99式主战坦克", names)
        scores = [member["score"] for member in members]
        self.assertEqual(scores, sorted(scores, reverse=True))   # 按相关度降序
        self.assertEqual(scores[0], 100)                         # 名称命中最强
        # 国别过滤生效
        us_members = self.reader.class_members("主战坦克", country="美国", limit=10)
        self.assertEqual(us_members, [])

    def test_aggregate_block_direction_follows_ask(self) -> None:
        """关系聚合方向随 ask 变（T-098）：下辖=入边、上级=出边。

        fixture 里 20(北方工业) -研制→ 10(99式主战坦克)。
        """
        targets = [{"id": 10, "name": "99式主战坦克"}]
        out_blocks = qa._aggregate_block(self.reader, targets, "研制")
        self.assertIn("【关系聚合（研制）·研制】", out_blocks)
        self.assertIn("中国兵器工业集团", out_blocks)
        # 该关系没有入边时返回空串（不产出空壳块）；ask 不在映射表里也不产出
        self.assertEqual(qa._aggregate_block(self.reader, targets, "属性"), "")
        self.assertEqual(qa._aggregate_block(self.reader, targets, "上级"), "")

    def test_class_size_reports_true_total(self) -> None:
        """名录被截断时必须能取到真实总数（T-098 评测用例 10 的根因）。"""
        total = self.reader.class_size("主战坦克")
        members = self.reader.class_members("主战坦克", limit=1)
        self.assertGreaterEqual(total, len(members))
        self.assertGreater(total, 0)
        # 精确同名优先：类实体本身排第一（它带定义与上级关系）
        names = [member["name"] for member in self.reader.class_members("主战坦克")]
        self.assertEqual(names[0], "99式主战坦克")
        exact = self.reader.class_members("99式主战坦克")
        self.assertEqual(exact[0]["name"], "99式主战坦克")
        self.assertEqual(exact[0]["score"], 120)   # 名称完全相同 = 最高档

    def test_class_block_states_count(self) -> None:
        """名录块要写清"匹配总数 / 列出条数"的计数口径（T-098）。"""
        block, members = qa._class_block(self.reader, "主战坦克", None, counting=True)
        self.assertIn("计数口径", block)
        self.assertIn("匹配到", block)
        self.assertTrue(members)

    def test_retrieve_context_budget(self) -> None:
        original = qa.MAX_CONTEXT_CHARS
        qa.MAX_CONTEXT_CHARS = 120
        try:
            retrieved = retrieve_context(self.reader, ["99式主战坦克"])
            self.assertLessEqual(len(retrieved["context"]), 120 + len("…（资料已截断）"))
            self.assertTrue(retrieved["context"].endswith("…（资料已截断）"))
        finally:
            qa.MAX_CONTEXT_CHARS = original

    def test_resolve_markers(self) -> None:
        retrieved = retrieve_context(self.reader, ["99式主战坦克"])
        text = "【99式主战坦克】由【北方工业】研制[1]，另见【不存在实体】[9]。"
        entities, sources = resolve_markers(
            text, self.reader, retrieved["matched"], retrieved["sources"])
        self.assertEqual(entities.get("99式主战坦克"), 10)
        self.assertEqual(entities.get("北方工业"), 20)
        self.assertNotIn("不存在实体", entities)
        self.assertIn(1, sources)
        self.assertNotIn(9, sources)
        self.assertEqual(sources[1]["title"], "99式主战坦克")


class QaFlowTests(FixtureMixin, unittest.TestCase):
    def test_handle_qa_event_flow(self) -> None:
        client = FakeQaClient(
            recognized={"mentions": ["99式主战坦克"], "intent": "实体查询"},
            stream_items=[
                ("content", "99式的"),
                ("reasoning", "先查主炮属性"),
                ("content", "主炮是125毫米滑膛炮，由【中国兵器工业集团】研制[1]。"),
            ],
        )
        events = parse_frames(list(handle_qa(self.reader, client, "99式主战坦克的主炮？")))
        # 首个 status 帧带模型与推理档（供界面显示模型名与 MAX 档，T-081）
        self.assertEqual(events[0][0], "status")
        self.assertEqual(events[0][1]["stage"], "recognizing")
        self.assertEqual(events[0][1]["model"], "deepseek-flash")
        self.assertEqual(events[0][1]["reasoning_effort"], "max")
        self.assertEqual(events[1:3],
                         [("status", {"stage": "retrieving"}),
                          ("status", {"stage": "answering"})])
        kinds = [event for event, _ in events]
        self.assertIn("reasoning", kinds)
        self.assertIn("token", kinds)
        meta = next(data for event, data in events if event == "meta")
        self.assertEqual(meta["entities"].get("中国兵器工业集团"), 20)
        self.assertIn("1", meta["sources"])  # JSON键为字符串
        done = next(data for event, data in events if event == "done")
        self.assertIsNotNone(done.get("usage"))
        self.assertNotIn("error", kinds)
        self.assertEqual(len(client.json_calls), 1)
        self.assertEqual(len(client.stream_calls), 1)
        self.assertIn("99式主战坦克", client.stream_calls[0])  # 上下文已注入

    def test_handle_qa_empty_and_too_long(self) -> None:
        client = FakeQaClient()
        events = parse_frames(list(handle_qa(self.reader, client, "  ")))
        self.assertEqual(events[0][0], "error")
        events = parse_frames(list(handle_qa(self.reader, client, "长" * (MAX_QUESTION_CHARS + 1))))
        self.assertEqual(events[0][0], "error")
        self.assertIn("过长", events[0][1]["message"])

    def test_handle_qa_recognition_failure(self) -> None:
        client = FakeQaClient(raise_on_json="LLM挂了")
        events = parse_frames(list(handle_qa(self.reader, client, "问题")))
        self.assertEqual(events[-1][0], "error")
        self.assertIn("实体识别失败", events[-1][1]["message"])

    def test_handle_qa_mid_stream_failure_keeps_tokens(self) -> None:
        client = FakeQaClient(
            recognized={"mentions": [], "intent": "其他"},
            stream_items=[("content", "部分回答")],
            raise_mid=True,
        )
        events = parse_frames(list(handle_qa(self.reader, client, "问题")))
        tokens = [data["text"] for event, data in events if event == "token"]
        self.assertEqual(tokens, ["部分回答"])
        self.assertEqual(events[-1][0], "error")
        self.assertIn("中途失败", events[-1][1]["message"])

    def test_sse_frame_format(self) -> None:
        frame = sse_frame("status", {"stage": "recognizing"})
        self.assertEqual(frame, 'event: status\ndata: {"stage": "recognizing"}\n\n')


class QaConfigTests(unittest.TestCase):
    def test_parse_qa_request(self) -> None:
        question, error = parse_qa_request(
            json.dumps({"question": "99式是什么？"}).encode("utf-8"))
        self.assertEqual(question, "99式是什么？")
        self.assertIsNone(error)
        self.assertIsNone(parse_qa_request(b"not json")[0])
        self.assertIsNotNone(parse_qa_request(b"not json")[1])
        self.assertIsNotNone(parse_qa_request(b"[]")[1])
        self.assertIsNotNone(parse_qa_request(b'{"question": "  "}')[1])

    def test_build_client_missing_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "config.toml"
            config.write_text(
                '[llm]\nbase_url = "https://api.deepseek.com"\n'
                'model = "deepseek-v4-flash"\napi_key_env = "DEEPSEEK_API_KEY"\n'
                'timeout_seconds = 180\nmax_retries = 3\ntemperature = 0\n',
                encoding="utf-8",
            )
            saved = os.environ.pop("DEEPSEEK_API_KEY", None)
            try:
                client, error = build_client(
                    config_path=config, env_path=Path(temp) / "no.env")
                self.assertIsNone(client)
                self.assertIn("DEEPSEEK_API_KEY", error)
            finally:
                if saved is not None:
                    os.environ["DEEPSEEK_API_KEY"] = saved

    def test_client_types(self) -> None:
        settings = qa.load_qa_settings(
            Path(__file__).resolve().parent / "config.toml")
        self.assertIsInstance(settings.model, str)
        client = DeepSeekQaClient(settings, "test-key")
        self.assertEqual(client.settings.model, settings.model)

    def test_load_qa_settings_parses_reasoning_effort_and_rejects_bad_value(self) -> None:
        """推理等级与kg_extraction同口径：low/high/max可配，其它值必须报错。"""
        with tempfile.TemporaryDirectory() as temp:
            base = (
                '[llm]\nbase_url = "https://api.deepseek.com"\n'
                'model = "deepseek-flash"\napi_key_env = "DEEPSEEK_API_KEY"\n'
                'timeout_seconds = 180\nmax_retries = 3\ntemperature = 0\n'
            )
            config = Path(temp) / "config.toml"
            config.write_text(base + 'reasoning_effort = "max"\n', encoding="utf-8")
            saved = os.environ.pop("MMKG_REASONING_EFFORT", None)
            try:
                self.assertEqual(qa.load_qa_settings(config).reasoning_effort, "max")
                # 环境变量优先于配置文件
                os.environ["MMKG_REASONING_EFFORT"] = "low"
                self.assertEqual(qa.load_qa_settings(config).reasoning_effort, "low")
            finally:
                os.environ.pop("MMKG_REASONING_EFFORT", None)
                if saved is not None:
                    os.environ["MMKG_REASONING_EFFORT"] = saved
            config.write_text(base + 'reasoning_effort = "ultra"\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "reasoning_effort"):
                qa.load_qa_settings(config)

    def test_request_body_carries_reasoning_effort(self) -> None:
        """推理等级必须真的随请求发出（实体识别与流式回答两处）。"""
        settings = qa.QaLlmSettings(
            base_url="https://api.deepseek.com", model="deepseek-flash",
            api_key_env="DEEPSEEK_API_KEY", timeout_seconds=180, max_retries=3,
            temperature=0, reasoning_effort="max",
        )
        client = DeepSeekQaClient(settings, "test-key")
        for stream in (False, True):
            body = client.build_body("sys", "user", stream=stream)
            self.assertEqual(body["model"], "deepseek-flash")
            self.assertEqual(body["reasoning_effort"], "max")
            self.assertEqual(body.get("stream"), True if stream else None)
            self.assertEqual(body.get("response_format"),
                             None if stream else {"type": "json_object"})
        relaxed = qa.QaLlmSettings(
            base_url="https://api.deepseek.com", model="deepseek-flash",
            api_key_env="DEEPSEEK_API_KEY", timeout_seconds=180, max_retries=3,
            temperature=0, reasoning_effort=None,
        )
        self.assertNotIn("reasoning_effort",
                         DeepSeekQaClient(relaxed, "k").build_body("s", "u", stream=True))


if __name__ == "__main__":
    unittest.main()
