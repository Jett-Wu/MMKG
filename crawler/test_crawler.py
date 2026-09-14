from __future__ import annotations

import argparse
import csv
import io
import json
import os
import tempfile
import tomllib
import unittest
import urllib.error
from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from crawler_engine import (
    ALLOWED_COUNTRIES, ALLOWED_GROUPS, Config, DataError, HttpClient, Ledger,
    NetworkError, RateLimitError, Seed, _network_result, atomic_replace,
    load_config, sha256_file,
)
from discovery import (
    SCREEN_PROMPT, Candidate, DeepSeekClient, DiscoveryStore, GrowthRunner,
    LlmError, append_seeds, load_api_key, load_llm_config, next_growth_round,
    parse_json_response, remove_seed, seeds_for_round, validate_candidates,
)
from run import build_parser, main, print_group_stats, print_status
from wiki import (
    WIKIDATA_API, ZH_API, NoWikiPageError, TimeEstimator, WikiCollector,
    article_images, clean_article_html, ext_value, extract_navboxes,
    file_page_url, format_duration, green_links, progress_line,
    rank_search_results, safe_name, select_wiki_sitelink,
)


def run_network_worker_in_process(function, arguments, timeout):
    """Run a network worker function synchronously so urlopen patches apply."""
    return function(*arguments)


class ChineseWikiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ledger = Ledger(self.root / "采集记录.sqlite3")

    def tearDown(self) -> None:
        self.ledger.connection.close()
        self.temp.cleanup()

    def test_config_has_minimal_seeds_with_valid_taxonomy(self) -> None:
        config = load_config(Path(__file__).parent / "config" / "wiki.toml")
        by_keyword = {seed.keyword: seed for seed in config.seeds}
        self.assertTrue({"中国人民解放军陆军", "美国陆军"}.issubset(by_keyword))
        self.assertEqual(len(by_keyword), len(config.seeds))
        split_groups = [seed.group.split("/") for seed in config.seeds]
        self.assertTrue(all(len(parts) == 2 for parts in split_groups))
        self.assertTrue(all(seed.group in ALLOWED_GROUPS for seed in config.seeds))
        self.assertEqual(
            {group.split("/", 1)[0] for group in ALLOWED_GROUPS},
            {"兵力与军事组织", "武器装备", "战略、条令与战术", "军事任务与能力", "战场环境"},
        )
        self.assertFalse(any(group.startswith("军事行动与事件/") for group in ALLOWED_GROUPS))
        self.assertTrue({seed.country for seed in config.seeds}.issubset(ALLOWED_COUNTRIES))
        self.assertTrue(all(seed.keyword for seed in config.seeds))
        self.assertEqual(by_keyword["中国人民解放军陆军"].country, "中国")
        self.assertEqual(
            by_keyword["中国人民解放军陆军"].group,
            "兵力与军事组织/军队、军种与兵种",
        )
        self.assertEqual(by_keyword["美国陆军"].country, "美国")
        self.assertEqual(
            by_keyword["美国陆军"].group, "兵力与军事组织/军队、军种与兵种"
        )
        self.assertEqual(config.data_root.name, "wiki")
        self.assertEqual(config.db_path.parent.name, "state")
        project_llm = tomllib.loads(
            (Path(__file__).parent.parent / "config.toml").read_text(encoding="utf-8")
        )["llm"]
        self.assertEqual(
            config.llm_concurrency,
            int(os.environ.get("MMKG_LLM_CONCURRENCY") or project_llm["concurrency"]),
        )

    def test_llm_concurrency_follows_project_config_and_rejects_invalid(self) -> None:
        # A56：并发量唯一来源是根目录config.toml（MMKG_LLM_CONCURRENCY可覆盖），
        # wiki.toml不再携带llm_concurrency。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"MMKG_LLM_CONCURRENCY": "64"}):
            self.assertEqual(load_config(wiki_config).llm_concurrency, 64)
        with patch.dict(os.environ, {"MMKG_LLM_CONCURRENCY": "0"}):
            with self.assertRaisesRegex(ValueError, "llm_concurrency"):
                load_config(wiki_config)
        with patch.dict(os.environ, {"MMKG_LLM_CONCURRENCY": "2501"}):
            with self.assertRaisesRegex(ValueError, "llm_concurrency"):
                load_config(wiki_config)

    def test_config_tolerates_utf8_bom(self) -> None:
        # A56续：编辑器可能以带BOM的UTF-8保存TOML，读取统一按utf-8-sig剥离。
        wiki_config = self.root / "wiki.toml"
        body = """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
"""
        wiki_config.write_bytes(b"\xef\xbb\xbf" + body.encode("utf-8"))
        self.assertEqual(len(load_config(wiki_config).seeds), 1)
        project_config = self.root / "config.toml"
        project_config.write_bytes(b"\xef\xbb\xbf" + b"[llm]\nconcurrency = 37\n")
        with patch("crawler_engine.PROJECT_CONFIG_PATH", project_config):
            self.assertEqual(load_config(wiki_config).llm_concurrency, 37)

    def test_cli_only_exposes_current_workflow(self) -> None:
        parser = build_parser()
        subparsers = next(
            action for action in parser._actions
            if isinstance(action, argparse._SubParsersAction)
        )
        self.assertEqual(set(subparsers.choices), {"crawl", "grow", "status"})
        crawl = subparsers.choices["crawl"]
        self.assertEqual(
            {option for action in crawl._actions for option in action.option_strings},
            {"-h", "--help", "--limit"},
        )
        grow = subparsers.choices["grow"]
        self.assertEqual(
            {option for action in grow._actions for option in action.option_strings},
            {"-h", "--help", "--max-rounds", "--limit-articles", "--verbose"},
        )
        self.assertTrue(
            next(action for action in grow._actions if action.dest == "max_rounds").required
        )

    def test_root_llm_config_contains_no_secret_and_missing_key_fails(self) -> None:
        project_config = Path(__file__).parent.parent / "config.toml"
        text = project_config.read_text(encoding="utf-8")
        llm = load_llm_config(project_config)
        self.assertNotIn("api_key =", text)
        self.assertNotIn("sk-", text)
        self.assertNotIn("max_candidates_per_article", text)
        self.assertNotIn("max_new_keywords_per_round", text)
        self.assertNotIn("max_input_chars", text)
        self.assertNotIn("max_output_tokens", text)
        self.assertNotIn("max_rounds", text)
        self.assertEqual(llm.api_key_env, "DEEPSEEK_API_KEY")
        # 2026-09-14用户定：统一调用DeepSeek V4.1 Flash（真实标识deepseek-flash）
        self.assertEqual(llm.model, "deepseek-flash")
        self.assertEqual(llm.reasoning_effort, "max")
        self.assertEqual(llm.temperature, 0)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "缺少TEST_DEEPSEEK_KEY"):
                load_api_key("TEST_DEEPSEEK_KEY", self.root / ".env")

    def test_root_llm_config_tolerates_utf8_bom(self) -> None:
        project_config = self.root / "config.toml"
        project_config.write_bytes(b"\xef\xbb\xbf" + """[llm]
base_url = "https://api.example.com"
model = "m"
api_key_env = "K"
timeout_seconds = 60
max_retries = 2
temperature = 0
""".encode("utf-8"))
        llm = load_llm_config(project_config)
        self.assertEqual(llm.base_url, "https://api.example.com")

    def test_local_env_key_is_read_without_entering_project_config(self) -> None:
        env_path = self.root / ".env"
        env_path.write_text("TEST_DEEPSEEK_KEY=test-local-value\n", encoding="utf-8")
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                load_api_key("TEST_DEEPSEEK_KEY", env_path), "test-local-value"
            )

    def test_grow_missing_key_does_not_open_state_or_change_wiki_config(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        project_config = self.root / "config.toml"
        project_config.write_text(
            """[llm]
base_url = "https://api.deepseek.com"
model = "deepseek-v4-flash"
api_key_env = "TEST_MISSING_KEY"
timeout_seconds = 90
max_retries = 3
temperature = 0.2
""",
            encoding="utf-8",
        )
        before = wiki_config.read_bytes()

        with patch.dict(os.environ, {}, clear=True):
            result = main([
                "--config", str(wiki_config), "--project-config", str(project_config),
                "grow", "--max-rounds", "1",
            ])

        self.assertEqual(result, 2)
        self.assertEqual(wiki_config.read_bytes(), before)
        self.assertFalse((self.root / "state").exists())

    def test_llm_json_candidates_are_validated_with_existing_taxonomy(self) -> None:
        payload = parse_json_response("""{"candidates":[
          {"keyword":"新型坦克","country":"中国","group":"武器装备/地面装备"},
          {"keyword":" 新型坦克 ","country":"中国","group":"武器装备/地面装备"},
          {"keyword":"分类错误","country":"中国","group":"不存在分类"}
        ]}""")

        candidates, rejected = validate_candidates(payload)

        self.assertEqual(candidates, [Candidate(
            "新型坦克", "中国", "武器装备/地面装备",
        )])
        self.assertEqual(
            [reason for _item, reason in rejected],
            ["关键词重复", "分类'不存在分类'不在允许列表中"],
        )
        with self.assertRaisesRegex(LlmError, "不是有效JSON"):
            parse_json_response('```json\n{"candidates":[]}\n```')

    def test_discovery_prompt_matches_project_scope(self) -> None:
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")
        captured = {}

        def fake_post(payload):
            captured.update(payload)
            return {"choices": [{"message": {"content": '{"candidates":[]}'}}]}

        client._post = fake_post
        result = client.discover(
            {"entity": {"name": "来源", "qid": "Q1"}, "source": {"language": "zh-cn"}},
            "中国", "兵力与军事组织/军队、军种与兵种", "<p>正文</p>",
        )

        prompt = captured["messages"][0]["content"]
        self.assertEqual(result, {"candidates": []})
        self.assertIn("中国、美国陆军", prompt)
        self.assertIn("兵力与军事组织、武器装备", prompt)
        self.assertIn("能用于抽取", prompt)
        self.assertIn("不收录战争、战役、起义、冲突等事件", prompt)
        self.assertIn("前政权军队、历史战争时期组织、他国军队组织一律不收", prompt)
        self.assertIn("官方口径", prompt)
        self.assertIn("不设置固定数量", prompt)
        self.assertNotIn("军事行动与事件/", prompt)
        self.assertIn("<p>正文</p>", captured["messages"][1]["content"])
        self.assertNotIn("max_tokens", captured)
        self.assertEqual(captured["temperature"], 0)
        self.assertIn('"relevant"', prompt)
        self.assertIn("第一步", prompt)
        self.assertIn("第二步", prompt)
        self.assertNotIn("历任领导", prompt)
        self.assertNotIn("政治人物", prompt)
        self.assertNotIn("颜色", prompt)

    def test_screen_prompt_is_relevance_only(self) -> None:
        # 收尾筛查只判断相关性：不生成候选、不要求国别/分类，输出极小；
        # 必须含“JSON”字样（response_format=json_object 的接口要求）。
        self.assertIn("relevant", SCREEN_PROMPT)
        self.assertIn("JSON", SCREEN_PROMPT)
        self.assertIn("前政权军队、历史战争时期组织、他国军队组织一律不收", SCREEN_PROMPT)
        self.assertIn("官方口径", SCREEN_PROMPT)
        self.assertNotIn("candidates", SCREEN_PROMPT)
        self.assertNotIn("country", SCREEN_PROMPT)
        self.assertNotIn("group", SCREEN_PROMPT)
        self.assertNotIn("{{", SCREEN_PROMPT)

    def test_reclassify_prompt_contains_rejected_items(self) -> None:
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")
        captured = {}

        def fake_post(payload):
            captured.update(payload)
            return {"choices": [{"message": {"content": '{"candidates":[]}'}}]}

        client._post = fake_post
        result = client.reclassify([(
            {
                "keyword": "美国陆军特种部队", "country": "美国",
                "group": "战略,条令与战术/军事战略", "evidence": "特种部队",
            },
            "分类'战略,条令与战术/军事战略'不在允许列表中",
        )])

        self.assertEqual(result, {"candidates": []})
        prompt = captured["messages"][0]["content"]
        self.assertIn("本地校验失败", prompt)
        self.assertIn("拒绝原因", prompt)
        self.assertIn("官方口径", prompt)
        self.assertIn("美国陆军特种部队", prompt)
        self.assertIn("战略、条令与战术/军事战略", prompt)
        self.assertEqual(captured["temperature"], 0)
        self.assertIn("请返回修正后的候选JSON", captured["messages"][1]["content"])

    def test_discovery_sends_long_article_once_without_generation_caps(self) -> None:
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")
        captured = []

        def fake_post(payload):
            captured.append(payload)
            return {"choices": [{"message": {"content": '{"candidates":[]}'}}]}

        client._post = fake_post
        article_html = "<p>" + "陆军装备" * 20_000 + "</p>"
        client.discover(
            {"entity": {"name": "来源", "qid": "Q1"}, "source": {"language": "zh-cn"}},
            "中国", "武器装备/地面装备", article_html,
        )

        self.assertEqual(len(captured), 1)
        request = captured[0]
        self.assertIn(article_html, request["messages"][1]["content"])
        self.assertNotIn("max_tokens", request)
        self.assertEqual(request["temperature"], 0)

    def test_discover_retries_when_llm_message_is_not_json(self) -> None:
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")
        calls = []

        def fake_post(payload):
            calls.append(payload)
            if len(calls) < 3:
                return {"choices": [{"message": {"content": "抱歉，请稍后重试"}}]}
            return {"choices": [{"message": {"content": '{"candidates":[]}'}}]}

        client._post = fake_post
        with patch("crawler.discovery.time.sleep") as sleep:
            result = client.discover(
                {"entity": {"name": "来源", "qid": "Q1"},
                 "source": {"language": "zh-cn"}},
                "中国", "兵力与军事组织/军队、军种与兵种", "<p>正文</p>",
            )

        self.assertEqual(result, {"candidates": []})
        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.call_count, 2)

    def test_discover_raises_after_message_json_retries_exhausted(self) -> None:
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")
        calls = []

        def fake_post(payload):
            calls.append(payload)
            return {"choices": [{"message": {"content": "not-json"}}]}

        client._post = fake_post
        with patch("crawler.discovery.time.sleep"):
            with self.assertRaisesRegex(NetworkError, "消息解析重试后仍失败"):
                client.discover(
                    {"entity": {"name": "来源", "qid": "Q1"},
                     "source": {"language": "zh-cn"}},
                    "中国", "兵力与军事组织/军队、军种与兵种", "<p>正文</p>",
                )

        self.assertEqual(len(calls), 3)

    def test_rejected_candidates_are_reclassified_and_recovered(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        article_path = config.data_root / "text" / "来源实体.json"
        article = {
            "entity": {"name": "来源实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {"html": "<p>装备新型坦克，组建合成旅。</p>", "navboxes": []},
        }
        digest = atomic_replace(
            article_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class FakeLlm:
            def __init__(self):
                self.reclassified = None

            @staticmethod
            def discover(*_args, **_kwargs):
                return {"candidates": [
                    {
                        "keyword": "新型坦克", "country": "中国",
                        "group": "武器装备/地面装备", "evidence": "装备新型坦克",
                    },
                    {
                        "keyword": "合成旅", "country": "中国",
                        "group": "战略,条令与战术/战术与作战方法",
                        "evidence": "组建合成旅",
                    },
                ]}

            def reclassify(self, rejected):
                self.reclassified = rejected
                return {"candidates": [
                    {
                        "keyword": "合成旅", "country": "中国",
                        "group": "战略、条令与战术/战术与作战方法",
                        "evidence": "组建合成旅",
                    },
                ]}

        fake_llm = FakeLlm()
        runner = GrowthRunner(wiki_config, config, self.ledger, fake_llm)
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            stats = runner._discover_round(1, runner.store.pending_articles())

        seeds = load_config(wiki_config).seeds
        self.assertEqual(
            [seed.keyword for seed in seeds],
            ["来源实体", "新型坦克", "合成旅"],
        )
        self.assertEqual(stats["候选无效"], 0)
        self.assertEqual(len(fake_llm.reclassified), 1)
        self.assertEqual(fake_llm.reclassified[0][0]["keyword"], "合成旅")
        output = terminal.getvalue()
        self.assertIn("本地校验拒绝1个候选", output)
        self.assertIn("重新分类后仍拒绝0个", output)

    def test_discovery_store_only_returns_unprocessed_text_revisions(self) -> None:
        path = self.root / "text" / "来源.json"
        digest = atomic_replace(path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源",
            page_id=1, revision_id=10, metadata_json="{}",
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", path, digest, 200)
        store = DiscoveryStore(self.ledger)
        self.assertNotIn(
            "reason",
            {row[1] for row in store.connection.execute("PRAGMA table_info(discovery_candidates)")},
        )
        self.assertNotIn(
            "prompt_sha256",
            {row[1] for row in store.connection.execute("PRAGMA table_info(discovery_articles)")},
        )
        pending = store.pending_articles()
        self.assertEqual([row["resource_key"] for row in pending], ["text:zh-cn:Q1:10"])

        store.mark_article(pending[0], "completed", {"candidates": []}, 0, 0)

        self.assertEqual(store.pending_articles(), [])

        updated_digest = atomic_replace(path, b'{"schema_version":3}')
        self.ledger.mark_complete("text:zh-cn:Q1:10", path, updated_digest, 200)
        self.assertEqual(
            [row["resource_key"] for row in store.pending_articles()],
            ["text:zh-cn:Q1:10"],
        )

    def test_discovery_navboxes_are_processed_once_by_cleaned_hash(self) -> None:
        store = DiscoveryStore(self.ledger)
        navbox_html = '<table class="navbox"><tr><td>99式坦克</td></tr></table>'
        navbox = {
            "title": "中华人民共和国的装甲战斗车辆",
            "sha256": "不可信的旧哈希",
            "html": navbox_html,
        }

        pending = store.pending_navboxes([navbox])
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["html"], navbox_html)
        self.assertEqual(len(pending[0]["sha256"]), 64)
        self.assertNotEqual(pending[0]["sha256"], navbox["sha256"])
        store.complete_navboxes(pending, "Q1", 10)
        self.assertEqual(store.pending_navboxes([navbox]), [])

    def test_growth_round_header_has_no_time_and_is_not_duplicated(self) -> None:
        path = self.root / "wiki.toml"
        path.write_text("[settings]\n", encoding="utf-8")
        first = Seed("实体A", "中国", "武器装备/地面装备")
        second = Seed("实体B", "美国", "武器装备/地面装备")

        append_seeds(path, [first], 4)
        append_seeds(path, [second], 4)

        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count("# LLM增量发现 / 第4轮"), 1)
        self.assertNotRegex(text, r"第4轮\s*/")
        self.assertEqual(seeds_for_round(path, 4), [first, second])
        self.assertEqual(next_growth_round(path), 5)

    def test_max_rounds_is_global_ceiling(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        append_seeds(wiki_config, [Seed("第一轮实体", "中国", "武器装备/地面装备")], 1)
        append_seeds(wiki_config, [Seed("第二轮实体", "中国", "武器装备/地面装备")], 2)
        config = load_config(wiki_config)
        source_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", source_seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": source_seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(source_seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(
            article_path,
            json.dumps({
                "entity": {"name": "来源实体", "qid": "Q1"},
                "source": {"language": "zh-cn"},
                "content": {"html": "<p>正文</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)
        store = DiscoveryStore(self.ledger)
        for seed, qid in ((config.seeds[1], "Q2"), (config.seeds[2], "Q3")):
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": seed.keyword, "检索关键词": seed.keyword,
                "国别": seed.country, "所属范围": seed.group,
                "维基词条": seed.keyword, "原文语言代码": "zh-cn", "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
            round_path = config.data_root / "text" / f"{seed.keyword}.json"
            round_digest = atomic_replace(round_path, b"{}")
            resource_key = f"text:zh-cn:{qid}:10"
            self.ledger.register_resource(
                resource_key=resource_key, resource_type="text",
                source_url="https://example.test/?oldid=10", qid=qid,
                title=seed.keyword, page_id=1, revision_id=10,
                metadata_json=json.dumps({"正文图片列表": []}),
            )
            self.ledger.mark_complete(resource_key, round_path, round_digest, 200)
            row = self.ledger.connection.execute(
                "SELECT * FROM resources WHERE resource_key=?", (resource_key,)
            ).fetchone()
            store.mark_article(row, "completed", {"candidates": []}, 0, 0)

        class EmptyLlm:
            calls = 0

            def discover(self, *_args, **_kwargs):
                self.calls += 1
                return {"candidates": []}

            def screen(self, *_args, **_kwargs):
                return {"relevant": True}

        class NoCrawlCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                raise AssertionError("没有候选时不应采集")

        llm = EmptyLlm()
        with patch("discovery.WikiCollector", NoCrawlCollector):
            first = GrowthRunner(wiki_config, config, self.ledger, llm).run(2)

        self.assertEqual(first["轮次"], 0)
        self.assertEqual(first["分析正文"], 0)
        # 达到最大轮次后自动收尾筛查：来源实体被筛查并标记完成，不再挖掘
        self.assertEqual(first["筛查通过"], 1)

        # 提高上限后，只有新采正文进入下一轮发现（已筛查文章不再重分析）。
        # 手工种子按A30口径补在已结束轮次区间，其新采正文由第3轮发现分析。
        new_seed = Seed("第三轮实体", "中国", "武器装备/地面装备")
        append_seeds(wiki_config, [new_seed], 2)
        self.ledger.upsert_entity("Q4", new_seed, {
            "实体名称": new_seed.keyword, "检索关键词": new_seed.keyword,
            "国别": new_seed.country, "所属范围": new_seed.group,
            "维基词条": new_seed.keyword, "原文语言代码": "zh-cn", "实体标识": "Q4",
        })
        self.ledger.record_resolution(new_seed, "Q4")
        new_path = config.data_root / "text" / "第三轮实体.json"
        new_digest = atomic_replace(
            new_path,
            json.dumps({
                "entity": {"name": "第三轮实体", "qid": "Q4"},
                "source": {"language": "zh-cn"},
                "content": {"html": "<p>正文</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        new_key = "text:zh-cn:Q4:10"
        self.ledger.register_resource(
            resource_key=new_key, resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q4",
            title="第三轮实体", page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete(new_key, new_path, new_digest, 200)

        with patch("discovery.WikiCollector", NoCrawlCollector):
            second = GrowthRunner(wiki_config, load_config(wiki_config), self.ledger, llm).run(3)

        self.assertEqual(second["轮次"], 1)
        self.assertEqual(second["分析正文"], 1)
        self.assertEqual(llm.calls, 1)

    def test_growth_saves_each_article_then_crawls_round_seeds(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "第二来源"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        source_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", source_seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": source_seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(source_seed, "Q1")
        second_seed = config.seeds[1]
        self.ledger.upsert_entity("Q3", second_seed, {
            "实体名称": "第二来源", "检索关键词": "第二来源", "国别": "中国",
            "所属范围": second_seed.group, "维基词条": "第二来源",
            "原文语言代码": "zh-cn", "实体标识": "Q3",
        })
        self.ledger.record_resolution(second_seed, "Q3")
        article_path = config.data_root / "text" / "来源实体.json"
        article = {
            "entity": {"name": "来源实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {
                "html": "<p>来源实体装备新型坦克。</p>",
                "navboxes": [{
                    "title": "陆军装备",
                    "html": '<table class="navbox"><tr><td>新型坦克</td></tr></table>',
                }],
            },
        }
        digest = atomic_replace(
            article_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)
        second_path = config.data_root / "text" / "第二来源.json"
        second_digest = atomic_replace(
            second_path,
            (json.dumps({
                "entity": {"name": "第二来源", "qid": "Q3"},
                "source": {"language": "zh-cn", "revision_id": 20},
                "content": {"html": "<p>第二来源装备新型火炮。</p>", "navboxes": []},
            }, ensure_ascii=False) + "\n").encode("utf-8"),
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q3:20", resource_type="text",
            source_url="https://example.test/?oldid=20", qid="Q3", title="第二来源",
            page_id=3, revision_id=20,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q3:20", second_path, second_digest, 200)

        class FakeLlm:
            def __init__(self):
                self.calls = 0
                self.parts = []

            def discover(self, *_args, **_kwargs):
                self.calls += 1
                self.parts.append(_args[3])
                if _args[0]["entity"]["qid"] == "Q3":
                    return {"candidates": [{
                        "keyword": "新型火炮", "country": "中国",
                        "group": "武器装备/地面装备", "evidence": "装备新型火炮",
                    }]}
                return {"candidates": [
                    {
                        "keyword": "新型坦克", "country": "中国",
                        "group": "武器装备/地面装备", "evidence": "装备新型坦克",
                    },
                    {
                        "keyword": "来源别名", "country": "中国",
                        "group": "兵力与军事组织/军队、军种与兵种", "evidence": "来源实体",
                    },
                ]}

        class FakeWikiCollector:
            crawled = []
            config_seen_before_crawl = []

            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                current = load_config(wiki_config)
                self.config_seen_before_crawl.append(
                    [seed.keyword for seed in current.seeds]
                )
                self.crawled.extend(seeds)
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        fake_llm = FakeLlm()
        terminal = io.StringIO()
        with (
            patch("discovery.WikiCollector", FakeWikiCollector),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                    wiki_config, config, self.ledger, fake_llm,
                ).run(2, verbose=True)

        updated = load_config(wiki_config)
        self.assertEqual(
            [seed.keyword for seed in updated.seeds],
            ["来源实体", "第二来源", "新型坦克", "来源别名", "新型火炮"],
        )
        self.assertEqual(result["新增关键词"], 3)
        self.assertEqual(result["候选重复"], 0)
        self.assertEqual(fake_llm.calls, 2)
        self.assertIn("导航框候选：陆军装备", fake_llm.parts[0])
        self.assertIn("新型坦克", fake_llm.parts[0])
        self.assertEqual(
            [seed.keyword for seed in FakeWikiCollector.crawled],
            ["新型坦克", "来源别名", "新型火炮"],
        )
        self.assertEqual(
            FakeWikiCollector.config_seen_before_crawl,
            [["来源实体", "第二来源", "新型坦克", "来源别名", "新型火炮"]],
        )
        output = terminal.getvalue()
        self.assertIn("1. 新型坦克 | 中国 | 武器装备/地面装备", output)
        self.assertIn("2. 来源别名 | 中国 | 兵力与军事组织/军队、军种与兵种", output)
        self.assertIn("写入2个", output)
        self.assertNotIn("依据：", output)
        self.assertNotIn("决定：", output)
        self.assertNotIn("revision=", output)
        self.assertNotIn("LLM仍在分析", output)
        self.assertNotIn("未分析导航框", output)
        self.assertNotIn("字符", output)
        self.assertNotIn("API请求", output)
        self.assertIn("第1轮关键词发现完成", output)
        self.assertLess(output.index("[1/2]"), output.index("[2/2]"))
        store = DiscoveryStore(self.ledger)
        self.assertEqual(
            store.connection.execute(
                "SELECT COUNT(*) FROM discovery_candidates WHERE status='queued'"
            ).fetchone()[0],
            3,
        )

    def test_content_risk_400_is_marked_permanent(self) -> None:
        # A54：invalid_request_error（Content Exists Risk）是确定性失败
        llm_settings = load_llm_config(Path(__file__).parent.parent / "config.toml")
        client = DeepSeekClient(llm_settings, "test-local-value")

        def raise_400(*_args, **_kwargs):
            raise urllib.error.HTTPError(
                "https://api.deepseek.com/chat/completions", 400, "Bad Request",
                {}, io.BytesIO(
                    b'{"error":{"message":"Content Exists Risk",'
                    b'"type":"invalid_request_error","param":null,'
                    b'"code":"invalid_request_error"}}'
                ),
            )

        with patch("discovery.urllib.request.urlopen", side_effect=raise_400):
            with self.assertRaises(LlmError) as ctx:
                client.discover(
                    {"entity": {"name": "来源", "qid": "Q1"},
                     "source": {"language": "zh-cn"}},
                    "中国", "武器装备/地面装备", "<p>正文</p>",
                )
        self.assertTrue(ctx.exception.permanent)
        self.assertIn("Content Exists Risk", str(ctx.exception))

    def test_pending_articles_excludes_aborted(self) -> None:
        store = DiscoveryStore(self.ledger)
        seed = Seed("测试实体", "中国", "兵力与军事组织/军队、军种与兵种")
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group,
            "维基词条": seed.keyword, "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        path = self.root / "text" / "测试实体.json"
        digest = atomic_replace(path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1",
            title=seed.keyword, page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", path, digest, 200)

        rows = store.pending_articles()
        self.assertEqual(len(rows), 1)
        store.mark_article(rows[0], "aborted", None, 0, 0, "内容风控拒绝")
        self.assertEqual(store.pending_articles(), [])
        # failed仍属待重试，不会被排除
        store.mark_article(rows[0], "failed", None, 0, 0, "网络错误")
        self.assertEqual(len(store.pending_articles()), 1)

    def test_growth_aborts_content_risk_article_and_proceeds(self) -> None:
        # A54：风控拒绝的文章永久放弃，不阻塞轮次，下次grow不再重试
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "../data/wiki"
state_root = "../state"
user_agent = "MMKG测试"
timeout_seconds = 30
delay_seconds = 1.0
max_retries = 4
max_media_mb = 25
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "敏感实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        for seed, qid in zip(config.seeds, ("Q1", "Q9")):
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": seed.keyword, "检索关键词": seed.keyword,
                "国别": seed.country, "所属范围": seed.group,
                "维基词条": seed.keyword, "原文语言代码": "zh-cn", "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
            path = config.data_root / "text" / f"{seed.keyword}.json"
            digest = atomic_replace(
                path,
                (json.dumps({
                    "entity": {"name": seed.keyword, "qid": qid},
                    "source": {"language": "zh-cn", "revision_id": 10},
                    "content": {"html": "<p>正文内容。</p>", "navboxes": []},
                }, ensure_ascii=False) + "\n").encode("utf-8"),
            )
            self.ledger.register_resource(
                resource_key=f"text:zh-cn:{qid}:10", resource_type="text",
                source_url=f"https://example.test/?oldid=10", qid=qid,
                title=seed.keyword, page_id=1, revision_id=10,
                metadata_json=json.dumps({"正文图片列表": []}),
            )
            self.ledger.mark_complete(f"text:zh-cn:{qid}:10", path, digest, 200)

        class FakeLlm:
            def __init__(self):
                self.calls = 0

            def discover(self, *_args, **_kwargs):
                self.calls += 1
                if _args[0]["entity"]["qid"] == "Q9":
                    raise LlmError(
                        "DeepSeek请求失败：HTTP 400 Bad Request："
                        '{"error":{"message":"Content Exists Risk",'
                        '"type":"invalid_request_error"}}',
                        permanent=True,
                    )
                return {"candidates": [{
                    "keyword": "新型坦克", "country": "中国",
                    "group": "武器装备/地面装备",
                }]}

        class FakeWikiCollector:
            crawled = []

            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                self.crawled.extend(seeds)
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        fake_llm = FakeLlm()
        terminal = io.StringIO()
        with (
            patch("discovery.WikiCollector", FakeWikiCollector),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                wiki_config, config, self.ledger, fake_llm,
            ).run(1)

        output = terminal.getvalue()
        self.assertEqual(result["永久放弃"], 1)
        self.assertEqual(result["发现失败"], 0)
        self.assertIn("内容风控拒绝，永久放弃该篇", output)
        self.assertNotIn("尚未完成", output)
        self.assertIn("第1轮关键词发现完成", output)
        self.assertEqual(
            [seed.keyword for seed in FakeWikiCollector.crawled], ["新型坦克"],
        )
        store = DiscoveryStore(self.ledger)
        status = store.connection.execute(
            "SELECT status FROM discovery_articles WHERE qid='Q9'"
        ).fetchone()[0]
        self.assertEqual(status, "aborted")
        self.assertEqual(
            [row["qid"] for row in store.pending_articles()], [],
        )

    def test_growth_analyzes_manually_edited_article_despite_hash_mismatch(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        source_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", source_seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": source_seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(source_seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        original = {
            "entity": {"name": "来源实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {"html": "<p>来源实体装备旧式坦克。</p>", "navboxes": []},
        }
        digest = atomic_replace(
            article_path, (json.dumps(original, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)
        # 人工清洗违禁词后重写文件，文件哈希不再等于采集记录哈希
        article_path.write_text(
            json.dumps({
                "entity": {"name": "来源实体", "qid": "Q1"},
                "source": {"language": "zh-cn", "revision_id": 10},
                "content": {"html": "<p>来源实体装备编辑后坦克。</p>", "navboxes": []},
            }, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": [{
                    "keyword": "编辑后坦克", "country": "中国",
                    "group": "武器装备/地面装备", "evidence": "装备编辑后坦克",
                }]}

        class FakeWikiCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        terminal = io.StringIO()
        with (
            patch("discovery.WikiCollector", FakeWikiCollector),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                wiki_config, config, self.ledger, FakeLlm(),
            ).run(1)

        output = terminal.getvalue()
        self.assertEqual(result["分析正文"], 1)
        self.assertEqual(result["发现失败"], 0)
        self.assertEqual(result["新增关键词"], 1)
        self.assertEqual(
            [seed.keyword for seed in load_config(wiki_config).seeds],
            ["来源实体", "编辑后坦克"],
        )
        self.assertNotIn("哈希", output)
        self.assertEqual(DiscoveryStore(self.ledger).pending_articles(), [])

    def test_growth_with_no_candidate_completes_without_config_change(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        source_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", source_seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": source_seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(source_seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(
            article_path,
            json.dumps({
                "entity": {"name": "来源实体", "qid": "Q1"},
                "content": {"html": "<p>没有新增候选。</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class EmptyLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": []}

        class NoCrawlCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                raise AssertionError("没有候选时不应开始采集")

        before = wiki_config.read_bytes()
        terminal = io.StringIO()
        with (
            patch("discovery.WikiCollector", NoCrawlCollector),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                wiki_config, config, self.ledger, EmptyLlm(),
            ).run(1)

        self.assertEqual(wiki_config.read_bytes(), before)
        self.assertEqual(result["分析正文"], 1)
        self.assertEqual(result["新增关键词"], 0)
        self.assertIn("写入0个", terminal.getvalue())

    def test_growth_resumes_collecting_phase_without_reanalysis(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        seed = Seed("待采集实体", "中国", "武器装备/地面装备")
        append_seeds(wiki_config, [seed], 1)
        config = load_config(wiki_config)
        base_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", base_seed, {
            "实体名称": base_seed.keyword, "检索关键词": base_seed.keyword,
            "国别": base_seed.country, "所属范围": base_seed.group,
            "维基词条": base_seed.keyword, "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(base_seed, "Q1")
        base_path = config.data_root / "text" / "来源实体.json"
        base_digest = atomic_replace(base_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", base_path, base_digest, 200)
        store = DiscoveryStore(self.ledger)
        store.start_round(1, [])
        store.set_round_phase("collecting")

        class NoLlm:
            def discover(self, *_args, **_kwargs):
                raise AssertionError("采集阶段恢复时不应重新调用LLM")

        class FakeCollector:
            crawled = []

            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                self.crawled.extend(seeds)
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        with patch("discovery.WikiCollector", FakeCollector):
            result = GrowthRunner(
                wiki_config, config, self.ledger, NoLlm(),
            ).run(1)

        self.assertEqual(FakeCollector.crawled, [seed])
        self.assertEqual(result["轮次"], 1)
        self.assertIsNone(DiscoveryStore(self.ledger).active_round())

    def test_growth_collects_uncollected_seeds_outside_active_round(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "基础新种子"
country = "中国"
group = "武器装备/地面装备"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "轮内新种子"
country = "中国"
group = "武器装备/地面装备"

# LLM增量发现 / 第2轮

[[seeds]]
keyword = "活跃轮种子"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        source_seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", source_seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": source_seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(source_seed, "Q1")
        text_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, digest, 200)
        DiscoveryStore(self.ledger).start_round(2, [])

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                raise AssertionError("活跃轮快照为空，不应调用LLM")

        class FakeCollector:
            crawled = []

            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                self.crawled.extend(seeds)
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        with patch("discovery.WikiCollector", FakeCollector):
            result = GrowthRunner(
                wiki_config, config, self.ledger, FakeLlm(),
            ).run(2)

        # 基础区与已结束轮次区间的手工种子由开头补采；活跃轮种子由本轮统一采集
        self.assertEqual(
            [seed.keyword for seed in FakeCollector.crawled],
            ["基础新种子", "轮内新种子", "活跃轮种子"],
        )
        self.assertEqual(result["轮次"], 1)
        self.assertEqual(result["爬取失败"], 0)

    def test_growth_pending_seed_collection_failure_is_counted(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "新种子"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                raise AssertionError("不应调用LLM")

        class FailingCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                return {"新增正文": 0, "新增图片": 0, "失败": 1}

        with patch("discovery.WikiCollector", FailingCollector):
            result = GrowthRunner(
                wiki_config, config, self.ledger, FakeLlm(),
            ).run(1)

        self.assertEqual(result["爬取失败"], 1)

    def test_crawl_keeps_entity_by_entity_text_then_image_order(self) -> None:
        seeds = (
            Seed("实体A", "通用", "战略、条令与战术/军事战略"),
            Seed("实体B", "通用", "战略、条令与战术/军事战略"),
        )
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": seeds, "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        events = []

        def record_resolution(seed):
            qid = {"实体A": "Q1", "实体B": "Q2"}[seed.keyword]
            events.append((qid, "resolve"))
            return qid, {
                "实体名称": seed.keyword, "检索关键词": seed.keyword,
                "维基词条": seed.keyword, "国别": seed.country, "所属范围": seed.group,
                "原文语言代码": "zh-cn",
            }

        collector._resolve_seed = record_resolution
        collector._fetch_revisions_batch = lambda _language, _titles: {}
        collector._collect_one_text = lambda qid, _metadata, _page=None: (
            events.append((qid, "text")) or "新增正文"
        )
        collector._collect_one_image = lambda qid, _metadata: (
            events.append((qid, "image")) or {"新增图片": 1, "跳过": 0}
        )

        result = collector.crawl(None)

        self.assertEqual(events, [
            ("Q1", "resolve"), ("Q2", "resolve"),
            ("Q1", "text"), ("Q1", "image"),
            ("Q2", "text"), ("Q2", "image"),
        ])
        self.assertEqual(result["失败"], 0)

    def test_crawl_directly_skips_fully_collected_cached_entity(self) -> None:
        seed = Seed("已完成实体", "中国", "兵力与军事组织/军队、军种与兵种")
        metadata = {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group,
            "维基词条": seed.keyword, "原文语言代码": "zh-cn", "实体标识": "Q1",
        }
        self.ledger.upsert_entity("Q1", seed, metadata)
        self.ledger.record_resolution(seed, "Q1")

        text_path = self.root / "text" / "已完成实体.json"
        text_digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title=seed.keyword,
            page_id=1, revision_id=10, metadata_json="{}",
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, text_digest, 200)

        image_path = self.root / "img" / "已完成实体.png"
        image_digest = atomic_replace(image_path, b"png")
        image_key = "image:Q1:File:Done.png"
        self.ledger.add_media_candidates("Q1", ["File:Done.png"])
        self.ledger.register_resource(
            resource_key=image_key, resource_type="image",
            source_url="https://example.test/File:Done.png", qid="Q1", title=seed.keyword,
            page_id=2, revision_id=None, metadata_json="{}",
        )
        self.ledger.mark_complete(image_key, image_path, image_digest, 200)
        self.ledger.select_media("Q1", "File:Done.png", image_key)

        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": (seed,), "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        collector._collect_one_text = lambda *_args: self.fail("不应再次采集正文")
        collector._collect_one_image = lambda *_args: self.fail("不应再次采集图片")

        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl(None)

        output = terminal.getvalue()
        # A51修订：可用缓存命中的完成实体静默跳过，只打一行汇总标记
        self.assertNotIn("读取缓存", output)
        self.assertNotIn("已完成，跳过", output)
        self.assertNotIn("[1/1", output)
        self.assertIn("解析静默跳过1个（重复QID 0、已完成 1、已知无此词条 0），待爬正文 0", output)
        self.assertNotIn("采集正文", output)
        self.assertNotIn("采集图片", output)
        self.assertEqual(result["跳过正文"], 1)
        self.assertEqual(result["跳过图片"], 1)
        self.assertEqual(result["失败"], 0)

    def test_cached_duplicate_qid_seed_is_silent_on_resume(self) -> None:
        # A51修订：两个缓存命中的别名种子指向同一已完成QID时，续爬不逐条
        # 打印，只输出一行汇总（重复QID 1、已完成 1）。
        seeds = [
            Seed("已完成实体", "中国", "兵力与军事组织/军队、军种与兵种"),
            Seed("别名种子", "中国", "兵力与军事组织/军队、军种与兵种"),
        ]
        metadata = {
            "实体名称": "已完成实体", "检索关键词": "已完成实体",
            "国别": "中国", "所属范围": "兵力与军事组织/军队、军种与兵种",
            "维基词条": "已完成实体", "原文语言代码": "zh-cn", "实体标识": "Q1",
        }
        self.ledger.upsert_entity("Q1", seeds[0], metadata)
        for seed in seeds:
            self.ledger.record_resolution(seed, "Q1")

        text_path = self.root / "text" / "已完成实体.json"
        text_digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1",
            title=seeds[0].keyword, page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}, ensure_ascii=False),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, text_digest, 200)

        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": tuple(seeds), "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        collector._collect_one_text = lambda *_args: self.fail("不应重新采集正文")
        collector._collect_one_image = lambda *_args: self.fail("不应重新采集图片")

        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl(None)

        output = terminal.getvalue()
        self.assertNotIn("[1/2", output)
        self.assertNotIn("[2/2", output)
        self.assertIn("解析静默跳过2个（重复QID 1、已完成 1、已知无此词条 0），待爬正文 0", output)
        self.assertEqual(result["QID重复"], 1)
        self.assertEqual(result["跳过正文"], 1)
        self.assertEqual(result["跳过图片"], 1)
        self.assertEqual(result["失败"], 0)

    def test_mark_unresolvable_roundtrip(self) -> None:
        self.ledger.mark_unresolvable("幽灵A")
        self.ledger.mark_unresolvable("幽灵A")  # 幂等
        self.ledger.mark_unresolvable("幽灵B")
        self.assertEqual(
            self.ledger.unresolvable_keywords(), {"幽灵A", "幽灵B"},
        )

    def test_known_unresolvable_seed_skips_network_on_resume(self) -> None:
        # A55：已记录"Wiki无此词条"的关键词断点续爬直接跳过，不再发搜索请求
        seed = Seed("幽灵词条", "中国", "兵力与军事组织/军队、军种与兵种")
        self.ledger.mark_unresolvable(seed.keyword)
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": (seed,), "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        collector._resolve_seed = lambda *_args: self.fail("不应发起搜索/解析")
        collector._collect_one_text = lambda *_args: self.fail("不应采集正文")
        collector._collect_one_image = lambda *_args: self.fail("不应采集图片")

        unresolvable = []
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl_seeds([seed], unresolvable)

        self.assertEqual(unresolvable, ["幽灵词条"])
        self.assertEqual(result["失败"], 0)
        output = terminal.getvalue()
        self.assertNotIn("搜索词条", output)
        self.assertIn(
            "解析静默跳过1个（重复QID 0、已完成 0、已知无此词条 1），待爬正文 0",
            output,
        )

    def test_crawl_keeps_manually_edited_text_without_redownload(self) -> None:
        seed = Seed("已完成实体", "中国", "兵力与军事组织/军队、军种与兵种")
        metadata = {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group,
            "维基词条": seed.keyword, "原文语言代码": "zh-cn", "实体标识": "Q1",
        }
        self.ledger.upsert_entity("Q1", seed, metadata)
        self.ledger.record_resolution(seed, "Q1")

        text_path = self.root / "text" / "已完成实体.json"
        text_digest = atomic_replace(text_path, b"{}")
        text_key = "text:zh-cn:Q1:10"
        self.ledger.register_resource(
            resource_key=text_key, resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title=seed.keyword,
            page_id=1, revision_id=10, metadata_json="{}",
        )
        self.ledger.mark_complete(text_key, text_path, text_digest, 200)

        image_path = self.root / "img" / "已完成实体.png"
        image_digest = atomic_replace(image_path, b"png")
        image_key = "image:Q1:File:Done.png"
        self.ledger.add_media_candidates("Q1", ["File:Done.png"])
        self.ledger.register_resource(
            resource_key=image_key, resource_type="image",
            source_url="https://example.test/File:Done.png", qid="Q1", title=seed.keyword,
            page_id=2, revision_id=None, metadata_json="{}",
        )
        self.ledger.mark_complete(image_key, image_path, image_digest, 200)
        self.ledger.select_media("Q1", "File:Done.png", image_key)

        edited = "{\"content\": \"人工清洗后的正文\"}".encode("utf-8")
        text_path.write_bytes(edited)

        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": (seed,), "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        collector._collect_one_text = lambda *_args: self.fail("不应重新下载正文")
        collector._collect_one_image = lambda *_args: self.fail("不应重新下载图片")

        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl(None)

        self.assertEqual(text_path.read_bytes(), edited)
        self.assertNotIn("已完成，跳过", terminal.getvalue())
        self.assertIn("解析静默跳过1个（重复QID 0、已完成 1、已知无此词条 0），待爬正文 0", terminal.getvalue())
        self.assertEqual(result["跳过正文"], 1)
        self.assertEqual(result["跳过图片"], 1)
        self.assertEqual(result["失败"], 0)

    def test_completed_text_check_preserves_saved_metadata(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda *_args, **_kwargs: ({"query": {"pages": [{
                "pageid": 1, "title": "测试实体",
                "revisions": [{"revid": 10, "timestamp": "2026-08-17T00:00:00Z",
                               "sha1": "wiki-sha1"}],
            }]}}, 200)
        )})()
        saved_metadata = json.dumps({
            "正文语言代码": "zh-cn",
            "正文图片列表": [{"title": "File:Done.png", "caption": ""}],
        }, ensure_ascii=False)
        text_path = self.root / "text" / "测试实体.json"
        text_digest = atomic_replace(text_path, b"{}")
        key = "text:zh-cn:Q1:10"
        self.ledger.register_resource(
            resource_key=key, resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="测试实体",
            page_id=1, revision_id=10, metadata_json=saved_metadata,
        )
        self.ledger.mark_complete(key, text_path, text_digest, 200)

        outcome = collector._collect_one_text("Q1", {
            "实体名称": "测试实体", "实体标识": "Q1", "检索关键词": "测试实体",
            "国别": "中国", "维基词条": "测试实体", "原文语言代码": "zh-cn",
        })

        row = self.ledger.connection.execute(
            "SELECT metadata_json FROM resources WHERE resource_key=?", (key,)
        ).fetchone()
        self.assertEqual(outcome, "跳过")
        self.assertEqual(row["metadata_json"], saved_metadata)

    def test_legacy_image_list_fails_with_actionable_error(self) -> None:
        text_path = self.root / "text" / "旧格式.json"
        text_digest = atomic_replace(text_path, b"{}")
        key = "text:zh-cn:Q1:10"
        self.ledger.register_resource(
            resource_key=key, resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="旧格式",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({
                "正文语言代码": "zh-cn",
                "正文图片列表": ["File:Old_Flag.svg"],
            }, ensure_ascii=False),
        )
        self.ledger.mark_complete(key, text_path, text_digest, 200)
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger

        with self.assertRaisesRegex(DataError, "旧格式"):
            collector._collect_one_image("Q1", {})

    def test_crawl_skips_two_keywords_resolving_to_same_qid(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": (Seed("艾布拉姆斯", "美国", "武器装备/地面装备"),
                      Seed("M1 Abrams", "美国", "武器装备/地面装备")),
            "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger
        collector._resolve_seed = lambda seed: ("Q173684", {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group,
            "维基词条": "M1艾布拉姆斯主战坦克",
            "原文语言代码": "zh-cn", "实体标识": "Q173684",
        })
        collected = []
        collector._fetch_revisions_batch = lambda _language, _titles: {}
        collector._collect_one_text = (
            lambda qid, _metadata, _page=None: collected.append(qid) or "新增正文"
        )
        collector._collect_one_image = lambda _qid, _metadata: {"新增图片": 1, "跳过": 0}

        result = collector.crawl(None)

        self.assertEqual(collected, ["Q173684"])
        self.assertEqual(result["QID重复"], 1)
        self.assertEqual(self.ledger.resolution_count(), 2)

    def test_print_status_shows_resolved_and_unresolved(self) -> None:
        seeds = [
            Seed("已解析实体", "中国", "兵力与军事组织/军队、军种与兵种"),
            Seed("未解析候选", "美国", "武器装备/地面装备"),
        ]
        config = type("Config", (), {
            "seeds": tuple(seeds),
            "data_root": self.root / "data" / "wiki",
        })()
        self.ledger.record_resolution(seeds[0], "Q1")
        terminal = io.StringIO()
        with redirect_stdout(terminal):
            print_status(config, self.ledger)
        output = terminal.getvalue()
        self.assertIn("配置关键词：2", output)
        self.assertIn("已解析关键词：1", output)
        self.assertIn("已知无此词条：0", output)
        self.assertIn("未解析关键词：1", output)
        self.assertNotIn("待统一采集解析", output)

    def test_print_status_separates_known_no_page(self) -> None:
        seeds = [
            Seed("已解析实体", "中国", "兵力与军事组织/军队、军种与兵种"),
            Seed("无此词条候选", "美国", "武器装备/地面装备"),
            Seed("真未解析候选", "中国", "武器装备/地面装备"),
        ]
        config = type("Config", (), {
            "seeds": tuple(seeds),
            "data_root": self.root / "data" / "wiki",
        })()
        self.ledger.record_resolution(seeds[0], "Q1")
        self.ledger.mark_unresolvable("无此词条候选")
        terminal = io.StringIO()
        with redirect_stdout(terminal):
            print_status(config, self.ledger)
        output = terminal.getvalue()
        self.assertIn("已知无此词条：1", output)
        self.assertIn("未解析关键词：1", output)

    def test_revisions_fetch_is_batched_and_chunked(self) -> None:
        collector = object.__new__(WikiCollector)
        calls = []

        def fake_get_json(url, params=None):
            calls.append(params["titles"])
            titles = params["titles"].split("|")
            pages = [
                {
                    "pageid": idx + 1, "title": title,
                    "revisions": [{"revid": idx + 1,
                                   "timestamp": "2026-08-17T00:00:00Z", "sha1": "sha"}],
                }
                for idx, title in enumerate(titles)
            ]
            return {"query": {"pages": pages}}, 200

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()

        titles = [f"标题{i}" for i in range(120)]
        found = collector._fetch_revisions_batch("zh-cn", titles)

        self.assertEqual(len(calls), 3)
        self.assertEqual(len(calls[0].split("|")), 50)
        self.assertEqual(len(calls[1].split("|")), 50)
        self.assertEqual(len(calls[2].split("|")), 20)
        self.assertEqual(len(found), 120)
        self.assertEqual(found["标题7"]["revisions"][0]["revid"], 8)

    def test_revisions_batch_maps_redirects(self) -> None:
        collector = object.__new__(WikiCollector)

        def fake_get_json(url, params=None):
            return {"query": {
                "redirects": [{"from": "旧标题", "to": "目标标题"}],
                "pages": [{
                    "pageid": 9, "title": "目标标题",
                    "revisions": [{"revid": 42,
                                   "timestamp": "2026-08-17T00:00:00Z", "sha1": "sha"}],
                }],
            }}, 200

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()

        found = collector._fetch_revisions_batch("zh-cn", ["旧标题"])

        self.assertEqual(found["旧标题"]["revisions"][0]["revid"], 42)

    def test_search_ranking_prefers_exact_match(self) -> None:
        results = [
            {"id": "Q1", "label": "M1", "match": {"text": "M1"},
             "_language_rank": 0, "_result_rank": 0},
            {"id": "Q2", "label": "M1 Abrams", "match": {"text": "艾布拉姆斯"},
             "_language_rank": 0, "_result_rank": 1},
        ]
        ranked = rank_search_results("艾布拉姆斯", results)
        self.assertEqual(ranked[0]["id"], "Q2")

    def test_keyword_search_stops_after_chinese_hits(self) -> None:
        collector = object.__new__(WikiCollector)
        calls = []

        def fake_get_json(url, _params=None):
            calls.append(url)
            title = "美国陆军" if url == ZH_API else "United States Army"
            return ({"query": {"pages": [{
                "pageid": 1, "index": 1, "title": title,
                "pageprops": {"wikibase_item": "Q9212"},
            }]}}, 200)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()

        candidates = collector._search_keyword("United States Army")

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["id"], "Q9212")
        self.assertEqual(candidates[0]["_titles"], {"zh-cn": "美国陆军"})
        self.assertEqual(calls, [ZH_API])

    def test_chinese_search_hit_resolves_without_wikidata(self) -> None:
        seed = Seed("美国陆军", "美国", "兵力与军事组织/军队、军种与兵种")
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "Q9212", "_titles": {
                "zh-cn": "美国陆军", "en": "United States Army",
            },
        }]
        collector.http = type("NoNetwork", (), {"get_json": staticmethod(
            lambda *_args, **_kwargs: self.fail("中文命中不应请求Wikidata")
        )})()

        qid, metadata = collector._resolve_seed(seed)

        self.assertEqual(qid, "Q9212")
        self.assertEqual(metadata["原文语言代码"], "zh-cn")
        self.assertEqual(metadata["维基词条"], "美国陆军")

    def test_english_only_hit_confirms_only_selected_qid(self) -> None:
        seed = Seed("English entity", "美国", "武器装备/地面装备")
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "Q9", "_titles": {"en": "English entity"},
        }]
        calls = []

        def fake_get_json(url, params=None):
            calls.append((url, params))
            return ({"entities": {"Q9": {"sitelinks": {
                "zhwiki": {"title": "中文实体"},
                "enwiki": {"title": "English entity"},
            }}}}, 200)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()

        qid, metadata = collector._resolve_seed(seed)

        self.assertEqual(qid, "Q9")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], WIKIDATA_API)
        self.assertEqual(calls[0][1]["ids"], "Q9")
        self.assertNotIn("|", calls[0][1]["ids"])
        self.assertEqual(metadata["原文语言代码"], "zh-cn")
        self.assertEqual(metadata["维基词条"], "中文实体")

    def test_english_hit_survives_optional_wikidata_failure(self) -> None:
        seed = Seed("English entity", "美国", "武器装备/地面装备")
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "Q9", "_titles": {"en": "English entity"},
        }]
        collector.http = type("FailedWikidata", (), {"get_json": staticmethod(
            lambda *_args, **_kwargs: (_ for _ in ()).throw(NetworkError("temporary failure"))
        )})()

        terminal = io.StringIO()
        with redirect_stderr(terminal):
            qid, metadata = collector._resolve_seed(seed)

        self.assertEqual(qid, "Q9")
        self.assertEqual(metadata["原文语言代码"], "en")
        self.assertEqual(metadata["维基词条"], "English entity")
        self.assertIn("使用英文Wikipedia结果", terminal.getvalue())

    def test_wikidata_fallback_skipped_for_strong_zh_match(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "Q1", "_titles": {"zh-cn": "合成（军事）"},
        }]
        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda *_args, **_kwargs: self.fail("不应请求Wikidata")
        )})()
        seed = Seed("合成旅", "中国", "兵力与军事组织/兵力编制与部署")
        qid, metadata = collector._resolve_seed(seed)
        self.assertEqual(qid, "Q1")
        self.assertEqual(metadata["维基词条"], "合成（军事）")
        self.assertEqual(metadata["原文语言代码"], "zh-cn")

    def test_wikidata_fallback_switches_to_en_for_missing_zh(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "QOLD", "_titles": {"zh-cn": "军事战术列表"},
        }]
        calls = []

        def fake_get_json(url, params=None):
            calls.append(params)
            if params["action"] == "wbsearchentities":
                return ({"search": [{
                    "id": "QNEW", "label": "步兵小队战术", "aliases": [],
                    "description": "",
                }]}, 200)
            if params["action"] == "wbgetentities":
                return ({"entities": {"QNEW": {"sitelinks": {
                    "enwiki": {"title": "Individual movement techniques"},
                }}}}, 200)
            raise AssertionError(params)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        seed = Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法")
        qid, metadata = collector._resolve_seed(seed)
        self.assertEqual(qid, "QNEW")
        self.assertEqual(metadata["维基词条"], "Individual movement techniques")
        self.assertEqual(metadata["原文语言代码"], "en")
        self.assertEqual([call["action"] for call in calls], [
            "wbsearchentities", "wbgetentities",
        ])

    def test_wikidata_fallback_keeps_zh_when_entity_has_zhwiki(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "QOLD", "_titles": {"zh-cn": "军事战术列表"},
        }]

        def fake_get_json(url, params=None):
            if params["action"] == "wbsearchentities":
                return ({"search": [{
                    "id": "QNEW", "label": "步兵小队战术", "aliases": [],
                    "description": "",
                }]}, 200)
            if params["action"] == "wbgetentities":
                return ({"entities": {"QNEW": {"sitelinks": {
                    "zhwiki": {"title": "步兵小队战术"},
                    "enwiki": {"title": "Individual movement techniques"},
                }}}}, 200)
            raise AssertionError(params)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        seed = Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法")
        qid, metadata = collector._resolve_seed(seed)
        self.assertEqual(qid, "QOLD")
        self.assertEqual(metadata["维基词条"], "军事战术列表")
        self.assertEqual(metadata["原文语言代码"], "zh-cn")

    def test_wikidata_fallback_keeps_zh_without_entity(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "QOLD", "_titles": {"zh-cn": "军事战术列表"},
        }]

        def fake_get_json(url, params=None):
            if params["action"] == "wbsearchentities":
                return ({"search": []}, 200)
            raise AssertionError(params)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        seed = Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法")
        qid, metadata = collector._resolve_seed(seed)
        self.assertEqual(qid, "QOLD")
        self.assertEqual(metadata["原文语言代码"], "zh-cn")

    def test_wikidata_fallback_ignores_unrelated_candidate(self) -> None:
        # A34：Wikidata反查仅在精确匹配或相似度≥0.8时采纳；
        # 无达标候选时保持原中文结果，不把首个搜索结果当兜底QID。
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector._search_keyword = lambda _keyword: [{
            "id": "QOLD", "_titles": {"zh-cn": "军事战术列表"},
        }]
        calls = []

        def fake_get_json(url, params=None):
            calls.append(params)
            if params["action"] == "wbsearchentities":
                return ({"search": [{
                    "id": "QWRONG", "label": "完全无关的另一个概念",
                    "aliases": [], "description": "",
                }]}, 200)
            raise AssertionError(params)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        seed = Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法")
        qid, metadata = collector._resolve_seed(seed)
        self.assertEqual(qid, "QOLD")
        self.assertEqual(metadata["维基词条"], "军事战术列表")
        self.assertEqual([call["action"] for call in calls], ["wbsearchentities"])

    def test_resolved_keyword_uses_cache_without_searching_again(self) -> None:
        seed = Seed("测试关键词", "通用", "战略、条令与战术/军事战略")
        metadata = {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group, "维基词条": "测试词条",
            "维基站点": "zhwiki", "原文语言代码": "zh-cn", "实体标识": "Q9",
        }
        self.ledger.upsert_entity("Q9", seed, metadata)
        self.ledger.record_resolution(seed, "Q9")
        collector = object.__new__(WikiCollector)
        collector.ledger = self.ledger
        collector.http = type("NoNetwork", (), {
            "get_json": staticmethod(lambda *_args, **_kwargs: self.fail("不应重新搜索")),
        })()

        qid, cached = collector._resolve_seed(seed)

        self.assertEqual(qid, "Q9")
        self.assertEqual(cached["维基词条"], "测试词条")
        self.assertEqual(cached["国别"], "通用")
        row = self.ledger.connection.execute(
            "SELECT seed_country,seed_group FROM seed_resolutions WHERE keyword=?",
            (seed.keyword,),
        ).fetchone()
        self.assertEqual((row["seed_country"], row["seed_group"]), (seed.country, seed.group))

    def test_source_selection_prefers_chinese_and_falls_back_to_english(self) -> None:
        both = {"sitelinks": {
            "zhwiki": {"title": "中文词条"}, "enwiki": {"title": "English article"},
        }}
        english_only = {"sitelinks": {"enwiki": {"title": "English article"}}}
        self.assertEqual(select_wiki_sitelink(both), ("zh-cn", "中文词条"))
        self.assertEqual(select_wiki_sitelink(english_only), ("en", "English article"))
        with self.assertRaisesRegex(RuntimeError, "既没有中文维基词条，也没有英文维基词条"):
            select_wiki_sitelink({"sitelinks": {}})

    def test_ledger_text_accepts_manual_edits_and_images_keep_hash_check(self) -> None:
        seed = Seed("测试实体", "通用", "战略、条令与战术/军事战略")
        metadata = {
            "实体名称": "测试实体", "检索关键词": "测试实体",
            "国别": "通用", "维基词条": "测试实体", "原文语言代码": "zh-cn",
        }
        self.assertTrue(self.ledger.upsert_entity("Q1", seed, metadata))
        self.assertFalse(self.ledger.upsert_entity("Q1", seed, metadata))
        text_key = "text:zh-cn:Q1:10"
        self.ledger.register_resource(
            resource_key=text_key, resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="测试实体",
            page_id=1, revision_id=10, metadata_json="{}",
        )
        path = self.root / "text" / "测试实体.json"
        digest = atomic_replace(path, b'{"content":"test"}')
        self.ledger.mark_complete(text_key, path, digest, 200)
        self.assertTrue(self.ledger.is_complete(text_key))
        self.assertEqual(self.ledger.completed_text_count("zh-cn"), 1)
        self.assertEqual(self.ledger.completed_text_count("en"), 0)
        # 人工修改正文（仍是合法JSON的正文文件）：仍视为完成，哈希与元数据摘要重新登记
        path.write_text(
            json.dumps({
                "schema_version": 3,
                "entity": {"name": "测试实体", "qid": "Q1"},
                "content": {"html": "<p>人工清洗后的正文</p>", "navboxes": []},
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        self.assertTrue(self.ledger.is_complete(text_key))
        row = self.ledger.connection.execute(
            "SELECT sha256,metadata_json,status FROM resources WHERE resource_key=?",
            (text_key,),
        ).fetchone()
        self.assertEqual(row["status"], "completed")
        self.assertEqual(row["sha256"], sha256_file(path))
        self.assertEqual(json.loads(row["metadata_json"])["正文文件哈希"], sha256_file(path))
        # 文件存在但连JSON对象都读不出来：不是“人工修改”而是损坏，置回pending重采
        path.write_text("被截断的正文", encoding="utf-8")
        self.assertFalse(self.ledger.is_complete(text_key))
        self.assertEqual(
            self.ledger.connection.execute(
                "SELECT status FROM resources WHERE resource_key=?", (text_key,)
            ).fetchone()["status"],
            "pending",
        )
        # 正文文件缺失：仍重新下载（断点续爬）
        path.unlink()
        self.assertFalse(self.ledger.is_complete(text_key))
        self.assertEqual(
            self.ledger.connection.execute(
                "SELECT status FROM resources WHERE resource_key=?", (text_key,)
            ).fetchone()["status"],
            "pending",
        )
        # 图片仍按哈希校验：内容变化即失效
        image_key = "image:Q1:File:Done.png"
        image_path = self.root / "img" / "测试实体.png"
        image_digest = atomic_replace(image_path, b"png")
        self.ledger.register_resource(
            resource_key=image_key, resource_type="image",
            source_url="https://example.test/File:Done.png", qid="Q1", title="测试实体",
            page_id=2, revision_id=None, metadata_json="{}",
        )
        self.ledger.mark_complete(image_key, image_path, image_digest, 200)
        self.assertTrue(self.ledger.is_complete(image_key))
        image_path.write_bytes("修改过的图片".encode("utf-8"))
        self.assertFalse(self.ledger.is_complete(image_key))

    def test_ledger_stats_by_group(self) -> None:
        def complete_entity(qid, keyword, group):
            seed = Seed(keyword, "中国", group)
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": keyword, "检索关键词": keyword, "国别": "中国",
                "所属范围": group, "维基词条": keyword, "原文语言代码": "zh-cn",
                "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
            text_path = self.root / "text" / f"{keyword}.json"
            digest = atomic_replace(text_path, b"{}")
            self.ledger.register_resource(
                resource_key=f"text:zh-cn:{qid}:10", resource_type="text",
                source_url="https://example.test/?oldid=10", qid=qid, title=keyword,
                page_id=1, revision_id=10,
                metadata_json=json.dumps({"正文图片列表": []}),
            )
            self.ledger.mark_complete(f"text:zh-cn:{qid}:10", text_path, digest, 200)

        complete_entity("Q1", "地面装备甲", "武器装备/地面装备")
        complete_entity("Q2", "组织单位乙", "兵力与军事组织/军队、军种与兵种")
        image_path = self.root / "img" / "地面装备甲.png"
        image_digest = atomic_replace(image_path, b"png")
        image_key = "image:Q1:File:A.png"
        self.ledger.add_media_candidates("Q1", ["File:A.png"])
        self.ledger.register_resource(
            resource_key=image_key, resource_type="image",
            source_url="https://example.test/File:A.png", qid="Q1", title="地面装备甲",
            page_id=2, revision_id=None, metadata_json="{}",
        )
        self.ledger.mark_complete(image_key, image_path, image_digest, 200)
        self.ledger.select_media("Q1", "File:A.png", image_key)

        stats = self.ledger.stats_by_group()
        self.assertEqual(
            stats["武器装备/地面装备"],
            {"实体": 1, "正文": 1, "图片": 1, "已解析": 1},
        )
        self.assertEqual(
            stats["兵力与军事组织/军队、军种与兵种"],
            {"实体": 1, "正文": 1, "图片": 0, "已解析": 1},
        )
        self.assertNotIn("战场环境/陆地战场环境", stats)

    def test_status_group_stats_shows_domain_subtotals(self) -> None:
        config = Config(
            data_root=self.root / "data",
            db_path=self.root / "state" / "wiki.sqlite3",
            user_agent="MMKG-Test", timeout_seconds=30, delay_seconds=0.0,
            max_retries=1, max_media_bytes=1024, thumbnail_width=100,
            seeds=(
                Seed("组织甲", "中国", "兵力与军事组织/军队、军种与兵种"),
                Seed("组织乙", "中国", "兵力与军事组织/部队与作战单位"),
                Seed("装备丙", "中国", "武器装备/地面装备"),
            ),
        )
        for keyword, qid, group in (
            ("组织甲", "Q1", "兵力与军事组织/军队、军种与兵种"),
            ("装备丙", "Q2", "武器装备/地面装备"),
        ):
            seed = Seed(keyword, "中国", group)
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": keyword, "检索关键词": keyword, "国别": "中国",
                "所属范围": group, "维基词条": keyword, "原文语言代码": "zh-cn",
                "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
        text_path = config.data_root / "text" / "组织甲.json"
        digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="组织甲",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, digest, 200)

        terminal = io.StringIO()
        with redirect_stdout(terminal):
            print_group_stats(config, self.ledger)

        output = terminal.getvalue()
        self.assertIn(
            "-- 兵力与军事组织 -- 小计：关键词2 已解析1 实体1 正文1 图片0",
            output,
        )
        self.assertIn(
            "-- 武器装备 -- 小计：关键词1 已解析1 实体1 正文0 图片0",
            output,
        )

    def test_discovery_auto_drops_unfixable_candidates(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        article = {
            "entity": {"name": "来源实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {"html": "<p>来源实体装备新型坦克。</p>", "navboxes": []},
        }
        digest = atomic_replace(
            article_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": [
                    {
                        "keyword": "潜水艇", "country": "中国",
                        "group": "军事行动与事件/战争",
                    },
                ]}

            def reclassify(self, rejected):
                return {"candidates": []}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        runner.verbose = True  # 拒绝明细（含被删候选名）在 --verbose 下打印
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            stats = runner._discover_round(1, runner.store.pending_articles())

        self.assertEqual([seed.keyword for seed in load_config(wiki_config).seeds], ["来源实体"])
        self.assertEqual(stats["候选无效"], 1)
        output = terminal.getvalue()
        self.assertIn("本地校验拒绝1个候选", output)
        self.assertIn("自动删除1个", output)
        self.assertIn("潜水艇", output)
        self.assertIn("写入0个", output)

    def test_remove_seed_removes_matching_blocks(self) -> None:
        path = self.root / "wiki.toml"
        path.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "基础甲"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "基础乙"
country = "通用"
group = "武器装备/地面装备"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "轮内甲"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        self.assertTrue(remove_seed(path, "轮内甲"))
        self.assertEqual(
            [seed.keyword for seed in load_config(path).seeds],
            ["基础甲", "基础乙"],
        )
        self.assertEqual(seeds_for_round(path, 1), [])
        self.assertIn("# LLM增量发现 / 第1轮", path.read_text(encoding="utf-8"))
        self.assertFalse(remove_seed(path, "不存在的关键词"))

    def test_remove_seed_keeps_round_header_and_base_seeds(self) -> None:
        # 删除某轮最后一个种子时必须保留轮次头（A33轮次头保留，否则轮号回退）；
        # only_rounds=True（自动清理口径，A43）不得越过轮次头删基础区手工种子。
        path = self.root / "wiki.toml"
        path.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "手工种子"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "轮一甲"
country = "中国"
group = "武器装备/地面装备"

[[seeds]]
keyword = "轮一乙"
country = "通用"
group = "武器装备/地面装备"

# LLM增量发现 / 第2轮

[[seeds]]
keyword = "轮二甲"
country = "美国"
group = "武器装备/航空装备"
""",
            encoding="utf-8",
        )
        self.assertTrue(remove_seed(path, "轮一乙"))
        text = path.read_text(encoding="utf-8")
        self.assertIn("# LLM增量发现 / 第1轮", text)
        self.assertIn("# LLM增量发现 / 第2轮", text)
        self.assertEqual(
            [seed.keyword for seed in seeds_for_round(path, 1)], ["轮一甲"],
        )
        self.assertEqual(
            [seed.keyword for seed in seeds_for_round(path, 2)], ["轮二甲"],
        )
        self.assertEqual(next_growth_round(path), 3)
        # 自动清理口径：基础区的手工种子不受影响
        self.assertFalse(remove_seed(path, "手工种子", only_rounds=True))
        self.assertTrue(remove_seed(path, "轮一甲", only_rounds=True))
        self.assertEqual(
            [seed.keyword for seed in load_config(path).seeds],
            ["手工种子", "轮二甲"],
        )
        self.assertEqual(
            seeds_for_round(path, 1), [],
        )
        self.assertIn("# LLM增量发现 / 第1轮", path.read_text(encoding="utf-8"))
        # 显式调用（only_rounds=False）保留全文件匹配语义，可以删基础区
        self.assertTrue(remove_seed(path, "手工种子"))
        self.assertEqual(
            [seed.keyword for seed in load_config(path).seeds], ["轮二甲"],
        )

    def test_growth_discards_irrelevant_article_and_cleans_up(self) -> None:
        # 自动删除只作用于轮次区间内的LLM种子；基础区的手工种子必须保留（A43）。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "手工种子"
country = "中国"
group = "武器装备/地面装备"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "无关词条"
country = "中国"
group = "武器装备/地面装备"

[[seeds]]
keyword = "正常实体"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = next(item for item in config.seeds if item.keyword == "无关词条")
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "无关词条", "检索关键词": "无关词条", "国别": "中国",
            "所属范围": seed.group, "维基词条": "无关词条",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        # 该QID还有一个解析别名落在基础区：整表匹配会把这条手工种子一起删掉。
        self.ledger.record_resolution(
            Seed("手工种子", "中国", "武器装备/地面装备"), "Q1",
        )
        text_path = config.data_root / "text" / "无关词条.json"
        article = {
            "entity": {"name": "无关词条", "keyword": "无关词条", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {"html": "<p>他是一位英国诗人。</p>", "navboxes": []},
        }
        digest = atomic_replace(
            text_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="无关词条",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, digest, 200)
        image_path = config.data_root / "img" / "无关词条.jpg"
        image_digest = atomic_replace(image_path, b"jpg")
        image_key = "image:Q1:File:Portrait.jpg"
        self.ledger.add_media_candidates("Q1", ["File:Portrait.jpg"])
        self.ledger.register_resource(
            resource_key=image_key, resource_type="image",
            source_url="https://example.test/File:Portrait.jpg", qid="Q1",
            title="无关词条", page_id=2, revision_id=None,
            metadata_json=json.dumps({
                "实体名称": "无关词条", "实体标识": "Q1",
                "正文原文语言代码": "zh-cn", "许可证": "Public domain",
            }, ensure_ascii=False),
        )
        self.ledger.mark_complete(image_key, image_path, image_digest, 200)
        self.ledger.select_media("Q1", "File:Portrait.jpg", image_key)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"relevant": False}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            stats = runner._discover_round(1, runner.store.pending_articles())

        self.assertEqual(stats["无关词条删除"], 1)
        self.assertEqual(stats["分析正文"], 1)
        self.assertEqual(stats["候选无效"], 0)
        self.assertEqual(
            [seed.keyword for seed in load_config(wiki_config).seeds],
            ["手工种子", "正常实体"],
        )
        self.assertFalse(text_path.exists())
        self.assertFalse(image_path.exists())
        self.assertIsNone(self.ledger.entity("Q1"))
        self.assertEqual(
            self.ledger.connection.execute(
                "SELECT COUNT(*) FROM resources WHERE qid='Q1'"
            ).fetchone()[0],
            0,
        )
        self.assertEqual(
            self.ledger.connection.execute(
                "SELECT COUNT(*) FROM seed_resolutions WHERE qid='Q1'"
            ).fetchone()[0],
            0,
        )
        row = self.ledger.connection.execute(
            "SELECT status,response_json FROM discovery_articles WHERE resource_key=?",
            ("text:zh-cn:Q1:10",),
        ).fetchone()
        self.assertEqual(row["status"], "completed")
        self.assertIs(json.loads(row["response_json"]).get("relevant"), False)
        output = terminal.getvalue()
        self.assertIn("LLM判定无关", output)
        # 别名（手工种子）也在affected里，但基础区的手工种子块必须留着（A43）
        self.assertIn("已删除关键词：手工种子、无关词条", output)

    def test_growth_max_rounds_screen_cleans_up_without_mining(self) -> None:
        # 达到最大轮次后自动收尾筛查：无关词条删除、相关词条标记完成，
        # 不再挖掘新关键词（不写新的轮次头）。自动删除只作用于轮次区间，
        # 基础区的手工种子在收尾筛查后仍保留（A43）。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "手工种子"
country = "中国"
group = "武器装备/地面装备"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "无关词条"
country = "中国"
group = "武器装备/地面装备"

[[seeds]]
keyword = "正常实体"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        for keyword, qid in (("无关词条", "Q1"), ("正常实体", "Q2")):
            seed = next(s for s in config.seeds if s.keyword == keyword)
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": keyword, "检索关键词": keyword, "国别": "中国",
                "所属范围": seed.group, "维基词条": keyword,
                "原文语言代码": "zh-cn", "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
            text_path = config.data_root / "text" / f"{keyword}.json"
            article = {
                "entity": {"name": keyword, "keyword": keyword, "qid": qid},
                "source": {"language": "zh-cn", "revision_id": 10},
                "content": {"html": "<p>他是一位英国诗人。</p>", "navboxes": []},
            }
            digest = atomic_replace(
                text_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
            )
            self.ledger.register_resource(
                resource_key=f"text:zh-cn:{qid}:10", resource_type="text",
                source_url="https://example.test/?oldid=10", qid=qid, title=keyword,
                page_id=1, revision_id=10,
                metadata_json=json.dumps({"正文图片列表": []}),
            )
            self.ledger.mark_complete(f"text:zh-cn:{qid}:10", text_path, digest, 200)
            image_path = config.data_root / "img" / f"{keyword}.jpg"
            image_digest = atomic_replace(image_path, b"jpg")
            image_key = f"image:{qid}:File:Portrait.jpg"
            self.ledger.add_media_candidates(qid, ["File:Portrait.jpg"])
            self.ledger.register_resource(
                resource_key=image_key, resource_type="image",
                source_url="https://example.test/File:Portrait.jpg", qid=qid,
                title=keyword, page_id=2, revision_id=None,
                metadata_json=json.dumps({
                    "实体名称": keyword, "实体标识": qid,
                    "正文原文语言代码": "zh-cn", "许可证": "Public domain",
                }, ensure_ascii=False),
            )
            self.ledger.mark_complete(image_key, image_path, image_digest, 200)
            self.ledger.select_media(qid, "File:Portrait.jpg", image_key)

        class FakeLlm:
            def screen(self, article, _html):
                if article["entity"]["name"] == "无关词条":
                    return {"relevant": False}
                return {"relevant": True}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            totals = runner.run(0)

        self.assertEqual(totals["筛查通过"], 1)
        self.assertEqual(totals["无关词条删除"], 1)
        self.assertEqual(totals["轮次"], 0)
        updated = load_config(wiki_config)
        self.assertEqual(
            [seed.keyword for seed in updated.seeds], ["手工种子", "正常实体"],
        )
        self.assertFalse((config.data_root / "text" / "无关词条.json").exists())
        self.assertFalse((config.data_root / "img" / "无关词条.jpg").exists())
        self.assertIsNone(self.ledger.entity("Q1"))
        self.assertTrue((config.data_root / "text" / "正常实体.json").exists())
        self.assertEqual(runner.store.pending_articles(), [])
        # A33：删掉第1轮最后一个轮内种子后轮次头仍在（轮号不回退）
        self.assertIn("# LLM增量发现 / 第1轮", wiki_config.read_text(encoding="utf-8"))
        self.assertIn("收尾筛查2篇", terminal.getvalue())

    def test_crawl_seeds_collects_unresolvable_keywords(self) -> None:
        # Wiki无此词条的确定性失败：传入列表时收集关键词不计失败；
        # 不传列表时维持旧行为（计入失败）。
        seed = Seed("幽灵词条", "中国", "武器装备/地面装备")
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"db_path": self.root / "state.sqlite3"})()
        collector.ledger = self.ledger
        collector._resolve_direct_batch = lambda _seeds: {}

        def fail(_seed):
            raise NoWikiPageError("Wiki未搜索到候选：幽灵词条")

        collector._resolve_seed = fail
        unresolvable = []
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = collector.crawl_seeds([seed], unresolvable)
        self.assertEqual(unresolvable, ["幽灵词条"])
        self.assertEqual(result["失败"], 0)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            result = collector.crawl_seeds([seed])
        self.assertEqual(result["失败"], 1)
        self.assertEqual(result["关键词"], 1)

    def test_growth_drops_unresolvable_round_seed_and_finishes_round(self) -> None:
        # 轮次采集阶段遇到Wiki无此词条的种子：自动从wiki.toml删除并计数，
        # 轮次正常收尾（不再死循环重试）。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        append_seeds(wiki_config, [Seed("幽灵词条", "中国", "武器装备/地面装备")], 1)
        config = load_config(wiki_config)
        for seed, qid in ((config.seeds[0], "Q1"), (config.seeds[1], "Q9")):
            self.ledger.upsert_entity(qid, seed, {
                "实体名称": seed.keyword, "检索关键词": seed.keyword, "国别": "中国",
                "所属范围": seed.group, "维基词条": seed.keyword,
                "原文语言代码": "zh-cn", "实体标识": qid,
            })
            self.ledger.record_resolution(seed, qid)
            text_path = config.data_root / "text" / f"{seed.keyword}.json"
            article = {
                "entity": {"name": seed.keyword, "keyword": seed.keyword, "qid": qid},
                "source": {"language": "zh-cn", "revision_id": 10},
                "content": {"html": "<p>正文</p>", "navboxes": []},
            }
            digest = atomic_replace(
                text_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
            )
            self.ledger.register_resource(
                resource_key=f"text:zh-cn:{qid}:10", resource_type="text",
                source_url="https://example.test/?oldid=10", qid=qid,
                title=seed.keyword, page_id=1, revision_id=10,
                metadata_json=json.dumps({"正文图片列表": []}),
            )
            self.ledger.mark_complete(f"text:zh-cn:{qid}:10", text_path, digest, 200)
            image_path = config.data_root / "img" / f"{seed.keyword}.jpg"
            image_digest = atomic_replace(image_path, b"jpg")
            image_key = f"image:{qid}:File:Portrait.jpg"
            self.ledger.add_media_candidates(qid, ["File:Portrait.jpg"])
            self.ledger.register_resource(
                resource_key=image_key, resource_type="image",
                source_url="https://example.test/File:Portrait.jpg", qid=qid,
                title=seed.keyword, page_id=2, revision_id=None,
                metadata_json=json.dumps({
                    "实体名称": seed.keyword, "实体标识": qid,
                    "正文原文语言代码": "zh-cn", "许可证": "Public domain",
                }, ensure_ascii=False),
            )
            self.ledger.mark_complete(image_key, image_path, image_digest, 200)
            self.ledger.select_media(qid, "File:Portrait.jpg", image_key)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": []}

            def screen(self, *_args, **_kwargs):
                return {"relevant": True}

        class FakeCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                if unresolvable is not None:
                    unresolvable.append(seeds[0].keyword)
                return {"失败": 0, "新增正文": 0, "新增图片": 0,
                        "跳过正文": 0, "跳过图片": 0}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        # 模拟真实场景：第1轮已进入采集阶段（发现完成、种子已写入），grow续跑
        store = DiscoveryStore(self.ledger)
        store.start_round(1, ["text:zh-cn:Q1:10"])
        store.set_round_phase("collecting")
        terminal = io.StringIO()
        with patch("discovery.WikiCollector", FakeCollector), \
                redirect_stdout(terminal), redirect_stderr(terminal):
            totals = runner.run(1)

        self.assertEqual(totals["无法解析删除"], 1)
        self.assertEqual(totals["轮次"], 1)
        updated = load_config(wiki_config)
        self.assertEqual([seed.keyword for seed in updated.seeds], ["来源实体"])
        self.assertIn("# LLM增量发现 / 第1轮", wiki_config.read_text(encoding="utf-8"))
        self.assertIn("删除1个无法解析词条", terminal.getvalue())

    def test_growth_quarantines_corrupt_article_json(self) -> None:
        # A29：正文JSON损坏不能把整批轮次卡死——该篇记为本次失败/跳过（轮次停在
        # 断点），坏文件删掉、正文资源置回pending，下次crawl重采（重采优先于隔离）。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(article_path, b'{"content":{"html":"<p>truncated')
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                self.fail("正文不可解析时不应调用LLM")

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        terminal = io.StringIO()
        with redirect_stdout(terminal), redirect_stderr(terminal):
            stats = runner._discover_round(1, runner.store.pending_articles())

        self.assertEqual(stats["发现失败"], 1)
        self.assertEqual(stats["分析正文"], 0)
        self.assertFalse(article_path.exists())
        row = self.ledger.connection.execute(
            "SELECT status,last_error FROM resources WHERE resource_key=?",
            ("text:zh-cn:Q1:10",),
        ).fetchone()
        self.assertEqual(row["status"], "pending")
        self.assertIn("重新采集", row["last_error"])
        article_row = self.ledger.connection.execute(
            "SELECT status FROM discovery_articles WHERE resource_key=?",
            ("text:zh-cn:Q1:10",),
        ).fetchone()
        self.assertEqual(article_row["status"], "failed")
        # 该篇已退出本轮待分析集合，grow下一轮不会再撞同一篇坏文件
        self.assertEqual(runner.store.pending_articles(), [])
        self.assertIn("已标记重新采集", terminal.getvalue())
        # 重新采集回来的文件（新revision）重新进入待分析集合
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:11", resource_type="text",
            source_url="https://example.test/?oldid=11", qid="Q1", title="来源实体",
            page_id=1, revision_id=11,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        new_path = config.data_root / "text" / "来源实体.json"
        new_digest = atomic_replace(
            new_path,
            json.dumps({
                "schema_version": 3,
                "entity": {"name": "来源实体", "qid": "Q1"},
                "source": {"language": "zh-cn", "revision_id": 11},
                "content": {"html": "<p>正文</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:11", new_path, new_digest, 200)
        self.assertEqual(
            [row["resource_key"] for row in runner.store.pending_articles()],
            ["text:zh-cn:Q1:11"],
        )

    def test_growth_unresolvable_cleanup_keeps_base_section_seed(self) -> None:
        # A43：无法解析词条的自动删除只作用于轮次区间，基础区同名手工种子不受影响。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "幽灵词条"
country = "中国"
group = "武器装备/地面装备"

# LLM增量发现 / 第1轮

[[seeds]]
keyword = "幽灵词条"
country = "中国"
group = "武器装备/地面装备"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)

        class FakeCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                if unresolvable is not None:
                    unresolvable.append("幽灵词条")
                return {"失败": 0, "新增正文": 0, "新增图片": 0,
                        "跳过正文": 0, "跳过图片": 0}

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": []}

            def screen(self, *_args, **_kwargs):
                return {"relevant": True}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        runner.store.start_round(1, [])
        runner.store.set_round_phase("collecting")
        with patch("discovery.WikiCollector", FakeCollector), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            totals = runner.run(1)

        self.assertEqual(totals["无法解析删除"], 1)
        remaining = [
            (seed.keyword, index)
            for index, seed in enumerate(load_config(wiki_config).seeds)
        ]
        self.assertEqual(remaining, [("幽灵词条", 0)])
        text = wiki_config.read_text(encoding="utf-8")
        # 只剩基础区那一个种子块（第11行），轮次头保留
        self.assertEqual(
            [
                number for number, line in enumerate(text.splitlines(), 1)
                if line.strip() == "[[seeds]]"
            ],
            [11],
        )
        self.assertIn("# LLM增量发现 / 第1轮", text)

    def test_green_links_extraction(self) -> None:
        html = (
            '<span class="ilh-all" data-lang-code="en" data-lang-name="英语" '
            'data-foreign-title="Individual Movement Techniques">'
            '<span class="ilh-page"><a href="/w/index.php?title=%E6%AD%A5%E5%85%B5&'
            'action=edit&amp;redlink=1" class="new" title="步兵小队战术（页面不存在）">'
            '步兵小队战术</a></span><span class="noprint ilh-comment">（英语：'
            '<span lang="en">Individual Movement Techniques</span>）</span></span>'
            '<span class="ilh-all" data-lang-code="ja" data-lang-name="日语" '
            'data-foreign-title="ja article"><span class="ilh-page">'
            '<a href="/w/index.php?title=%E4%BE%8B&action=edit" class="new" '
            'title="例（页面不存在）">例</a></span></span>'
        )
        links = green_links(html)
        self.assertEqual(
            links,
            {
                "步兵小队战术": {
                    "title": "Individual Movement Techniques", "lang": "en",
                },
                "例": {"title": "ja article", "lang": "ja"},
            },
        )

    def test_append_seeds_writes_target_fields_and_round_reads_back(self) -> None:
        path = self.root / "wiki.toml"
        path.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        append_seeds(path, [
            Seed("新型坦克", "中国", "武器装备/地面装备", "99式主战坦克", "zh-cn"),
            Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法",
                 "Individual Movement Techniques", "en"),
        ], 1)
        seeds = seeds_for_round(path, 1)
        self.assertEqual(
            [(s.keyword, s.target, s.target_language) for s in seeds],
            [
                ("新型坦克", "99式主战坦克", "zh-cn"),
                ("步兵小队战术", "Individual Movement Techniques", "en"),
            ],
        )
        loaded = load_config(path).seeds
        self.assertEqual(loaded[1].target, "99式主战坦克")
        self.assertEqual(loaded[2].target_language, "en")

    def test_crawl_direct_resolution_skips_search(self) -> None:
        seed = Seed("步兵小队战术", "通用", "战略、条令与战术/战术与作战方法",
                    "Individual Movement Techniques", "en")
        self.ledger.upsert_entity("QNEW", seed, {
            "实体名称": seed.keyword, "检索关键词": seed.keyword,
            "国别": seed.country, "所属范围": seed.group,
            "维基词条": "Individual Movement Techniques",
            "原文语言代码": "en", "实体标识": "QNEW",
        })
        text_path = self.root / "text" / "Individual Movement Techniques.json"
        text_digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:en:QNEW:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="QNEW",
            title="Individual Movement Techniques", page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:en:QNEW:10", text_path, text_digest, 200)

        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "seeds": (seed,), "db_path": self.root / "state" / "wiki.sqlite3",
        })()
        collector.ledger = self.ledger

        def fake_get_json(url, params=None):
            if params and params.get("action") == "query":
                return ({"query": {"pages": [{
                    "pageid": 1, "title": "Individual Movement Techniques",
                    "pageprops": {"wikibase_item": "QNEW"},
                }]}}, 200)
            raise AssertionError(params)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        collector._resolve_seed = lambda _seed: self.fail("带target的种子不应搜索")

        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl(None)

        self.assertEqual(result["失败"], 0)
        self.assertEqual(result["跳过正文"], 1)
        self.assertEqual(result["跳过图片"], 1)
        self.assertIn("链接直达", terminal.getvalue())

    def test_discovery_attaches_link_targets(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        article = {
            "entity": {"name": "来源实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 10},
            "content": {
                "html": "<p>来源实体装备<a>新型坦克</a>，并演练步兵小队战术。</p>",
                "navboxes": [],
            },
        }
        digest = atomic_replace(
            article_path, (json.dumps(article, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({
                "正文图片列表": [],
                "跨语言链接": {
                    "步兵小队战术": {
                        "title": "Individual Movement Techniques", "lang": "en",
                    },
                },
            }, ensure_ascii=False),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": [
                    {
                        "keyword": "新型坦克", "country": "中国",
                        "group": "武器装备/地面装备",
                    },
                    {
                        "keyword": "步兵小队战术", "country": "通用",
                        "group": "战略、条令与战术/战术与作战方法",
                    },
                ]}

        runner = GrowthRunner(wiki_config, config, self.ledger, FakeLlm())
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            runner._discover_round(1, runner.store.pending_articles())

        seeds = load_config(wiki_config).seeds
        self.assertEqual(
            [(s.keyword, s.target, s.target_language) for s in seeds[1:]],
            [
                ("新型坦克", "新型坦克", "zh-cn"),
                ("步兵小队战术", "Individual Movement Techniques", "en"),
            ],
        )

    def test_growth_bootstraps_collection_from_fresh_state(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100

[[seeds]]
keyword = "中国人民解放军陆军"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "美国陆军"
country = "美国"
group = "兵力与军事组织/军队、军种与兵种"

[[seeds]]
keyword = "军事战术列表"
country = "通用"
group = "战略、条令与战术/战术与作战方法"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": []}

        class FakeCollector:
            crawled = []

            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, seeds, unresolvable=None):
                self.crawled.extend(seeds)
                return {"新增正文": 1, "新增图片": 1, "失败": 0}

        with patch("discovery.WikiCollector", FakeCollector):
            result = GrowthRunner(
                wiki_config, config, self.ledger, FakeLlm(),
            ).run(1)

        # 从零启动：先补采3个起始种子，再进入轮次循环（无已采正文则停止）
        self.assertEqual(
            [seed.keyword for seed in FakeCollector.crawled],
            ["中国人民解放军陆军", "美国陆军", "军事战术列表"],
        )
        self.assertEqual(result["爬取失败"], 0)
        self.assertEqual(result["轮次"], 0)

    def test_growth_auto_scrubs_after_collection(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(
            article_path,
            json.dumps({
                "entity": {"name": "来源实体", "qid": "Q1"},
                "source": {"language": "zh-cn", "revision_id": 10},
                "content": {"html": "<p>没有新增候选。</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        class EmptyLlm:
            def discover(self, *_args, **_kwargs):
                return {"candidates": []}

        class NoCrawlCollector:
            def __init__(self, _config, _ledger):
                pass

            def crawl_seeds(self, _seeds, unresolvable=None):
                raise AssertionError("没有候选时不应开始采集")

        scrubbed_dirs = []

        def fake_word_pairs():
            return [("坦克", "战车")]

        def fake_process_file(path, _pairs, dry_run=False):
            scrubbed_dirs.append(path.parent)
            return 0, 0, True

        terminal = io.StringIO()
        with (
            patch("discovery.scrub_text.word_pairs", fake_word_pairs),
            patch("discovery.scrub_text.process_file", fake_process_file),
            patch("discovery.WikiCollector", NoCrawlCollector),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                wiki_config, config, self.ledger, EmptyLlm(),
            ).run(1)

        self.assertEqual(result["分析正文"], 1)
        self.assertEqual(scrubbed_dirs, [
            config.data_root / "text", config.data_root / "text",
        ])
        self.assertIn("自动清洗正文", terminal.getvalue())

    def test_growth_skips_scrub_when_word_list_empty(self) -> None:
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(article_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)
        DiscoveryStore(self.ledger).mark_article(
            self.ledger.connection.execute(
                "SELECT * FROM resources WHERE resource_key=?", ("text:zh-cn:Q1:10",)
            ).fetchone(),
            "completed", {"candidates": []}, 0, 0,
        )

        class FakeLlm:
            def discover(self, *_args, **_kwargs):
                raise AssertionError("不应调用LLM")

        def fail_word_pairs():
            raise ValueError("REPLACEMENTS 词表为空：请先在脚本顶部填写要替换的词")

        terminal = io.StringIO()
        with (
            patch("discovery.scrub_text.word_pairs", fail_word_pairs),
            redirect_stdout(terminal), redirect_stderr(terminal),
        ):
            result = GrowthRunner(
                wiki_config, config, self.ledger, FakeLlm(),
            ).run(1)

        self.assertEqual(result["爬取失败"], 0)
        self.assertIn("跳过自动清洗", terminal.getvalue())

    def test_scrub_syncs_resource_hash_after_rewrite(self) -> None:
        # Bug回归：清洗改写正文后必须同步resources.sha256，
        # 否则第二次grow的补采会把哈希重新登记成清洗后值，与
        # discovery_articles记录的清洗前哈希错位，导致已分析文章整批重分析。
        wiki_config = self.root / "wiki.toml"
        wiki_config.write_text(
            """[settings]
data_root = "data/wiki"
state_root = "state"
user_agent = "MMKG-Test"
timeout_seconds = 30
delay_seconds = 0
max_retries = 1
max_media_mb = 1
thumbnail_width = 100
[[seeds]]
keyword = "来源实体"
country = "中国"
group = "兵力与军事组织/军队、军种与兵种"
""",
            encoding="utf-8",
        )
        config = load_config(wiki_config)
        seed = config.seeds[0]
        self.ledger.upsert_entity("Q1", seed, {
            "实体名称": "来源实体", "检索关键词": "来源实体", "国别": "中国",
            "所属范围": seed.group, "维基词条": "来源实体",
            "原文语言代码": "zh-cn", "实体标识": "Q1",
        })
        self.ledger.record_resolution(seed, "Q1")
        article_path = config.data_root / "text" / "来源实体.json"
        digest = atomic_replace(
            article_path,
            json.dumps({
                "entity": {"name": "来源实体", "qid": "Q1"},
                "source": {"language": "zh-cn", "revision_id": 10},
                "content": {"html": "<p>正文内容。</p>", "navboxes": []},
            }, ensure_ascii=False).encode("utf-8"),
        )
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="来源实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文图片列表": []}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", article_path, digest, 200)

        def fake_word_pairs():
            return [("正文", "文本")]

        def fake_process_file(path, _pairs, dry_run=False):
            # 模拟清洗改写文件
            path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            return 1, 0, True

        runner = GrowthRunner(wiki_config, config, self.ledger, object())
        with (
            patch("discovery.scrub_text.word_pairs", fake_word_pairs),
            patch("discovery.scrub_text.process_file", fake_process_file),
            redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
        ):
            runner._scrub_texts()

        row = self.ledger.connection.execute(
            "SELECT sha256, metadata_json FROM resources WHERE resource_key=?",
            ("text:zh-cn:Q1:10",),
        ).fetchone()
        self.assertEqual(row["sha256"], sha256_file(article_path))
        self.assertIn(
            sha256_file(article_path),
            json.loads(row["metadata_json"]).get("正文文件哈希", ""),
        )

    def test_article_json_keeps_clean_infobox_and_table_html(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        article_html = (
            '<div class="mw-parser-output"><a href="/wiki/File:Tank.svg">'
            '<img width="200" height="100"></a>'
            '<table class="infobox">'
            "<tr><th>类型</th><td>主战坦克</td></tr>"
            "<tr><th>重量</th><td>64.6吨</td></tr></table>"
            "<h2>服役记录</h2><p>1980年至今。</p>"
            '<table class="navbox" role="navigation"><tr>'
            '<th class="navbox-title"><div class="navbar">'
            '<a href="/wiki/Template:美国陆军车辆">查</a>・论・编</div>'
            "美国陆军车辆</th></tr><tr>"
            '<th class="navbox-group">坦克</th><td class="navbox-list">'
            '<a href="/wiki/M1艾布拉姆斯" title="M1艾布拉姆斯">M1艾布拉姆斯</a>'
            "</td></tr></table></div>"
        )
        calls = []

        def fake_get_json(_url, params=None):
            calls.append(params)
            if params and params.get("action") == "query":
                return ({"query": {"pages": [{
                    "pageid": 1, "title": "M1艾布拉姆斯",
                    "revisions": [{"revid": 10, "timestamp": "2026-08-14T00:00:00Z",
                                   "sha1": "wiki-sha1"}],
                }]}}, 200)
            return ({"parse": {
                "displaytitle": "M1艾布拉姆斯主战坦克", "text": article_html,
            }}, 200)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        outcome = collector._collect_one_text("Q1", {
            "实体名称": "M1艾布拉姆斯主战坦克", "实体标识": "Q1",
            "检索关键词": "M1艾布拉姆斯主战坦克",
            "国别": "美国", "所属范围": "武器装备/地面装备",
            "维基词条": "M1艾布拉姆斯",
            "原文语言代码": "zh-cn",
        })

        self.assertEqual(outcome, "新增正文")
        record = json.loads(
            (self.root / "text" / "M1艾布拉姆斯.json").read_text(encoding="utf-8")
        )
        self.assertEqual(record["schema_version"], 3)
        self.assertEqual(record["entity"]["keyword"], "M1艾布拉姆斯主战坦克")
        self.assertEqual(record["entity"]["name"], "M1艾布拉姆斯主战坦克")
        self.assertEqual(record["entity"]["qid"], "Q1")
        self.assertEqual(set(record["entity"]), {"name", "keyword", "qid"})
        self.assertEqual(record["source"]["revision_id"], 10)
        self.assertIn("variant=zh-cn", record["source"]["url"])
        self.assertEqual(record["content"]["format"], "text/html")
        self.assertEqual(
            record["content"]["html"],
            '<table class="infobox"><tr><th>类型</th><td>主战坦克</td></tr>'
            '<tr><th>重量</th><td>64.6吨</td></tr></table>'
            '<h2>服役记录</h2><p>1980年至今。</p>',
        )
        self.assertIn('<table class="infobox">', record["content"]["html"])
        self.assertEqual(len(record["content"]["navboxes"]), 1)
        navbox = record["content"]["navboxes"][0]
        self.assertEqual(navbox["title"], "美国陆军车辆")
        self.assertEqual(navbox["format"], "text/html")
        self.assertEqual(len(navbox["sha256"]), 64)
        self.assertIn('<table class="navbox">', navbox["html"])
        self.assertIn('<th class="navbox-group">坦克</th>', navbox["html"])
        self.assertIn("M1艾布拉姆斯", navbox["html"])
        self.assertNotIn("查", navbox["html"])
        self.assertNotIn("论", navbox["html"])
        self.assertNotIn("编", navbox["html"])
        self.assertNotIn("Template:", navbox["html"])
        self.assertNotIn("/wiki/", navbox["html"])
        self.assertNotIn("text", record["content"])
        text_metadata = json.loads(self.ledger.latest_text("Q1")["metadata_json"])
        self.assertEqual(
            text_metadata["正文图片列表"],
            [{"title": "File:Tank.svg", "caption": ""}],
        )
        parse_params = next(params for params in calls if params.get("action") == "parse")
        self.assertEqual(parse_params["prop"], "text|displaytitle")
        self.assertEqual(parse_params["variant"], "zh-cn")

    def test_clean_article_html_removes_noise_but_keeps_llm_content(self) -> None:
        source = (
            '<style>.navbox{display:none}</style><script>alert("noise")</script>'
            '<div class="mw-parser-output"><div id="toc">目录内容</div>'
            '<table class="infobox vcard" style="width:22em"><tr>'
            '<th style="color:red">类型</th><td data-sort-value="tank">'
            '<a class="mw-redirect" href="./主战坦克">主战坦克 &amp; 装备</a>'
            '<sup class="reference">[1]</sup></td></tr></table>'
            '<h2 id="性能">性能<span class="mw-editsection">[编辑]</span></h2>'
            '<p>正文包含<strong>重要文本</strong>。</p>'
            '<ul><li>最大速度：67 km/h</li><li>乘员：4人</li></ul>'
            '<table class="wikitable sortable" data-mw="noise"><tr>'
            '<th>参数</th><th>数值</th></tr><tr><td>重量</td><td>64.6吨</td></tr></table>'
            '<div class="reflist"><ol class="references"><li>参考文献详情</li></ol></div>'
            '<table class="navbox"><tr><td>导航模板内容</td></tr></table></div>'
        )

        cleaned = clean_article_html(source)

        self.assertIn('<table class="infobox">', cleaned)
        self.assertIn('<a>主战坦克 &amp; 装备</a>', cleaned)
        self.assertIn("<h2>性能</h2>", cleaned)
        self.assertIn("<p>正文包含<strong>重要文本</strong>。</p>", cleaned)
        self.assertIn("最大速度：67 km/h", cleaned)
        self.assertIn('<table class="wikitable sortable">', cleaned)
        self.assertIn("重量", cleaned)
        self.assertIn("64.6吨", cleaned)
        for noise in (
            "<style", "<script", "目录内容", "[编辑]", "[1]", "参考文献详情",
            "导航模板内容", "style=", "data-mw=", "mw-parser-output", "vcard",
        ):
            self.assertNotIn(noise, cleaned)

    def test_navbox_extraction_keeps_taxonomy_without_maintenance_controls(self) -> None:
        source = (
            '<div class="navbox" role="navigation"><table><tr><th class="navbox-title">'
            '<div class="navbar"><a href="/wiki/Template:中国装甲车辆">查</a>・论・编</div>'
            "中华人民共和国的装甲战斗车辆</th></tr>"
            '<tr><th class="navbox-group">坦克</th><td class="navbox-list">'
            '<a href="/wiki/99式坦克" title="99式坦克">99式坦克</a>・'
            '<a class="new" href="/w/index.php?title=100式坦克&action=edit" '
            'title="100式坦克（页面不存在）">100式坦克</a>'
            '<a href="/wiki/Template:中国人民解放军陆军" '
            'title="Template:中国人民解放军陆军">陆军</a>'
            "</td></tr></table></div>"
        )

        navboxes = extract_navboxes(source)

        self.assertEqual(len(navboxes), 1)
        self.assertEqual(navboxes[0]["title"], "中华人民共和国的装甲战斗车辆")
        self.assertIn("坦克", navboxes[0]["html"])
        self.assertIn("99式坦克", navboxes[0]["html"])
        self.assertIn("100式坦克", navboxes[0]["html"])
        self.assertIn("<a>陆军</a>", navboxes[0]["html"])
        self.assertNotIn("查", navboxes[0]["html"])
        self.assertNotIn("论", navboxes[0]["html"])
        self.assertNotIn("编", navboxes[0]["html"])
        self.assertNotIn("Template:", navboxes[0]["html"])
        self.assertNotIn("/wiki/", navboxes[0]["html"])
        self.assertEqual(extract_navboxes("<p>没有导航框</p>"), [])

    def test_links_are_trimmed_but_keep_disambiguation(self) -> None:
        source = (
            '<div class="mw-parser-output"><p>'
            '<a href="/wiki/%E5%8D%97%E6%98%8C%E8%B5%B7%E4%B9%89" title="南昌起义">南昌起义</a>'
            '<a href="/wiki/%E7%AC%AC%E4%B8%80%E6%AC%A1%E5%9B%BD%E5%85%B1%E5%86%85%E6%88%98" '
            'title="第一次国共内战">土地革命战争</a>'
            '<a href="http://www.81.cn/lj/index.htm">解放军陆军新闻报</a>'
            '<a href="/wiki/File:Flag.svg"></a>'
            "</p></div>"
        )

        cleaned = clean_article_html(source)

        self.assertIn("<a>南昌起义</a>", cleaned)
        self.assertIn('<a title="第一次国共内战">土地革命战争</a>', cleaned)
        self.assertIn('<a href="http://www.81.cn/lj/index.htm">解放军陆军新闻报</a>', cleaned)
        self.assertNotIn("File:Flag.svg", cleaned)
        self.assertNotIn("/wiki/", cleaned)

    def test_safe_folder_name(self) -> None:
        self.assertEqual(safe_name('M1:主战/坦克?'), "M1_主战_坦克")

    def test_ext_value_tolerates_non_dict_shapes(self) -> None:
        self.assertIsNone(ext_value([], "LicenseShortName"))
        self.assertIsNone(ext_value({"LicenseShortName": ["Public domain"]}, "LicenseShortName"))
        self.assertEqual(
            ext_value({"LicenseShortName": {"value": "Public domain"}}, "LicenseShortName"),
            "Public domain",
        )
        self.assertIsNone(ext_value({"LicenseShortName": {"value": "Public domain"}}, "UsageTerms"))

    def test_article_images_skip_header_icon_and_keep_caption(self) -> None:
        html = (
            '<div class="noprint"><a href="/wiki/File:Zh_conversion_icon_m.svg">'
            '<img width="20" height="20"></a></div>'
            '<table class="infobox"><tr><th>15式轻型坦克'
            '<a href="/wiki/File:Flag_of_the_People%27s_Republic_of_China.svg">'
            '<img width="23" height="15"></a></th></tr>'
            '<tr><td class="infobox-image"><a href="/wiki/File:Type_15_tank.jpg">'
            '<img width="300" height="220"></a>'
            '<div class="infobox-caption">北京展览馆“奋进新时代”主题展公开展示的'
            '<a href="./15式轻型坦克">15式轻型坦克</a></div></td></tr></table>'
            '<a href="./File:Bluetank.png"><img width="200" height="150"></a>'
        )
        self.assertEqual(
            article_images(html),
            [
                {
                    "title": "File:Type 15 tank.jpg",
                    "caption": "北京展览馆“奋进新时代”主题展公开展示的15式轻型坦克",
                },
                {"title": "File:Bluetank.png", "caption": ""},
            ],
        )

    def test_article_images_prefer_custom_infobox_main_image(self) -> None:
        html = (
            '<table class="infobox vevent">'
            '<tr><th class="summary">2022年环台军事演练'
            '<a href="/wiki/File:Flag.svg"><img width="23" height="15"></a></th></tr>'
            '<tr><td colspan="2" style="text-align:center;">'
            '<a href="/wiki/File:PLA-Taiwan-202208.map.png">'
            '<img width="400" height="218"></a></td></tr></table>'
            '<ul class="gallery mw-gallery-traditional">'
            '<li class="gallerybox"><div class="thumb">'
            '<a href="/wiki/File:Shenyang_J-6.jpg" title="歼-6（改装无人机）">'
            '<img width="120" height="80"></a>'
            '<div class="gallerytext">歼-6（改装无人机）</div></div></li></ul>'
        )
        self.assertEqual(
            article_images(html),
            [
                {"title": "File:PLA-Taiwan-202208.map.png", "caption": ""},
                {
                    "title": "File:Shenyang J-6.jpg",
                    "caption": "歼-6（改装无人机）",
                },
            ],
        )

    def test_first_available_image_skips_unavailable_article_image(self) -> None:
        collector = object.__new__(WikiCollector)
        collector._image_metadata = lambda _titles, _language: [
            {"file_title": "File:Second.jpg"}
        ]
        image, item = collector._first_available_image(
            [
                {"title": "File:Local-only.jpg", "caption": "first"},
                {"title": "File:Second.jpg", "caption": "second"},
            ],
            "en",
        )
        self.assertEqual(image, {"title": "File:Second.jpg", "caption": "second"})
        self.assertEqual(item["file_title"], "File:Second.jpg")

    def test_svg_uses_png_thumbnail_and_keeps_original_url(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"thumbnail_width": 1600})()
        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda _url, _params=None: ({"query": {"pages": [{
                "pageid": -1, "title": "File:China Emblem PLA.svg",
                "missing": True, "known": True, "imagerepository": "shared",
                "imageinfo": [{
                    "url": "https://upload.wikimedia.org/China_Emblem_PLA.svg",
                    "thumburl": "https://upload.wikimedia.org/China_Emblem_PLA.svg.png",
                }],
            }]}}, 200)
        )})()

        items = collector._image_metadata(["File:China_Emblem_PLA.svg"], "zh-cn")

        self.assertEqual(len(items), 1)
        self.assertEqual(
            items[0]["source_url"],
            "https://zh.wikipedia.org/wiki/File:China_Emblem_PLA.svg",
        )
        self.assertEqual(
            items[0]["download_url"],
            "https://upload.wikimedia.org/China_Emblem_PLA.svg.png",
        )
        self.assertEqual(
            items[0]["original_url"],
            "https://upload.wikimedia.org/China_Emblem_PLA.svg",
        )

    def test_raster_image_still_uses_bounded_thumbnail(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"thumbnail_width": 1600})()
        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda _url, _params=None: ({"query": {"pages": [{
                "pageid": 2, "title": "File:Tank.jpg",
                "imageinfo": [{
                    "url": "https://upload.wikimedia.org/original/Tank.jpg",
                    "thumburl": "https://upload.wikimedia.org/thumb/Tank-1600px.jpg",
                }],
            }]}}, 200)
        )})()

        items = collector._image_metadata(["File:Tank.jpg"], "en")

        self.assertEqual(
            items[0]["download_url"],
            "https://upload.wikimedia.org/thumb/Tank-1600px.jpg",
        )

    def test_text_file_names_disambiguate_different_qids(self) -> None:
        # A31前向修复：两个QID解析到同一篇文章标题时，第二个改用`标题.QID.json`，
        # 不再互相覆盖（否则落败方DB行留旧sha256、is_complete只看文件存在）。
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        page = {
            "pageid": 1, "title": "共用标题",
            "revisions": [{"revid": 10, "timestamp": "2026-08-20T00:00:00Z",
                           "sha1": "wiki-sha1"}],
        }

        def fake_get_json(_url, params=None):
            if params and params.get("action") == "parse":
                return ({"parse": {
                    "displaytitle": "共用标题",
                    "text": "<p>正文</p>", "images": [],
                }}, 200)
            return ({"query": {"pages": [page]}}, 200)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()

        def entity(name):
            return {
                "实体名称": name, "实体标识": "Q1", "检索关键词": name,
                "国别": "美国", "所属范围": "武器装备/地面装备",
                "维基词条": "共用标题", "原文语言代码": "zh-cn",
            }

        self.assertEqual(
            collector._collect_one_text("Q1", entity("甲装备"), page), "新增正文",
        )
        first_path = self.root / "text" / "共用标题.json"
        self.assertTrue(first_path.exists())

        self.assertEqual(
            collector._collect_one_text("Q2", entity("乙装备"), page), "新增正文",
        )
        second_path = self.root / "text" / "共用标题.Q2.json"
        self.assertTrue(second_path.exists())

        rows = {
            row["resource_key"]: row["local_path"]
            for row in self.ledger.connection.execute(
                "SELECT resource_key,local_path FROM resources"
            )
        }
        self.assertEqual(rows["text:zh-cn:Q1:10"], str(first_path))
        self.assertEqual(rows["text:zh-cn:Q2:10"], str(second_path))
        # 同一QID重跑仍固定用同一个名字（幂等）
        self.assertEqual(
            collector._available_artifact_path(
                self.root / "text", "共用标题", ".json", "Q2",
            ),
            second_path,
        )

    def test_image_file_names_disambiguate_different_qids(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "data_root": self.root,
            "db_path": self.root / "state" / "wiki.sqlite3",
            "thumbnail_width": 100,
        })()
        collector.ledger = self.ledger

        def fake_download(_url, part_path):
            Path(part_path).parent.mkdir(parents=True, exist_ok=True)
            Path(part_path).write_bytes(b"png-bytes")
            return 200, 9

        collector.http = type("FakeHttp", (), {"download": staticmethod(fake_download)})()
        item = {
            "file_title": "File:Tank.png", "page_id": 2,
            "source_url": "https://zh.wikipedia.org/wiki/File:Tank.png",
            "download_url": "https://upload.wikimedia.org/Tank.png",
            "original_url": None, "license": "CC BY-SA 4.0",
        }

        def entity(name, qid):
            return {
                "实体名称": name, "实体标识": qid, "检索关键词": name,
                "国别": "美国", "所属范围": "武器装备/地面装备",
                "维基词条": "共用标题", "原文语言代码": "zh-cn",
            }

        self.assertEqual(
            collector._download_image(
                "Q1", entity("甲装备", "Q1"), item,
                {"title": "File:Tank.png", "caption": ""}, "共用标题",
            ),
            "新增图片",
        )
        self.assertEqual(
            collector._download_image(
                "Q2", entity("乙装备", "Q2"), item,
                {"title": "File:Tank.png", "caption": ""}, "共用标题",
            ),
            "新增图片",
        )
        first_path = self.root / "img" / "共用标题.png"
        second_path = self.root / "img" / "共用标题.Q2.png"
        self.assertTrue(first_path.exists())
        self.assertTrue(second_path.exists())
        rows = {
            row["resource_key"]: row["local_path"]
            for row in self.ledger.connection.execute(
                "SELECT resource_key,local_path FROM resources"
            )
        }
        self.assertEqual(rows["image:Q1:File:Tank.png"], str(first_path))
        self.assertEqual(rows["image:Q2:File:Tank.png"], str(second_path))

    def test_text_revision_fetch_missing_page_is_per_seed_failure(self) -> None:
        # A22：搜索与revision查询之间页面被删除/移动时，原实现直接
        # `["query"]["pages"][0]`/`["revisions"][0]`抛KeyError/IndexError穿透整批。
        # 现在统一转成NoWikiPageError/DataError，由crawl_seeds按单篇失败处理。
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        entity = {
            "实体名称": "测试实体", "实体标识": "Q1", "检索关键词": "测试实体",
            "国别": "中国", "所属范围": "武器装备/地面装备",
            "维基词条": "测试实体", "原文语言代码": "zh-cn",
        }
        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda _url, _params=None: ({"query": {"pages": []}}, 200)
        )})()
        with self.assertRaisesRegex(NoWikiPageError, "不存在或已删除"):
            collector._collect_one_text("Q1", entity)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda _url, _params=None: ({"query": {"pages": [{
                "pageid": 1, "title": "测试实体", "missing": True,
            }]}}, 200)
        )})()
        with self.assertRaisesRegex(NoWikiPageError, "不存在或已删除"):
            collector._collect_one_text("Q1", entity)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(
            lambda _url, _params=None: ({"query": {"pages": [{
                "pageid": 1, "title": "测试实体", "revisions": [],
            }]}}, 200)
        )})()
        with self.assertRaisesRegex(DataError, "没有可用版本"):
            collector._collect_one_text("Q1", entity)

    def test_unselected_image_deletion_ignores_locked_file(self) -> None:
        # 图片清理遇到被杀毒/索引器锁住的文件只能跳过，不能中断grow。
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        image_dir = self.root / "img"
        locked = image_dir / "被锁住的图.png"
        kept = image_dir / "保留的图.png"
        atomic_replace(locked, b"png")
        atomic_replace(kept, b"png")
        real_unlink = Path.unlink

        def fake_unlink(self, *args, **kwargs):
            if self.name == locked.name:
                raise PermissionError("文件被占用")
            return real_unlink(self, *args, **kwargs)

        terminal = io.StringIO()
        with patch.object(Path, "unlink", fake_unlink), redirect_stderr(terminal):
            collector._remove_unselected_image_files({kept.name})

        self.assertTrue(locked.exists())
        self.assertTrue(kept.exists())
        self.assertIn("删除未选中图片失败（忽略）", terminal.getvalue())

    def test_ledger_complete_text_probe_rejects_unusable_json(self) -> None:
        # A29：文件存在但仍视为完成；只有连JSON对象都读不出来时才置回pending重采
        # （损坏正文否则会让grow每轮零进展）。
        for name, payload in (
            ("空文件.json", b""),
            ("截断.json", b'{"content": '),
            ("非对象.json", b"[1, 2, 3]"),
        ):
            key = f"text:zh-cn:Q1:{name}"
            path = self.root / "text" / name
            digest = atomic_replace(path, payload)
            self.ledger.register_resource(
                resource_key=key, resource_type="text",
                source_url="https://example.test/?oldid=1", qid="Q1", title=name,
                page_id=1, revision_id=1, metadata_json="{}",
            )
            self.ledger.mark_complete(key, path, digest, 200)
            self.assertFalse(self.ledger.is_complete(key), name)
            row = self.ledger.connection.execute(
                "SELECT status,last_error FROM resources WHERE resource_key=?", (key,)
            ).fetchone()
            self.assertEqual(row["status"], "pending", name)
            self.assertEqual(row["last_error"], "正文文件无法解析", name)

    def test_latest_text_prefers_chinese_row(self) -> None:
        # A5：同一QID同时存在中英两行正文时取中文；英文revid更大也不能盖掉中文。
        for key, revision_id in (("text:zh-cn:Q1:10", 10), ("text:en:Q1:999999", 999999)):
            path = self.root / "text" / f"{key.replace(':', '_')}.json"
            digest = atomic_replace(path, b"{}")
            self.ledger.register_resource(
                resource_key=key, resource_type="text",
                source_url="https://example.test/?oldid=1", qid="Q1", title="实体",
                page_id=1, revision_id=revision_id, metadata_json="{}",
            )
            self.ledger.mark_complete(key, path, digest, 200)
        self.assertEqual(self.ledger.latest_text("Q1")["resource_key"], "text:zh-cn:Q1:10")

    def test_image_file_named_by_article_title(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {
            "data_root": self.root,
            "db_path": self.root / "state" / "wiki.sqlite3",
            "thumbnail_width": 100,
        })()
        collector.ledger = self.ledger

        def fake_download(url, part_path):
            Path(part_path).parent.mkdir(parents=True, exist_ok=True)
            Path(part_path).write_bytes(b"jpg-bytes")
            return 200, 9

        collector.http = type("FakeHttp", (), {"download": staticmethod(fake_download)})()
        entity = {
            "实体名称": "坦克师", "实体标识": "Q1",
            "检索关键词": "坦克师", "国别": "中国", "所属范围": "武器装备/地面装备",
            "维基词条": "装甲师", "原文语言代码": "zh-cn",
        }
        item = {
            "file_title": "File:Tank.jpg", "page_id": 2,
            "source_url": "https://zh.wikipedia.org/wiki/File:Tank.jpg",
            "download_url": "https://upload.wikimedia.org/Tank.jpg",
            "original_url": "https://upload.wikimedia.org/Tank-raw.jpg",
            "license": "CC BY-SA 4.0",
        }
        outcome = collector._download_image(
            "Q1", entity, item, {"title": "File:Tank.jpg", "caption": "图注"},
            "装甲师",
        )
        self.assertEqual(outcome, "新增图片")
        self.assertTrue((self.root / "img" / "装甲师.jpg").exists())
        self.assertFalse((self.root / "img" / "坦克师.jpg").exists())
        row = self.ledger.connection.execute(
            "SELECT metadata_json FROM resources WHERE resource_key=?",
            ("image:Q1:File:Tank.jpg",),
        ).fetchone()
        self.assertEqual(json.loads(row["metadata_json"])["实体名称"], "坦克师")

    def test_file_page_url_uses_adopted_wikipedia_site(self) -> None:
        self.assertEqual(
            file_page_url("zh-cn", "File:China_Emblem_PLA.svg"),
            "https://zh.wikipedia.org/wiki/File:China_Emblem_PLA.svg",
        )
        self.assertEqual(
            file_page_url(
                "zh-cn", "File:Ground Force Flag of the People's Republic of China.svg"
            ),
            "https://zh.wikipedia.org/wiki/File:Ground_Force_Flag_of_the_"
            "People%27s_Republic_of_China.svg",
        )

    def test_image_source_csv_contains_one_url_column(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        image_path = self.root / "img" / "工程兵.png"
        digest = atomic_replace(image_path, b"png")
        title = "File:China_Emblem_PLA.svg"
        source_url = file_page_url("zh-cn", title)
        self.ledger.add_media_candidates("Q1", [title])
        self.ledger.register_resource(
            resource_key=f"image:Q1:{title}", resource_type="image",
            source_url=source_url, qid="Q1", title="工程兵", page_id=1,
            revision_id=None, metadata_json=json.dumps({
                "实体名称": "工程兵", "实体标识": "Q1",
                "正文原文语言代码": "zh-cn", "图片来源": source_url,
                "图注": "中国人民解放军军徽",
                "许可证": "Public domain",
            }, ensure_ascii=False),
        )
        self.ledger.mark_complete(f"image:Q1:{title}", image_path, digest, 200)
        self.ledger.select_media("Q1", title, f"image:Q1:{title}")

        collector._refresh_image_source_csv()

        with (self.root / "img" / "image_sources.csv").open(
            encoding="utf-8-sig", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            self.assertEqual(
                reader.fieldnames,
                [
                    "local_file", "entity", "qid", "text_language", "image_url",
                    "caption", "license", "sha256",
                ],
            )
        self.assertEqual(rows[0]["image_url"], source_url)
        self.assertEqual(rows[0]["caption"], "中国人民解放军军徽")
        self.assertEqual([name for name in rows[0] if name.endswith("url")], ["image_url"])

    def test_english_text_keeps_language_and_fixed_revision_url(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger

        def fake_get_json(_url, params=None):
            if params and params.get("action") == "query":
                return ({"query": {"pages": [{
                    "pageid": 5, "title": "English article",
                    "revisions": [{"revid": 20, "timestamp": "2026-08-14T00:00:00Z",
                                   "sha1": "abc"}],
                }]}}, 200)
            return ({"parse": {
                "displaytitle": "English article",
                "text": "<p>English battlefield text.</p>", "images": [],
            }}, 200)

        collector.http = type("FakeHttp", (), {"get_json": staticmethod(fake_get_json)})()
        outcome = collector._collect_one_text("Q2", {
            "实体名称": "英文测试实体", "实体标识": "Q2",
            "检索关键词": "English article",
            "国别": "美国", "所属范围": "武器装备/地面装备",
            "维基词条": "English article", "原文语言代码": "en",
        })
        self.assertEqual(outcome, "新增正文")
        record = json.loads(
            (self.root / "text" / "English article.json").read_text(encoding="utf-8")
        )
        self.assertEqual(record["source"]["language"], "en")
        self.assertEqual(record["source"]["url"], "https://en.wikipedia.org/w/index.php?oldid=20")
        self.assertEqual(record["content"]["html"], "<p>English battlefield text.</p>")
        self.assertEqual(record["content"]["navboxes"], [])
        text = self.ledger.latest_text("Q2")
        self.assertEqual(json.loads(text["metadata_json"])["正文语言代码"], "en")

    def test_missing_old_image_is_omitted_from_source_csv(self) -> None:
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"data_root": self.root})()
        collector.ledger = self.ledger
        text_path = self.root / "text" / "实体.json"
        text_digest = atomic_replace(text_path, b"{}")
        self.ledger.register_resource(
            resource_key="text:zh-cn:Q1:10", resource_type="text",
            source_url="https://example.test/?oldid=10", qid="Q1", title="实体",
            page_id=1, revision_id=10,
            metadata_json=json.dumps({"正文语言代码": "zh-cn"}),
        )
        self.ledger.mark_complete("text:zh-cn:Q1:10", text_path, text_digest, 200)
        self.ledger.add_media_candidates("Q1", ["File:Old.jpg"])
        self.ledger.register_resource(
            resource_key="image:Q1:File:Old.jpg", resource_type="image",
            source_url="https://example.test/old.jpg", qid="Q1", title="实体",
            page_id=2, revision_id=None, metadata_json="{}",
        )
        missing_path = self.root / "img" / "已删除旧图片.jpg"
        self.ledger.mark_complete(
            "image:Q1:File:Old.jpg", missing_path, "missing", 200
        )
        self.ledger.select_media("Q1", "File:Old.jpg", "image:Q1:File:Old.jpg")

        collector._refresh_image_source_csv()

        csv_text = (self.root / "img" / "image_sources.csv").read_text(encoding="utf-8-sig")
        self.assertEqual(len(csv_text.splitlines()), 1)

    def test_mediawiki_maxlag_is_not_valid_data(self) -> None:
        client = object.__new__(HttpClient)
        client.config = type("Config", (), {"max_retries": 1})()
        client.get = lambda *_args, **_kwargs: (
            json.dumps({"error": {"code": "maxlag", "info": "busy", "lag": 0}}).encode(),
            200,
        )
        with self.assertRaisesRegex(RuntimeError, "持续繁忙"):
            client.get_json("https://example.test/api")

    def test_http_timeout_reports_next_retry(self) -> None:
        client = object.__new__(HttpClient)
        client.config = type("Config", (), {
            "max_retries": 2, "timeout_seconds": 30, "delay_seconds": 0,
            "user_agent": "MMKG-Test",
        })()
        client.last_request = 0.0

        class Response:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            @staticmethod
            def read():
                return b"ok"

        terminal = io.StringIO()
        with (
            patch(
                "crawler_engine._NETWORK_WORKER.run",
                new=run_network_worker_in_process,
            ),
            patch(
                "crawler_engine.urllib.request.urlopen",
                side_effect=[TimeoutError("timed out"), Response()],
            ),
            patch("crawler_engine.time.sleep"),
            redirect_stderr(terminal),
        ):
            data, status = client.get("https://zh.wikipedia.org/w/api.php")

        self.assertEqual((data, status), (b"ok", 200))
        output = terminal.getvalue()
        self.assertIn("网络请求失败（zh.wikipedia.org）", output)
        self.assertIn("timed out", output)
        self.assertIn("1秒后重试（2/2）", output)

    def test_rate_limit_waits_and_retries_the_same_request(self) -> None:
        client = object.__new__(HttpClient)
        client.config = type("Config", (), {
            "max_retries": 1, "timeout_seconds": 30, "delay_seconds": 0,
            "user_agent": "MMKG-Test",
        })()
        client.last_request = 0.0
        terminal = io.StringIO()
        with (
            patch(
                "crawler_engine.request_bytes",
                side_effect=[
                    RateLimitError("HTTP 429", 429, 10),
                    RateLimitError("HTTP 429", 429, 20),
                    (b"ok", 200),
                ],
            ),
            patch("crawler_engine.time.sleep") as sleep,
            redirect_stderr(terminal),
        ):
            data, status = client.get("https://zh.wikipedia.org/w/api.php")

        self.assertEqual((data, status), (b"ok", 200))
        self.assertEqual([item.args[0] for item in sleep.call_args_list], [10, 20])
        output = terminal.getvalue()
        self.assertEqual(output.count("Wikimedia限流"), 2)
        self.assertEqual(output.count("暂停采集"), 2)
        self.assertEqual(output.count("限流等待结束，继续采集"), 2)
        self.assertIn("zh.wikipedia.org", output)
        self.assertIn("HTTP 429", output)
        self.assertRegex(output, r"Retry-After=10秒")
        self.assertRegex(output, r"Retry-After=20秒")
        self.assertRegex(output, r"预计继续：\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")

    def test_rate_limit_with_padded_float_retry_after_still_waits(self) -> None:
        # A25：`Retry-After:  120.0 `这类合法值过去被isdigit判成“未提供”而直接中止
        # 批次；现在解析成等待秒数，暂停后重试同一请求。
        client = object.__new__(HttpClient)
        client.config = type("Config", (), {
            "max_retries": 1, "timeout_seconds": 30, "delay_seconds": 0,
            "user_agent": "MMKG-Test",
        })()
        client.last_request = 0.0
        rate_limited: list[Exception] = []

        def fake_request(*_args, **_kwargs):
            if not rate_limited:
                try:
                    _network_result(("http", 429, "Too Many Requests", " 120.0 ", ""))
                except RateLimitError as error:
                    rate_limited.append(error)
                    raise
            return b"ok", 200

        terminal = io.StringIO()
        with (
            patch("crawler_engine.request_bytes", side_effect=fake_request),
            patch("crawler_engine.time.sleep") as sleep,
            redirect_stderr(terminal),
        ):
            data, status = client.get("https://zh.wikipedia.org/w/api.php")

        self.assertEqual(rate_limited[0].retry_after, 120.0)
        self.assertEqual((data, status), (b"ok", 200))
        self.assertEqual([item.args[0] for item in sleep.call_args_list], [120.0])
        self.assertIn("Retry-After=120秒", terminal.getvalue())

    def test_retry_after_accepts_http_date_format(self) -> None:
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from crawler_engine import _retry_after_seconds

        future = datetime.now(timezone.utc) + timedelta(seconds=90)
        header = format_datetime(future, usegmt=True)
        seconds = _retry_after_seconds(header)
        self.assertIsNotNone(seconds)
        self.assertTrue(85 <= seconds <= 95)
        self.assertEqual(_retry_after_seconds("42"), 42.0)
        # A25：合法但非纯整数的值不能被当成“未提供等待时间”而中止批次
        self.assertEqual(_retry_after_seconds(" 120 "), 120.0)
        self.assertEqual(_retry_after_seconds("120.0"), 120.0)
        self.assertEqual(_retry_after_seconds("+120"), 120.0)
        self.assertEqual(_retry_after_seconds("-5"), 0.0)
        self.assertIsNone(_retry_after_seconds("not-a-date"))
        self.assertIsNone(_retry_after_seconds(None))

    def test_rate_limit_without_retry_time_stops_batch(self) -> None:
        seed = Seed("测试实体", "通用", "战略、条令与战术/军事战略")
        collector = object.__new__(WikiCollector)
        collector.config = type("Config", (), {"db_path": self.root / "state.sqlite3"})()
        collector.ledger = self.ledger

        def rate_limited(_seed):
            raise RateLimitError("HTTP 429 Too many requests", 429, None)

        collector._resolve_seed = rate_limited
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            result = collector.crawl_seeds([seed])

        output = terminal.getvalue()
        self.assertEqual(result["失败"], 1)
        self.assertIn("Wikimedia限流，停止本轮", output)

    def test_image_download_retries_from_partial_file(self) -> None:
        client = object.__new__(HttpClient)
        client.config = type("Config", (), {
            "max_retries": 2, "timeout_seconds": 30, "delay_seconds": 0,
            "user_agent": "MMKG-Test", "max_media_bytes": 1024,
        })()
        client.last_request = 0.0
        requests = []

        class Response:
            def __init__(self, status, chunks):
                self.status = status
                self.headers = {"Content-Length": "3"}
                self.chunks = iter(chunks)

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self, _size):
                value = next(self.chunks)
                if isinstance(value, Exception):
                    raise value
                return value

        responses = iter([
            Response(200, [b"abc", TimeoutError("timed out")]),
            Response(206, [b"def", b""]),
        ])

        def open_url(request, timeout):
            requests.append((request, timeout))
            return next(responses)

        part = self.root / "state" / "image.part"
        terminal = io.StringIO()
        with (
            patch(
                "crawler_engine._NETWORK_WORKER.run",
                new=run_network_worker_in_process,
            ),
            patch("crawler_engine.urllib.request.urlopen", side_effect=open_url),
            patch("crawler_engine.time.sleep"),
            redirect_stderr(terminal),
        ):
            status, total = client.download(
                "https://upload.wikimedia.org/image.png", part
            )

        self.assertEqual((status, total), (206, 6))
        self.assertEqual(part.read_bytes(), b"abcdef")
        self.assertIsNone(requests[0][0].get_header("Range"))
        self.assertEqual(requests[1][0].get_header("Range"), "bytes=3-")
        self.assertIn("1秒后重试（2/2）", terminal.getvalue())

    def test_atomic_replace_produces_expected_hash(self) -> None:
        path = self.root / "文件.bin"
        digest = atomic_replace(path, "内容".encode())
        self.assertEqual(digest, sha256_file(path))

    def test_atomic_replace_retries_on_transient_permission_error(self) -> None:
        # A53：首次rename撞瞬时锁（杀毒扫描等），0.5秒后重试成功
        path = self.root / "wiki.toml"
        calls = {"n": 0}
        real_replace = Path.replace

        def flaky_replace(self_path, target):
            calls["n"] += 1
            if calls["n"] == 1:
                raise PermissionError(5, "拒绝访问", "wiki.toml")
            return real_replace(self_path, target)

        with patch("pathlib.Path.replace", new=flaky_replace), \
                patch("crawler_engine.time.sleep"):
            digest = atomic_replace(path, "新配置".encode())

        self.assertEqual(digest, sha256_file(path))
        self.assertEqual(path.read_bytes(), "新配置".encode())
        self.assertEqual(calls["n"], 2)
        self.assertFalse(path.with_suffix(".toml.tmp").exists())

    def test_atomic_replace_raises_after_retries_exhausted(self) -> None:
        path = self.root / "wiki.toml"
        with patch(
            "pathlib.Path.replace",
            side_effect=PermissionError(5, "拒绝访问", "wiki.toml"),
        ), patch("crawler_engine.time.sleep"):
            with self.assertRaises(PermissionError):
                atomic_replace(path, "新配置".encode())
        self.assertFalse(path.exists())  # 目标从未被替换成功


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class TimeEstimatorTests(unittest.TestCase):
    """A48：采集阶段剩余时长显示（滑窗≤50中位数、首格起算、阶段重置）。"""

    def test_format_duration_tqdm_style(self) -> None:
        self.assertEqual(format_duration(0), "0:00")
        self.assertEqual(format_duration(-3), "0:00")
        self.assertEqual(format_duration(59), "0:59")
        self.assertEqual(format_duration(65), "1:05")
        self.assertEqual(format_duration(3600), "1:00:00")
        self.assertEqual(format_duration(3661), "1:01:01")

    def test_first_tick_gives_finite_estimate(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(10)
        estimator.tick(1)
        self.assertGreaterEqual(estimator.eta_seconds(), 0.0)

    def test_same_item_extra_lines_do_not_double_count(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(3)
        estimator.tick(1)          # t=0
        estimator.tick(1)          # 同条目第二行，不采样
        clock.t = 6.0
        estimator.tick(2)          # 样本=6秒（1→2的完整条目耗时）
        self.assertEqual(estimator.eta_seconds(), 6.0)

    def test_window_caps_at_50_and_uses_median(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(window=50, clock=clock)
        estimator.begin_phase(100)
        for item in range(1, 12):
            estimator.tick(item)
            clock.t += 1.0        # 前10个样本各1秒
        for item in range(12, 62):
            estimator.tick(item)
            clock.t += 10.0       # 后50个样本各10秒
        # 窗口只剩最近50个10秒样本：(100-61)×10=390
        self.assertEqual(estimator.eta_seconds(), 390.0)

    def test_phase_reset_drops_previous_samples(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(5)
        for item in range(1, 5):
            estimator.tick(item)
            clock.t += 100.0
        estimator.begin_phase(5)  # 阶段切换清空
        estimator.tick(1)
        clock.t += 1.0
        estimator.tick(2)         # 新样本=1秒：(5-2)×1=3
        self.assertEqual(estimator.eta_seconds(), 3.0)

    def test_progress_line_plain_format_without_estimator(self) -> None:
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            progress_line(3, 10, "测试", "状态")
        self.assertEqual(terminal.getvalue(), "[3/10] 测试：状态\n")

    def test_progress_line_compact_prefix_with_estimator(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(10)
        estimator.tick(1)
        clock.t = 5.0
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            progress_line(2, 10, "关键词", "状态", estimator=estimator, item_no=2)
        self.assertEqual(terminal.getvalue(), "[2/10 0:05<0:40] 关键词：状态\n")

    def test_progress_line_elapsed_is_run_level_not_phase_level(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(3)
        estimator.tick(1)
        clock.t = 100.0
        estimator.begin_phase(2)  # 阶段切换不影响总计时
        estimator.tick(1)
        clock.t = 101.0
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            progress_line(1, 2, "k", "s", estimator=estimator, item_no=1)
        # 已用=101秒；剩余=(2-1)×1秒样本=1秒
        self.assertEqual(terminal.getvalue(), "[1/2 1:41<0:01] k：s\n")

    def test_instant_items_do_not_sample_or_count(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(4)  # 本阶段计入条目=2条网络条目
        estimator.tick(1, count=False)   # 瞬时条目
        clock.t = 2.0
        estimator.tick(2)                # 网络条目1：首条，无样本
        clock.t = 2.5
        estimator.tick(3, count=False)   # 瞬时条目：不采样、不推进采样起点
        clock.t = 4.5
        estimator.tick(4)                # 样本=4.5-2.0=2.5（若瞬时条推进起点则为2.0）
        self.assertEqual(estimator.eta_seconds(), 5.0)  # (4-2)×2.5

    def test_all_instant_phase_eta_zero(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(0)  # 全部缓存命中 → 阶段计入总数0
        for item in range(1, 6):
            estimator.tick(item, count=False)
        self.assertEqual(estimator.eta_seconds(), 0.0)

    def test_progress_line_count_flag_flows_through(self) -> None:
        clock = FakeClock()
        estimator = TimeEstimator(clock=clock)
        estimator.begin_phase(2)
        terminal = io.StringIO()
        with redirect_stderr(terminal):
            progress_line(1, 3, "k", "读取缓存", estimator=estimator, count=False)
            clock.t = 2.0
            progress_line(2, 3, "k2", "搜索词条", estimator=estimator)
        # 瞬时条目未计入done；网络条目done=1 → 剩余(2-1)×阶段均值(2秒/1)=2秒
        self.assertEqual(estimator.eta_seconds(), 2.0)


if __name__ == "__main__":
    unittest.main()
