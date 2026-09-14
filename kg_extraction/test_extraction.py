from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path

from core import (
    EXTRACTION_PROMPT, CrawlerError, DataError, DeepSeekClient, LlmSettings,
    NetworkError, load_llm_config, render_prompt,
)
from dedup import (
    DEDUP_TEMPLATE, _valid_verdicts, apply_merges, generate_candidates,
    judge_candidates, record_verdicts, run_dedup,
)
from extractor import (
    _load_article, attach_image, attach_qids, build_extraction_plan,
    build_image_index, build_qid_cache, compact_navboxes, extract_articles,
    lookup_image, validate_extraction,
)
from merge import CanonicalMerger, export_csv, load_generic_keys, normalize_name
from run import build_parser
from store import CanonicalStore, KgStore


class ExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = KgStore(self.root / "kg.sqlite3")
        self.canonical = CanonicalStore(self.root / "kg_merged.sqlite3")

    def tearDown(self) -> None:
        self.store.close()
        self.canonical.close()
        self.temp.cleanup()

    def test_prompt_excludes_persons_and_events_and_defines_relations(self) -> None:
        self.assertIn("不抽取人物", EXTRACTION_PROMPT)
        self.assertIn("事件", EXTRACTION_PROMPT)
        self.assertIn("前政权军队、历史战争时期组织、他国军队组织一律不收", EXTRACTION_PROMPT)
        for relation in (
            "隶属", "装备", "运用", "对抗", "衍生", "承担",
            "研制", "搭载", "部署", "支援", "改编", "指挥", "协同", "具备",
        ):
            self.assertIn(relation, EXTRACTION_PROMPT)
        self.assertIn("country", EXTRACTION_PROMPT)
        self.assertIn("status", EXTRACTION_PROMPT)
        self.assertIn("description", EXTRACTION_PROMPT)
        self.assertIn("attributes", EXTRACTION_PROMPT)
        self.assertIn("官方口径", EXTRACTION_PROMPT)
        self.assertIn("M1艾布拉姆斯", EXTRACTION_PROMPT)
        self.assertNotIn("evidence", EXTRACTION_PROMPT)
        self.assertIn("导航框", EXTRACTION_PROMPT)
        self.assertNotIn("{{", EXTRACTION_PROMPT)

    def test_validate_accepts_valid_entities_and_relations(self) -> None:
        payload = {
            "entities": [
                {"name": "中国人民解放军陆军", "type": "兵力与军事组织/军队、军种与兵种",
                 "aliases": ["中国陆军", "人民陆军"], "country": "中国",
                 "status": "现役",
                 "description": "中国人民解放军的主要军种，负责陆地作战。"},
                {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备", "aliases": [],
                 "attributes": {
                     "重量": "52吨",
                     "主武器": "125毫米ZPT-98坦克炮",
                     "副武器": ["12.7毫米机枪", "7.62毫米同轴机枪"],
                 }},
            ],
            "relations": [
                {"head": "中国人民解放军陆军", "relation": "装备",
                 "tail": "ZTZ-99主战坦克", "evidence": "拥有世界先进的99式主战坦克。"},
            ],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 0)
        self.assertEqual([item["name"] for item in entities],
                         ["中国人民解放军陆军", "ZTZ-99主战坦克"])
        self.assertEqual(entities[0]["aliases"], ["中国陆军", "人民陆军"])
        self.assertEqual(entities[0]["country"], "中国")
        self.assertEqual(entities[0]["status"], "现役")
        self.assertEqual(entities[0]["description"], "中国人民解放军的主要军种，负责陆地作战。")
        self.assertIsNone(entities[1]["country"])
        self.assertIsNone(entities[1]["status"])
        self.assertIsNone(entities[1]["description"])
        self.assertEqual(entities[1]["attributes"], {
            "重量": "52吨",
            "主武器": "125毫米ZPT-98坦克炮",
            "副武器": "12.7毫米机枪；7.62毫米同轴机枪",
        })
        self.assertIsNone(entities[0]["attributes"])
        self.assertEqual(len(relations), 1)

    def test_validate_drops_non_dict_attributes(self) -> None:
        payload = {
            "entities": [
                {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
                 "attributes": ["重量", "52吨"]},
            ],
            "relations": [],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 1)
        self.assertIsNone(entities[0]["attributes"])

    def test_attach_image_links_only_source_entity(self) -> None:
        img_dir = self.root / "img"
        img_dir.mkdir()
        (img_dir / "测试坦克.jpg").write_bytes(b"x")
        entities = [
            {"qid": "Q9", "image": None},
            {"qid": None, "image": None},
        ]
        attach_image(entities, "Q9", str(img_dir / "测试坦克.jpg"))
        self.assertEqual(entities[0]["image"], str(img_dir / "测试坦克.jpg"))
        self.assertIsNone(entities[1]["image"])

    def test_image_index_lookup_with_legacy_fallback(self) -> None:
        img_dir = self.root / "img"
        img_dir.mkdir()
        (img_dir / "测试坦克.jpg").write_bytes(b"x")
        (img_dir / "别的实体_01.png").write_bytes(b"y")
        (img_dir / "别的实体.png").write_bytes(b"z")
        (img_dir / "仅遗留词条_01.webp").write_bytes(b"w")
        index = build_image_index(img_dir)
        self.assertEqual(
            lookup_image(index, "测试坦克"), str(img_dir / "测试坦克.jpg")
        )
        self.assertEqual(
            lookup_image(index, "别的实体"), str(img_dir / "别的实体.png")
        )
        self.assertEqual(
            lookup_image(index, "仅遗留词条"), str(img_dir / "仅遗留词条_01.webp")
        )
        self.assertIsNone(lookup_image(index, "不存在的文章"))
        self.assertEqual(build_image_index(None), {})

    def test_validate_normalizes_country_and_rejects_bad_status(self) -> None:
        payload = {
            "entities": [
                {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备",
                 "aliases": [], "country": "通用", "status": "已退役"},
                {"name": "M1艾布拉姆斯", "type": "武器装备/地面装备",
                 "aliases": [], "country": "俄罗斯", "status": "已撤销"},
                {"name": "闪击战", "type": "战略、条令与战术/战术与作战方法",
                 "aliases": [], "status": "现役"},
            ],
            "relations": [],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 3)
        self.assertEqual(entities[0]["country"], None)
        self.assertEqual(entities[0]["status"], "已退役")
        self.assertEqual(entities[1]["country"], None)
        self.assertEqual(entities[1]["status"], None)
        self.assertEqual(entities[2]["status"], None)

    def test_attach_qids_uses_aliases_and_cache(self) -> None:
        entities = [
            {"name": "PTL-02轮式突击炮", "aliases": ["02式100毫米轮式突击炮"],
             "qid": None},
            {"name": "ZBD-04步兵战车", "aliases": [], "qid": None},
            {"name": "未知装备", "aliases": [], "qid": None},
        ]
        attach_qids(entities, "02式100毫米轮式突击炮", "Q-Article",
                    {"zbd-04步兵战车": "Q-Cache"})
        self.assertEqual(entities[0]["qid"], "Q-Article")
        self.assertEqual(entities[1]["qid"], "Q-Cache")
        self.assertIsNone(entities[2]["qid"])

    def test_validate_enforces_relation_domains(self) -> None:
        payload = {
            "entities": [
                {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备", "aliases": []},
                {"name": "ZPT-98主炮", "type": "武器装备/地面装备", "aliases": []},
                {"name": "某集团军", "type": "兵力与军事组织/部队与作战单位",
                 "aliases": []},
            ],
            "relations": [
                {"head": "ZTZ-99主战坦克", "relation": "装备", "tail": "ZPT-98主炮",
                 "evidence": "装备一门主炮。"},
                {"head": "某集团军", "relation": "装备", "tail": "ZTZ-99主战坦克",
                 "evidence": "列装99式。"},
            ],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 1)
        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0]["head"], "某集团军")

    def test_validate_enforces_development_head_subtypes(self) -> None:
        payload = {
            "entities": [
                {"name": "北方工业", "type": "兵力与军事组织/军工企业", "aliases": []},
                {"name": "某指挥机构", "type": "兵力与军事组织/指挥机构", "aliases": []},
                {"name": "坦克", "type": "武器装备/地面装备", "aliases": []},
            ],
            "relations": [
                {"head": "北方工业", "relation": "研制", "tail": "坦克"},
                {"head": "某指挥机构", "relation": "研制", "tail": "坦克"},
            ],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 1)
        self.assertEqual(len(relations), 1)
        self.assertEqual(relations[0]["head"], "北方工业")

    def test_validate_drops_person_type_unknown_endpoint_and_self_loop(self) -> None:
        payload = {
            "entities": [
                {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备", "aliases": []},
                {"name": "蔡志军", "type": "人物/将领", "aliases": []},
            ],
            "relations": [
                {"head": "ZTZ-99主战坦克", "relation": "对抗",
                 "tail": "不存在的实体", "evidence": "依据"},
                {"head": "ZTZ-99主战坦克", "relation": "衍生",
                 "tail": "ZTZ-99主战坦克", "evidence": ""},
                {"head": "ZTZ-99主战坦克", "relation": "部署",
                 "tail": "ZTZ-99主战坦克", "evidence": "依据"},
            ],
        }
        entities, relations, invalid = validate_extraction(payload)
        self.assertEqual(invalid, 4)
        self.assertEqual([item["name"] for item in entities], ["ZTZ-99主战坦克"])
        self.assertEqual(relations, [])

    def test_store_resume_skips_processed_article(self) -> None:
        response = {"entities": [], "relations": []}
        self.store.save_extraction("article.json", "Q1", 10, "hash-a", response, [], [], 0)
        self.assertTrue(self.store.is_processed("article.json", "hash-a"))
        self.assertFalse(self.store.is_processed("article.json", "hash-b"))
        self.assertEqual(self.store.processed_articles(), 1)

    def test_store_counts_and_type_breakdown(self) -> None:
        response = {"entities": [], "relations": []}
        entities = [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [], "qid": None},
            {"name": "步兵", "type": "兵力与军事组织/军队、军种与兵种",
             "aliases": [], "qid": None},
        ]
        relations = [{
            "head": "步兵", "relation": "装备", "tail": "坦克", "evidence": "依据",
        }]
        self.store.save_extraction(
            "a.json", "Q1", 1, "hash-a", response, entities, relations, 0,
            {"prompt_tokens": 12, "completion_tokens": 7},
        )
        self.assertEqual(self.store.entity_count(), 2)
        self.assertEqual(self.store.relation_count(), 1)
        self.assertEqual(
            [tuple(row) for row in self.store.entities_by_type()],
            [("兵力与军事组织/军队、军种与兵种", 1), ("武器装备/地面装备", 1)],
        )
        self.assertEqual(
            [tuple(row) for row in self.store.relations_by_type()],
            [("装备", 1)],
        )

    def test_export_json_mirrors_store(self) -> None:
        # D-112：extract后同步导出的可读JSON镜像，含实体/关系与运行元数据
        path = self.root / "text" / "测试坦克.json"
        self.store.save_extraction(
            str(path), "Q9", 42, "digest", {"entities": []},
            [
                {"name": "测试坦克", "type": "武器装备/地面装备", "aliases": ["甲"],
                 "country": "中国", "status": "现役", "description": "简介",
                 "image": None, "attributes": {"重量": "50吨"}, "qid": "Q9"},
                {"name": "测试炮", "type": "武器装备/地面装备", "aliases": [],
                 "country": None, "status": None, "description": None,
                 "image": None, "attributes": None, "qid": None},
            ],
            [{"head": "测试坦克", "relation": "搭载", "tail": "测试炮"}],
            1, {"prompt_tokens": 10, "completion_tokens": 20},
        )
        out = self.root / "kg_extract.json"
        self.store.export_json(out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["articles"]), 1)
        article = payload["articles"][0]
        self.assertEqual(article["status"], "completed")
        self.assertEqual(article["qid"], "Q9")
        self.assertEqual(article["invalid"], 1)
        self.assertEqual(article["prompt_tokens"], 10)
        self.assertEqual(len(article["entities"]), 2)
        self.assertEqual(article["entities"][0]["attributes"], {"重量": "50吨"})
        self.assertEqual(
            [relation["head"] for relation in article["relations"]], ["测试坦克"]
        )
        # 失败记录也出现在镜像中（含失败原因与熔断计数）
        self.store.mark_failed(str(path), "Q9", 42, "digest", "模拟失败")
        self.store.export_json(out)
        payload = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(payload["articles"][0]["status"], "failed")
        self.assertEqual(payload["articles"][0]["last_error"], "模拟失败")
        self.assertEqual(payload["articles"][0]["failed_attempts"], 1)

    def test_render_prompt_rejects_missing_section(self) -> None:
        with self.assertRaises(ValueError):
            render_prompt("不存在的小节", {})

    def test_load_llm_config_parses_reasoning_effort_and_rejects_bad_value(self) -> None:
        config = self.root / "config.toml"
        config.write_text(
            """[llm]
base_url = "https://api.example.com"
model = "m"
api_key_env = "K"
timeout_seconds = 60
max_retries = 2
temperature = 0.2
reasoning_effort = "low"
""", encoding="utf-8")
        settings = load_llm_config(config)
        self.assertEqual(settings.reasoning_effort, "low")
        config.write_text(
            """[llm]
base_url = "https://api.example.com"
model = "m"
api_key_env = "K"
timeout_seconds = 60
max_retries = 2
temperature = 0.2
reasoning_effort = "ultra"
""", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_llm_config(config)

    def test_load_llm_config_tolerates_utf8_bom(self) -> None:
        config = self.root / "config.toml"
        config.write_bytes(b"\xef\xbb\xbf" + """[llm]
base_url = "https://api.example.com"
model = "m"
api_key_env = "K"
timeout_seconds = 60
max_retries = 2
temperature = 0.2
""".encode("utf-8"))
        settings = load_llm_config(config)
        self.assertEqual(settings.base_url, "https://api.example.com")

    def test_extract_force_reprocesses_completed_article(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        article = {
            "schema_version": 3,
            "entity": {"name": "测试坦克", "keyword": "测试坦克", "qid": "Q9"},
            "source": {"language": "zh-cn", "revision_id": 42},
            "content": {"html": "<p>测试炮兵装备测试坦克。</p>", "navboxes": []},
        }
        (data_dir / "测试坦克.json").write_text(
            json.dumps(article, ensure_ascii=False), encoding="utf-8"
        )

        class FakeClient:
            def __init__(self):
                self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}

            def chat_json(self, _system, _user):
                return {"entities": [], "relations": []}

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            first = extract_articles(data_dir, self.store, FakeClient(), None)
            second = extract_articles(data_dir, self.store, FakeClient(), None)
            third = extract_articles(data_dir, self.store, FakeClient(), None, force=True)

        self.assertEqual(first["文章"], 1)
        self.assertEqual(second["文章"], 0)
        self.assertEqual(third["文章"], 1)
        run = self.store.connection.execute(
            "SELECT prompt_tokens,completion_tokens FROM extraction_runs"
        ).fetchone()
        self.assertEqual(run["prompt_tokens"], 10)
        self.assertEqual(run["completion_tokens"], 5)

    def test_normalize_name_collapses_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_name(" M1  艾布拉姆斯 "), "m1 艾布拉姆斯")
        self.assertEqual(normalize_name("ZTZ-99主战坦克"), "ztz-99主战坦克")

    def test_merge_dedups_by_qid_and_alias(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "中国人民解放军陆军",
             "type": "兵力与军事组织/军队、军种与兵种",
             "aliases": ["中国陆军"], "qid": "Q1"},
            {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备",
             "aliases": [], "qid": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "中国陆军", "type": "兵力与军事组织/军队、军种与兵种",
             "aliases": [], "qid": None},
        ], [], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        self.assertEqual(result["唯一实体"], 2)
        self.assertEqual(result["实体提及合并"], 3)
        self.assertEqual(self.canonical.merged_entity_count(), 2)
        merged = {
            row["name"]: row
            for row in self.canonical.connection.execute("SELECT id,qid,name,aliases_json FROM canonical_entities"
            )
        }
        self.assertEqual(merged["中国人民解放军陆军"]["qid"], "Q1")
        self.assertIn("中国陆军", json.loads(merged["中国人民解放军陆军"]["aliases_json"]))

    def test_merge_relations_dedup_and_homonym_merges(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "中国人民解放军陆军",
             "type": "兵力与军事组织/军队、军种与兵种",
             "aliases": ["中国陆军"], "qid": "Q1"},
            {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备",
             "aliases": [], "qid": None},
        ], [{
            "head": "中国人民解放军陆军", "relation": "装备",
            "tail": "ZTZ-99主战坦克", "evidence": "装备99式主战坦克。",
        }], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "中国陆军", "type": "兵力与军事组织/军队、军种与兵种",
             "aliases": [], "qid": None},
        ], [{
            "head": "中国陆军", "relation": "装备",
            "tail": "ZTZ-99主战坦克", "evidence": "中国陆军装备99式。",
        }], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "突击队", "type": "兵力与军事组织/部队与作战单位",
             "aliases": [], "qid": None},
        ], [{
            "head": "突击队", "relation": "装备",
            "tail": "ZTZ-99主战坦克", "evidence": "突击队装备99式。",
        }], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        self.assertEqual(result["唯一关系"], 2)
        counts = [
            row["source_count"]
            for row in self.canonical.connection.execute("SELECT source_count FROM canonical_relations ORDER BY id"
            )
        ]
        self.assertEqual(counts, [2, 1])

    def test_merge_keeps_same_name_different_countries(self) -> None:
        # D-129：同名但国别都标且不同 → 不并（如中美各有"第1骑兵师"）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "第1骑兵师", "type": "兵力与军事组织/部队与作战单位",
             "aliases": [], "qid": None, "country": "中国"},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "第1骑兵师", "type": "兵力与军事组织/部队与作战单位",
             "aliases": [], "qid": None, "country": "美国"},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 2)
        countries = sorted(
            row["country"] for row in self.canonical.connection.execute(
                "SELECT country FROM canonical_entities"
            )
        )
        self.assertEqual(countries, ["中国", "美国"])

    def test_merge_keeps_same_name_different_families(self) -> None:
        # D-129：同名但类型族不同（组织 vs 装备）→ 不并
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "猎鹰", "type": "武器装备/航空装备",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "猎鹰", "type": "兵力与军事组织/部队与作战单位",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 2)

    def test_merge_drops_self_loop_after_alias_merge(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "PHL-03自行火箭炮", "type": "武器装备/地面装备",
             "aliases": ["卫士-2D"], "qid": "Q1", "country": "中国", "status": "现役"},
            {"name": "卫士-2D", "type": "武器装备/地面装备", "aliases": [],
             "qid": None, "country": None, "status": None},
        ], [{
            "head": "卫士-2D", "relation": "衍生", "tail": "PHL-03自行火箭炮",
            "evidence": "卫士-2D为出口型号。",
        }], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        self.assertEqual(result["唯一实体"], 1)
        self.assertEqual(result["唯一关系"], 0)
        self.assertEqual(result["自环关系丢弃"], 1)

    def test_merge_relation_endpoints_follow_article_source_path(self) -> None:
        # D-144/D-148：同名不同QID分属两篇文章（各自都是本文章节主题）时，
        # 关系端点必须落在“本篇文章自己的那个实体”上，不能按最小id跨篇乱挂。
        # 两篇用不同关系名，避免同一三元组被source_count折叠掩盖错挂。
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
            {"name": "甲型火箭筒", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [{
            "head": "巴祖卡", "relation": "衍生", "tail": "甲型火箭筒",
            "evidence": "甲型火箭筒由巴祖卡衍生。",
        }], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q2", "country": None},
            {"name": "乙型火箭筒", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [{
            "head": "巴祖卡", "relation": "运用", "tail": "乙型火箭筒",
            "evidence": "b文章中巴祖卡用于乙型火箭筒。",
        }], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        self.assertEqual(result["唯一实体"], 4)  # QID不同 → 两个“巴祖卡”各自独立
        self.assertEqual(result["唯一关系"], 2)
        # 同名不同QID → 必须按（名称,QID）取id，不能只按名称
        ids = {
            (row["name"], row["qid"]): row["id"]
            for row in self.canonical.connection.execute(
                "SELECT id,name,qid FROM canonical_entities"
            )
        }
        triples = {
            (row["head"], row["relation"], row["tail"])
            for row in self.canonical.connection.execute(
                "SELECT head,relation,tail FROM canonical_relations"
            )
        }
        # a.json关系只挂a.json的巴祖卡与甲型火箭筒；b.json关系只挂b.json的两个实体
        self.assertEqual(triples, {
            (ids[("巴祖卡", "Q1")], "衍生", ids[("甲型火箭筒", None)]),
            (ids[("巴祖卡", "Q2")], "运用", ids[("乙型火箭筒", None)]),
        })
        self.assertEqual(
            sorted(
                row["source_count"] for row in self.canonical.connection.execute(
                    "SELECT source_count FROM canonical_relations"
                )
            ),
            [1, 1],
        )

    def test_merge_relation_endpoint_prefers_same_article_qid_entity(self) -> None:
        # 同名候选里一篇文章的行带QID、另一篇的行qid为NULL：必须选本篇文章带
        # QID的规范实体（本例b.json是“火箭筒”自己的文章，带Q2）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "甲型导弹", "type": "武器装备/导弹与防空装备",
             "aliases": [], "qid": "Q101", "country": None},
            {"name": "火箭筒", "type": "武器装备/单兵武器",
             "aliases": [], "qid": None, "country": None},
        ], [{
            "head": "甲型导弹", "relation": "衍生", "tail": "火箭筒",
            "evidence": "由火箭筒衍生。",
        }], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "火箭筒", "type": "武器装备/单兵武器",
             "aliases": [], "qid": "Q2", "country": None},
            {"name": "乙型导弹", "type": "武器装备/导弹与防空装备",
             "aliases": [], "qid": "Q102", "country": None},
        ], [{
            "head": "火箭筒", "relation": "衍生", "tail": "乙型导弹",
            "evidence": "衍生出乙型导弹。",
        }], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        # D-144 S归附语义：a.json的无QID“火箭筒”与b.json的Q2行同名同类型 →
        # 归附进Q2组（唯一实体=3），带QID的规范实体不被无QID行顶替
        self.assertEqual(result["唯一实体"], 3)
        ids = {
            (row["name"], row["qid"]): row["id"]
            for row in self.canonical.connection.execute(
                "SELECT id,name,qid FROM canonical_entities"
            )
        }
        self.assertIn(("火箭筒", "Q2"), ids)
        self.assertNotIn(("火箭筒", None), ids)  # 无QID同名行未自成一档
        triples = {
            (row["head"], row["relation"], row["tail"])
            for row in self.canonical.connection.execute(
                "SELECT head,relation,tail FROM canonical_relations"
            )
        }
        # 两条关系的“火箭筒”端点都落在b.json带QID的那个实体上
        self.assertEqual(triples, {
            (ids[("甲型导弹", "Q101")], "衍生", ids[("火箭筒", "Q2")]),
            (ids[("火箭筒", "Q2")], "衍生", ids[("乙型导弹", "Q102")]),
        })

    def test_merge_relation_endpoint_unique_article_unchanged(self) -> None:
        # 名称只在一篇文章出现：端点解析行为不变（仍取该唯一候选）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "独有坦克", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
            {"name": "通用靶车", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q7", "country": None},
        ], [{
            "head": "独有坦克", "relation": "搭载", "tail": "通用靶车",
            "evidence": "搭载靶车。",
        }], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "通用靶车", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        rows = list(self.canonical.connection.execute(
            "SELECT head,tail,source_count FROM canonical_relations"
        ))
        self.assertEqual(len(rows), 1)
        ids = {
            (row["name"], row["qid"]): row["id"]
            for row in self.canonical.connection.execute(
                "SELECT id,name,qid FROM canonical_entities"
            )
        }
        self.assertEqual(rows[0]["head"], ids[("独有坦克", "Q1")])
        self.assertEqual(rows[0]["tail"], ids[("通用靶车", "Q7")])
        self.assertEqual(rows[0]["source_count"], 1)

    def test_merge_relation_endpoint_same_article_tie_breaks_by_min_id(self) -> None:
        # 同一篇文章内同名候选全部带QID时按最小id取值（确定性，保持既有裁决）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "双写榴弹炮", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q8", "country": None},
            {"name": "双写榴弹炮", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q9", "country": None},
            {"name": "目标车辆", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [{
            "head": "双写榴弹炮", "relation": "运用", "tail": "目标车辆",
            "evidence": "运用该炮。",
        }], 0)

        CanonicalMerger(self.store, self.canonical).run()

        heads = [
            row["head"] for row in self.canonical.connection.execute(
                "SELECT head FROM canonical_relations"
            )
        ]
        self.assertEqual(heads, [1])  # 行id 1、2同名同文章 → 取最小id（可复现）

    def test_merge_does_not_bridge_systems_by_bare_designator(self) -> None:
        # D-138/D-141：裸代号“M48”被不同系统共享（坦克别名、防空导弹别名、
        # 导弹主名），一律不作为合并键；宁可漏并，不并错
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "M48巴顿坦克", "type": "武器装备/地面装备",
             "aliases": ["M48"], "qid": None, "country": "美国"},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "榭树导弹系统", "type": "武器装备/防空导弹",
             "aliases": ["M48"], "qid": None, "country": "美国"},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "M48", "type": "武器装备/导弹",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        self.store.save_extraction("d.json", "Q4", 4, "hash-d", {}, [
            {"name": "M48", "type": "武器装备/导弹",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        self.store.save_extraction("e.json", "Q5", 5, "hash-e", {}, [
            {"name": "M48", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)

        result = CanonicalMerger(self.store, self.canonical).run()

        # 裸代号键不并：五组全部各自独立
        self.assertEqual(result["唯一实体"], 5)
        mention_counts = sorted(
            row["mention_count"] for row in self.canonical.connection.execute(
                "SELECT mention_count FROM canonical_entities"
            )
        )
        self.assertEqual(mention_counts, [1, 1, 1, 1, 1])

    def test_merge_keeps_different_qids_separate_by_name(self) -> None:
        # D-141：两边都带QID且不同 → 同名也不并（QID是权威标识）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q2", "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 2)

    def test_merge_qidless_row_joins_qid_cluster(self) -> None:
        # D-141：qid缺失的行仍可按名称并入QID组（多数真实合并场景）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "巴祖卡", "type": "武器装备/地面装备",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 1)

    def test_merge_ambiguous_row_stays_orphan(self) -> None:
        # D-142/R7：无QID行的线索指向两个不同QID → 孤儿，且标记ambiguous
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "甲装备", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "乙装备", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q2", "country": None},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "丙装备", "type": "武器装备/地面装备",
             "aliases": ["甲装备", "乙装备"], "qid": None, "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 3)
        orphan = self.canonical.connection.execute(
            "SELECT ambiguous, mention_count FROM canonical_entities "
            "WHERE name='丙装备'"
        ).fetchone()
        self.assertEqual(int(orphan["ambiguous"]), 1)
        self.assertEqual(int(orphan["mention_count"]), 1)

    def test_merge_multi_qid_key_not_counted_for_attach(self) -> None:
        # D-142/R3：跨2个QID的键（黑鹰）不计入S，也不作合并键
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "V-22鱼鹰", "type": "武器装备/航空装备",
             "aliases": ["黑鹰"], "qid": "Q1", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "S-67", "type": "武器装备/航空装备",
             "aliases": ["黑鹰"], "qid": "Q2", "country": None},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "UH-60", "type": "武器装备/航空装备",
             "aliases": ["黑鹰", "UH-60直升机"], "qid": None, "country": None},
        ], [], 0)
        self.store.save_extraction("d.json", "Q4", 4, "hash-d", {}, [
            {"name": "UH-60", "type": "武器装备/航空装备",
             "aliases": ["UH-60直升机"], "qid": None, "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        # D-143：S=0行只按主名合并（主名UH-60是裸代号，不并）→ 四组独立
        self.assertEqual(result["唯一实体"], 4)

    def test_merge_generic_key_config_excludes(self) -> None:
        # D-142/R6：清单里的通用词键不作合并键，也不计入S
        generic_path = self.root / "generic_keys.txt"
        generic_path.write_text("特种作战司令部\n", encoding="utf-8")
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "特种作战司令部", "type": "兵力与军事组织/部队与作战单位",
             "aliases": [], "qid": None, "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "美国陆军特种作战司令部", "type": "兵力与军事组织/部队与作战单位",
             "aliases": ["特种作战司令部"], "qid": "Q1", "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run(
            generic_keys_path=generic_path)
        self.assertEqual(result["唯一实体"], 2)

    def test_merge_designator_article_qid_cross_article_dropped(self) -> None:
        # D-142/R5：裸代号词条的QID不跨文章信任（M2消歧义页污染）
        self.store.save_extraction("M2.json", "Q219225", 1, "hash-a", {}, [
            {"name": "M2", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q219225", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "M2重机枪", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q219225", "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 2)
        qids = {
            row["name"]: row["qid"] for row in self.canonical.connection.execute(
                "SELECT name,qid FROM canonical_entities"
            )
        }
        self.assertEqual(qids["M2"], "Q219225")  # 词条自身行保留
        self.assertIsNone(qids["M2重机枪"])      # 跨文章行被消毒

    def test_merge_disambig_article_qid_dropped(self) -> None:
        # D-142/R5：消歧义页（正文“可以指”）的QID完全不用
        text_dir = self.root / "text"
        text_dir.mkdir()
        (text_dir / "M2.json").write_text(
            json.dumps({"entity": {"name": "M2", "qid": "Q219225"},
                        "content": {"html": "<p>M2 可以指：多种装备。</p>"}}),
            encoding="utf-8",
        )
        self.store.save_extraction("M2.json", "Q219225", 1, "hash-a", {}, [
            {"name": "M2", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q219225", "country": None},
        ], [], 0)
        result = CanonicalMerger(self.store, self.canonical).run(
            text_dir=text_dir)
        self.assertEqual(result["唯一实体"], 1)
        row = self.canonical.connection.execute(
            "SELECT qid FROM canonical_entities"
        ).fetchone()
        self.assertIsNone(row["qid"])

    def test_dedup_candidates_skip_ambiguous(self) -> None:
        # D-142/R8：歧义孤儿不进入消歧候选（LLM不得把它并回）
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "甲装备", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q1", "country": None},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "乙装备", "type": "武器装备/地面装备",
             "aliases": [], "qid": "Q2", "country": None},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "甲装备改进型", "type": "武器装备/地面装备",
             "aliases": ["甲装备", "乙装备"], "qid": None, "country": None},
        ], [], 0)
        CanonicalMerger(self.store, self.canonical).run()
        orphan_id = self.canonical.connection.execute(
            "SELECT id FROM canonical_entities WHERE name='甲装备改进型'"
        ).fetchone()["id"]
        pairs = generate_candidates(self.canonical, min_similarity=0.3)
        ids = {pair["a"] for pair in pairs} | {pair["b"] for pair in pairs}
        self.assertNotIn(orphan_id, ids)

    def test_merge_restores_image_from_entity_article(self) -> None:
        # D-139：行级qid挂接因名称变体（歼-35 vs 歼-35战斗机）漏挂时，
        # 代表图仍按“文章qid==实体组qid”取到实体自己文章的图
        self.store.save_extraction("歼-35.json", "Q762551", 1, "hash-a", {}, [
            {"name": "歼-35", "type": "武器装备/航空装备",
             "aliases": ["歼-35战斗机"], "qid": None, "country": "中国"},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "歼-35战斗机", "type": "武器装备/航空装备",
             "aliases": [], "qid": "Q762551", "country": None},
        ], [], 0)
        img_dir = self.root / "img"
        img_dir.mkdir()
        (img_dir / "歼-35.jpg").write_bytes(b"")

        CanonicalMerger(self.store, self.canonical).run(img_dir=img_dir)

        rows = list(self.canonical.connection.execute(
            "SELECT image, mention_count FROM canonical_entities"
        ))
        self.assertEqual(len(rows), 1)
        self.assertEqual(Path(rows[0]["image"]), img_dir / "歼-35.jpg")
        self.assertEqual(rows[0]["mention_count"], 2)

    def test_merge_prefers_subject_description_over_longer_mention(self) -> None:
        # a.json 是“坦克”自己的文章（run qid == 实体 qid），简介短但准确
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": None, "status": None,
             "description": "某国研制的主战坦克。", "image": "img/a.jpg"},
        ], [], 0)
        # b.json 只是提到“坦克”，简介长但是上下文描述
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": None, "status": None,
             "description": "在本文中用于对比说明另一型车辆的发动机功率更高的一段很长的上下文描述。",
             "image": None},
        ], [], 0)

        CanonicalMerger(self.store, self.canonical).run()

        row = self.canonical.connection.execute("SELECT description,image FROM canonical_entities"
        ).fetchone()
        self.assertEqual(row["description"], "某国研制的主战坦克。")
        self.assertEqual(row["image"], "img/a.jpg")

    def test_merge_aggregates_description_and_image(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q9", "country": "中国", "status": "现役",
             "description": "短简介。", "image": "img/a.jpg"},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q9", "country": "中国", "status": "现役",
             "description": "这是一段更长的简介，包含更多有价值的内容。",
             "image": None},
        ], [], 0)

        CanonicalMerger(self.store, self.canonical).run()

        row = self.canonical.connection.execute("SELECT description,image FROM canonical_entities"
        ).fetchone()
        self.assertEqual(row["description"], "这是一段更长的简介，包含更多有价值的内容。")
        self.assertEqual(row["image"], "img/a.jpg")

    def test_merge_aggregates_attributes_subject_wins_conflicts(self) -> None:
        # a.json 是“坦克”自己的文章：重量52吨、主武器炮A
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": None, "status": None,
             "description": None, "image": None,
             "attributes": {"重量": "52吨", "主武器": "炮A"}},
        ], [], 0)
        # b.json 只是提及：重量有冲突且多了“速度”——一律丢弃，不补缺
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": None, "status": None,
             "description": None, "image": None,
             "attributes": {"重量": "55吨", "速度": "70千米/时"}},
        ], [], 0)

        CanonicalMerger(self.store, self.canonical).run()

        row = self.canonical.connection.execute("SELECT attributes_json FROM canonical_entities"
        ).fetchone()
        attributes = json.loads(row["attributes_json"])
        self.assertEqual(attributes, {
            "重量": "52吨",  # 只用自己文章属性
            "主武器": "炮A",
        })

    def test_merge_attributes_majority_when_no_subject_article(self) -> None:
        # 无独立词条：每个键多数票，平票取更长值
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "某导弹", "type": "武器装备/导弹与防空装备", "aliases": [],
             "qid": None, "country": None, "status": None,
             "description": None, "image": None,
             "attributes": {"射程": "10公里", "速度": "3马赫"}},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "某导弹", "type": "武器装备/导弹与防空装备", "aliases": [],
             "qid": None, "country": None, "status": None,
             "description": None, "image": None,
             "attributes": {"射程": "10公里", "速度": "3马赫"}},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "某导弹", "type": "武器装备/导弹与防空装备", "aliases": [],
             "qid": None, "country": None, "status": None,
             "description": None, "image": None,
             "attributes": {"射程": "10千米", "速度": "2.8马赫"}},
        ], [], 0)

        CanonicalMerger(self.store, self.canonical).run()

        row = self.canonical.connection.execute("SELECT attributes_json FROM canonical_entities"
        ).fetchone()
        attributes = json.loads(row["attributes_json"])
        self.assertEqual(attributes, {
            "射程": "10公里",  # 2:1 多数票
            "速度": "3马赫",   # 2:1 多数票
        })

    def test_merge_aggregates_country_and_status_by_majority(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": "中国", "status": "现役"},
        ], [], 0)
        self.store.save_extraction("b.json", "Q2", 2, "hash-b", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": "中国", "status": "已退役"},
        ], [], 0)
        self.store.save_extraction("c.json", "Q3", 3, "hash-c", {}, [
            {"name": "坦克", "type": "武器装备/地面装备", "aliases": [],
             "qid": "Q1", "country": "中国", "status": "已退役"},
        ], [], 0)

        CanonicalMerger(self.store, self.canonical).run()

        row = self.canonical.connection.execute("SELECT country,status FROM canonical_entities"
        ).fetchone()
        self.assertEqual(row["country"], "中国")
        self.assertEqual(row["status"], "已退役")

    def test_export_writes_entities_and_relations_csv(self) -> None:
        self.store.save_extraction("a.json", "Q1", 1, "hash-a", {}, [
            {"name": "ZTZ-99主战坦克", "type": "武器装备/地面装备",
             "aliases": ["99式"], "qid": "Q1"},
        ], [], 0)
        CanonicalMerger(self.store, self.canonical).run()
        out_dir = self.root / "export"
        export_csv(self.canonical, out_dir)
        self.assertTrue((out_dir / "entities.csv").exists())
        self.assertTrue((out_dir / "relations.csv").exists())
        text = (out_dir / "entities.csv").read_text(encoding="utf-8-sig")
        self.assertIn("ZTZ-99主战坦克", text)
        self.assertIn("99式", text)

    def test_full_pipeline_with_fake_client(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        article = {
            "schema_version": 3,
            "entity": {"name": "测试坦克", "keyword": "测试坦克", "qid": "Q9"},
            "source": {"language": "zh-cn", "revision_id": 42},
            "content": {"html": "<p>测试炮兵装备测试坦克。</p>", "navboxes": []},
        }
        (data_dir / "测试坦克.json").write_text(
            json.dumps(article, ensure_ascii=False), encoding="utf-8"
        )

        class FakeClient:
            def chat_json(self, _system, _user):
                return {
                    "entities": [
                        {"name": "测试主战坦克", "type": "武器装备/地面装备",
                         "aliases": ["测试坦克"], "country": "中国", "status": "现役"},
                        {"name": "测试炮兵",
                         "type": "兵力与军事组织/军队、军种与兵种", "aliases": [],
                         "country": "中国", "status": "现役"},
                    ],
                    "relations": [
                        {"head": "测试炮兵", "relation": "装备",
                         "tail": "测试主战坦克", "evidence": "装备测试坦克。"},
                    ],
                }

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            totals = extract_articles(data_dir, self.store, FakeClient(), None)

        self.assertEqual(totals["文章"], 1)
        self.assertEqual(totals["实体"], 2)
        self.assertEqual(totals["关系"], 1)
        self.assertEqual(totals["失败"], 0)

        result = CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(result["唯一实体"], 2)
        self.assertEqual(result["唯一关系"], 1)
        qids = {
            row["name"]: row["qid"]
            for row in self.canonical.connection.execute("SELECT name,qid FROM canonical_entities"
            )
        }
        self.assertEqual(qids["测试主战坦克"], "Q9")
        self.assertIsNone(qids["测试炮兵"])
        export_csv(self.canonical, self.root / "out")
        self.assertTrue((self.root / "out" / "relations.csv").exists())

    def test_compact_navboxes_extracts_paths_plain_items_and_retired_marks(self) -> None:
        article = {
            "content": {"navboxes": [{
                "title": "测试装甲战斗车辆",
                "html": (
                    '<table><tbody>'
                    '<tr><th scope="col" class="navbox-title">测试</th></tr>'
                    '<tr><th scope="row" class="navbox-group"><a>坦克</a></th>'
                    '<td class="navbox-list"><table class="navbox-subgroup"><tbody>'
                    '<tr><th scope="row" class="navbox-group">主战坦克</th>'
                    '<td class="navbox-list"><ul>'
                    '<li><a title="ZTZ-96主战坦克">96式坦克</a></li>'
                    '<li><a>59-16轻型坦克</a><sup>×</sup></li>'
                    '<li>无链接装备名</li>'
                    '</ul></td></tr></tbody></table></td></tr>'
                    '<tr><td class="navbox-abovebelow"><ul>'
                    '<li>●上标：可被同时用作外贸出口的装备</li>'
                    '</ul></td></tr>'
                    '</tbody></table>'
                ),
            }]},
        }
        text = compact_navboxes(article)
        self.assertIn("【导航框】测试装甲战斗车辆", text)
        self.assertIn("坦克 > 主战坦克：", text)
        self.assertIn("96式坦克", text)
        self.assertIn("59-16轻型坦克×", text)
        self.assertIn("无链接装备名", text)
        self.assertNotIn("上标", text)

    def test_compact_navboxes_empty_when_no_navboxes(self) -> None:
        self.assertEqual(compact_navboxes({"content": {"navboxes": []}}), "")
        self.assertEqual(compact_navboxes({"content": {}}), "")

    def test_extract_tolerates_file_disappearing_mid_run(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        for name in ("a测试坦克", "b测试坦克"):
            article = {
                "schema_version": 3,
                "entity": {"name": name, "keyword": name, "qid": f"Q-{name}"},
                "source": {"language": "zh-cn", "revision_id": 1},
                "content": {"html": "<p>正文。</p>", "navboxes": []},
            }
            (data_dir / f"{name}.json").write_text(
                json.dumps(article, ensure_ascii=False), encoding="utf-8"
            )

        class FakeClient:
            def __init__(self):
                self.last_usage = None
                self.calls = 0

            def chat_json(self, _system, _user):
                self.calls += 1
                if self.calls == 1:
                    (data_dir / "b测试坦克.json").unlink()  # 处理第一篇时第二篇消失
                return {"entities": [], "relations": []}

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            totals = extract_articles(data_dir, self.store, FakeClient(), None)

        # 并行流水线：两篇都被排入任务；处理中途消失的第二篇按“文件不存在”跳过
        self.assertEqual(totals["文章"], 2)
        self.assertEqual(totals["失败"], 0)

    def test_resume_skips_after_max_failures_and_force_retries(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        article = {
            "schema_version": 3,
            "entity": {"name": "测试坦克", "keyword": "测试坦克", "qid": "Q9"},
            "source": {"language": "zh-cn", "revision_id": 42},
            "content": {"html": "<p>测试炮兵装备测试坦克。</p>", "navboxes": []},
        }
        (data_dir / "测试坦克.json").write_text(
            json.dumps(article, ensure_ascii=False), encoding="utf-8"
        )

        class FailingClient:
            def chat_json(self, _system, _user):
                raise CrawlerError("模拟失败")

        class GoodClient:
            def __init__(self):
                self.last_usage = None

            def chat_json(self, _system, _user):
                return {"entities": [], "relations": []}

        for _ in range(3):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                extract_articles(data_dir, self.store, FailingClient(), None)
        self.assertEqual(self.store.failed_attempts(str(data_dir / "测试坦克.json")), 3)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            skipped = extract_articles(data_dir, self.store, GoodClient(), None)
        self.assertEqual(skipped["跳过失败"], 1)
        self.assertEqual(skipped["文章"], 0)

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            forced = extract_articles(data_dir, self.store, GoodClient(), None, force=True)
        self.assertEqual(forced["文章"], 1)
        self.assertEqual(self.store.failed_attempts(str(data_dir / "测试坦克.json")), 0)

    def _write_article(self, data_dir: Path, name: str, keyword: str,
                       qid: str, revision: int) -> None:
        article = {
            "schema_version": 3,
            "entity": {"name": name, "keyword": keyword, "qid": qid},
            "source": {"language": "zh-cn", "revision_id": revision},
            "content": {"html": "<p>正文。</p>", "navboxes": []},
        }
        (data_dir / f"{name}.json").write_text(
            json.dumps(article, ensure_ascii=False), encoding="utf-8"
        )

    def test_plan_orders_by_seed_birth_and_gates_unsettled(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        self._write_article(data_dir, "b第二轮词条", "第二轮词条", "Q2", 200)
        self._write_article(data_dir, "a基础词条", "基础词条", "Q1", 100)
        self._write_article(data_dir, "c第一轮词条", "第一轮词条", "Q3", 300)
        self._write_article(data_dir, "d未知词条", "未知词条", "Q4", 400)
        seeds = self.root / "wiki.toml"
        seeds.write_text(
            '[[seeds]]\nkeyword = "基础词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n'
            '# LLM增量发现 / 第1轮\n'
            '[[seeds]]\nkeyword = "第一轮词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n'
            '# LLM增量发现 / 第2轮\n'
            '[[seeds]]\nkeyword = "第二轮词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n',
            encoding="utf-8",
        )
        state = self.root / "crawler.sqlite3"
        conn = sqlite3.connect(state)
        conn.execute(
            "CREATE TABLE discovery_articles "
            "(qid TEXT, revision_id INTEGER, status TEXT)"
        )
        conn.execute("INSERT INTO discovery_articles VALUES ('Q1', 100, 'completed')")
        conn.execute("INSERT INTO discovery_articles VALUES ('Q3', 300, 'completed')")
        conn.commit()
        conn.close()

        files, gated, warnings = build_extraction_plan(
            data_dir, seeds_path=seeds, crawler_state_path=state,
        )
        self.assertEqual(
            [f.stem for f in files],
            ["a基础词条", "c第一轮词条", "b第二轮词条", "d未知词条"],
        )
        self.assertEqual({f.stem for f in gated}, {"b第二轮词条"})
        self.assertEqual(warnings, [])

    def test_plan_limit_applies_to_birth_order_queue(self) -> None:
        # D-112：--limit 取诞生顺序队列的前N篇，而不是文件名序前N篇
        data_dir = self.root / "text"
        data_dir.mkdir()
        self._write_article(data_dir, "b第二轮词条", "第二轮词条", "Q2", 200)
        self._write_article(data_dir, "a基础词条", "基础词条", "Q1", 100)
        self._write_article(data_dir, "c第一轮词条", "第一轮词条", "Q3", 300)
        seeds = self.root / "wiki.toml"
        seeds.write_text(
            '[[seeds]]\nkeyword = "基础词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n'
            '# LLM增量发现 / 第1轮\n'
            '[[seeds]]\nkeyword = "第一轮词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n'
            '# LLM增量发现 / 第2轮\n'
            '[[seeds]]\nkeyword = "第二轮词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n',
            encoding="utf-8",
        )
        files, _gated, warnings = build_extraction_plan(
            data_dir, limit=2, seeds_path=seeds,
        )
        self.assertEqual([f.stem for f in files], ["a基础词条", "c第一轮词条"])
        self.assertEqual(warnings, [])

    def test_plan_falls_back_when_state_missing(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        self._write_article(data_dir, "x词条", "基础词条", "Q1", 100)
        seeds = self.root / "wiki.toml"
        seeds.write_text(
            '[[seeds]]\nkeyword = "基础词条"\ncountry = "中国"\n'
            'group = "武器装备/地面装备"\n',
            encoding="utf-8",
        )
        files, gated, warnings = build_extraction_plan(
            data_dir, seeds_path=seeds,
            crawler_state_path=self.root / "none.sqlite3",
        )
        self.assertEqual(len(files), 1)
        self.assertEqual(gated, set())
        self.assertEqual(len(warnings), 1)

    def test_qid_cache_backfills_cross_article_entities(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        for name, qid in (("测试坦克", "Q9"), ("测试炮兵", "Q1")):
            article = {
                "schema_version": 3,
                "entity": {"name": name, "keyword": name, "qid": qid},
                "source": {"language": "zh-cn", "revision_id": 1},
                "content": {"html": "<p></p>", "navboxes": []},
            }
            (data_dir / f"{name}.json").write_text(
                json.dumps(article, ensure_ascii=False), encoding="utf-8"
            )

        cache = build_qid_cache(data_dir)
        self.assertEqual(cache[normalize_name("测试坦克")], "Q9")
        entities = [{"name": "测试坦克", "aliases": [], "qid": None}]
        attach_qids(entities, "无关文章", "Q-X", cache)
        self.assertEqual(entities[0]["qid"], "Q9")

    def test_build_qid_cache_excludes_designator_keys(self) -> None:
        # D-141：裸代号键不进跨篇缓存（M2消歧义页曾把QID分发给所有"M2"别名实体）
        data_dir = self.root / "text"
        data_dir.mkdir()
        for name, entity in (
            ("M2", {"name": "M2", "keyword": "M2", "qid": "Q219225"}),
            ("勃朗宁M2重机枪",
             {"name": "勃朗宁M2重机枪", "keyword": "勃朗宁M2重机枪", "qid": "Q218932"}),
        ):
            article = {
                "schema_version": 3,
                "entity": entity,
                "source": {"language": "zh-cn", "revision_id": 1},
                "content": {"html": "<p></p>", "navboxes": []},
            }
            (data_dir / f"{name}.json").write_text(
                json.dumps(article, ensure_ascii=False), encoding="utf-8"
            )
        cache = build_qid_cache(data_dir)
        self.assertNotIn(normalize_name("M2"), cache)
        self.assertEqual(cache[normalize_name("勃朗宁M2重机枪")], "Q218932")

    def test_build_qid_cache_tolerates_missing_and_null_qid(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        for name, entity in (
            ("缺QID实体", {"name": "缺QID实体", "keyword": "缺QID实体"}),
            ("空QID实体", {"name": "空QID实体", "keyword": "空QID实体", "qid": None}),
            ("正常实体", {"name": "正常实体", "keyword": "正常实体", "qid": "Q7"}),
        ):
            article = {
                "schema_version": 3,
                "entity": entity,
                "source": {"language": "zh-cn", "revision_id": 1},
                "content": {"html": "<p></p>", "navboxes": []},
            }
            (data_dir / f"{name}.json").write_text(
                json.dumps(article, ensure_ascii=False), encoding="utf-8"
            )
        cache = build_qid_cache(data_dir)
        self.assertEqual(cache[normalize_name("正常实体")], "Q7")
        self.assertNotIn(normalize_name("缺QID实体"), cache)
        self.assertNotIn(normalize_name("空QID实体"), cache)

    def test_load_article_rejects_missing_entity_and_source_fields(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        base = {
            "schema_version": 3,
            "entity": {"name": "测试坦克", "keyword": "测试坦克", "qid": "Q9"},
            "source": {"language": "zh-cn", "revision_id": 42},
            "content": {"html": "<p>正文。</p>", "navboxes": []},
        }

        def write(name: str, article: dict) -> Path:
            path = data_dir / f"{name}.json"
            path.write_text(json.dumps(article, ensure_ascii=False), encoding="utf-8")
            return path

        broken = [
            ("缺name", {**base, "entity": {**base["entity"], "name": ""}}),
            ("缺qid", {**base, "entity": {**base["entity"], "qid": None}}),
            ("缺language", {**base, "source": {**base["source"], "language": ""}}),
            ("缺revision", {**base, "source": {**base["source"], "revision_id": "42"}}),
        ]
        for name, article in broken:
            with self.assertRaises(DataError):
                _load_article(write(name, article))
        article, html = _load_article(write("正常", base))
        self.assertEqual(article["entity"]["qid"], "Q9")
        self.assertEqual(html, "<p>正文。</p>")

    def test_extract_articles_counts_malformed_article_as_failure(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        good = {
            "schema_version": 3,
            "entity": {"name": "正常实体", "keyword": "正常实体", "qid": "Q1"},
            "source": {"language": "zh-cn", "revision_id": 1},
            "content": {"html": "<p>正文。</p>", "navboxes": []},
        }
        (data_dir / "正常实体.json").write_text(
            json.dumps(good, ensure_ascii=False), encoding="utf-8"
        )
        bad = {
            "schema_version": 3,
            "entity": {"name": "坏实体"},
            "source": {},
            "content": {"html": "<p></p>"},
        }
        (data_dir / "坏实体.json").write_text(
            json.dumps(bad, ensure_ascii=False), encoding="utf-8"
        )

        class FakeClient:
            def __init__(self):
                self.last_usage = None

            def chat_json(self, _system, _user):
                return {"entities": [], "relations": []}

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            totals = extract_articles(data_dir, self.store, FakeClient(), None)
        # “文章”按任务构建计数：两篇都提交，畸形篇计入失败而不是拖垮整批
        self.assertEqual(totals["文章"], 2)
        self.assertEqual(totals["失败"], 1)

    def test_max_failures_arg_rejects_non_positive(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args(["extract", "--max-failures", "5"]).max_failures, 5)
        with self.assertRaises(SystemExit):
            parser.parse_args(["extract", "--max-failures", "0"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["extract", "--max-failures", "-2"])

    def test_merge_dedup_min_sim_arg_validates_range(self) -> None:
        parser = build_parser()
        self.assertEqual(
            parser.parse_args(["merge"]).dedup_min_sim, 0.6
        )
        self.assertEqual(
            parser.parse_args(["merge", "--dedup-min-sim", "0.7"]).dedup_min_sim, 0.7
        )
        with self.assertRaises(SystemExit):
            parser.parse_args(["merge", "--dedup-min-sim", "0"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["merge", "--dedup-min-sim", "1.5"])

    def test_merge_drain_flag(self) -> None:
        parser = build_parser()
        self.assertTrue(parser.parse_args(["merge"]).drain)
        self.assertFalse(parser.parse_args(["merge", "--no-drain"]).drain)

    def test_json_command_regenerates_mirror(self) -> None:
        # D-124：`json`命令按当前raw库重建kg_extract.json（手工改库后同步镜像）
        from run import main
        path = self.root / "text" / "测试坦克.json"
        self.store.save_extraction(
            str(path), "Q9", 42, "digest", {"entities": []},
            [{"name": "测试坦克", "type": "武器装备/地面装备", "aliases": [],
              "country": None, "status": None, "description": None,
              "image": None, "attributes": None, "qid": "Q9"}],
            [], 0, None,
        )
        state = self.root / "kg.sqlite3"
        self.store.close()
        with redirect_stdout(io.StringIO()):
            code = main(["json", "--state", str(state)])
        self.assertEqual(code, 0)
        payload = json.loads(
            (self.root / "kg_extract.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["articles"][0]["entities"][0]["name"], "测试坦克")
        self.store = KgStore(state)  # 供tearDown正常关闭

    def test_chat_json_retries_when_response_is_not_json(self) -> None:
        class FakeResponse:
            def __init__(self, payload: bytes):
                self.payload = payload

            def read(self) -> bytes:
                return self.payload

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args) -> None:
                return None

        settings = LlmSettings(
            base_url="https://api.example.test", model="m", api_key_env="K",
            timeout_seconds=10, max_retries=3, temperature=0.0,
        )
        client = DeepSeekClient(settings, "test-key")
        responses = [
            b"<html>502 Bad Gateway</html>",  # 接口返回非JSON
            json.dumps({
                "choices": [{"message": {"content": "not-json"}}],
            }).encode("utf-8"),  # 消息内容非JSON
            json.dumps({
                "choices": [{"message": {"content": '{"entities":[]}'}}],
            }).encode("utf-8"),
        ]

        def fake_urlopen(request, timeout):
            return FakeResponse(responses.pop(0))

        with patch("core.urllib.request.urlopen", side_effect=fake_urlopen), \
                patch("core.time.sleep"):
            result = client.chat_json("system", "user")

        self.assertEqual(result, {"entities": []})
        self.assertEqual(responses, [])

    def test_chat_json_raises_after_json_retries_exhausted(self) -> None:
        class FakeResponse:
            def __init__(self, payload: bytes):
                self.payload = payload

            def read(self) -> bytes:
                return self.payload

            def __enter__(self) -> "FakeResponse":
                return self

            def __exit__(self, *_args) -> None:
                return None

        settings = LlmSettings(
            base_url="https://api.example.test", model="m", api_key_env="K",
            timeout_seconds=10, max_retries=3, temperature=0.0,
        )
        client = DeepSeekClient(settings, "test-key")

        def fake_urlopen(request, timeout):
            return FakeResponse(b"not-json")

        with patch("core.urllib.request.urlopen", side_effect=fake_urlopen), \
                patch("core.time.sleep"):
            with self.assertRaisesRegex(NetworkError, "重试后仍失败"):
                client.chat_json("system", "user")

    # ---------- 疑似重复LLM消歧（Cascade ER残余层） ----------

    def _seed_canonical(self) -> None:
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'AH-64阿帕奇直升机','武器装备/航空装备','[]','[]',NULL,NULL,
             '主简介','','{}',3),
            (2,NULL,'AH-64阿帕契直升機','武器装备/航空装备','[]','[]',NULL,NULL,
             '','','{}',2),
            (3,NULL,'99式坦克','武器装备/地面装备','[]','[]',NULL,NULL,
             NULL,NULL,'{}',1);
            INSERT INTO canonical_relations(head,relation,tail,source_count)
            VALUES(2,'装备',3,1);
            """
        )
        self.canonical.connection.commit()

    def test_judge_candidates_parallel_multiple_batches(self) -> None:
        # D-131：多批并行判定，各批判定结果完整汇合
        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0

            def chat_json(self, system: str, _user: str) -> dict:
                self.calls += 1
                payload = json.loads(system.split("候选列表：", 1)[1])
                return {"pairs": [
                    {"a": c["a"], "b": c["b"], "same": True} for c in payload
                ]}

        candidates = [
            {"a": i, "b": i + 100, "a_name": f"甲{i}", "b_name": f"乙{i}"}
            for i in range(1, 7)
        ]
        client = FakeClient()
        verdicts = judge_candidates(client, candidates, batch_size=2, workers=4)
        self.assertEqual(client.calls, 3)
        self.assertEqual(
            sorted((v["a"], v["b"]) for v in verdicts),
            sorted((i, i + 100) for i in range(1, 7)),
        )

    def test_dedup_candidates_judge_apply_and_cache(self) -> None:
        self._seed_canonical()
        candidates = generate_candidates(self.canonical)
        pairs = {(c["a"], c["b"]) for c in candidates}
        self.assertIn((1, 2), pairs)
        self.assertNotIn((1, 3), pairs)

        class FakeClient:
            def __init__(self) -> None:
                self.calls = 0
                self.last_usage = None

            def chat_json(self, _system: str, _user: str) -> dict:
                self.calls += 1
                return {"pairs": [{"a": 1, "b": 2, "same": True}]}

        client = FakeClient()
        result = run_dedup(self.canonical, client, limit=10, batch_size=5)
        self.assertEqual(result["候选对"], 1)
        self.assertEqual(result["合并组"], 1)
        self.assertEqual(self.canonical.merged_entity_count(), 2)
        relations = list(self.canonical.connection.execute(
            "SELECT head,tail,source_count FROM canonical_relations"
        ))
        self.assertEqual(
            [(r["head"], r["tail"], r["source_count"]) for r in relations],
            [(1, 3, 1)],
        )
        survivor = self.canonical.connection.execute(
            "SELECT aliases_json,mention_count,description FROM canonical_entities "
            "WHERE id=1"
        ).fetchone()
        self.assertIn("AH-64阿帕契直升機", json.loads(survivor["aliases_json"]))
        self.assertEqual(survivor["mention_count"], 5)
        self.assertEqual(survivor["description"], "主简介")
        # 缓存：再次运行不产生新候选与新LLM调用
        second = run_dedup(self.canonical, client, limit=10, batch_size=5)
        self.assertEqual(second["候选对"], 0)
        self.assertEqual(client.calls, 1)

    def test_apply_merges_keeps_qid_survivor(self) -> None:
        # D-144：合并幸存者优先保留带QID的实体，避免组丢失QID/代表图
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (5,NULL,'M2HB变体','武器装备/单兵武器','[]','[]',NULL,NULL,
             NULL,NULL,'{}',2),
            (10,'Q218932','M2HB重机枪','武器装备/单兵武器','[]','[]',NULL,NULL,
             NULL,'img.jpg','{}',3);
            INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
            VALUES(5,10,1,'2026-08-24T00:00:00+00:00','m2hb变体','m2hb重机枪');
            """
        )
        self.canonical.connection.commit()
        merged = apply_merges(self.canonical)
        self.assertEqual(merged, 1)
        row = self.canonical.connection.execute(
            "SELECT id,qid,name,mention_count,image FROM canonical_entities"
        ).fetchone()
        self.assertEqual(row["id"], 10)
        self.assertEqual(row["qid"], "Q218932")
        self.assertEqual(row["name"], "M2HB重机枪")
        self.assertEqual(int(row["mention_count"]), 5)
        self.assertEqual(row["image"], "img.jpg")

    def test_dedup_skips_generic_named_entities(self) -> None:
        # R6：主名为通用词的实体不参与消歧，且已缓存的判定作废不合并
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'第1装甲旅级战斗队','兵力与军事组织/部队与作战单位','[]','[]',
             NULL,NULL,NULL,NULL,'{}',5),
            (2,NULL,'第3步兵师第1装甲旅级战斗队','兵力与军事组织/部队与作战单位',
             '[]','[]',NULL,NULL,NULL,NULL,'{}',4);
            INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
            VALUES(1,2,1,'2026-08-24T00:00:00+00:00','第1装甲旅级战斗队',
                   '第3步兵师第1装甲旅级战斗队');            """
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical, min_similarity=0.3)
        ids = {candidate["a"] for candidate in candidates} | {
            candidate["b"] for candidate in candidates
        }
        self.assertNotIn(1, ids)
        apply_merges(self.canonical)  # 缓存判定应作废，不合并
        self.assertEqual(self.canonical.merged_entity_count(), 2)

    def test_dedup_candidates_exclude_normalized_equals(self) -> None:
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'M1艾布拉姆斯','武器装备/地面装备','[]','[]',NULL,NULL,
             NULL,NULL,'{}',1),
            (2,NULL,'m1艾布拉姆斯','武器装备/地面装备','[]','[]',NULL,NULL,
             NULL,NULL,'{}',1);
            """
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertEqual(candidates, [])

    def test_dedup_candidates_exclude_qid_conflict(self) -> None:
        # 名称相近但双方QID不同 → 必定不同实体，直接排除
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,'Q100','AH-64阿帕奇直升机','武器装备/航空装备','[]','[]',NULL,NULL,
             NULL,NULL,'{}',1),
            (2,'Q200','AH-64阿帕契直升機','武器装备/航空装备','[]','[]',NULL,NULL,
             NULL,NULL,'{}',1);
            """
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertEqual(candidates, [])

    def test_dedup_candidates_exclude_country_conflict(self) -> None:
        # 名称相近但双方国别都标且不同 → 直接排除，不送LLM判定（D-117）
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'中国第1骑兵师','兵力与军事组织/部队与作战单位','[]','[]','中国',
             NULL,NULL,NULL,'{}',1),
            (2,NULL,'美国第1骑兵师','兵力与军事组织/部队与作战单位','[]','[]','美国',
             NULL,NULL,NULL,'{}',1);
            """
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertEqual(candidates, [])

    def test_dedup_candidates_number_gate(self) -> None:
        # 同骨架、编号不同的同类单位（第37…第1营 vs 第133…第1营）→ 编号闸门排除；
        # 编号相同的异写（第八十集团军 vs 第80集团军）→ 保留给LLM判定（D-121）
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'第37野战炮兵团第1营','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (2,NULL,'第133野战炮兵团第1营','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (3,NULL,'第八十集团军','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (4,NULL,'第80集团军','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1);
            """
        )
        self.canonical.connection.commit()
        pairs = {(c["a"], c["b"]) for c in generate_candidates(self.canonical)}
        self.assertNotIn((1, 2), pairs)
        self.assertIn((3, 4), pairs)

    def test_dedup_candidates_recall_chinese_numeral_variants(self) -> None:
        # "第八十集团军"与"第80集团军"：原写法bigram几乎不重叠（Jaccard 0.25），
        # 数字归一索引让这对同实体异写能被召回送LLM判定（D-119）
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'第八十集团军','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (2,NULL,'第80集团军','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1);
            """
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertIn((1, 2), {(c["a"], c["b"]) for c in candidates})

    def test_dedup_relation_collision_merges_source_counts(self) -> None:
        # 两实体合并后同向关系叠成同一三元组 → 整体重建合并source_count，
        # 不撞UNIQUE约束（D-120）
        self.canonical.connection.executescript(
            """
            INSERT INTO canonical_entities(id,qid,name,type,types_json,aliases_json,
                country,status,description,image,attributes_json,mention_count)
            VALUES
            (1,NULL,'第1骑兵师','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (2,NULL,'第一骑兵师','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1),
            (3,NULL,'美国陆军第三军','兵力与军事组织/部队与作战单位','[]','[]',NULL,
             NULL,NULL,NULL,'{}',1);
            INSERT INTO canonical_relations(head,relation,tail,source_count)
            VALUES(1,'隶属',3,1),(2,'隶属',3,1);
            INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
            VALUES(1,2,1,'2026-08-24T00:00:00+00:00','第1骑兵师','第一骑兵师');
            """
        )
        self.canonical.connection.commit()
        merged = apply_merges(self.canonical)
        self.assertEqual(merged, 1)
        rows = list(self.canonical.connection.execute(
            "SELECT head,tail,source_count FROM canonical_relations"
        ))
        self.assertEqual(
            [(r["head"], r["tail"], r["source_count"]) for r in rows],
            [(1, 3, 2)],
        )

    def test_judge_candidates_skips_failed_batch(self) -> None:
        class BadClient:
            def chat_json(self, _system: str, _user: str) -> dict:
                raise CrawlerError("模拟失败")

        verdicts = judge_candidates(BadClient(), [{"a": 1, "b": 2}], batch_size=10)
        self.assertEqual(verdicts, [])

    def test_judge_candidates_ignores_pairs_outside_batch(self) -> None:
        class FakeClient:
            def chat_json(self, _system: str, _user: str) -> dict:
                return {"pairs": [
                    {"a": 1, "b": 2, "same": True},   # 批内
                    {"a": 7, "b": 8, "same": True},   # 批外：丢弃
                    {"a": 2, "b": 1, "same": False},  # 顺序颠倒仍属批内
                ]}

        verdicts = judge_candidates(FakeClient(), [
            {"a": 1, "b": 2, "a_name": "甲", "b_name": "乙"},
        ], batch_size=10)
        self.assertEqual(
            [
                (v["a"], v["b"], v["same"], v["a_name"], v["b_name"])
                for v in verdicts
            ],
            [(1, 2, True, "甲", "乙"), (1, 2, False, "甲", "乙")],
        )

    def test_dedup_valid_cached_verdict_survives_rebuild(self) -> None:
        # D-111：名称一致的判定在merge重建后依然生效（缓存复用、不重复调用LLM）
        self._seed_canonical()
        self.canonical.connection.execute(
            """INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
               VALUES(1,2,1,'2026-08-21T00:00:00+00:00',
                      'ah-64阿帕奇直升机','ah-64阿帕契直升機')"""
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertNotIn((1, 2), {(c["a"], c["b"]) for c in candidates})
        self.assertEqual(apply_merges(self.canonical), 1)
        self.assertEqual(self.canonical.merged_entity_count(), 2)

    def test_dedup_stale_cached_verdict_is_voided_and_cleaned(self) -> None:
        # D-111：raw重抽导致实体id漂移后，旧判定名字对不上 → 作废清理、重新候选
        self._seed_canonical()
        self.canonical.connection.execute(
            """INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
               VALUES(1,2,1,'2026-08-21T00:00:00+00:00','旧名A','旧名B')"""
        )
        self.canonical.connection.commit()
        candidates = generate_candidates(self.canonical)
        self.assertIn((1, 2), {(c["a"], c["b"]) for c in candidates})
        self.assertEqual(apply_merges(self.canonical), 0)
        self.assertEqual(self.canonical.merged_entity_count(), 3)
        left = self.canonical.connection.execute(
            "SELECT COUNT(*) FROM dedup_pairs"
        ).fetchone()[0]
        self.assertEqual(left, 0)

    def test_dedup_legacy_verdict_rows_get_names_backfilled(self) -> None:
        # 旧库dedup_pairs无名称列 → 迁移补列并按当前实体名回填
        self._seed_canonical()
        connection = self.canonical.connection
        connection.execute("ALTER TABLE dedup_pairs DROP COLUMN a_name")
        connection.execute("ALTER TABLE dedup_pairs DROP COLUMN b_name")
        connection.execute(
            "INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at) "
            "VALUES(1,2,1,'2026-08-21T00:00:00+00:00')"
        )
        connection.commit()
        valid = _valid_verdicts(self.canonical)
        self.assertEqual([(r["entity_a"], r["entity_b"]) for r in valid], [(1, 2)])
        row = connection.execute(
            "SELECT a_name,b_name FROM dedup_pairs WHERE entity_a=1 AND entity_b=2"
        ).fetchone()
        self.assertEqual(row["a_name"], normalize_name("AH-64阿帕奇直升机"))
        self.assertEqual(row["b_name"], normalize_name("AH-64阿帕契直升機"))

    def test_dedup_prompt_section_present(self) -> None:
        self.assertIn("{{PAIRS}}", DEDUP_TEMPLATE)
        self.assertIn("same", DEDUP_TEMPLATE)
        self.assertIn("宁可漏并，不可错并", DEDUP_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
