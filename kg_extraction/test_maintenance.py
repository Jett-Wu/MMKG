"""kg_extraction/test_maintenance.py — T-103 缺陷修复的定向回归测试。

覆盖（不触网、不调用LLM）：
1. store.export_json 流式落盘：输出与改造前 `json.dumps` 逐字节一致
   （字节相同 = 同一 indent/ensure_ascii/换行处理），且仍走临时文件+原子替换；
2. entities/relations(source_path) 索引存在且被 DELETE ... WHERE source_path=? 使用；
3. `merge --no-dedup` 仍应用已缓存判定（只跳过新候选对的LLM判定）；
4. `extract --data 不存在` 返回退出码2，且不重写JSON镜像；
5. --generic-keys 透传到消歧层的候选生成与缓存判定复核；
6. record_verdicts 只统计真正新增的行（SQLite官方口径：INSERT OR IGNORE 冲突时
   rowcount 为0）；
7. 告警计数在并发下精确（锁保护），不会打印超过3条重复警告。
"""

from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from dedup import (
    _valid_verdicts, apply_merges, generate_candidates, judge_candidates,
    record_verdicts, run_dedup,
)
from run import main
from store import CanonicalStore, KgStore


def seed_canonical(store: CanonicalStore, rows: list[tuple]) -> None:
    """rows: (id, qid, name, type, aliases, mention_count)。"""
    for entity_id, qid, name, etype, aliases, mentions in rows:
        store.connection.execute(
            """INSERT INTO canonical_entities(id,qid,name,type,types_json,
               aliases_json,country,status,description,image,attributes_json,
               mention_count) VALUES(?,?,?,?,?,?,NULL,NULL,NULL,NULL,'{}',?)""",
            (entity_id, qid, name, etype, "[]", json.dumps(aliases, ensure_ascii=False),
             mentions),
        )
    store.connection.commit()


class MaintenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = KgStore(self.root / "kg.sqlite3")
        self.canonical = CanonicalStore(self.root / "kg_merged.sqlite3")

    def tearDown(self) -> None:
        self.store.close()
        self.canonical.close()
        self.temp.cleanup()

    # ---------- P1：export_json 流式导出 ----------

    def test_export_json_stream_is_byte_identical_and_atomic(self) -> None:
        # 英文+中文+转义字符混排，确保 ensure_ascii=False 与逗号/换行处理一致
        self.store.save_extraction(
            str(self.root / "text" / "测试坦克.json"), "Q9", 42, "digest",
            {"entities": []},
            [
                {"name": "测试坦克", "type": "武器装备/地面装备", "aliases": ["甲"],
                 "country": "中国", "status": "现役", "description": "简介\n换行",
                 "image": None, "attributes": {"重量": "50吨"}, "qid": "Q9"},
                {"name": "M1A2 \"艾布拉姆斯\"", "type": "武器装备/地面装备",
                 "aliases": [], "country": "美国", "status": None,
                 "description": None, "image": None, "attributes": None,
                 "qid": None},
            ],
            [{"head": "测试坦克", "relation": "搭载", "tail": "M1A2 \"艾布拉姆斯\""}],
            1, {"prompt_tokens": 10, "completion_tokens": 20},
        )
        self.store.mark_failed(
            str(self.root / "text" / "失败件.json"), "Q1", 7, "d", "模拟失败",
        )
        out = self.root / "kg_extract.json"
        pinned = "2026-01-01T00:00:00Z"
        with patch("store.utc_now", return_value=pinned):
            self.store.export_json(out)
        # 参照：改造前的 buffer 版序列化（同一 indent/ensure_ascii/换行处理）
        articles = []
        for run in self.store.connection.execute(
            "SELECT article_path,qid,revision_id,status,invalid_count,prompt_tokens,"
            "completion_tokens,failed_attempts,last_error,processed_at "
            "FROM extraction_runs ORDER BY processed_at,article_path"
        ):
            articles.append({
                "path": run["article_path"], "qid": run["qid"],
                "revision_id": run["revision_id"], "status": run["status"],
                "entities": [
                    {
                        "qid": row["qid"], "name": row["name"], "type": row["type"],
                        "aliases": json.loads(row["aliases_json"] or "[]"),
                        "country": row["country"], "status": row["status"],
                        "description": row["description"], "image": row["image"],
                        "attributes": json.loads(row["attributes_json"] or "{}"),
                        "source_revision": row["source_revision"],
                    }
                    for row in self.store.connection.execute(
                        "SELECT qid,name,type,aliases_json,country,status,description,"
                        "image,attributes_json,source_revision FROM entities "
                        "WHERE source_path=?", (run["article_path"],)
                    )
                ],
                "relations": [
                    {
                        "head": row["head"], "relation": row["relation"],
                        "tail": row["tail"],
                        "source_revision": row["source_revision"],
                    }
                    for row in self.store.connection.execute(
                        "SELECT head,relation,tail,source_revision FROM relations "
                        "WHERE source_path=?", (run["article_path"],)
                    )
                ],
                "invalid": run["invalid_count"],
                "prompt_tokens": run["prompt_tokens"],
                "completion_tokens": run["completion_tokens"],
                "failed_attempts": run["failed_attempts"],
                "last_error": run["last_error"],
                "processed_at": run["processed_at"],
            })
        reference = json.dumps(
            {"generated_at": pinned, "articles": articles},
            ensure_ascii=False, indent=2,
        )
        raw = out.read_bytes()
        # （a）内容与旧 buffer 版序列化完全一致（文本层面的字节级比较）
        self.assertEqual(raw.decode("utf-8").splitlines(), reference.splitlines())
        # （b）文件字节 = 旧实现写出的文件字节：Windows 文本模式把 \n 写成 \r\n，
        # 与改造前 Path.write_text 完全相同的换行处理，故落盘字节逐字节相同
        self.assertEqual(raw, reference.replace("\n", "\r\n").encode("utf-8"))
        # 临时文件已原子替换掉，不留残件
        self.assertEqual(list(self.root.glob("*.tmp")), [])

    def test_export_json_replaces_target_only_after_full_write(self) -> None:
        # 原子替换语义：临时名与目标同目录，写完后 os.replace 覆盖目标
        out = self.root / "mirror.json"
        out.write_bytes(b"OLD-CONTENT")
        self.store.save_extraction(
            "a.json", "Q1", 1, "d", {}, [], [], 0, None,
        )
        self.store.export_json(out)
        self.assertNotEqual(out.read_bytes(), b"OLD-CONTENT")
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["articles"][0]
                         ["path"], "a.json")

    # ---------- P2：source_path 索引 ----------

    def test_source_path_indexes_exist_and_are_used(self) -> None:
        tables = {
            row[0]: row[1]
            for row in self.store.connection.execute(
                "SELECT name,tbl_name FROM sqlite_master WHERE type='index'"
            )
        }
        self.assertEqual(tables.get("idx_entities_source_path"), "entities")
        self.assertEqual(tables.get("idx_relations_source_path"), "relations")
        plans = {
            name: " ".join(
                str(row[3]) for row in self.store.connection.execute(
                    f"EXPLAIN QUERY PLAN DELETE FROM {name} WHERE source_path=?",
                    ("x",),
                )
            )
            for name in ("entities", "relations")
        }
        for name, plan in plans.items():
            self.assertIn("idx_", plan, f"{name} 未用索引：{plan}")
            self.assertNotIn("SCAN", plan, f"{name} 仍在全表扫描：{plan}")

    def test_existing_db_gets_indexes_without_migration(self) -> None:
        legacy = self.root / "legacy.sqlite3"
        connection = sqlite3.connect(legacy)
        connection.executescript(
            """CREATE TABLE entities (id INTEGER PRIMARY KEY, source_path TEXT NOT NULL);
               CREATE TABLE relations (id INTEGER PRIMARY KEY, source_path TEXT NOT NULL);"""
        )
        connection.commit()
        connection.close()
        store = KgStore(legacy)  # 旧库直接打开即补建索引（IF NOT EXISTS 幂等）
        try:
            names = {
                row[0] for row in store.connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                )
            }
        finally:
            store.close()
        self.assertIn("idx_entities_source_path", names)
        self.assertIn("idx_relations_source_path", names)

    # ---------- P2：--no-dedup 仍应用缓存判定 ----------

    def _seed_two_variants(self) -> None:
        """两条同名异写实体：确定性层不并（QID不同），只能靠消歧判定合并。"""
        self.store.save_extraction("a.json", "Q1", 1, "h1", {}, [
            {"name": "AH-64阿帕奇直升机", "type": "武器装备/航空装备",
             "aliases": [], "qid": "Q1", "country": None},
        ], [], 0, None)
        self.store.save_extraction("b.json", "Q2", 1, "h2", {}, [
            {"name": "AH-64阿帕契直升機", "type": "武器装备/航空装备",
             "aliases": [], "qid": "Q2", "country": None},
        ], [], 0, None)

    def test_merge_no_dedup_still_applies_cached_verdicts(self) -> None:
        self._seed_two_variants()
        with redirect_stdout(io.StringIO()):
            from merge import CanonicalMerger
            CanonicalMerger(self.store, self.canonical).run()
        self.assertEqual(self.canonical.merged_entity_count(), 2)
        ids = [row["id"] for row in self.canonical.connection.execute(
            "SELECT id FROM canonical_entities ORDER BY id"
        )]
        self.canonical.connection.execute(
            """INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
               VALUES(?,?,1,'2026-01-01','ah-64阿帕奇直升机','ah-64阿帕契直升機')""",
            (ids[0], ids[1]),
        )
        self.canonical.connection.commit()
        self.canonical.close()
        self.store.close()

        # --no-dedup 下不得加载LLM配置（改前会先探配置，缺失即报错）
        def boom(*_args, **_kwargs):
            raise FileNotFoundError("config.toml 缺失（--no-dedup 不应读取）")

        stdout, stderr = io.StringIO(), io.StringIO()
        with patch("run.load_llm_config", side_effect=boom), \
                patch("run.load_api_key", side_effect=boom), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            code = main([
                "merge",
                "--state", str(self.root / "kg.sqlite3"),
                "--merged", str(self.root / "kg_merged.sqlite3"),
                "--no-dedup",
            ])
        self.assertEqual(code, 0)
        canonical = CanonicalStore(self.root / "kg_merged.sqlite3")
        try:
            self.assertEqual(canonical.merged_entity_count(), 1)  # 缓存判定已应用
        finally:
            canonical.close()
        self.assertIn("只应用已缓存判定", stderr.getvalue())

    # ---------- P2：--data 缺失 ----------

    def test_extract_missing_data_dir_returns_2_without_rewriting_mirror(self) -> None:
        mirror = self.root / "kg_extract.json"
        mirror.write_text('{"sentinel": true}\n', encoding="utf-8")
        before = mirror.read_bytes()
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main([
                "extract",
                "--data", str(self.root / "根本没有这个目录"),
                "--state", str(self.root / "kg.sqlite3"),
            ])
        self.assertEqual(code, 2)
        self.assertIn("正文目录不存在", stderr.getvalue())
        self.assertEqual(mirror.read_bytes(), before)  # 镜像未被重建

    def test_extract_empty_data_dir_returns_2(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main([
                "extract", "--data", str(empty),
                "--state", str(self.root / "kg.sqlite3"),
            ])
        self.assertEqual(code, 2)
        self.assertIn("没有可抽取的JSON文章", stderr.getvalue())

    def test_extract_only_filter_matching_nothing_returns_2(self) -> None:
        data_dir = self.root / "text"
        data_dir.mkdir()
        (data_dir / "某坦克.json").write_text(
            json.dumps({"entity": {"name": "某坦克", "qid": "Q1"},
                        "source": {"language": "zh-cn", "revision_id": 1},
                        "content": {"html": "<p>正文</p>"}}, ensure_ascii=False),
            encoding="utf-8",
        )
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            code = main([
                "extract", "--data", str(data_dir), "--only", "不存在的筛选词",
                "--state", str(self.root / "kg.sqlite3"),
            ])
        self.assertEqual(code, 2)
        self.assertIn("没有可抽取的JSON文章", stderr.getvalue())

    # ---------- P2：--generic-keys 透传到消歧层 ----------

    def test_generic_keys_path_reaches_candidate_generation(self) -> None:
        seed_canonical(self.canonical, [
            (1, None, "阿帕奇武装直升机", "武器装备/航空装备", [], 3),
            (2, None, "阿帕奇武装直升机（改进型）", "武器装备/航空装备", [], 2),
        ])
        custom = self.root / "自定义通用词.txt"
        custom.write_text("阿帕奇武装直升机\n", encoding="utf-8")
        # 默认清单（不含该键）：两条进入候选
        self.assertTrue(generate_candidates(self.canonical, 0.5))
        # 自定义清单：主名是通用词的实体不参与消歧（改前该参数根本传不到这里）
        self.assertEqual(generate_candidates(self.canonical, 0.5, custom), [])

    def test_generic_keys_path_voids_cached_verdict_and_blocks_merge(self) -> None:
        seed_canonical(self.canonical, [
            (1, None, "阿帕奇武装直升机", "武器装备/航空装备", [], 3),
            (2, None, "阿帕奇武装直升机（改进型）", "武器装备/航空装备", [], 2),
        ])
        self.canonical.connection.execute(
            """INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
               VALUES(1,2,1,'2026-01-01','阿帕奇武装直升机','阿帕奇武装直升机（改进型）')"""
        )
        self.canonical.connection.commit()
        custom = self.root / "自定义通用词.txt"
        custom.write_text("阿帕奇武装直升机\n", encoding="utf-8")
        self.assertEqual(len(_valid_verdicts(self.canonical, custom)), 0)  # 作废
        self.assertEqual(apply_merges(self.canonical, custom), 0)
        self.assertEqual(self.canonical.merged_entity_count(), 2)

    def test_run_dedup_without_judging_still_applies_cached_verdict(self) -> None:
        seed_canonical(self.canonical, [
            (1, None, "AH-64阿帕奇直升机", "武器装备/航空装备", [], 3),
            (2, None, "AH-64阿帕契直升機", "武器装备/航空装备", [], 2),
        ])
        self.canonical.connection.execute(
            """INSERT INTO dedup_pairs(entity_a,entity_b,same,judged_at,a_name,b_name)
               VALUES(1,2,1,'2026-01-01','ah-64阿帕奇直升机','ah-64阿帕契直升機')"""
        )
        self.canonical.connection.commit()
        stderr = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
            result = run_dedup(self.canonical, None, judge=False)
        self.assertEqual(result["本次判定"], 0)
        self.assertEqual(result["合并组"], 1)
        self.assertEqual(self.canonical.merged_entity_count(), 1)
        self.assertIn("只应用已缓存判定", stderr.getvalue())

    # ---------- P2：只统计真正新增的判定行 ----------

    def test_record_verdicts_counts_only_real_inserts(self) -> None:
        seed_canonical(self.canonical, [
            (1, None, "AH-64阿帕奇直升机", "武器装备/航空装备", [], 3),
            (2, None, "AH-64阿帕契直升機", "武器装备/航空装备", [], 2),
        ])
        verdict = {"a": 2, "b": 1, "same": True,
                   "a_name": "AH-64阿帕契直升機", "b_name": "AH-64阿帕奇直升机"}
        self.assertEqual(record_verdicts(self.canonical, [verdict]), 1)
        # 重复返回（批内/跨批重复）不新增行，也不再计入"本次判定"
        self.assertEqual(record_verdicts(self.canonical, [verdict]), 0)
        self.assertEqual(
            record_verdicts(self.canonical, [dict(verdict, same=False)]), 0
        )
        rows = list(self.canonical.connection.execute(
            "SELECT COUNT(*) FROM dedup_pairs"
        ))
        self.assertEqual(rows[0][0], 1)

    def test_record_verdicts_dedup_remaining_is_accurate(self) -> None:
        seed_canonical(self.canonical, [
            (1, None, "AH-64阿帕奇直升机", "武器装备/航空装备", [], 3),
            (2, None, "AH-64阿帕契直升機", "武器装备/航空装备", [], 2),
        ])
        verdict = {"a": 1, "b": 2, "same": True,
                   "a_name": "AH-64阿帕奇直升机", "b_name": "AH-64阿帕契直升機"}

        class DuplicatingClient:
            """每批都重复返回同一对子（模拟LLM重复输出）。"""

            last_usage = None

            def chat_json(self, _system: str, _user: str) -> dict:
                return {"pairs": [{"a": 1, "b": 2, "same": True}]}

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            first = run_dedup(
                self.canonical, DuplicatingClient(), min_similarity=0.5,
                batch_size=1, workers=1,
            )
        self.assertEqual(first["本次判定"], 1)
        self.assertEqual(first["剩余未判定"], 0)

    # ---------- P2：告警计数并发安全 ----------

    def test_judge_candidates_warns_exactly_three_times_under_concurrency(
        self,
    ) -> None:
        class FailingClient:
            def chat_json(self, _system: str, _user: str) -> dict:
                raise RuntimeError("模拟网络故障")

        candidates = [
            {"a": index, "b": index + 1000, "a_name": f"甲{index}",
             "b_name": f"乙{index}"}
            for index in range(1, 25)
        ]
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            verdicts = judge_candidates(
                FailingClient(), candidates, batch_size=1, workers=8,
            )
        self.assertEqual(verdicts, [])
        # 锁保护：计数不会因并发竞态超过3（也不会少打印）
        self.assertEqual(stderr.getvalue().count("警告：疑似重复判定一批失败"), 3)


if __name__ == "__main__":
    unittest.main()
