from __future__ import annotations

import json
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path

from data_access import FAMILY_ORDER, KgReader, normalize_name, type_family
from graph_data import build_graph, node_size
from server import dispatch
from run import build_parser

TEXT_DIR_FILES = {
    "99式主战坦克.json": {
        "source": {
            "article_title": "99式主战坦克",
            "url": "https://zh.wikipedia.org/w/index.php?title=99式主战坦克&oldid=123",
            "revision_id": 123,
        },
    },
    "ZTZ-99.json": {
        "source": {
            "article_title": "ZTZ-99",
            "url": "https://zh.wikipedia.org/w/index.php?title=ZTZ-99&oldid=456",
            "revision_id": 456,
        },
    },
    "装甲突击战术.json": {
        "source": {
            "article_title": "装甲突击战术",
            "url": "https://zh.wikipedia.org/w/index.php?title=装甲突击战术&oldid=789",
            "revision_id": 789,
        },
    },
}


def make_fixture_kg(path: Path) -> None:
    """合成小型kg.sqlite3（canonical+raw+extraction_runs），供单元测试使用。"""
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE canonical_entities (
            id INTEGER PRIMARY KEY, qid TEXT, name TEXT NOT NULL, type TEXT NOT NULL,
            types_json TEXT NOT NULL, aliases_json TEXT NOT NULL, country TEXT,
            status TEXT, description TEXT, image TEXT, attributes_json TEXT,
            mention_count INTEGER NOT NULL
        );
        CREATE TABLE canonical_relations (
            id INTEGER PRIMARY KEY, head INTEGER NOT NULL, relation TEXT NOT NULL,
            tail INTEGER NOT NULL, source_count INTEGER NOT NULL
        );
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY, qid TEXT, name TEXT NOT NULL, type TEXT NOT NULL,
            aliases_json TEXT NOT NULL DEFAULT '[]', country TEXT, status TEXT,
            description TEXT, image TEXT, attributes_json TEXT,
            source_path TEXT NOT NULL, source_revision INTEGER NOT NULL
        );
        CREATE TABLE relations (
            id INTEGER PRIMARY KEY, head TEXT NOT NULL, relation TEXT NOT NULL,
            tail TEXT NOT NULL, source_path TEXT NOT NULL,
            source_revision INTEGER NOT NULL
        );
        CREATE TABLE extraction_runs (
            article_path TEXT PRIMARY KEY, qid TEXT NOT NULL,
            revision_id INTEGER NOT NULL, sha256 TEXT NOT NULL, status TEXT NOT NULL,
            response_json TEXT, entity_count INTEGER NOT NULL DEFAULT 0,
            relation_count INTEGER NOT NULL DEFAULT 0,
            invalid_count INTEGER NOT NULL DEFAULT 0,
            prompt_tokens INTEGER, completion_tokens INTEGER,
            failed_attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
            processed_at TEXT NOT NULL
        );
        """
    )
    conn.executemany(
        "INSERT INTO canonical_entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (10, "Q1", "99式主战坦克", "武器装备/地面装备", '["武器装备/地面装备"]',
             '["ZTZ-99","99式"]', "中国", "现役", "第三代主战坦克。", "IMG_PLACEHOLDER",
             '{"主炮":"125毫米滑膛炮"}', 5),
            (20, None, "中国兵器工业集团", "兵力与军事组织/军工企业",
             '["兵力与军事组织/军工企业"]', '["北方工业"]', "中国", None,
             "大型军工集团。", None, "{}", 3),
            (30, "Q3", "火力打击能力", "军事任务与能力/作战与保障能力",
             '["军事任务与能力/作战与保障能力"]', "[]", None, None,
             "火力打击相关能力。", None, "{}", 2),
            (40, None, "装甲突击战术", "战略、条令与战术/战术与作战方法",
             '["战略、条令与战术/战术与作战方法"]', "[]", None, None,
             "装甲部队突击战术。", None, "{}", 1),
        ],
    )
    conn.executemany(
        "INSERT INTO canonical_relations VALUES(?,?,?,?,?)",
        [
            (1, 20, "研制", 10, 2),
            (2, 10, "具备", 30, 1),
            (3, 40, "运用", 10, 1),
        ],
    )
    conn.executemany(
        "INSERT INTO entities(id,qid,name,type,aliases_json,source_path,source_revision) "
        "VALUES(?,?,?,?,?,?,?)",
        [
            (1, "Q1", "99式主战坦克", "武器装备/地面装备", "[]", "PATH_A", 123),
            (2, None, "ZTZ-99", "武器装备/地面装备", "[]", "PATH_B", 456),
            (3, None, "北方工业", "兵力与军事组织/军工企业", "[]", "PATH_A", 123),
            (4, "Q3", "火力打击能力", "军事任务与能力/作战与保障能力", "[]", "PATH_A", 123),
            (5, None, "装甲突击战术", "战略、条令与战术/战术与作战方法", "[]", "PATH_C", 789),
        ],
    )
    conn.executemany(
        "INSERT INTO relations(head,relation,tail,source_path,source_revision) "
        "VALUES(?,?,?,?,?)",
        [
            ("北方工业", "研制", "99式主战坦克", "PATH_A", 123),
            ("北方工业", "研制", "ZTZ-99", "PATH_B", 456),
        ],
    )
    conn.executemany(
        "INSERT INTO extraction_runs(article_path,qid,revision_id,sha256,status,processed_at) "
        "VALUES(?,?,?,?,?,?)",
        [
            ("PATH_A", "Q1", 123, "a" * 64, "completed", "2026-08-20T00:00:00+00:00"),
            ("PATH_B", "Q1", 456, "b" * 64, "completed", "2026-08-20T00:00:00+00:00"),
            ("PATH_C", "Q4", 789, "c" * 64, "completed", "2026-08-20T00:00:00+00:00"),
        ],
    )
    conn.commit()
    conn.close()


class FixtureMixin:
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.kg_path = self.root / "kg.sqlite3"
        make_fixture_kg(self.kg_path)
        self.text_dir = self.root / "text"
        self.text_dir.mkdir()
        for name, content in TEXT_DIR_FILES.items():
            (self.text_dir / name).write_text(
                json.dumps({"entity": {"name": name, "qid": "Q1"}, **content},
                           ensure_ascii=False),
                encoding="utf-8",
            )
        # PATH_A/B/C 指向上述正文文件
        path_map = {
            "PATH_A": self.text_dir / "99式主战坦克.json",
            "PATH_B": self.text_dir / "ZTZ-99.json",
            "PATH_C": self.text_dir / "装甲突击战术.json",
        }
        conn = sqlite3.connect(self.kg_path)
        for placeholder, path in path_map.items():
            conn.execute("UPDATE entities SET source_path=? WHERE source_path=?",
                         (str(path), placeholder))
            conn.execute("UPDATE relations SET source_path=? WHERE source_path=?",
                         (str(path), placeholder))
            conn.execute("UPDATE extraction_runs SET article_path=? WHERE article_path=?",
                         (str(path), placeholder))
        conn.commit()
        conn.close()
        self.img_dir = self.root / "img"
        self.img_dir.mkdir()
        image_path = self.img_dir / "99式主战坦克_01.jpg"
        image_path.write_bytes(b"\xff\xd8\xff fake jpeg")
        with (self.img_dir / "image_sources.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            handle.write("local_file,entity,qid,text_language,image_url,caption,"
                         "license,sha256\n")
            handle.write("99式主战坦克_01.jpg,99式主战坦克,Q1,zh-cn,"
                         "https://zh.wikipedia.org/wiki/File:99tank.jpg,"
                         "99式主战坦克,CC0,abc\n")
        conn = sqlite3.connect(self.kg_path)
        conn.execute("UPDATE canonical_entities SET image=? WHERE id=10",
                     (str(image_path),))
        conn.commit()
        conn.close()
        self.web_dir = self.root / "web"
        self.web_dir.mkdir()
        (self.web_dir / "index.html").write_text(
            '<html><head><link rel="stylesheet" href="style.css"></head>'
            '<body><script src="vendor/g6.min.js"></script>'
            '<script src="litegraph.js"></script>'
            '<script src="app.js"></script></body></html>',
            encoding="utf-8",
        )
        (self.web_dir / "app.js").write_text("// app", encoding="utf-8")
        (self.web_dir / "litegraph.js").write_text(
            "window.MMKG_LiteGraph={create:function(){return{};}};",
            encoding="utf-8",
        )
        (self.web_dir / "style.css").write_text("body{}", encoding="utf-8")
        (self.web_dir / "vendor").mkdir()
        (self.web_dir / "vendor" / "g6.min.js").write_text(
            "window.G6={};", encoding="utf-8",
        )
        self.reader = KgReader(
            kg_path=self.kg_path, text_dir=self.text_dir, img_dir=self.img_dir,
            video_dir=self.root / "video", audio_dir=self.root / "audio",
        )

    def tearDown(self) -> None:
        self.reader.close()
        self.temp.cleanup()


class DataAccessTests(FixtureMixin, unittest.TestCase):
    def test_type_family_mapping(self) -> None:
        self.assertEqual(type_family("武器装备/地面装备"), "装备")
        self.assertEqual(type_family("兵力与军事组织/军工企业"), "组织")
        self.assertEqual(type_family("战场环境/电磁与网络环境"), "战场环境")
        self.assertEqual(type_family("未知类型"), "其他")

    def test_normalize_name(self) -> None:
        self.assertEqual(normalize_name("  ZTZ-99 坦克 "), "ztz-99 坦克")
        self.assertEqual(normalize_name("ＡＢＣ"), normalize_name("abc"))

    def test_stats(self) -> None:
        stats = self.reader.stats()
        self.assertTrue(stats["has_canonical"])
        self.assertEqual(stats["merged_entities"], 4)
        self.assertEqual(stats["merged_relations"], 3)
        self.assertEqual(stats["processed_articles"], 3)
        self.assertEqual(stats["entities_with_image"], 1)
        self.assertEqual(stats["by_family"]["装备"], 1)
        self.assertEqual(stats["by_family"]["组织"], 1)
        self.assertEqual(stats["by_relation"]["研制"], 1)

    def test_search_rank_and_alias(self) -> None:
        results = self.reader.search("99式")
        self.assertEqual(results[0]["name"], "99式主战坦克")
        results = self.reader.search("北方工业")
        self.assertEqual(results[0]["name"], "中国兵器工业集团")
        self.assertEqual(self.reader.search("不存在的东西"), [])
        self.assertEqual(self.reader.search("  "), [])

    def test_search_contains_not_starved_by_prefix(self) -> None:
        """输入"坦克"时，"xxx坦克"（中部包含）不能被"坦克xxx"（前缀）整档挤掉。"""
        import sqlite3
        db = self.root / "search.sqlite3"
        conn = sqlite3.connect(db)
        conn.executescript(
            """
            CREATE TABLE canonical_entities (
                id INTEGER PRIMARY KEY, qid TEXT, name TEXT NOT NULL,
                type TEXT NOT NULL, types_json TEXT NOT NULL,
                aliases_json TEXT NOT NULL, country TEXT, status TEXT,
                description TEXT, image TEXT, attributes_json TEXT,
                mention_count INTEGER NOT NULL
            );
            """
        )
        rows = [
            (i, None, f"坦克连队{i}", "兵力与军事组织/部队与作战单位",
             "[]", "[]", None, None, None, None, "{}", 1)
            for i in range(1, 21)  # 20个前缀实体、提及数1
        ]
        rows.append((30, None, "99式主战坦克", "武器装备/地面装备",
                     "[]", "[]", None, None, None, None, "{}", 50))
        conn.executemany(
            "INSERT INTO canonical_entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", rows)
        conn.commit()
        conn.close()
        reader = KgReader(kg_path=db, text_dir=self.text_dir, img_dir=self.img_dir)
        try:
            results = reader.search("坦克")
            names = [item["name"] for item in results]
            self.assertIn("99式主战坦克", names)  # 包含匹配未被挤掉
            self.assertEqual(names[0], "99式主战坦克")  # 提及数高者优先
            self.assertLess(names.index("99式主战坦克"), len(results))
        finally:
            reader.close()

    def test_signature_detects_wal_only_change(self) -> None:
        """T-104：只写在 WAL 里的提交也必须让签名变化。

        触发场景就是 README 推荐的更新方式——用 sqlite backup 把新库覆盖到 data/：
        主库文件的 mtime 与 size 可能原样不变，数据只落在 `-wal`。此前签名只取主库，
        于是运行中的服务继续吃磁盘布局缓存，图谱停在旧规模（实测 stats 已是 50,266
        实体，全量图仍是旧的 40,141/61,220）。
        """
        path = Path(self.temp.name) / "wal_case.sqlite3"
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA wal_autocheckpoint=0")   # 不自动 checkpoint，保证变化留在 WAL
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
        conn.commit()
        before = KgReader._signature(path)
        # 小事务：主库文件不动，只追加 WAL
        conn.execute("INSERT INTO t(v) VALUES('x')")
        conn.commit()
        after = KgReader._signature(path)
        self.assertIsNotNone(before)
        self.assertIsNotNone(after)
        self.assertNotEqual(before, after, "WAL 里的变化没有体现在签名里，缓存不会失效")
        # 没有 wal 时行为不变（文件没动 → 签名相同）
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.close()
        stable_a = KgReader._signature(path)
        time.sleep(0.02)
        stable_b = KgReader._signature(path)
        self.assertEqual(stable_a, stable_b)

    def test_search_cache_refreshes_after_kg_rewrite(self) -> None:
        """D-140：merge重建库后，运行中的reader应自动失效搜索缓存，不再返回旧名。"""
        self.reader.search("99式")  # 先构建惰性缓存
        time.sleep(0.02)  # 保护mtime分辨率
        conn = sqlite3.connect(self.kg_path)
        conn.execute(
            "UPDATE canonical_entities SET name='99A式主战坦克', "
            "aliases_json='[\"ZTZ-99A\"]' WHERE id=10"
        )
        conn.execute(
            "INSERT INTO canonical_entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (50, None, "99A式主战坦克", "武器装备/地面装备", "[]", "[]",
             None, None, None, None, "{}", 1),
        )
        conn.commit()
        conn.close()

        names = [item["name"] for item in self.reader.search("99A式")]
        self.assertEqual(names[0], "99A式主战坦克")
        self.assertNotIn(
            "99式主战坦克",
            [item["name"] for item in self.reader.search("99式")],
        )

    def test_raw_rewrite_does_not_touch_kg_connection_or_cache(self) -> None:
        """D-141：raw库文件变化只失效raw连接/缓存，不误杀kg库的连接与缓存
        （曾导致portable构建中kg光标被raw库变化误关："Cannot operate on a
        closed database"）。"""
        raw_path = Path(self.temp.name) / "raw_other.sqlite3"
        raw_conn = sqlite3.connect(raw_path)
        raw_conn.executescript(
            """
            CREATE TABLE entities (
                id INTEGER PRIMARY KEY, qid TEXT, name TEXT NOT NULL, type TEXT NOT NULL,
                aliases_json TEXT NOT NULL DEFAULT '[]', country TEXT, status TEXT,
                description TEXT, image TEXT, attributes_json TEXT,
                source_path TEXT NOT NULL, source_revision INTEGER NOT NULL
            );
            CREATE TABLE relations (
                id INTEGER PRIMARY KEY, head TEXT NOT NULL, relation TEXT NOT NULL,
                tail TEXT NOT NULL, source_path TEXT NOT NULL,
                source_revision INTEGER NOT NULL
            );
            CREATE TABLE extraction_runs (
                article_path TEXT PRIMARY KEY, qid TEXT NOT NULL,
                revision_id INTEGER NOT NULL, sha256 TEXT NOT NULL, status TEXT NOT NULL,
                response_json TEXT, entity_count INTEGER NOT NULL DEFAULT 0,
                relation_count INTEGER NOT NULL DEFAULT 0,
                invalid_count INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER, completion_tokens INTEGER,
                failed_attempts INTEGER NOT NULL DEFAULT 0, last_error TEXT,
                processed_at TEXT NOT NULL
            );
            """
        )
        raw_conn.commit()
        reader = KgReader(kg_path=self.kg_path, raw_kg_path=raw_path)
        try:
            reader.search("99式")  # 先构建kg惰性缓存
            kg_conn = reader._db()
            raw_conn_before = reader._raw_db()
            time.sleep(0.02)  # 保护mtime分辨率
            raw_conn.execute(
                "INSERT INTO entities(id,qid,name,type,aliases_json,"
                "source_path,source_revision) VALUES(9,'Q9','新实体',"
                "'武器装备/地面装备','[]','PATH_X',789)"
            )
            raw_conn.commit()
            reader._ensure_fresh()
            # kg连接与缓存不受raw库变化影响
            self.assertIs(reader._db(), kg_conn)
            self.assertIn(
                "99式主战坦克",
                [item["name"] for item in reader.search("99式")],
            )
            # raw连接已因文件变化被丢弃并重开
            self.assertIsNot(reader._raw_db(), raw_conn_before)
        finally:
            reader.close()
            raw_conn.close()

    def test_copy_images_by_merge_references(self) -> None:
        """D-144：copy-images按合并库image字段引用复制图片，带csv、幂等，
        未引用的图片不复制。"""
        from copy_images import copy_images
        src = Path(self.temp.name) / "img_src"
        src.mkdir()
        (src / "99式主战坦克_01.jpg").write_bytes(b"abc")
        (src / "unused.jpg").write_bytes(b"zzz")
        (src / "image_sources.csv").write_text(
            "local_file,entity,qid,source_url,caption,license\n",
            encoding="utf-8",
        )
        out = Path(self.temp.name) / "data_img"
        result = copy_images(src, out, self.kg_path)
        self.assertEqual(result["referenced"], 1)
        self.assertEqual(result["copied"], 1)
        self.assertEqual(result["missing"], [])
        self.assertTrue((out / "99式主战坦克_01.jpg").is_file())
        self.assertFalse((out / "unused.jpg").exists())
        self.assertTrue((out / "image_sources.csv").is_file())
        # 幂等：再次运行跳过
        result2 = copy_images(src, out, self.kg_path)
        self.assertEqual(result2["copied"], 0)
        self.assertEqual(result2["skipped"], 1)

    def test_entity_detail(self) -> None:
        detail = self.reader.entity_detail(10)
        self.assertIsNotNone(detail)
        self.assertEqual(detail["name"], "99式主战坦克")
        self.assertEqual(detail["family"], "装备")
        self.assertEqual(detail["attributes"]["主炮"], "125毫米滑膛炮")
        self.assertEqual(detail["degree"], 3)
        self.assertEqual(detail["video"], [])
        self.assertEqual(detail["audio"], [])
        image = detail["image"]
        self.assertIsNotNone(image)
        from urllib.parse import quote
        self.assertEqual(image["url"], "/media/image/" + quote("99式主战坦克_01.jpg", safe="/"))
        self.assertEqual(image["caption"], "99式主战坦克")
        self.assertEqual(image["license"], "CC0")
        titles = [source["title"] for source in detail["sources"]]
        self.assertIn("99式主战坦克", titles)
        self.assertIn("ZTZ-99", titles)
        source = detail["sources"][0]
        self.assertIn("oldid=", source["url"])
        self.assertEqual(source["revision"], detail["sources"][0]["revision"])
        relations = {(n["name"], n["relation"], n["direction"]) for n in detail["neighbors"]}
        self.assertIn(("中国兵器工业集团", "研制", "in"), relations)
        self.assertIn(("火力打击能力", "具备", "out"), relations)
        self.assertIn(("装甲突击战术", "运用", "in"), relations)
        self.assertIsNone(self.reader.entity_detail(999))

    def test_relation_sources(self) -> None:
        sources = self.reader.relation_sources(20, "研制", 10)
        titles = sorted(source["title"] for source in sources)
        self.assertEqual(titles, ["99式主战坦克", "ZTZ-99"])
        self.assertEqual(self.reader.relation_sources(20, "研制", 30), [])

    def test_no_image_and_media_degrade(self) -> None:
        detail = self.reader.entity_detail(20)
        self.assertIsNone(detail["image"])
        self.assertEqual(detail["video"], [])
        self.assertEqual(detail["audio"], [])
        self.assertIsNotNone(self.reader.entity_detail(20))

    def test_resolve_media_path_safety(self) -> None:
        self.assertIsNotNone(self.reader.resolve_media_path(
            "image", "99式主战坦克_01.jpg"))
        self.assertIsNone(self.reader.resolve_media_path("image", "不存在.jpg"))
        self.assertIsNone(self.reader.resolve_media_path("image", "../secret.txt"))
        self.assertIsNone(self.reader.resolve_media_path("image", "..\\secret.txt"))
        self.assertIsNone(self.reader.resolve_media_path("bogus", "x.jpg"))

    def test_missing_article_file_degrades_to_filename(self) -> None:
        (self.text_dir / "99式主战坦克.json").unlink()
        detail = self.reader.entity_detail(10)
        titles = [source["title"] for source in detail["sources"]]
        self.assertIn("99式主战坦克", titles)  # 文件名降级

    def test_check(self) -> None:
        result = self.reader.check()
        self.assertTrue(result["has_canonical"])
        self.assertEqual(result["merged_entities"], 4)
        self.assertEqual(result["images_on_disk"], 1)
        self.assertEqual(result["images_missing_on_disk"], 0)
        self.assertFalse(result["video_dir_present"])
        self.assertEqual(result["entities_with_sources"], 4)

    def test_missing_kg_db_check(self) -> None:
        reader = KgReader(kg_path=self.root / "不存在.sqlite3")
        try:
            result = reader.check()
            self.assertFalse(result["kg_db_exists"])
            self.assertFalse(result["has_canonical"])
        finally:
            reader.close()


class GraphDataTests(FixtureMixin, unittest.TestCase):
    def test_overview_selects_by_degree(self) -> None:
        graph = build_graph(self.reader, "overview", limit=2)
        self.assertEqual(graph["mode"], "overview")
        self.assertEqual(len(graph["nodes"]), 2)
        self.assertEqual(graph["total_nodes"], 4)
        ids = [node["id"] for node in graph["nodes"]]
        self.assertIn(10, ids)  # 度数最高
        for edge in graph["edges"]:
            self.assertIn(edge["source"], ids)
            self.assertIn(edge["target"], ids)

    def test_full_layout_deterministic(self) -> None:
        first = build_graph(self.reader, "full")
        second = build_graph(self.reader, "full")
        self.assertEqual(first, second)
        self.assertEqual(len(first["nodes"]), 4)
        for node in first["nodes"]:
            self.assertIsInstance(node["x"], float)
            self.assertIsInstance(node["y"], float)
            self.assertGreaterEqual(node["size"], 6.0)

    def test_balloon_layout_properties(self) -> None:
        """全局力导向布局（D-150）：边两端邻近（吸引）、坐标有限、确定性。"""
        import math
        graph = build_graph(self.reader, "full")
        positions = {node["id"]: node for node in graph["nodes"]}
        for node in graph["nodes"]:
            self.assertTrue(math.isfinite(node["x"]) and math.isfinite(node["y"]))
        edge_lengths = [
            math.hypot(
                positions[e["source"]]["x"] - positions[e["target"]]["x"],
                positions[e["source"]]["y"] - positions[e["target"]]["y"],
            )
            for e in graph["edges"]
        ]
        self.assertGreater(len(edge_lengths), 0)
        # 力导向后边两端应彼此邻近（边吸引生效）
        self.assertLess(max(edge_lengths), 400.0)
        # 整体铺开（斥力生效，不是挤成一团）
        xs = [node["x"] for node in graph["nodes"]]
        ys = [node["y"] for node in graph["nodes"]]
        spread = max(max(xs) - min(xs), max(ys) - min(ys))
        self.assertGreater(spread, 50.0)

    def test_full_excludes_isolated_nodes(self) -> None:
        """孤立节点（degree=0）不渲染进关系图，但保留在统计/搜索/详情（D-150）。"""
        conn = sqlite3.connect(self.kg_path)
        conn.execute(
            "INSERT INTO canonical_entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (50, None, "无关系样例实体", "武器装备/地面装备", "[]", "[]",
             None, None, None, None, "{}", 1),
        )
        conn.commit()
        conn.close()
        graph = build_graph(self.reader, "full")
        self.assertEqual(graph["total_nodes"], 5)          # 全量统计不变
        self.assertEqual(graph["isolated_count"], 1)
        self.assertEqual(len(graph["nodes"]), 4)           # 图内不含孤立节点
        self.assertNotIn(50, [n["id"] for n in graph["nodes"]])
        # 统计接口同步
        self.assertEqual(self.reader.stats()["isolated_entities"], 1)
        # 孤立实体仍可搜索、可打开详情
        matches = [item["id"] for item in self.reader.search("无关系样例实体")]
        self.assertIn(50, matches)
        self.assertIsNotNone(self.reader.entity_detail(50))

    def test_force_layout_cache(self) -> None:
        """布局缓存：同签名命中（返回同一对象）；数据变化自动失效重算。"""
        first = build_graph(self.reader, "full")
        second = build_graph(self.reader, "full")
        self.assertIs(first, second)  # 缓存命中
        # 真实数据变化：改写库文件 → 签名变化 → 缓存自动失效重算
        time.sleep(0.02)  # 保护mtime分辨率
        conn = sqlite3.connect(self.kg_path)
        conn.execute("UPDATE canonical_entities SET mention_count=6 WHERE id=10")
        conn.commit()
        conn.close()
        third = build_graph(self.reader, "full")
        self.assertIsNot(third, first)
        node10 = [n for n in third["nodes"] if n["id"] == 10][0]
        self.assertEqual(node10["mention_count"], 6)
        # 重算后命中新缓存
        self.assertIs(build_graph(self.reader, "full"), third)

    def test_node_size_bounds(self) -> None:
        self.assertGreaterEqual(node_size(0), 6.0)
        self.assertLessEqual(node_size(10**9), 22.0)


class ServerTests(FixtureMixin, unittest.TestCase):
    def get(self, path: str):
        return dispatch(path, self.reader, self.web_dir)

    def test_api_stats(self) -> None:
        status, body, ctype = self.get("/api/stats")
        self.assertEqual(status, 200)
        self.assertIn("application/json", ctype)
        payload = json.loads(body)
        self.assertEqual(payload["merged_entities"], 4)
        # 统计卡片字段：图片/视频/音频数量（D-151），孤立实体单独计数
        self.assertEqual(payload["entities_with_image"], 1)
        self.assertEqual(payload["video_count"], 0)
        self.assertEqual(payload["audio_count"], 0)
        self.assertEqual(payload["isolated_entities"], 0)

    def test_api_graph(self) -> None:
        status, body, _ = self.get("/api/graph?mode=overview&limit=3")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["nodes"]), 3)
        self.assertEqual(self.get("/api/graph?mode=bogus")[0], 400)
        self.assertEqual(self.get("/api/graph?limit=abc")[0], 400)
        self.assertEqual(self.get("/api/graph?limit=0")[0], 400)
        status, body, _ = self.get("/api/graph?mode=full")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)["nodes"]), 4)

    def test_api_search(self) -> None:
        status, body, _ = self.get("/api/search?q=99")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)[0]["name"], "99式主战坦克")
        self.assertEqual(self.get("/api/search")[0], 400)

    def test_api_entity(self) -> None:
        status, body, _ = self.get("/api/entity/10")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["name"], "99式主战坦克")
        self.assertEqual(self.get("/api/entity/999")[0], 404)
        self.assertEqual(self.get("/api/entity/abc")[0], 400)

    def test_api_relation_sources(self) -> None:
        status, body, _ = self.get(
            "/api/relation/sources?head=20&tail=10&relation=%E7%A0%94%E5%88%B6")
        self.assertEqual(status, 200)
        self.assertEqual(len(json.loads(body)), 2)
        self.assertEqual(self.get("/api/relation/sources?head=20&tail=10")[0], 400)

    def test_media_serving_and_safety(self) -> None:
        status, body, ctype = self.get(
            "/media/image/"
            "99%E5%BC%8F%E4%B8%BB%E6%88%98%E5%9D%A6%E5%85%8B_01.jpg")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "image/jpeg")
        self.assertTrue(body.startswith(b"\xff\xd8\xff"))
        self.assertEqual(self.get("/media/image/../secret.txt")[0], 404)
        self.assertEqual(self.get("/media/video/x.mp4")[0], 404)

    def test_static_and_unknown(self) -> None:
        status, body, ctype = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        status, body, ctype = self.get("/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", ctype)
        status, body, ctype = self.get("/litegraph.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", ctype)
        self.assertEqual(self.get("/nope")[0], 404)


class BuildTests(FixtureMixin, unittest.TestCase):
    def test_build_portable(self) -> None:
        from build import build
        out_dir = self.root / "out"
        build(self.reader, self.web_dir, out_dir, mode="portable", limit=2, images="core")
        dist = out_dir / "dist"
        self.assertTrue((dist / "index.html").is_file())
        self.assertTrue((dist / "data.js").is_file())
        self.assertTrue((dist / "vendor" / "g6.min.js").is_file())
        index_html = (dist / "index.html").read_text(encoding="utf-8")
        self.assertIn('<script src="data.js"></script>', index_html)
        data_js = (dist / "data.js").read_text(encoding="utf-8")
        self.assertTrue(data_js.startswith("window.__KG_DATA__ = "))
        self.assertIn("'portable'", data_js)
        snapshot = json.loads(data_js[len("window.__KG_DATA__ = "):data_js.index(";\nwindow.__KG_MODE__")])
        self.assertEqual(snapshot["full"]["total_nodes"], 4)
        detail = snapshot["entities"]["10"]
        from urllib.parse import quote
        self.assertEqual(detail["image"]["url"],
                         "media/image/" + quote("99式主战坦克_01.jpg", safe="/"))
        self.assertTrue((dist / "media" / "image" / "99式主战坦克_01.jpg").is_file())
        # core之外实体的图片不复制
        self.assertEqual(snapshot["entities"]["20"]["image"], None)

    def test_build_single(self) -> None:
        from build import SINGLE_OUT_NAME, build
        out_dir = self.root / "out"
        build(self.reader, self.web_dir, out_dir, mode="single", limit=2)
        target = out_dir / SINGLE_OUT_NAME
        self.assertTrue(target.is_file())
        html = target.read_text(encoding="utf-8")
        self.assertIn("window.__KG_DATA__", html)
        self.assertIn("window.G6={}", html)  # vendor已内联
        self.assertIn("window.MMKG_LiteGraph", html)  # litegraph已内联
        self.assertNotIn('<script src="vendor', html)
        self.assertNotIn('<link rel="stylesheet"', html)


class PerformanceTests(unittest.TestCase):
    def test_20k_nodes_50k_edges_graph_build(self) -> None:
        temp = tempfile.TemporaryDirectory()
        root = Path(temp.name)
        try:
            kg_path = root / "big.sqlite3"
            conn = sqlite3.connect(kg_path)
            conn.executescript(
                """
                CREATE TABLE canonical_entities (
                    id INTEGER PRIMARY KEY, qid TEXT, name TEXT NOT NULL,
                    type TEXT NOT NULL, types_json TEXT NOT NULL,
                    aliases_json TEXT NOT NULL, country TEXT, status TEXT,
                    description TEXT, image TEXT, attributes_json TEXT,
                    mention_count INTEGER NOT NULL
                );
                CREATE TABLE canonical_relations (
                    id INTEGER PRIMARY KEY, head INTEGER NOT NULL,
                    relation TEXT NOT NULL, tail INTEGER NOT NULL,
                    source_count INTEGER NOT NULL
                );
                CREATE TABLE extraction_runs (
                    article_path TEXT PRIMARY KEY, qid TEXT NOT NULL,
                    revision_id INTEGER NOT NULL, sha256 TEXT NOT NULL,
                    status TEXT NOT NULL, response_json TEXT,
                    entity_count INTEGER NOT NULL DEFAULT 0,
                    relation_count INTEGER NOT NULL DEFAULT 0,
                    invalid_count INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER, completion_tokens INTEGER,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT, processed_at TEXT NOT NULL
                );
                """
            )
            types = [
                "兵力与军事组织/部队与作战单位", "武器装备/地面装备",
                "战略、条令与战术/战术与作战方法",
                "军事任务与能力/作战与保障能力", "战场环境/陆地战场环境",
            ]
            relations = ["隶属", "装备", "研制", "搭载", "具备"]
            total = 20000
            conn.executemany(
                "INSERT INTO canonical_entities VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    (i, None, f"测试实体{i}", types[i % 5], "[]", "[]",
                     None, None, None, None, "{}", 1)
                    for i in range(1, total + 1)
                ),
            )
            conn.executemany(
                "INSERT INTO canonical_relations VALUES(?,?,?,?,?)",
                (
                    (i, (i * 7) % total + 1, relations[i % 5],
                     (i * 13) % total + 1, 1)
                    for i in range(1, 50001)
                ),
            )
            conn.commit()
            conn.close()
            reader = KgReader(kg_path=kg_path, text_dir=root, img_dir=root)
            try:
                started = time.monotonic()
                graph = build_graph(reader, "full")
                elapsed = time.monotonic() - started
                self.assertEqual(len(graph["nodes"]), total)
                self.assertEqual(len(graph["edges"]), 50000)
                # 阈值是"病态回归"护栏而不是基准测试：本机正常约 90~115s，原来的 120s
                # 余量太小，机器被占满（并行跑测试/其它进程）时会偶发失败——实测三套
                # 测试连跑时出现过一次 FAILED(1)，单独复跑连续两次 OK。放到 300s 仍能
                # 抓住量级回归（如 D-150 之前 O(N²) 斥力那种分钟级以上劣化）。
                self.assertLess(elapsed, 300.0, f"全量图构建耗时{elapsed:.1f}s超过300s")
                # 说明：力导向为离线预计算（run.py layout）+磁盘缓存，首次构建
                # 一次性成本，前端打开直接读坐标零等待（D-150/D-156纯逐节点斥力）
                overview = build_graph(reader, "overview", limit=600)
                self.assertEqual(len(overview["nodes"]), 600)
                started = time.monotonic()
                stats = reader.stats()
                elapsed = time.monotonic() - started
                self.assertEqual(stats["merged_entities"], total)
                # 同理：正常 0.3s 量级，15s 仍能抓住"没有索引/退化成全表扫描"的回归
                self.assertLess(elapsed, 15.0)
            finally:
                reader.close()
        finally:
            temp.cleanup()


class CliTests(unittest.TestCase):
    def test_parser(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["serve", "--port", "9000", "--open"])
        self.assertEqual(args.command, "serve")
        self.assertEqual(args.port, 9000)
        args = parser.parse_args(["check"])
        self.assertEqual(args.command, "check")
        args = parser.parse_args(
            ["build", "--mode", "single", "--limit", "100", "--images", "all"])
        self.assertEqual(args.command, "build")
        self.assertEqual(args.mode, "single")
        args = parser.parse_args(["copy-images", "--src", "X", "--out", "Y"])
        self.assertEqual(args.command, "copy-images")
        self.assertEqual(args.src, Path("X"))
        self.assertEqual(args.out, Path("Y"))
        with self.assertRaises(SystemExit):
            parser.parse_args(["serve", "--port", "99999"])


if __name__ == "__main__":
    unittest.main()
