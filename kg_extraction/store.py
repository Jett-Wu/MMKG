from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from core import utc_now


class KgStore:
    """原始抽取层（extract写入）：extraction_runs / entities / relations。"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS extraction_runs (
                article_path TEXT PRIMARY KEY,
                qid TEXT NOT NULL,
                revision_id INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                status TEXT NOT NULL,
                response_json TEXT,
                entity_count INTEGER NOT NULL DEFAULT 0,
                relation_count INTEGER NOT NULL DEFAULT 0,
                invalid_count INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                processed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY,
                qid TEXT,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                aliases_json TEXT NOT NULL DEFAULT '[]',
                country TEXT,
                status TEXT,
                description TEXT,
                image TEXT,
                attributes_json TEXT,
                source_path TEXT NOT NULL,
                source_revision INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS relations (
                id INTEGER PRIMARY KEY,
                head TEXT NOT NULL,
                relation TEXT NOT NULL,
                tail TEXT NOT NULL,
                source_path TEXT NOT NULL,
                source_revision INTEGER NOT NULL
            );
            -- 按source_path删除是每篇保存/重抽的必经路径（save_extraction），
            -- 无索引时每篇都全表SCAN（实测38ms+21ms/篇）；键与建表同一路径创建，
            -- IF NOT EXISTS 对旧库是幂等补建，不需要额外迁移。
            CREATE INDEX IF NOT EXISTS idx_entities_source_path
                ON entities(source_path);
            CREATE INDEX IF NOT EXISTS idx_relations_source_path
                ON relations(source_path);
            """
        )
        self._ensure_columns()
        self.connection.commit()

    def _ensure_columns(self) -> None:
        """为旧库补齐后加列（新库建表已含，幂等）。"""
        additions = (
            ("entities", "country", "TEXT"),
            ("entities", "status", "TEXT"),
            ("entities", "description", "TEXT"),
            ("entities", "image", "TEXT"),
            ("entities", "attributes_json", "TEXT"),
            ("extraction_runs", "prompt_tokens", "INTEGER"),
            ("extraction_runs", "completion_tokens", "INTEGER"),
            ("extraction_runs", "failed_attempts", "INTEGER NOT NULL DEFAULT 0"),
        )
        for table, column, column_type in additions:
            existing = {
                row[1] for row in self.connection.execute(f"PRAGMA table_info({table})")
            }
            if column not in existing:
                self.connection.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {column_type}"
                )
        # 历史遗留列清理：evidence 已按 D-081 取消；canonical 表已按 D-102 移入
        # 独立库 kg_merged.sqlite3（旧单库结构带保护删除，避免误用陈旧合并数据）
        drops = (
            ("relations", "evidence"),
            ("canonical_relations", "evidence"),
            ("canonical_relations", "evidences_json"),
        )
        for table, column in drops:
            existing = {
                row[1] for row in self.connection.execute(f"PRAGMA table_info({table})")
            }
            if column in existing:
                self.connection.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        for table in ("canonical_entities", "canonical_relations"):
            exists = self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()
            if exists:
                self.connection.execute(f"DROP TABLE {table}")

    def close(self) -> None:
        self.connection.close()

    def is_processed(self, article_path: str, sha256: str) -> bool:
        row = self.connection.execute(
            "SELECT * FROM extraction_runs WHERE article_path=?", (article_path,)
        ).fetchone()
        return bool(row and row["status"] == "completed" and row["sha256"] == sha256)

    def save_extraction(
        self, article_path: str, qid: str, revision_id: int, sha256: str,
        response: dict, entities: list[dict], relations: list[dict], invalid: int,
        usage: dict | None = None,
    ) -> None:
        self.connection.execute(
            "DELETE FROM entities WHERE source_path=?", (article_path,)
        )
        self.connection.execute(
            "DELETE FROM relations WHERE source_path=?", (article_path,)
        )
        self.connection.executemany(
            """INSERT INTO entities(qid,name,type,aliases_json,country,status,
               description,image,attributes_json,source_path,source_revision)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            [
                (
                    entity.get("qid"),
                    entity["name"], entity["type"],
                    json.dumps(entity["aliases"], ensure_ascii=False),
                    entity.get("country"), entity.get("status"),
                    entity.get("description"), entity.get("image"),
                    json.dumps(entity.get("attributes") or {}, ensure_ascii=False),
                    article_path, revision_id,
                )
                for entity in entities
            ],
        )
        self.connection.executemany(
            """INSERT INTO relations(head,relation,tail,source_path,source_revision)
               VALUES(?,?,?,?,?)""",
            [
                (
                    relation["head"], relation["relation"], relation["tail"],
                    article_path, revision_id,
                )
                for relation in relations
            ],
        )
        prompt_tokens = usage.get("prompt_tokens") if usage else None
        completion_tokens = usage.get("completion_tokens") if usage else None
        self.connection.execute(
            """INSERT INTO extraction_runs(article_path,qid,revision_id,sha256,status,
               response_json,entity_count,relation_count,invalid_count,
               prompt_tokens,completion_tokens,processed_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(article_path) DO UPDATE SET
               qid=excluded.qid,revision_id=excluded.revision_id,sha256=excluded.sha256,
               status=excluded.status,response_json=excluded.response_json,
               entity_count=excluded.entity_count,relation_count=excluded.relation_count,
               invalid_count=excluded.invalid_count,
               prompt_tokens=excluded.prompt_tokens,
               completion_tokens=excluded.completion_tokens,
               failed_attempts=0,
               last_error=excluded.last_error,
               processed_at=excluded.processed_at""",
            (
                article_path, qid, revision_id, sha256, "completed",
                json.dumps(response, ensure_ascii=False),
                len(entities), len(relations), invalid,
                prompt_tokens, completion_tokens, utc_now(),
            ),
        )
        self.connection.commit()

    def mark_failed(self, article_path: str, qid: str, revision_id: int,
                    sha256: str, error: str) -> None:
        self.connection.execute(
            """INSERT INTO extraction_runs(article_path,qid,revision_id,sha256,status,
               last_error,failed_attempts,processed_at) VALUES(?,?,?,?,?,?,1,?)
               ON CONFLICT(article_path) DO UPDATE SET
               qid=excluded.qid,revision_id=excluded.revision_id,sha256=excluded.sha256,
               status=excluded.status,last_error=excluded.last_error,
               failed_attempts=failed_attempts+1,
               processed_at=excluded.processed_at""",
            (article_path, qid, revision_id, sha256, "failed", error[:2000], utc_now()),
        )
        self.connection.commit()

    def failed_attempts(self, article_path: str) -> int:
        row = self.connection.execute(
            "SELECT failed_attempts FROM extraction_runs WHERE article_path=?",
            (article_path,),
        ).fetchone()
        return int(row["failed_attempts"]) if row else 0

    def entity_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM entities").fetchone()[0])

    def relation_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM relations").fetchone()[0])

    def entities_by_type(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            "SELECT type,COUNT(*) AS count FROM entities GROUP BY type ORDER BY count DESC,type"
        ))

    def relations_by_type(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            "SELECT relation,COUNT(*) AS count FROM relations GROUP BY relation ORDER BY count DESC,relation"
        ))

    def processed_articles(self) -> int:
        return int(self.connection.execute(
            "SELECT COUNT(*) FROM extraction_runs WHERE status='completed'"
        ).fetchone()[0])

    def export_json(self, path: Path) -> None:
        """把raw库导出为可读JSON镜像（D-112，便于人工点开查看）。

        每篇文章一条记录，附其全部实体/关系与运行元数据；原始LLM响应体积大
        且不便阅读，仍只在SQLite的extraction_runs.response_json里。
        """
        runs = [
            dict(row) for row in self.connection.execute(
                "SELECT article_path,qid,revision_id,status,invalid_count,"
                "prompt_tokens,completion_tokens,failed_attempts,last_error,"
                "processed_at FROM extraction_runs ORDER BY processed_at,article_path"
            )
        ]
        entities_by_path: dict[str, list[dict]] = {}
        for row in self.connection.execute(
            "SELECT qid,name,type,aliases_json,country,status,description,image,"
            "attributes_json,source_path,source_revision FROM entities"
        ):
            entities_by_path.setdefault(row["source_path"], []).append({
                "qid": row["qid"],
                "name": row["name"],
                "type": row["type"],
                "aliases": json.loads(row["aliases_json"] or "[]"),
                "country": row["country"],
                "status": row["status"],
                "description": row["description"],
                "image": row["image"],
                "attributes": json.loads(row["attributes_json"] or "{}"),
                "source_revision": row["source_revision"],
            })
        relations_by_path: dict[str, list[dict]] = {}
        for row in self.connection.execute(
            "SELECT head,relation,tail,source_path,source_revision FROM relations"
        ):
            relations_by_path.setdefault(row["source_path"], []).append({
                "head": row["head"],
                "relation": row["relation"],
                "tail": row["tail"],
                "source_revision": row["source_revision"],
            })
        articles = []
        for run in runs:
            article_path = run["article_path"]
            articles.append({
                "path": article_path,
                "qid": run["qid"],
                "revision_id": run["revision_id"],
                "status": run["status"],
                "entities": entities_by_path.get(article_path, []),
                "relations": relations_by_path.get(article_path, []),
                "invalid": run["invalid_count"],
                "prompt_tokens": run["prompt_tokens"],
                "completion_tokens": run["completion_tokens"],
                "failed_attempts": run["failed_attempts"],
                "last_error": run["last_error"],
                "processed_at": run["processed_at"],
            })
        payload = {"generated_at": utc_now(), "articles": articles}
        temporary = path.with_name(path.name + ".tmp")
        # 流式写盘：json.dumps 先把整个64.8MB镜像拼成一个字符串再落盘
        # （实测8.2秒、峰值759MB RSS，随语料线性增长）；json.dump 逐块写临时
        # 文件，输出字节不变（同indent/ensure_ascii），原子替换语义也不变。
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)


class CanonicalStore:
    """合并层（merge写入，可随时删了重建）：canonical_entities / canonical_relations。"""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS canonical_entities (
                id INTEGER PRIMARY KEY,
                qid TEXT,
                name TEXT NOT NULL,
                type TEXT NOT NULL,
                types_json TEXT NOT NULL,
                aliases_json TEXT NOT NULL,
                country TEXT,
                status TEXT,
                description TEXT,
                image TEXT,
                attributes_json TEXT,
                mention_count INTEGER NOT NULL,
                ambiguous INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS canonical_relations (
                id INTEGER PRIMARY KEY,
                head INTEGER NOT NULL,
                relation TEXT NOT NULL,
                tail INTEGER NOT NULL,
                source_count INTEGER NOT NULL,
                UNIQUE(head, relation, tail)
            );
            CREATE TABLE IF NOT EXISTS dedup_pairs (
                entity_a INTEGER NOT NULL,
                entity_b INTEGER NOT NULL,
                same INTEGER NOT NULL,
                judged_at TEXT NOT NULL,
                a_name TEXT,
                b_name TEXT,
                PRIMARY KEY (entity_a, entity_b)
            );
            """
        )
        # 老库迁移（D-142）：补 ambiguous 列（歧义孤儿标记，dedup 跳过）
        columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(canonical_entities)")
        }
        if "ambiguous" not in columns:
            self.connection.execute(
                "ALTER TABLE canonical_entities "
                "ADD COLUMN ambiguous INTEGER NOT NULL DEFAULT 0"
            )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def merged_entity_count(self) -> int:
        return int(self.connection.execute(
            "SELECT COUNT(*) FROM canonical_entities"
        ).fetchone()[0])

    def merged_relation_count(self) -> int:
        return int(self.connection.execute(
            "SELECT COUNT(*) FROM canonical_relations"
        ).fetchone()[0])

    def merged_entities_by_type(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            "SELECT type,COUNT(*) AS count FROM canonical_entities GROUP BY type ORDER BY count DESC,type"
        ))

    def merged_relations_by_type(self) -> list[sqlite3.Row]:
        return list(self.connection.execute(
            "SELECT relation,COUNT(*) AS count FROM canonical_relations GROUP BY relation ORDER BY count DESC,relation"
        ))
