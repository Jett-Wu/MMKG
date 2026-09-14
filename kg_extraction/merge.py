from __future__ import annotations

import csv
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from store import CanonicalStore, KgStore


def normalize_name(value: str) -> str:
    text = unicodedata.normalize("NFKC", value)
    text = text.casefold()
    return " ".join(text.split())


_DESIGNATOR_RE = re.compile(r"^[a-z0-9][a-z0-9\-./]{0,7}$")
_DISAMBIG_RE = re.compile(r"可以指|可能指|消歧义|同名词条|disambiguation", re.I)


def is_designator(key: str) -> bool:
    """纯代号键（如 m48、t-72、ar-2、f-35c）：跨系统歧义极大。"""
    return bool(_DESIGNATOR_RE.match(key)) and any(ch.isdigit() for ch in key)


def load_generic_keys(path: Path | None = None) -> set[str]:
    """R6 通用词排除清单（可编辑配置，一行一键，#开头为注释；宁缺勿滥）。"""
    if path is None:
        path = Path(__file__).resolve().parent / "generic_keys.txt"
    keys: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return keys
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#"):
            keys.add(normalize_name(line))
    return keys


_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".svg", ".gif"})


class CanonicalMerger:
    """Cross-article entity dedup: QID first, then name/alias normalization (union-find).

    从raw库（KgStore）读取全部提及，全量重建canonical库（CanonicalStore）；
    canonical库可随时删除、按当前merge逻辑重新生成，不消耗LLM。
    """

    def __init__(self, store: KgStore, canonical_store: CanonicalStore):
        self.store = store
        self.connection = store.connection
        self.canonical = canonical_store.connection

    def run(
        self,
        img_dir: Path | None = None,
        text_dir: Path | None = None,
        generic_keys_path: Path | None = None,
    ) -> dict[str, int]:
        self.canonical.execute("DELETE FROM canonical_relations")
        self.canonical.execute("DELETE FROM canonical_entities")
        rows = list(self.connection.execute(
            "SELECT id,qid,name,type,aliases_json,country,status,description,"
            "image,attributes_json,source_path FROM entities"
        ))
        rows_by_id = {row["id"]: row for row in rows}

        def keys_of(row: sqlite3.Row) -> set[str]:
            return {
                normalize_name(name)
                for name in [row["name"], *json.loads(row["aliases_json"] or "[]")]
                if name
            }

        # ---- R5 QID消毒（D-142）：裸代号词条的QID不跨文章信任；消歧义页QID不用 ----
        run_paths_by_qid: dict[str, list[str]] = defaultdict(list)
        for run_row in self.connection.execute(
            "SELECT qid, article_path FROM extraction_runs "
            "WHERE status='completed' AND qid IS NOT NULL"
        ):
            run_paths_by_qid[run_row["qid"]].append(run_row["article_path"])
        designator_qids = {
            qid
            for qid, paths in run_paths_by_qid.items()
            if any(is_designator(normalize_name(Path(p).stem)) for p in paths)
        }
        disambig_qids: set[str] = set()
        if text_dir is not None:
            for qid in designator_qids:
                for path in run_paths_by_qid[qid]:
                    article_path = Path(path)
                    if not article_path.is_absolute():
                        article_path = Path(text_dir) / article_path.name
                    try:
                        article = json.loads(article_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    html = (article.get("content") or {}).get("html") or ""
                    if _DISAMBIG_RE.search(html):
                        disambig_qids.add(qid)
                        break

        def effective_qid(row: sqlite3.Row) -> str | None:
            qid = row["qid"]
            if not qid or qid not in designator_qids:
                return qid
            if qid in disambig_qids:
                return None
            if row["source_path"] not in run_paths_by_qid.get(qid, ()):
                return None
            return qid

        eff_qids = {row["id"]: effective_qid(row) for row in rows}

        # ---- 键画像与排除（R1裸代号 / R3跨多QID / R4多主名 / R6通用词清单）----
        key_names: dict[str, set[str]] = defaultdict(set)
        key_qids: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            for key in keys_of(row):
                key_names[key].add(row["name"])
                if eff_qids[row["id"]]:
                    key_qids[key].add(eff_qids[row["id"]])
        excluded_keys = (
            {key for key in key_names if is_designator(key)}
            | {key for key, qids in key_qids.items() if len(qids) >= 2}
            | {key for key, names in key_names.items() if len(names) >= 13}
            | load_generic_keys(generic_keys_path)
        )

        parent = {row["id"]: row["id"] for row in rows}

        def find(node: int) -> int:
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        def union(left: int, right: int) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[root_right] = root_left

        def name_conflicts(left: sqlite3.Row, right: sqlite3.Row) -> bool:
            """合并硬约束（D-129）：国别都标且不同、或类型族不同 → 不并。"""
            left_country, right_country = left["country"], right["country"]
            if left_country and right_country and left_country != right_country:
                return True
            return left["type"].split("/")[0] != right["type"].split("/")[0]

        # ---- R7 QID锚定：带QID的行只按QID并，名称不再跨QID合并 ----
        by_qid: dict[str, int] = {}
        for row in rows:
            qid = eff_qids[row["id"]]
            if qid:
                if qid in by_qid:
                    union(row["id"], by_qid[qid])
                else:
                    by_qid[qid] = row["id"]

        # ---- R7 S集合归附：无QID行的全部可用键若一致指向同一个QID才归附；
        # 指向多个QID（线索冲突）→ 孤儿（宁可漏并，不猜）；无任何QID线索 →
        # 只与同类行按精确键合并。----
        ambiguous_ids: set[int] = set()
        attach: dict[int, int] = {}  # 无QID行 -> 目标QID组代表行
        s0_ids: set[int] = set()
        for row in rows:
            if eff_qids[row["id"]]:
                continue
            qids: set[str] = set()
            for key in keys_of(row):
                if key not in excluded_keys:
                    qids |= key_qids[key]
            if len(qids) >= 2:
                ambiguous_ids.add(row["id"])
            elif len(qids) == 1:
                attach[row["id"]] = by_qid[next(iter(qids))]
            else:
                s0_ids.add(row["id"])

        for row_id, cluster_id in attach.items():
            if not name_conflicts(rows_by_id[row_id], rows_by_id[cluster_id]):
                union(row_id, cluster_id)

        # ---- R7 S=0 同类合并（D-143）：零QID线索的行之间，仅当“主名完全相同”
        # 时才并——别名是LLM随手生成的名称变体，跨主名的别名合并是字母番号
        # （B连/Battery B/Detachment 1）等通用词桥的根源；宁可漏并。----
        by_primary_s0: dict[str, list[int]] = defaultdict(list)
        for row in rows:
            if row["id"] not in s0_ids:
                continue
            primary_key = normalize_name(row["name"])
            if primary_key in excluded_keys:
                continue
            candidates = by_primary_s0[primary_key]
            for other_id in candidates:
                if name_conflicts(row, rows_by_id[other_id]):
                    continue
                union(row["id"], other_id)
                break
            candidates.append(row["id"])

        groups: dict[int, list[sqlite3.Row]] = {}
        for row in rows:
            groups.setdefault(find(row["id"]), []).append(row)

        # 实体作为"文章主题"出现的提及（其QID等于来源文章的QID）：其简介/图片优先采用
        subject_ids = {
            row["id"]
            for row in self.connection.execute(
                "SELECT e.id FROM entities e JOIN extraction_runs r "
                "ON e.source_path=r.article_path WHERE e.qid IS NOT NULL AND e.qid=r.qid"
            )
        }
        # D-139：代表图按“文章QID == 实体组QID”取文章本地图（不依赖行级挂接）
        img_index: dict[str, str] = {}
        if img_dir is not None and img_dir.is_dir():
            for entry in img_dir.iterdir():
                if entry.is_file() and entry.suffix.lower() in _IMAGE_SUFFIXES:
                    img_index.setdefault(entry.stem, str(entry))
        article_stems_by_qid: dict[str, list[str]] = defaultdict(list)
        for run_row in self.connection.execute(
            "SELECT qid, article_path FROM extraction_runs "
            "WHERE status='completed' AND qid IS NOT NULL ORDER BY article_path"
        ):
            article_stems_by_qid[run_row["qid"]].append(
                Path(run_row["article_path"]).stem
            )

        entity_rows: list[tuple] = []
        for root, members in groups.items():
            with_qid = [member for member in members if eff_qids[member["id"]]]
            qid = eff_qids[with_qid[0]["id"]] if with_qid else None
            if with_qid:
                name = Counter(member["name"] for member in with_qid).most_common(1)[0][0]
            else:
                name = Counter(member["name"] for member in members).most_common(1)[0][0]
            type_counts = Counter(member["type"] for member in members)
            etype = type_counts.most_common(1)[0][0]
            types = sorted({member["type"] for member in members})
            country_counts = Counter(
                member["country"] for member in members if member["country"]
            )
            country = country_counts.most_common(1)[0][0] if country_counts else None
            status_counts = Counter(
                member["status"] for member in members if member["status"]
            )
            status = status_counts.most_common(1)[0][0] if status_counts else None
            subject_descriptions = [
                member["description"] for member in members
                if member["description"] and member["id"] in subject_ids
            ]
            descriptions = [member["description"] for member in members
                            if member["description"]]
            description = (
                max(subject_descriptions, key=len) if subject_descriptions
                else max(descriptions, key=len) if descriptions else None
            )
            subject_images = [
                member["image"] for member in members
                if member["image"] and member["id"] in subject_ids
            ]
            images = [member["image"] for member in members if member["image"]]
            image = None
            if qid:
                for stem in article_stems_by_qid.get(qid, ()):
                    image = img_index.get(stem) or img_index.get(f"{stem}_01")
                    if image:
                        break
            if image is None:
                image = (subject_images[0] if subject_images
                         else images[0] if images else None)
            # 属性合并（D-106）：有独立词条的实体只用自己文章的属性（最新最全，
            # 其余提及可能过时，一律丢弃不补缺）；无独立词条的实体按键多数票
            # （平票取更长值，保持确定性）。
            subject_attributes: dict[str, str] = {}
            for member in members:
                if member["id"] in subject_ids:
                    subject_attributes.update(
                        json.loads(member["attributes_json"] or "{}")
                    )
            if subject_attributes:
                attributes = subject_attributes
            else:
                votes: dict[str, dict[str, int]] = {}
                for member in members:
                    for key, value in json.loads(member["attributes_json"] or "{}").items():
                        votes.setdefault(key, {}).setdefault(value, 0)
                        votes[key][value] += 1
                attributes = {}
                for key, counters in votes.items():
                    top = max(counters.values())
                    attributes[key] = max(
                        (value for value, count in counters.items() if count == top),
                        key=len,
                    )
            aliases = sorted(
                {alias for member in members
                 for alias in json.loads(member["aliases_json"] or "[]")}
                | {member["name"] for member in members if member["name"] != name}
            )
            entity_rows.append((
                root, qid, name, etype,
                json.dumps(types, ensure_ascii=False),
                json.dumps(aliases, ensure_ascii=False),
                country, status, description, image,
                json.dumps(attributes, ensure_ascii=False), len(members),
                # R8：歧义孤儿标记（线索冲突未归附），dedup阶段跳过
                int(any(member["id"] in ambiguous_ids for member in members)),
            ))
        # 批量写库（D-126）：9万实体逐条execute改为一次executemany，
        # 行内容与顺序不变，仅消除Python层逐条调用的开销。
        self.canonical.executemany(
            """INSERT INTO canonical_entities(id,qid,name,type,types_json,
               aliases_json,country,status,description,image,attributes_json,
               mention_count,ambiguous)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            entity_rows,
        )

        name_to_ids: dict[str, list[int]] = {}
        ids_by_source: dict[str, set[int]] = defaultdict(set)
        for row in rows:
            names = [row["name"], *json.loads(row["aliases_json"] or "[]")]
            for key in {normalize_name(name) for name in names if name}:
                name_to_ids.setdefault(key, []).append(row["id"])
            ids_by_source[row["source_path"]].add(row["id"])

        # 分组代表行（root）就是canonical_entities.id；带QID的组集合用于关系端点
        # 的QID优先判定（组qid非空 ⟺ 组内存在有效QID锚定行）。
        qid_roots = {
            root
            for root, members in groups.items()
            if any(eff_qids[member["id"]] for member in members)
        }
        # 端点候选拿到的是并查集根id，来源文章表装的是原始行id——必须先映射成根
        # 再求交（全部union已在分组前完成，此处求值即最终归属）。
        roots_by_source = {
            source: {find(row_id) for row_id in ids}
            for source, ids in ids_by_source.items()
        }

        def resolve_endpoint(source_path: str, components: set[int]) -> int:
            """按关系来源文章解析端点（D-144）：优先本篇文章的实体，QID优先。

            旧逻辑把全库同名候选按最小id取一，跨文章的同名实体（一篇文章的实体
            带QID、另一篇同名行qid为NULL）会把关系挂到别的文章实体上，破坏QID
            锚定。新顺序：①同文章且带QID → ②同文章（无QID）→ ③任意文章带QID
            → ④兜底取最小id（与旧行为一致，保证确定性且不会让已能解析的关系丢失）。
            """
            same_source = components & roots_by_source.get(source_path, set())
            for candidates in (
                same_source & qid_roots,
                same_source,
                components & qid_roots,
                components,
            ):
                if candidates:
                    return min(candidates)
            return min(components)  # candidates非空时不会到达，保留防御性兜底

        merged: dict[tuple[int, str, int], int] = {}
        self_loops = 0
        for relation in self.connection.execute(
            "SELECT head,relation,tail,source_path FROM relations"
        ):
            head_components = {
                find(entity_id)
                for entity_id in name_to_ids.get(normalize_name(relation["head"]), [])
            }
            tail_components = {
                find(entity_id)
                for entity_id in name_to_ids.get(normalize_name(relation["tail"]), [])
            }
            if not head_components or not tail_components:
                continue
            # 同名候选先按来源文章收窄（不改变分组结果，只决定端点归属）
            source_path = relation["source_path"]
            head_root = resolve_endpoint(source_path, head_components)
            tail_root = resolve_endpoint(source_path, tail_components)
            if head_root == tail_root:
                self_loops += 1
                continue
            key = (head_root, relation["relation"], tail_root)
            merged[key] = merged.get(key, 0) + 1

        self.canonical.executemany(
            """INSERT INTO canonical_relations(head,relation,tail,source_count)
               VALUES(?,?,?,?)""",
            [(head, relation, tail, count)
             for (head, relation, tail), count in merged.items()],
        )
        self.canonical.commit()
        return {
            "唯一实体": len(groups),
            "唯一关系": len(merged),
            "实体提及合并": sum(len(members) for members in groups.values()),
            "自环关系丢弃": self_loops,
        }


def export_csv(canonical_store: CanonicalStore, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = {
        row["id"]: row["name"]
        for row in canonical_store.connection.execute(
            "SELECT id,name FROM canonical_entities"
        )
    }
    entities_path = out_dir / "entities.csv"
    with entities_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "id", "qid", "name", "type", "country", "status",
            "description", "image", "attributes", "aliases", "mention_count",
        ])
        for row in canonical_store.connection.execute(
            "SELECT id,qid,name,type,country,status,description,image,"
            "attributes_json,aliases_json,mention_count FROM canonical_entities"
        ):
            attributes = json.loads(row["attributes_json"] or "{}")
            attributes_text = "；".join(
                f"{key}：{value}" for key, value in attributes.items()
            )
            writer.writerow([
                row["id"], row["qid"] or "", row["name"], row["type"],
                row["country"] or "", row["status"] or "",
                row["description"] or "", row["image"] or "",
                attributes_text,
                "|".join(json.loads(row["aliases_json"])), row["mention_count"],
            ])
    relations_path = out_dir / "relations.csv"
    with relations_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["head", "relation", "tail", "source_count"])
        for row in canonical_store.connection.execute(
            "SELECT head,relation,tail,source_count FROM canonical_relations"
        ):
            writer.writerow([
                names.get(row["head"], f"#{row['head']}"), row["relation"],
                names.get(row["tail"], f"#{row['tail']}"),
                row["source_count"],
            ])
    print(f"已导出：{entities_path}")
    print(f"已导出：{relations_path}")
