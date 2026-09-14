from __future__ import annotations

import concurrent.futures
import json
import sqlite3
import time
from html.parser import HTMLParser
from pathlib import Path

from core import (
    ALLOWED_GROUPS, ALLOWED_RELATIONS, RELATION_DOMAINS, CrawlerError, DataError,
    EXTRACTION_PROMPT, sha256_file, type_allowed,
)
from merge import is_designator, normalize_name
from store import KgStore

# 国别=项目关注范围（A9口径）；“通用”不标注。
ALLOWED_COUNTRIES = frozenset({"中国", "美国"})
# 状态标记（保留+标记政策）：组织用“现役/已撤销”，装备用“现役/已退役”，其余类型不标。
ORG_STATUSES = frozenset({"现役", "已撤销"})
EQUIP_STATUSES = frozenset({"现役", "已退役"})


def display_error(value: str) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= 160 else compact[:159] + "…"


def validate_extraction(payload: dict) -> tuple[list[dict], list[dict], int]:
    entities_raw = payload.get("entities")
    relations_raw = payload.get("relations")
    if not isinstance(entities_raw, list) or not isinstance(relations_raw, list):
        raise DataError("LLM响应缺少entities或relations数组")
    entities: list[dict] = []
    names: set[str] = set()
    invalid = 0
    for item in entities_raw:
        if not isinstance(item, dict):
            invalid += 1
            continue
        name = " ".join(str(item.get("name", "")).split())
        etype = str(item.get("type", "")).strip()
        raw_aliases = item.get("aliases", [])
        aliases = [
            alias for alias in (" ".join(str(value).split()) for value in raw_aliases)
            if alias
        ] if isinstance(raw_aliases, list) else []
        if not name or name in names or etype not in ALLOWED_GROUPS:
            invalid += 1
            continue
        names.add(name)
        country = str(item.get("country", "") or "").strip()
        if country == "通用":
            country = ""
        elif country and country not in ALLOWED_COUNTRIES:
            invalid += 1
            country = ""
        status = str(item.get("status", "") or "").strip()
        if status:
            if etype.startswith("兵力与军事组织/") and status not in ORG_STATUSES:
                invalid += 1
                status = ""
            elif etype.startswith("武器装备/") and status not in EQUIP_STATUSES:
                invalid += 1
                status = ""
            elif not etype.startswith(("兵力与军事组织/", "武器装备/")):
                invalid += 1
                status = ""
        description = " ".join(str(item.get("description", "") or "").split())
        if len(description) > 1000:
            description = description[:1000]
        attributes: dict[str, str] | None = None
        raw_attributes = item.get("attributes")
        if raw_attributes is not None:
            if not isinstance(raw_attributes, dict):
                invalid += 1
            else:
                attributes = {}
                for raw_key, raw_value in list(raw_attributes.items())[:100]:
                    key = " ".join(str(raw_key).split())
                    if not key:
                        invalid += 1
                        continue
                    if isinstance(raw_value, (list, tuple)):
                        value = "；".join(
                            " ".join(str(part).split()) for part in raw_value
                        )
                    else:
                        value = " ".join(str(raw_value).split())
                    if len(value) > 300:
                        value = value[:300]
                    attributes[key] = value
                if not attributes:
                    attributes = None
        entities.append({
            "name": name, "type": etype, "aliases": aliases, "qid": None,
            "country": country or None, "status": status or None,
            "description": description or None, "image": None,
            "attributes": attributes,
        })
    relations: list[dict] = []
    type_by_name = {entity["name"]: entity["type"] for entity in entities}
    for item in relations_raw:
        if not isinstance(item, dict):
            invalid += 1
            continue
        head = " ".join(str(item.get("head", "")).split())
        relation = str(item.get("relation", "")).strip()
        tail = " ".join(str(item.get("tail", "")).split())
        if (
            head not in names or tail not in names or head == tail
            or relation not in ALLOWED_RELATIONS
        ):
            invalid += 1
            continue
        domains = RELATION_DOMAINS[relation]
        if (
            not type_allowed(type_by_name[head], domains[0])
            or not type_allowed(type_by_name[tail], domains[1])
        ):
            invalid += 1
            continue
        relations.append({
            "head": head, "relation": relation, "tail": tail,
        })
    return entities, relations, invalid


def iter_article_files(
    data_dir: Path, only: list[str] | None = None,
) -> list[Path]:
    files = sorted(data_dir.glob("*.json"))
    if only:
        files = [
            path for path in files
            if any(term in path.stem for term in only)
        ]
    return files


def _load_seed_order(seeds_path: Path) -> tuple[dict[str, tuple[int, int]], bool]:
    """wiki.toml 关键词 → (序号, 轮次)，轮次0=基础区；文件顺序即诞生顺序。"""
    order: dict[str, tuple[int, int]] = {}
    try:
        lines = seeds_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return order, False
    current_round = 0
    index = 0
    keyword: str | None = None
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("#") and "增量发现" in stripped:
            current_round += 1
            keyword = None
            continue
        if stripped.startswith("[[seeds]]"):
            keyword = None
            continue
        if stripped.startswith("keyword"):
            value = stripped.split("=", 1)[1].strip().strip("\"'")
            if value:
                keyword = value
                order.setdefault(keyword, (index, current_round))
                index += 1
    return order, bool(order)


def _load_settled(crawler_state_path: Path) -> set[tuple[str, int]] | None:
    """已过增量发现/自检的 (qid, revision) 集合；状态库缺失/无该表返回None（全部放行）。"""
    if not crawler_state_path.is_file():
        return None
    try:
        connection = sqlite3.connect(crawler_state_path)
        try:
            rows = connection.execute(
                "SELECT qid, revision_id FROM discovery_articles WHERE status='completed'"
            ).fetchall()
        except sqlite3.OperationalError:
            return None
        finally:
            connection.close()
    except OSError:
        return None
    return {(str(qid), int(revision)) for qid, revision in rows}


def _article_keys(path: Path) -> tuple[str | None, str | None, int | None]:
    """读正文JSON，返回 (keyword, qid, revision_id)；失败返回空。"""
    try:
        article = json.loads(path.read_text(encoding="utf-8"))
        entity = article["entity"]
        source = article["source"]
        keyword = entity.get("keyword")
        qid = entity.get("qid")
        revision = source.get("revision_id")
        return (
            keyword if isinstance(keyword, str) else None,
            str(qid) if qid is not None else None,
            int(revision) if revision is not None else None,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError,
            ValueError, OSError):
        return None, None, None


def build_extraction_plan(
    data_dir: Path, limit: int | None = None, only: list[str] | None = None,
    seeds_path: Path | None = None, crawler_state_path: Path | None = None,
) -> tuple[list[Path], set[Path], list[str]]:
    """按关键词诞生顺序排定抽取队列；返回 (队列, 未过自检集合, 告警)。

    --limit 作用在诞生顺序队列上（"推进到队列第N篇"），而不是文件名序
    前N篇（D-112）。
    """
    warnings: list[str] = []
    files = iter_article_files(data_dir, only=only)
    order, order_ok = _load_seed_order(seeds_path) if seeds_path else ({}, False)
    if seeds_path and not order_ok:
        warnings.append(f"未读到种子顺序{seeds_path}，按文件名排序且不做过自检门控")
    settled = _load_settled(crawler_state_path) if crawler_state_path else None
    if crawler_state_path and settled is None:
        warnings.append(
            f"未读到增量发现状态{crawler_state_path}，轮次内容按已过自检处理"
        )
    if order_ok:
        def sort_key(path: Path) -> tuple[int, str]:
            keyword, _qid, _revision = _article_keys(path)
            entry = order.get(keyword) if keyword else None
            return (entry[0] if entry else 10 ** 9, str(path))
        files = sorted(files, key=sort_key)
    if limit is not None:
        files = files[:limit]
    gated: set[Path] = set()
    if order_ok and settled is not None:
        for path in files:
            keyword, qid, revision = _article_keys(path)
            if keyword is None or qid is None or revision is None:
                continue  # 无法判定归属/版本：放行
            entry = order.get(keyword)
            if entry and entry[1] > 0 and (qid, revision) not in settled:
                gated.add(path)  # 轮次关键词的该版本尚未通过增量发现/自检
    return files, gated, warnings


def build_qid_cache(data_dir: Path) -> dict[str, str]:
    """全部正文JSON的规范名/关键词 → QID，供跨篇实体QID回填（与crawler零耦合）。"""
    cache: dict[str, str] = {}
    for path in data_dir.glob("*.json"):
        try:
            article = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, OSError):
            continue
        if not isinstance(article, dict):
            continue
        entity = article.get("entity")
        if not isinstance(entity, dict):
            continue
        qid = entity.get("qid")
        if qid is None:
            continue
        for key in (entity.get("name"), entity.get("keyword")):
            # D-141：裸代号键（m2/b-17/rpg-7等）不进跨篇缓存——同一代号常被多套
            # 系统共享（M2消歧义页的QID曾分发给所有"M2"别名实体），跨文章挂接
            # 不可信；词条自身的源名精确挂接（attach_qids）不受影响。
            if (isinstance(key, str) and key.strip()
                    and not is_designator(normalize_name(key))):
                cache.setdefault(normalize_name(key), str(qid))
    return cache


def attach_qids(
    entities: list[dict], source_name: str, source_qid: str,
    qid_cache: dict[str, str],
) -> None:
    """来源实体优先按名称/别名挂QID，其余实体用全库QID缓存回填。"""
    source_key = normalize_name(source_name)
    for item in entities:
        if item["qid"] is not None:
            continue
        own_keys = [item["name"], *item["aliases"]]
        if any(normalize_name(key) == source_key for key in own_keys):
            item["qid"] = source_qid
            continue
        for key in own_keys:
            cached = qid_cache.get(normalize_name(key))
            if cached:
                item["qid"] = cached
                break


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".svg", ".gif"})


def build_image_index(img_dir: Path | None) -> dict[str, str]:
    """一次性把img目录扫成 {词条名stem: 图片路径}（D-111：避免逐篇遍历全目录）。"""
    index: dict[str, str] = {}
    if img_dir is None or not img_dir.is_dir():
        return index
    for entry in img_dir.iterdir():
        if entry.is_file() and entry.suffix.lower() in IMAGE_SUFFIXES:
            index.setdefault(entry.stem, str(entry))
    return index


def lookup_image(index: dict[str, str], article_stem: str) -> str | None:
    """新命名优先，旧命名 `{词条}_01` 回退。"""
    return index.get(article_stem) or index.get(f"{article_stem}_01")


def attach_image(entities: list[dict], source_qid: str, image_path: str | None) -> None:
    """来源实体（QID等于文章QID）关联其本地代表图路径。"""
    if not image_path:
        return
    for item in entities:
        if item["qid"] == source_qid:
            item["image"] = image_path


def _load_article(path: Path) -> tuple[dict, str]:
    try:
        article = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DataError(f"正文文件不是有效JSON：{path.name}") from error
    if not isinstance(article, dict):
        raise DataError(f"正文JSON根节点不是对象：{path.name}")
    try:
        entity = article["entity"]
        source = article["source"]
        html = article["content"]["html"]
    except KeyError as error:
        raise DataError(f"正文文件缺少必要字段：{path.name}") from error
    if not isinstance(entity, dict) or not isinstance(source, dict):
        raise DataError(f"正文文件entity/source不是对象：{path.name}")
    name = entity.get("name")
    if not isinstance(name, str) or not name.strip():
        raise DataError(f"正文文件缺少有效entity.name：{path.name}")
    if entity.get("qid") is None:
        raise DataError(f"正文文件缺少entity.qid：{path.name}")
    language = source.get("language")
    if not isinstance(language, str) or not language:
        raise DataError(f"正文文件缺少有效source.language：{path.name}")
    revision = source.get("revision_id")
    if not isinstance(revision, int) or isinstance(revision, bool):
        raise DataError(f"正文文件缺少有效source.revision_id：{path.name}")
    return article, html


class _NavboxParser(HTMLParser):
    """提取导航框的“分类路径 → 条目名”列表，供LLM收割高密度实体名单。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.table_depth = 0
        self.group_stack: list[tuple[int, str]] = []
        self.capture: list[str] | None = None
        self.capture_depth = 0
        self.li_stack: list[tuple[int, list[str]]] = []
        self.items: list[tuple[tuple[str, ...], str, bool]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        classes = set(dict(attrs).get("class", "").split())
        if tag == "table":
            self.table_depth += 1
        elif tag == "th" and "navbox-group" in classes:
            self.capture = []
            self.capture_depth = self.table_depth
        elif tag == "li":
            self.li_stack.append((self.table_depth, []))

    def handle_data(self, data: str) -> None:
        if self.capture is not None:
            self.capture.append(data)
        elif self.li_stack:
            self.li_stack[-1][1].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "th" and self.capture is not None:
            label = " ".join("".join(self.capture).split())
            while self.group_stack and self.group_stack[-1][0] >= self.capture_depth:
                self.group_stack.pop()
            if label:
                self.group_stack.append((self.capture_depth, label))
            self.capture = None
        elif tag == "li" and self.li_stack:
            _depth, buffer = self.li_stack.pop()
            text = " ".join("".join(buffer).split())
            name = text.replace("×", "").replace("●", "").replace("○", "").strip()
            prefix = text.lstrip("'\" ")
            if (
                name and len(name) <= 40 and "上标" not in name
                and not prefix.startswith(("●", "×", "†", "○"))
            ):
                self.items.append((
                    tuple(label for _depth, label in self.group_stack),
                    name, "×" in text,
                ))
        elif tag == "table":
            self.table_depth -= 1
            while self.group_stack and self.group_stack[-1][0] > self.table_depth:
                self.group_stack.pop()


def compact_navboxes(article: dict) -> str:
    """把content.navboxes压缩为“标题+分类路径+条目名单”文本；×表示已退役/中止研发。"""
    navboxes = article.get("content", {}).get("navboxes")
    if not isinstance(navboxes, list):
        return ""
    sections: list[str] = []
    for box in navboxes:
        if not isinstance(box, dict):
            continue
        html = box.get("html")
        if not isinstance(html, str) or not html.strip():
            continue
        parser = _NavboxParser()
        parser.feed(html)
        if not parser.items:
            continue
        grouped: dict[tuple[str, ...], list[str]] = {}
        for path, name, retired in parser.items:
            grouped.setdefault(path, []).append(f"{name}{'×' if retired else ''}")
        title = str(box.get("title", "")).strip()
        lines = [f"【导航框】{title}" if title else "【导航框】"]
        for path, names in grouped.items():
            prefix = " > ".join(path)
            lines.append(f"- {prefix}：" + "、".join(names) if prefix
                         else "- " + "、".join(names))
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _build_user_prompt(article: dict, html: str) -> str:
    entity = article["entity"]
    source = article["source"]
    prompt = f"""来源实体：{entity['name']}
来源QID：{entity['qid']}
来源语言：{source['language']}

正文HTML：
{html}"""
    navboxes = compact_navboxes(article)
    if navboxes:
        prompt += f"""

导航框实体候选（×表示已退役或已中止研发）：
{navboxes}"""
    return prompt


def _extract_one(path, client, qid_cache, img_index):
    """单篇：读正文+LLM抽取+校验+QID/图片回填（并行安全，不触碰SQLite）。"""
    article, html = _load_article(path)
    entity = article["entity"]
    source = article["source"]
    qid = str(entity["qid"])
    revision = int(source["revision_id"])
    started = time.monotonic()
    response = client.chat_json(EXTRACTION_PROMPT, _build_user_prompt(article, html))
    elapsed = time.monotonic() - started
    usage = getattr(client, "last_usage", None) or {}
    entities, relations, invalid = validate_extraction(response)
    attach_qids(entities, entity["name"], qid, qid_cache)
    image_path = lookup_image(img_index, path.stem)
    attach_image(entities, qid, image_path)
    return qid, revision, response, entities, relations, invalid, usage, elapsed


def extract_articles(
    data_dir: Path, store: KgStore, client, limit: int | None = None,
    force: bool = False, img_dir: Path | None = None, max_failures: int = 3,
    only: list[str] | None = None, seeds_path: Path | None = None,
    crawler_state_path: Path | None = None,
) -> dict[str, int]:
    totals = {"文章": 0, "实体": 0, "关系": 0, "无效": 0, "失败": 0, "跳过失败": 0,
              "未自检跳过": 0}
    files, gated, warnings = build_extraction_plan(
        data_dir, limit, only, seeds_path, crawler_state_path,
    )
    for warning in warnings:
        print(f"警告：{warning}", flush=True)
    qid_cache = build_qid_cache(data_dir)
    img_index = build_image_index(img_dir)
    settings = getattr(client, "settings", None)
    concurrency = max(
        1,
        int(getattr(settings, "concurrency", 500) or 500)
        if settings is not None else 500,
    )
    completed = 0
    digests: dict[str, str] = {}
    for path in files:
        article_path = str(path)
        try:
            digest = sha256_file(path)
        except OSError:
            continue  # 语料在运行中被更新时文件可能消失
        digests[article_path] = digest
        if store.is_processed(article_path, digest):
            completed += 1
    print(
        f"共{len(files)}篇：已完成{completed}篇，将抽取其余"
        f"{len(files) - completed}篇（断点续抽：已完成自动跳过）",
        flush=True,
    )
    tasks = []
    for index, path in enumerate(files, 1):
        article_path = str(path)
        digest = digests.get(article_path)
        if digest is None:
            print(
                f"[{index}/{len(files)}] {path.stem}：文件不存在，跳过",
                flush=True,
            )
            continue
        if not force and store.is_processed(article_path, digest):
            print(f"[{index}/{len(files)}] {path.stem}：已抽取，跳过", flush=True)
            continue
        if not force and store.failed_attempts(article_path) >= max_failures:
            totals["跳过失败"] += 1
            print(
                f"[{index}/{len(files)}] {path.stem}：连续失败"
                f"{store.failed_attempts(article_path)}次，跳过（--force 可重试）",
                flush=True,
            )
            continue
        if path in gated:
            totals["未自检跳过"] += 1
            print(
                f"[{index}/{len(files)}] {path.stem}：尚未通过增量发现/自检，跳过",
                flush=True,
            )
            continue
        totals["文章"] += 1
        tasks.append((index, path, article_path, digest))
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_extract_one, path, client, qid_cache, img_index):
                (index, path, article_path, digest)
            for index, path, article_path, digest in tasks
        }
        processed = 0
        for future in concurrent.futures.as_completed(futures):
            index, path, article_path, digest = futures[future]
            processed += 1
            try:
                (
                    qid, revision, response, entities, relations, invalid,
                    usage, elapsed,
                ) = future.result()
            except OSError:
                print(
                    f"[{index}/{len(files)}] {path.stem}：文件不存在，跳过",
                    flush=True,
                )
                continue
            except CrawlerError as error:
                totals["失败"] += 1
                store.mark_failed(article_path, "", 0, digest, str(error))
                print(
                    f"[{index}/{len(files)}] {path.stem}：失败（"
                    f"{display_error(str(error))}，下次续跑自动重试）",
                    flush=True,
                )
                continue
            store.save_extraction(
                article_path, qid, revision, digest, response,
                entities, relations, invalid, usage,
            )
            totals["实体"] += len(entities)
            totals["关系"] += len(relations)
            totals["无效"] += invalid
            extra = f"，无效{invalid}个" if invalid else ""
            print(
                f"[{index}/{len(files)}] {path.stem}：完成（"
                f"LLM用时{elapsed:.1f}秒｜实体{len(entities)}个，"
                f"关系{len(relations)}个{extra}）",
                flush=True,
            )
            if processed % 50 == 0 and tasks:
                print(
                    f"\n== 抽取进度：已完成{processed}/{len(tasks)}篇"
                    f"（{processed / len(tasks):.0%}，失败{totals['失败']}） ==\n",
                    flush=True,
                )
    return totals
