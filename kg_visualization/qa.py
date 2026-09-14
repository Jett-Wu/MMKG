from __future__ import annotations

"""kg_visualization/qa.py — 基于LLM的图谱问答（KG-RAG，两段式+SSE流式）。

链路：①LLM实体识别（非流式小请求）→ ②程序检索装配（KgReader，确定性，
不依赖LLM）→ ③LLM流式回答（逐块转发）。
口径：仅依据图谱、不足明说、不编造；提示词带A39合规句。零第三方依赖；
与kg_extraction零耦合（按D-055惯例复制最小LLM客户端，对照kg_extraction/core.py）。
"""

import http.client
import json
import os
import re
import sys
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from data_access import KgReader, normalize_name

# 自包含交付（D-145）：config.toml/.env 都读包内（kg_visualization/），
# 拷走即用；密钥仍只从环境变量或 .env 读取，不写进 config.toml。
ROOT = Path(__file__).resolve().parent
PROMPTS_PATH = Path(__file__).with_name("prompts.md")
DEFAULT_PROJECT_CONFIG = ROOT / "config.toml"

MAX_QUESTION_CHARS = 500
MAX_MENTIONS = 20
MAX_MATCHED_ENTITIES = 5      # 核心实体块数量
MAX_NEIGHBOR_ENTITIES = 3     # 展开一跳邻居的实体数量
MAX_NEIGHBORS_PER_ENTITY = 40
MAX_ATTRIBUTES_PER_ENTITY = 15
MAX_ATTRIBUTE_VALUE_CHARS = 120
MAX_DESCRIPTION_CHARS = 300
MAX_SOURCES = 8
MAX_CONTEXT_CHARS = 16000     # 总上下文预算（中文约合8-12K token）
# T-096 检索增强：类名录（"有哪些型号/哪些单位"）与关系聚合
MAX_CLASS_KEYWORDS = 4        # 每问最多处理几个"类别"关键词
MAX_CLASS_MEMBERS = 14        # 每类名录最多列出多少候选
MAX_CLASS_PARENTS = 4         # "下辖"聚合时最多取几个名录成员当父级
MAX_CHILD_PARENTS = 6         # 关系聚合最多处理几个父级实体
MAX_CHILDREN_PER_PARENT = 12  # 每个父级最多列几个下级
RELATION_SHOW_NAMES = 8       # 关系分组里每类最多列几个代表实体

_MARKER_ENTITY = re.compile(r"【([^】]{1,60})】")
_MARKER_SOURCE = re.compile(r"\[(\d{1,2})\]")


class QaError(RuntimeError):
    """预期的问答失败（LLM/网络/配置），转为SSE error事件。"""


@dataclass(frozen=True)
class QaLlmSettings:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: int
    max_retries: int
    temperature: float
    reasoning_effort: str | None = None


def load_qa_settings(path: str | Path = DEFAULT_PROJECT_CONFIG) -> QaLlmSettings:
    """读取config.toml [llm]（与kg_extraction/core.py口径一致，utf-8-sig兼容）。"""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8-sig"))
    llm = raw["llm"]
    # 推理等级与kg_extraction同口径（用户2026-09-14定：统一max）；
    # 环境变量MMKG_REASONING_EFFORT优先，便于临时降档省钱。
    reasoning_effort = os.environ.get("MMKG_REASONING_EFFORT") or llm.get("reasoning_effort")
    if reasoning_effort is not None and str(reasoning_effort) not in {"low", "high", "max"}:
        raise ValueError("LLM配置的reasoning_effort必须是low、high或max之一（可省略）")
    settings = QaLlmSettings(
        base_url=str(llm["base_url"]).rstrip("/"),
        model=str(llm["model"]),
        api_key_env=str(llm["api_key_env"]),
        timeout_seconds=int(llm["timeout_seconds"]),
        max_retries=int(llm["max_retries"]),
        temperature=float(llm["temperature"]),
        reasoning_effort=str(reasoning_effort) if reasoning_effort is not None else None,
    )
    if (
        not settings.base_url.startswith("https://")
        or settings.timeout_seconds <= 0
        or settings.max_retries <= 0
        or not 0 <= settings.temperature <= 2
    ):
        raise ValueError("LLM配置必须使用有效HTTPS地址、正数超时/重试和0到2的temperature")
    return settings


def load_api_key(variable: str, env_path: str | Path | None = None) -> str:
    """读取LLM密钥：环境变量优先，其次.env文件。

    env_path未显式给定时按回退链查找（D-157）：包内 kg_visualization/.env
    （自包含交付，拷走即用）→ 上级目录 .env（仓库根，开发习惯）。
    """
    value = os.environ.get(variable, "").strip()
    if value:
        return value
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path))
    else:
        package_env = ROOT / ".env"
        root_env = ROOT.parent / ".env"
        candidates.append(package_env)
        if root_env != package_env:
            candidates.append(root_env)
    for path in candidates:
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            name, separator, raw_value = line.partition("=")
            if separator and name.strip() == variable:
                value = raw_value.strip().strip("'\"")
                if value:
                    return value
    raise ValueError(
        f"缺少{variable}。请先轮换已暴露的密钥，再通过环境变量或根目录.env配置新密钥"
    )


def load_prompt_sections(path: Path = PROMPTS_PATH) -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    parts: list[str] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if raw_line.startswith("## "):
            if current is not None:
                sections[current] = "\n".join(parts).strip()
            current = raw_line[3:].strip()
            parts = []
        elif current is not None:
            parts.append(raw_line)
    if current is not None:
        sections[current] = "\n".join(parts).strip()
    return sections


def build_client(
    config_path: str | Path = DEFAULT_PROJECT_CONFIG,
    env_path: str | Path | None = None,
) -> tuple["DeepSeekQaClient", None] | tuple[None, str]:
    """构造问答客户端；失败返回(None, 错误信息)。"""
    try:
        settings = load_qa_settings(config_path)
        api_key = load_api_key(settings.api_key_env, env_path)
    except (FileNotFoundError, KeyError, ValueError) as error:
        return None, f"配置错误：{error}"
    return DeepSeekQaClient(settings, api_key), None


class DeepSeekQaClient:
    def __init__(self, settings: QaLlmSettings, api_key: str):
        self.settings = settings
        self.api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MMKG-KgVisualization/0.1",
        }

    def build_body(self, system: str, user: str, *, stream: bool) -> dict:
        """构造请求体（两处调用共用，便于单测核对推理等级确实随请求发出）。"""
        body: dict = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
        }
        if stream:
            body["stream"] = True
        else:
            body["response_format"] = {"type": "json_object"}
        if self.settings.reasoning_effort:
            body["reasoning_effort"] = self.settings.reasoning_effort
        return body

    def chat_json(self, system: str, user: str) -> dict:
        """非流式JSON调用（实体识别用），失败重试同kg口径。"""
        body = json.dumps(
            self.build_body(system, user, stream=False), ensure_ascii=False,
        ).encode("utf-8")
        url = f"{self.settings.base_url}/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries):
            try:
                request = urllib.request.Request(url, data=body, method="POST",
                                                 headers=self._headers())
                with urllib.request.urlopen(
                    request, timeout=self.settings.timeout_seconds,
                ) as response:
                    value = json.loads(response.read())
                content = value["choices"][0]["message"]["content"]
                result = json.loads(content)
                if not isinstance(result, dict):
                    raise QaError("LLM响应根节点必须是JSON对象")
                return result
            except QaError:
                raise
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                    OSError, http.client.HTTPException, json.JSONDecodeError,
                    KeyError, IndexError, TypeError) as error:
                last_error = error
                if attempt + 1 < self.settings.max_retries:
                    continue
        raise QaError(f"LLM请求失败：{last_error}")

    def stream_chat(self, system: str, user: str) -> Iterator[tuple[str, str | dict]]:
        """流式调用：逐块yield ("content"|"reasoning", 文本)，最后yield ("usage", dict)。

        只在首个内容块之前允许重试；已开始输出后失败立即停止并抛QaError（不回退重试）。
        """
        body_dict: dict = self.build_body(system, user, stream=True)
        body = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
        url = f"{self.settings.base_url}/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.settings.max_retries):
            started = False
            try:
                request = urllib.request.Request(url, data=body, method="POST",
                                                 headers=self._headers())
                with urllib.request.urlopen(
                    request, timeout=self.settings.timeout_seconds,
                ) as response:
                    usage: dict | None = None
                    for raw_line in response:
                        line = raw_line.decode("utf-8", "replace").strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                        except json.JSONDecodeError:
                            continue
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        choices = chunk.get("choices") or []
                        delta = (choices[0].get("delta") or {}) if choices else {}
                        piece = delta.get("content")
                        if piece:
                            started = True
                            yield ("content", piece)
                        reasoning = delta.get("reasoning_content")
                        if reasoning:
                            yield ("reasoning", reasoning)
                    if usage is not None:
                        yield ("usage", usage)
                    return
            except QaError:
                raise
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError,
                    OSError, http.client.HTTPException) as error:
                last_error = error
                if started or attempt + 1 >= self.settings.max_retries:
                    raise QaError(f"回答中断：{error}")
        raise QaError(f"LLM请求失败：{last_error}")


# ---------- 检索装配（确定性，不依赖LLM） ----------

# 关系方向词典（T-096）：图谱里 `头 -关系→ 尾` 的语义方向，实测确定——
#   合成营 -隶属→ 合成旅（下级→上级）；美国陆军 -装备→ M1（装备方→装备）；
#   通用动力陆地系统 -研制→ M1（研制方→型号）；M1A1 -衍生→ M1（后续型号→前型）。
# 装配上下文时把方向翻成中文说明，模型就不必猜"这条边到底谁属于谁"。
RELATION_DIRECTIONS: dict[str, tuple[str, str]] = {
    "隶属": ("上级单位", "下辖/下级单位"),
    "装备": ("本实体装备的装备/器材", "装备本实体的单位"),
    "运用": ("本实体运用的对象", "运用本实体的对象"),
    "对抗": ("本实体对抗的对象", "对抗本实体的对象"),
    "衍生": ("本实体衍生自的前型", "衍生自本实体的后续型号"),
    "承担": ("本实体承担的任务/角色", "承担本实体的对象"),
    "研制": ("本实体研制的型号", "研制本实体的单位"),
    "搭载": ("本实体搭载的部件/系统", "搭载本实体的平台"),
    "部署": ("本实体部署的地点/战区", "部署本实体的单位"),
    "支援": ("本实体支援的对象", "支援本实体的对象"),
    "改编": ("本实体改编成的单位", "改编为本实体的来源"),
    "指挥": ("本实体指挥的对象", "指挥本实体的上级"),
    "协同": ("与本实体协同的对象", "与本实体协同的对象"),
    "具备": ("本实体具备的能力", "具备本实体的对象"),
}

# 相关度排序：问题问到"下辖/成员"时优先这些关系
CHILD_RELATIONS = ("隶属", "改编", "指挥")

# 按 ask 决定"聚合关系"的方向（T-098）：
#   下辖/成员/编制 → 隶属的**入边**（子单位 -隶属→ 本实体）
#   上级           → 隶属的**出边**（本实体 -隶属→ 上级）——实测踩过：只做入边时
#                    "合成旅隶属于哪个单位"答不出，而类实体本身带有到集团军/陆军的出边
#   装备/研制/衍生 → 对应的入边（谁装备它/谁研制它/谁衍生自它）
ASK_RELATION_DIRECTION: dict[str, tuple[str, str]] = {
    "下辖": ("隶属", "in"),
    "成员": ("隶属", "in"),
    "编制": ("隶属", "in"),
    "上级": ("隶属", "out"),
    "装备": ("装备", "in"),
    "研制": ("研制", "in"),
    "衍生": ("衍生", "in"),
}

# 计数类问题：需要在名录块里给出真实总数（名录是截断的）
COUNT_HINTS = ("多少", "几个", "几种", "几款", "数量", "总数", "共有")


def _entity_block(detail: dict) -> str:
    lines = [f"【实体】{detail['name']}（类型：{detail['type']}"]
    extras = []
    if detail.get("country"):
        extras.append(f"国别：{detail['country']}")
    if detail.get("status"):
        extras.append(f"状态：{detail['status']}")
    if detail.get("qid"):
        extras.append(f"QID：{detail['qid']}")
    if extras:
        lines[0] += "；" + "；".join(extras)
    lines[0] += "）"
    description = (detail.get("description") or "").strip()
    if description:
        lines.append(f"简介：{description[:MAX_DESCRIPTION_CHARS]}")
    attributes = detail.get("attributes") or {}
    if attributes:
        shown = list(attributes.items())[:MAX_ATTRIBUTES_PER_ENTITY]
        lines.append("属性：" + "；".join(
            f"{key}：{str(value)[:MAX_ATTRIBUTE_VALUE_CHARS]}"
            for key, value in shown
        ))
    return "\n".join(lines)


def _relation_group_block(reader: KgReader, entity: dict) -> str:
    """把实体的关系**按类型与方向分组**（T-096）。

    旧实现平铺最多40条 `A -隶属→ B（类型；来源计数）`，模型看到的是一堆边，
    既占篇幅又难判断方向（"谁属于谁""谁装备谁"）。分组后每行给出中文方向说明
    与代表实体，信息密度高得多，也直接回答了"它搭载什么/谁装备它"。
    """
    detail = reader.entity_detail(entity["id"])
    if detail is None:
        return ""
    groups: dict[tuple[str, str], list[dict]] = {}
    for neighbor in detail["neighbors"]:
        key = (neighbor["relation"], neighbor["direction"])
        groups.setdefault(key, []).append(neighbor)
    if not groups:
        return ""
    lines = [f"【关系·{entity['name']}】"]
    # 先"入边"（谁指向它）再"出边"：问"谁装备/谁研制/有哪些衍生型号"时更常用
    ordered = sorted(groups.items(), key=lambda item: (item[0][1] != "in", item[0][0]))
    for (relation, direction), items in ordered:
        out_label, in_label = RELATION_DIRECTIONS.get(
            relation, (f"{relation}（指向）", f"{relation}（来源）"))
        label = in_label if direction == "in" else out_label
        names = [item["name"] for item in items[:RELATION_SHOW_NAMES]]
        more = f"等{len(items)}个" if len(items) > len(names) else ""
        lines.append(f"  {relation}（{label}）：{'、'.join(names)}{more}")
    return "\n".join(lines)


def _class_block(reader: KgReader, keyword: str, country: str | None,
                 counting: bool = False) -> tuple[str, list[dict]]:
    """同类名录块（T-096/T-098）：把"某类装备/部队有哪些"直接变成可用的清单。

    T-098：块头给出**真实匹配总数**（名录本身被 limit 截断）。此前块头写的是
    列出的条数，模型拿它当总数，问"一共有多少个合成旅"会答成"14个"（实为154个）。
    """
    total = reader.class_size(keyword, country=country or None)
    if not total:
        return "", []
    named = reader.class_size(keyword, country=country or None, min_score=80)
    members = reader.class_members(keyword, country=country or None,
                                   limit=MAX_CLASS_MEMBERS)
    scope = f"（{country}）" if country and country not in ("不限", "全部") else ""
    shown = len(members)
    head = (f"【同类名录·{keyword}{scope}】图谱中以该词命名的实体 {named} 个"
            f"（含简介/属性提及的候选共 {total} 个）"
            + (f"，按相关度列出前 {shown} 个：" if total > shown else "，全部列出："))
    lines = [head]
    for member in members:
        bits = [member["type"] or "", f"度{member['degree']}"]
        if member["country"]:
            bits.insert(0, member["country"])
        snippet = member["snippet"]
        lines.append(
            f"  - {member['name']}（{'，'.join(bits)}）"
            + (f"：{snippet}" if snippet else "")
        )
    lines.append("  说明：以上为按名称/属性/简介匹配到的候选，其中可能有仅提及该词"
                 "但并非同类的条目，请按机型常识筛选后再作答。")
    if counting or total > shown:
        lines.append(f"  计数口径：问『共有多少』时以名称命中的 {named} 个为准"
                     f"（若含简介/属性提及则为 {total} 个候选），"
                     f"不是这里列出的 {shown} 个。")
    return "\n".join(lines), members


def _aggregate_block(reader: KgReader, targets: list[dict],
                     ask: str | None) -> str:
    """按 ask 决定方向的关系聚合块（T-098）。

    下辖/成员 → 入边（子单位）；上级 → 出边（父单位）；装备/研制/衍生 → 入边。
    对所有匹配到的实体与名录前几名都做一次，覆盖"某类部队下辖谁/隶属谁"的问法。
    """
    mapping = ASK_RELATION_DIRECTION.get(ask or "")
    if not mapping or not targets:
        return ""
    relation, direction = mapping
    lines = []
    for target in targets[:MAX_CHILD_PARENTS]:
        related = reader.relation_targets(
            target["id"], relation, direction, limit=MAX_CHILDREN_PER_PARENT)
        if not related:
            continue
        names = "、".join(item["name"] for item in related)
        lines.append(f"  {target['name']}：{names}")
    if not lines:
        return ""
    if relation == "隶属":
        title = "下辖/成员" if direction == "in" else "上级单位"
    else:
        title = f"关系聚合（{relation}）"
    note = ("\n  说明：图谱中这些关系来自抽取结果，覆盖不完整；"
            "回答『一般下辖/隶属』时可据此概括，并说明样本量。")
    return f"【{title}·{relation}】\n" + "\n".join(lines) + note


def _expand_class_scopes(classes: list[dict], question: str | None) -> list[dict]:
    """把"没限定国别但问题里问了中国和美国"的类别拆成按国别的多份（T-096）。

    实测两个必须兜住的模型行为：①问"中国和美国的步兵战车"时，识别器有时只给
    {"keyword":"步兵战车","country":"不限"}——混排名录会被中国型号（101个）淹没；
    ②更常见的是只给了一个国别（如只给"中国"），另一国名录根本没装配进去，
    模型于是断言"美国未收录"，与图谱实情（美国46个候选）相反。
    所以这里做**确定性补齐**：问题里明确出现多个国别时，为每个类别补齐缺失国别。
    """
    asked = [country for country in ("中国", "美国")
             if question and country in question]
    expanded: list[dict] = []
    seen: set[tuple[str, str]] = set()
    keywords: list[str] = []

    def add(keyword: str, scope: str) -> None:
        key = (keyword, scope)
        if keyword and key not in seen:
            seen.add(key)
            expanded.append({"keyword": keyword, "country": scope})

    for item in classes:
        keyword = str(item.get("keyword") or "").strip()
        country = str(item.get("country") or "").strip()
        if country in ("不限", "全部", "无", "null", "None"):
            country = ""
        if keyword and keyword not in keywords:
            keywords.append(keyword)
        if not keyword:
            continue
        if country:
            add(keyword, country)
        elif len(asked) >= 2:
            for scope in asked:
                add(keyword, scope)
        else:
            add(keyword, "")
    if len(asked) >= 2:
        for keyword in keywords:
            for country in asked:
                add(keyword, country)
    return expanded


def retrieve_context(reader: KgReader, mentions: list[str],
                     classes: list[dict] | None = None,
                     ask: str | None = None,
                     question: str | None = None) -> dict:
    """把LLM识别的实体提及/类别程序化匹配为canonical实体并装配上下文。

    T-096 增强：除"具体实体名"匹配外，支持**类名录**（有哪些型号/哪些单位）与
    **关系聚合**（下辖哪些单位/谁装备谁）——这两类问题原来完全答不了，因为
    大模型不可能预先报出图谱里的具体实体名。
    """
    matched: dict[int, dict] = {}
    unmatched: list[str] = []
    for mention in mentions[:MAX_MENTIONS]:
        results = reader.search(mention, limit=1)
        if results:
            matched.setdefault(results[0]["id"], {
                "entity": results[0], "detail": reader.entity_detail(results[0]["id"]),
            })
        else:
            unmatched.append(mention)
    entities = list(matched.values())[:MAX_MATCHED_ENTITIES]
    counting = bool(ask == "统计" or any(hint in (question or "") for hint in COUNT_HINTS))

    # 名录类问题把名录放在最前（相关性最高的块先给模型，T-098）；
    # 实体类问题仍以实体块开头。
    entity_parts: list[str] = []
    for item in entities:
        if item["detail"]:
            entity_parts.append(_entity_block(item["detail"]))
    relation_parts: list[str] = []
    for item in entities[:MAX_NEIGHBOR_ENTITIES]:
        block = _relation_group_block(reader, item["entity"])
        if block:
            relation_parts.append(block)

    # 类名录（"有哪些"类问题）
    class_members: list[dict] = []
    class_parts: list[str] = []
    for item in _expand_class_scopes(classes or [], question)[:MAX_CLASS_KEYWORDS * 2]:
        keyword = str(item.get("keyword") or "").strip()
        country = str(item.get("country") or "").strip()
        if not keyword:
            continue
        block, members = _class_block(reader, keyword, country or None,
                                      counting=counting)
        if block:
            class_parts.append(block)
            class_members.extend(members)

    # "下辖/成员/上级/装备/研制/衍生"类问题：对匹配实体与名录前几名做方向聚合
    aggregate_targets = [item["entity"] for item in entities] + class_members[:MAX_CLASS_PARENTS]
    aggregate = _aggregate_block(reader, aggregate_targets, ask)

    if ask in ("名录", "统计") and class_parts:
        parts: list[str] = list(class_parts)
        parts.extend(entity_parts)
    else:
        parts = list(entity_parts)
        parts.extend(class_parts)
    parts.extend(relation_parts)
    if aggregate:
        parts.append(aggregate)

    sources: list[dict] = []
    for item in entities:
        if not item["detail"]:
            continue
        for source in item["detail"]["sources"]:
            if source not in sources:
                sources.append(source)
    # 名录候选也带来源（模型引用[1]时能落到具体文章）
    for member in class_members[:MAX_CLASS_MEMBERS]:
        detail = reader.entity_detail(member["id"])
        if not detail:
            continue
        for source in detail["sources"]:
            if source not in sources:
                sources.append(source)
        if len(sources) >= MAX_SOURCES:
            break
    sources = sources[:MAX_SOURCES]
    source_lines = [
        f"[{index}] {source['title']}"
        + (f"（revision {source['revision']}）" if source["revision"] else "")
        + (f" {source['url']}" if source["url"] else "")
        for index, source in enumerate(sources, start=1)
    ]

    if source_lines:
        parts.append("【来源列表】\n" + "\n".join(source_lines))
    # 背景统计只在"统计类问题"或什么都没匹配到时给——否则模型容易拿统计数字凑答案
    if ask == "统计" or (not entities and not class_members):
        stats = reader.stats()
        families = "，".join(
            f"{family}{count}" for family, count in stats["by_family"].items() if count)
        top_relations = "，".join(
            f"{relation}{count}"
            for relation, count in sorted(
                stats["by_relation"].items(), key=lambda item: -item[1])[:8]
        )
        parts.append(f"【背景统计】图谱唯一实体{stats['merged_entities']}、唯一关系"
                     f"{stats['merged_relations']}；按领域：{families or '无'}；"
                     f"主要关系：{top_relations or '无'}")
    if unmatched:
        parts.append(f"【未匹配提及】{'、'.join(unmatched)}"
                     "（以上提及在图谱实体名/别名中没有对应项；若问题问的是某一类"
                     "而非具体个体，请依据【同类名录】回答）")

    context = "\n\n".join(parts)
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "…（资料已截断）"
    return {
        "context": context,
        "matched": {item["entity"]["id"]: item["entity"] for item in entities},
        "sources": sources,
        "unmatched": unmatched,
        "class_members": class_members,
    }


def build_answer_prompt(question: str, context: str,
                        ask: str | None = None,
                        classes: list[dict] | None = None) -> str:
    """组装回答用 user 消息：把问题类型也告诉模型，便于按类型组织答案。"""
    head = f"用户问题：{question}"
    hints = []
    if ask:
        hints.append(f"问题类型：{ask}")
    keywords = [str(item.get("keyword") or "") for item in (classes or [])]
    keywords = [keyword for keyword in keywords if keyword]
    if keywords:
        hints.append("涉及类别：" + "、".join(keywords))
    if hints:
        head += "（" + "；".join(hints) + "）"
    return f"{head}\n\n图谱资料：\n{context}"


# ---------- 标记解析（【实体】→id、[n]→来源） ----------

def resolve_markers(
    text: str, reader: KgReader, matched: dict[int, dict], sources: list[dict],
) -> tuple[dict[str, int], dict[int, dict]]:
    """解析回答文本中的标记。返回(entity名→canonical id, 来源编号→来源信息)。"""
    matched_keys: dict[str, int] = {
        normalize_name(entity["name"]): entity_id
        for entity_id, entity in matched.items()
    }
    entities: dict[str, int] = {}
    for name in _MARKER_ENTITY.findall(text):
        if name in entities:
            continue
        key = normalize_name(name)
        if key in matched_keys:
            entities[name] = matched_keys[key]
            continue
        # 标记可能是别名：按名称/别名搜索取首个结果（search已按精确/前缀/别名排序）
        results = reader.search(name, limit=1)
        if results:
            entities[name] = results[0]["id"]
    source_map: dict[int, dict] = {}
    for index_text in _MARKER_SOURCE.findall(text):
        index = int(index_text)
        if 1 <= index <= len(sources):
            source_map[index] = sources[index - 1]
    return entities, source_map


def sse_frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def handle_qa(
    reader: KgReader, client: DeepSeekQaClient, question: str,
) -> Iterator[str]:
    """完整问答流程的SSE帧生成器（无套接字依赖，便于测试）。

    事件：status{stage:recognizing|retrieving|answering} / reasoning / token /
    meta{entities,sources} / done{usage} / error{message}
    """
    question = (question or "").strip()
    if not question:
        yield sse_frame("error", {"message": "问题不能为空"})
        return
    if len(question) > MAX_QUESTION_CHARS:
        yield sse_frame("error", {"message": f"问题过长（最多{MAX_QUESTION_CHARS}字）"})
        return
    sections = load_prompt_sections()
    try:
        yield sse_frame("status", {
            "stage": "recognizing",
            # 界面顶部要显示"用的哪个模型、什么推理档"（T-082）
            "model": client.settings.model,
            "reasoning_effort": client.settings.reasoning_effort,
        })
        recognized = client.chat_json(sections["问答实体识别"], f"问题：{question}")
        mentions = [
            str(value).strip() for value in (recognized.get("mentions") or [])
            if isinstance(value, str) and value.strip()
        ][:MAX_MENTIONS]
        # T-096：类别关键词（"步兵战车有哪些型号""合成旅下辖什么"这类问题，
        # 大模型报不出具体实体名，只能给类别，由检索按类别列名录）
        classes: list[dict] = []
        for item in (recognized.get("classes") or [])[:MAX_CLASS_KEYWORDS]:
            if isinstance(item, dict):
                keyword = str(item.get("keyword") or "").strip()
                country = str(item.get("country") or "").strip()
            else:
                keyword, country = str(item or "").strip(), ""
            if keyword and keyword not in {entry["keyword"] for entry in classes}:
                classes.append({"keyword": keyword, "country": country})
        ask = str(recognized.get("ask") or "").strip()
    except (QaError, KeyError) as error:
        yield sse_frame("error", {"message": f"实体识别失败：{error}"})
        return

    yield sse_frame("status", {"stage": "retrieving"})
    retrieved = retrieve_context(reader, mentions, classes=classes, ask=ask,
                                 question=question)

    yield sse_frame("status", {"stage": "answering"})
    answer_parts: list[str] = []
    usage: dict | None = None
    try:
        for kind, value in client.stream_chat(
            sections["图谱问答"],
            build_answer_prompt(question, retrieved["context"], ask=ask, classes=classes),
        ):
            if kind == "content":
                answer_parts.append(value)
                yield sse_frame("token", {"text": value})
            elif kind == "reasoning":
                yield sse_frame("reasoning", {"text": value})
            elif kind == "usage":
                usage = value
    except QaError as error:
        yield sse_frame("error", {"message": str(error)})
        return
    except (KeyError, urllib.error.URLError, TimeoutError, OSError,
            http.client.HTTPException) as error:
        yield sse_frame("error", {"message": f"回答失败：{error}"})
        return

    text = "".join(answer_parts)
    entities, source_map = resolve_markers(
        text, reader, retrieved["matched"], retrieved["sources"],
    )
    yield sse_frame("meta", {"entities": entities, "sources": source_map})
    yield sse_frame("done", {"usage": usage})
