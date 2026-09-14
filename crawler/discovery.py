from __future__ import annotations

import json
import hashlib
import http.client
import os
import re
import sqlite3
import sys
import time
import tomllib
import urllib.error
import urllib.request
import concurrent.futures
from dataclasses import dataclass
from pathlib import Path

from crawler_engine import (
    ALLOWED_COUNTRIES, ALLOWED_GROUPS, ArticleFileError, Config, CrawlerError,
    DataError, Ledger, NetworkError, RateLimitError, Seed, atomic_replace,
    load_config, sha256_file, utc_now,
)
from wiki import WikiCollector, normalized_search_text
import scrub_text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT_CONFIG = PROJECT_ROOT / "config.toml"
PROMPTS_PATH = Path(__file__).with_name("prompts.md")
# 轮次头（`# LLM增量发现 / 第N轮`）标记LLM增量区间的开始，是remove_seed区分
# “基础区手工种子”与“轮内自动种子”的依据（A33轮次头保留 / A43只删轮内种子）。
ROUND_HEADER_PATTERN = r"^# LLM增量发现 / 第(\d+)轮(?:\s|$)"


def groups_list_text() -> str:
    return "\n".join(f"- {value}" for value in sorted(ALLOWED_GROUPS))


def load_prompt_sections() -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    parts: list[str] = []
    for raw_line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines():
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


def render_prompt(section: str, values: dict[str, str]) -> str:
    sections = load_prompt_sections()
    if section not in sections:
        raise ValueError(f"prompts.md缺少“{section}”小节")
    body = sections[section]
    for key, value in values.items():
        placeholder = f"{{{{{key}}}}}"
        if body.count(placeholder) != 1:
            raise ValueError(f"prompts.md的“{section}”小节必须且只能包含一个{placeholder}占位符")
        body = body.replace(placeholder, value)
    if "{{" in body:
        raise ValueError(f"prompts.md的“{section}”小节存在未替换的占位符")
    return body


DISCOVERY_PROMPT = render_prompt("增量发现", {"GROUPS": groups_list_text()})
SCREEN_PROMPT = render_prompt("相关性筛查", {})


class LlmError(CrawlerError):
    """permanent=True表示确定性失败（如输入内容风控拒绝），重试无用。"""

    def __init__(self, message: str, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


@dataclass(frozen=True)
class LlmSettings:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: int
    max_retries: int
    temperature: float
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class Candidate:
    keyword: str
    country: str
    group: str


def load_llm_config(path: str | Path) -> LlmSettings:
    config_path = Path(path).resolve()
    # utf-8-sig：编辑器/工具可能给TOML写入UTF-8 BOM，解析时统一剥离（D-110）。
    raw = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    llm = raw["llm"]
    # 推理等级与kg_extraction/core.py同口径（用户2026-09-14定：统一max）；
    # 环境变量MMKG_REASONING_EFFORT优先，便于临时降档省钱。
    reasoning_effort = os.environ.get("MMKG_REASONING_EFFORT") or llm.get("reasoning_effort")
    if reasoning_effort is not None and str(reasoning_effort) not in {"low", "high", "max"}:
        raise ValueError("LLM配置的reasoning_effort必须是low、high或max之一（可省略）")
    llm_settings = LlmSettings(
        base_url=str(llm["base_url"]).rstrip("/"),
        model=str(llm["model"]),
        api_key_env=str(llm["api_key_env"]),
        timeout_seconds=int(llm["timeout_seconds"]),
        max_retries=int(llm["max_retries"]),
        temperature=float(llm["temperature"]),
        reasoning_effort=str(reasoning_effort) if reasoning_effort is not None else None,
    )
    if (
        not llm_settings.base_url.startswith("https://")
        or llm_settings.timeout_seconds <= 0
        or llm_settings.max_retries <= 0
        or not 0 <= llm_settings.temperature <= 2
    ):
        raise ValueError(
            "LLM配置必须使用有效HTTPS地址、正数超时/重试、0到2的temperature"
        )
    return llm_settings


def load_api_key(variable: str, env_path: Path = PROJECT_ROOT / ".env") -> str:
    value = os.environ.get(variable, "").strip()
    if value:
        return value
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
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


def parse_json_response(text: str) -> dict:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise LlmError("LLM消息不是有效JSON") from error
    if not isinstance(result, dict):
        raise LlmError("LLM响应根节点必须是JSON对象")
    return result


def validate_candidates(payload: dict) -> tuple[list[Candidate], list[tuple[dict, str]]]:
    items = payload.get("candidates")
    if not isinstance(items, list):
        raise LlmError("LLM响应缺少candidates数组")
    candidates: list[Candidate] = []
    rejected: list[tuple[dict, str]] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            rejected.append(({}, "条目不是JSON对象"))
            continue
        keyword = " ".join(str(item.get("keyword", "")).split())
        country = str(item.get("country", "")).strip()
        group = str(item.get("group", "")).strip()
        normalized = normalized_search_text(keyword)
        if not normalized:
            reason = "keyword为空"
        elif normalized in seen:
            reason = "关键词重复"
        elif country not in ALLOWED_COUNTRIES:
            reason = f"国别{country!r}不在中国/美国/通用中"
        elif group not in ALLOWED_GROUPS:
            reason = f"分类{group!r}不在允许列表中"
        else:
            seen.add(normalized)
            candidates.append(Candidate(keyword, country, group))
            continue
        rejected.append((item, reason))
    return candidates, rejected


class DeepSeekClient:
    def __init__(self, settings: LlmSettings, api_key: str):
        self.settings = settings
        self.api_key = api_key

    def _chat_payload(self, system: str, user: str) -> dict:
        """统一的请求体（三处调用共用）：带JSON响应格式与推理等级。

        推理等级与kg_extraction同口径（用户2026-09-14定：统一max）；
        未配置时不带该字段，行为与旧版一致。
        """
        payload: dict = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
            "response_format": {"type": "json_object"},
        }
        if self.settings.reasoning_effort:
            payload["reasoning_effort"] = self.settings.reasoning_effort
        return payload

    def discover(
        self, article: dict, source_country: str, source_group: str,
        article_html: str,
    ) -> dict:
        source = article["source"]
        entity = article["entity"]
        user_prompt = f"""来源实体：{entity['name']}
来源QID：{entity['qid']}
来源语言：{source['language']}
当前种子国别：{source_country}
当前种子分类：{source_group}

正文HTML：
{article_html}"""
        response = self._post_json(self._chat_payload(DISCOVERY_PROMPT, user_prompt))
        return response

    def screen(self, article: dict, article_html: str) -> dict:
        """收尾筛查：只判断相关性（相关/无关），不生成候选关键词。"""
        source = article["source"]
        entity = article["entity"]
        user_prompt = f"""来源实体：{entity['name']}
来源QID：{entity['qid']}
来源语言：{source['language']}

正文HTML：
{article_html}"""
        response = self._post_json(self._chat_payload(SCREEN_PROMPT, user_prompt))
        return response

    def reclassify(self, rejected: list[tuple[dict, str]]) -> dict:
        lines = [
            json.dumps({**item, "拒绝原因": reason}, ensure_ascii=False)
            for item, reason in rejected
        ]
        system = render_prompt(
            "拒绝候选重新分类",
            {
                "GROUPS": groups_list_text(),
                "REJECTED": "\n".join(lines),
            },
        )
        return self._post_json(self._chat_payload(
            system, "请返回修正后的候选JSON，不要解释。"))

    def _post_json(self, payload: dict) -> dict:
        """调用_post并解析消息JSON；消息非JSON等解析失败按临时错误退避重试。"""
        last_error: CrawlerError | None = None
        for attempt in range(self.settings.max_retries):
            response = self._post(payload)
            choices = response.get("choices", [])
            content = choices[0].get("message", {}).get("content") if choices else None
            try:
                if not isinstance(content, str):
                    raise LlmError("DeepSeek响应缺少message.content")
                return parse_json_response(content)
            except LlmError as error:
                last_error = error
            if attempt + 1 < self.settings.max_retries:
                delay = 2 ** attempt
                print(
                    f"      LLM消息解析失败：{last_error}；{delay:g}秒后重试"
                    f"（{attempt + 2}/{self.settings.max_retries}）",
                    file=sys.stderr, flush=True,
                )
                time.sleep(delay)
        raise NetworkError(f"DeepSeek消息解析重试后仍失败：{last_error}")

    def _post(self, payload: dict) -> dict:
        """线程直连的LLM传输（并行安全；硬时限由socket超时保证，Wiki采集仍走子进程）。"""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = f"{self.settings.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MMKG-Incremental-Discovery/0.1",
        }
        last_error: CrawlerError | None = None
        for attempt in range(self.settings.max_retries):
            try:
                request = urllib.request.Request(
                    url, data=body, method="POST", headers=headers,
                )
                with urllib.request.urlopen(
                    request, timeout=self.settings.timeout_seconds,
                ) as response:
                    data = response.read()
                try:
                    value = json.loads(data)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise LlmError("DeepSeek接口返回的不是有效JSON") from error
                if not isinstance(value, dict):
                    raise LlmError("DeepSeek接口JSON根节点不是对象")
                return value
            except LlmError as error:
                last_error = error
            except urllib.error.HTTPError as error:
                retry_after = error.headers.get("Retry-After")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.isdigit() else None
                )
                detail = error.read(500).decode("utf-8", errors="replace")
                if error.code == 429:
                    snippet = " ".join(detail.split())[:200]
                    suffix = f"：{snippet}" if snippet else ""
                    raise RateLimitError(
                        f"HTTP 429 {error.reason}{suffix}", error.code, delay,
                    )
                last_error = NetworkError(
                    f"HTTP {error.code} {error.reason}：{detail}",
                    error.code, delay,
                )
                if error.code not in {500, 502, 503, 504}:
                    # A54：invalid_request_error（如Content Exists Risk输入内容
                    # 风控拒绝）是确定性失败，重试无用，标记permanent供上层放弃
                    permanent = '"invalid_request_error"' in detail
                    raise LlmError(
                        f"DeepSeek请求失败：{last_error}", permanent=permanent,
                    ) from last_error
            except (urllib.error.URLError, TimeoutError, OSError,
                    http.client.HTTPException) as error:
                last_error = NetworkError(str(getattr(error, "reason", error)))
            if attempt + 1 < self.settings.max_retries:
                retry_after = getattr(last_error, "retry_after", None)
                delay = retry_after if retry_after is not None else 2**attempt
                print(
                    f"      LLM请求失败：{last_error}；{delay:g}秒后重试"
                    f"（{attempt + 2}/{self.settings.max_retries}）",
                    file=sys.stderr, flush=True,
                )
                time.sleep(delay)
        raise NetworkError(f"DeepSeek请求重试后仍失败：{last_error}")

class DiscoveryStore:
    def __init__(self, ledger: Ledger):
        self.ledger = ledger
        self.connection = ledger.connection
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS discovery_articles (
                resource_key TEXT PRIMARY KEY,
                qid TEXT NOT NULL,
                revision_id INTEGER NOT NULL,
                sha256 TEXT,
                status TEXT NOT NULL,
                response_json TEXT,
                candidate_count INTEGER NOT NULL DEFAULT 0,
                invalid_count INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                processed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discovery_candidates (
                id INTEGER PRIMARY KEY,
                source_qid TEXT NOT NULL,
                source_revision_id INTEGER NOT NULL,
                keyword TEXT NOT NULL,
                normalized_keyword TEXT NOT NULL,
                seed_country TEXT NOT NULL,
                seed_group TEXT NOT NULL,
                target_qid TEXT,
               status TEXT NOT NULL,
               created_at TEXT NOT NULL,
                UNIQUE(source_qid, source_revision_id, normalized_keyword)
            );
            CREATE TABLE IF NOT EXISTS discovery_navboxes (
                navbox_sha256 TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source_qid TEXT NOT NULL,
                source_revision_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                processed_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS discovery_runtime (
                id INTEGER PRIMARY KEY CHECK(id=1),
                round_number INTEGER NOT NULL,
                phase TEXT NOT NULL,
                source_keys_json TEXT NOT NULL,
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        try:
            self.connection.execute(
                "ALTER TABLE discovery_candidates DROP COLUMN priority"
            )
        except sqlite3.OperationalError as error:
            if "no such column" not in str(error):
                raise
        try:
            self.connection.execute(
                "ALTER TABLE discovery_candidates DROP COLUMN evidence"
            )
        except sqlite3.OperationalError as error:
            if "no such column" not in str(error):
                raise
        self.connection.commit()

    def pending_articles(self, limit: int | None = None) -> list[sqlite3.Row]:
        query = """SELECT r.* FROM resources r
                   LEFT JOIN discovery_articles d ON d.resource_key=r.resource_key
                   WHERE r.resource_type='text' AND r.status='completed'
                   AND (d.status IS NULL
                         OR d.status NOT IN ('completed','aborted')
                         OR COALESCE(d.sha256,'')!=COALESCE(r.sha256,''))
                   ORDER BY r.updated_at,r.qid"""
        params: tuple[object, ...] = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)
        return list(self.connection.execute(query, params))

    def active_round(self) -> sqlite3.Row | None:
        return self.connection.execute(
            "SELECT * FROM discovery_runtime WHERE id=1"
        ).fetchone()

    def start_round(self, round_number: int, source_keys: list[str]) -> None:
        now = utc_now()
        self.connection.execute(
            """INSERT INTO discovery_runtime(id,round_number,phase,source_keys_json,
               started_at,updated_at) VALUES(1,?,?,?,?,?)""",
            (round_number, "discovering", json.dumps(source_keys), now, now),
        )
        self.connection.commit()

    def active_round_articles(self) -> list[sqlite3.Row]:
        active = self.active_round()
        if active is None:
            return []
        keys = json.loads(active["source_keys_json"])
        pending = {row["resource_key"]: row for row in self.pending_articles()}
        return [pending[key] for key in keys if key in pending]

    def set_round_phase(self, phase: str) -> None:
        self.connection.execute(
            "UPDATE discovery_runtime SET phase=?,updated_at=? WHERE id=1",
            (phase, utc_now()),
        )
        self.connection.commit()

    def finish_round(self) -> None:
        self.connection.execute("DELETE FROM discovery_runtime WHERE id=1")
        self.connection.commit()

    def pending_navboxes(self, navboxes: list[dict[str, str]]) -> list[dict[str, str]]:
        pending: list[dict[str, str]] = []
        for value in navboxes:
            cleaned_html = value["html"].strip()
            if not cleaned_html:
                continue
            digest = hashlib.sha256(cleaned_html.encode("utf-8")).hexdigest()
            completed = self.connection.execute(
                """SELECT 1 FROM discovery_navboxes WHERE navbox_sha256=?
                   AND status='completed'""",
                (digest,),
            ).fetchone()
            if not completed:
                pending.append({
                    "title": value["title"].strip(),
                    "sha256": digest,
                    "html": cleaned_html,
                })
        return pending

    def complete_navboxes(
        self, navboxes: list[dict[str, str]], source_qid: str, source_revision_id: int,
    ) -> None:
        self.connection.executemany(
            """INSERT INTO discovery_navboxes(navbox_sha256,title,source_qid,
               source_revision_id,status,processed_at) VALUES(?,?,?,?,?,?)
               ON CONFLICT(navbox_sha256) DO UPDATE SET status=excluded.status,
               processed_at=excluded.processed_at""",
            [
                (
                    value["sha256"], value["title"], source_qid, source_revision_id,
                    "completed", utc_now(),
                )
                for value in navboxes
            ],
        )
        self.connection.commit()

    def mark_article(
        self, row: sqlite3.Row, status: str, response: dict | None,
        candidate_count: int, invalid_count: int, error: str | None = None,
    ) -> None:
        self.connection.execute(
            """INSERT INTO discovery_articles(resource_key,qid,revision_id,sha256,status,
               response_json,candidate_count,invalid_count,last_error,processed_at)
               VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(resource_key) DO UPDATE SET
               sha256=excluded.sha256,status=excluded.status,response_json=excluded.response_json,
               candidate_count=excluded.candidate_count,invalid_count=excluded.invalid_count,
               last_error=excluded.last_error,
               processed_at=excluded.processed_at""",
            (
                row["resource_key"], row["qid"], int(row["revision_id"]), row["sha256"], status,
                json.dumps(response, ensure_ascii=False) if response is not None else None,
                candidate_count, invalid_count, error[:2000] if error else None,
                utc_now(),
            ),
        )
        self.connection.commit()

    def record_candidate(
        self, source_qid: str, source_revision_id: int, candidate: Candidate,
        target_qid: str | None, status: str,
    ) -> None:
        self.connection.execute(
            """INSERT INTO discovery_candidates(source_qid,source_revision_id,keyword,
               normalized_keyword,seed_country,seed_group,target_qid,
               status,created_at) VALUES(?,?,?,?,?,?,?,?,?)
               ON CONFLICT(source_qid,source_revision_id,normalized_keyword) DO UPDATE SET
               keyword=excluded.keyword,seed_country=excluded.seed_country,
               seed_group=excluded.seed_group,
               target_qid=excluded.target_qid,status=excluded.status,
               created_at=excluded.created_at""",
            (
                source_qid, source_revision_id, candidate.keyword,
                normalized_search_text(candidate.keyword), candidate.country, candidate.group,
                target_qid, status,
                utc_now(),
            ),
        )

def append_seeds(config_path: Path, seeds: list[Seed], round_number: int) -> None:
    if not seeds:
        return
    original = config_path.read_text(encoding="utf-8").rstrip()
    header = f"# LLM增量发现 / 第{round_number}轮"
    blocks = [original]
    if header not in original.splitlines():
        blocks.extend(["", header])
    for seed in seeds:
        blocks.extend([
            "", "[[seeds]]",
            f"keyword = {json.dumps(seed.keyword, ensure_ascii=False)}",
            f"country = {json.dumps(seed.country, ensure_ascii=False)}",
            f"group = {json.dumps(seed.group, ensure_ascii=False)}",
        ])
        if seed.target:
            blocks.extend([
                f"target = {json.dumps(seed.target, ensure_ascii=False)}",
                f"target_language = {json.dumps(seed.target_language, ensure_ascii=False)}",
            ])
    atomic_replace(config_path, ("\n".join(blocks) + "\n").encode("utf-8"))


def next_growth_round(config_path: Path) -> int:
    text = config_path.read_text(encoding="utf-8")
    rounds = [int(value) for value in re.findall(r"^# LLM增量发现 / 第(\d+)轮(?:\s|$)", text, re.MULTILINE)]
    return max(rounds, default=0) + 1


def seeds_for_round(config_path: Path, round_number: int) -> list[Seed]:
    text = config_path.read_text(encoding="utf-8")
    header = re.search(
        rf"^# LLM增量发现 / 第{round_number}轮\s*$", text, re.MULTILINE
    )
    if header is None:
        return []
    next_header = re.search(
        r"^# LLM增量发现 / 第\d+轮\s*$", text[header.end():], re.MULTILINE
    )
    end = header.end() + next_header.start() if next_header else len(text)
    raw = tomllib.loads(text[header.end():end])
    return [
        Seed(
            str(item["keyword"]), str(item["country"]), str(item["group"]),
            str(item["target"]) if item.get("target") else None,
            str(item["target_language"]) if item.get("target_language") else None,
        )
        for item in raw.get("seeds", [])
    ]


def remove_seed(config_path: Path, keyword: str, only_rounds: bool = False) -> bool:
    """Atomically remove every [[seeds]] block whose keyword matches (normalized).

    only_rounds=True时只删除轮次头之后的块（自动清理口径）：基础区是用户手工维护的
    种子，自动清理（A33无关词条删除/A43无法解析删除）不得越界删除；显式调用
    （only_rounds=False）保持原来的全文件匹配语义。

    块收集必须在遇到轮次头时先落盘，否则轮次头会被吞进上一个种子的块里——删掉
    某轮最后一个种子时会连轮次头一起删掉（A33要求轮次头保留，否则轮号回退）。
    """
    target = normalized_search_text(keyword)
    lines = config_path.read_text(encoding="utf-8").splitlines()
    kept: list[str] = []
    block: list[str] | None = None
    block_keyword: str | None = None
    block_removable = True
    removed = False
    # 第一个轮次头之前是基础区（手工种子区）：only_rounds=True时基础区块不可删。
    round_removable = not only_rounds

    def flush() -> None:
        nonlocal block, block_keyword, block_removable, removed
        if block is not None:
            if (
                block_removable
                and block_keyword is not None
                and normalized_search_text(block_keyword) == target
            ):
                removed = True
            else:
                kept.extend(block)
            block = None
            block_keyword = None
            block_removable = True

    for line in lines:
        header = re.match(ROUND_HEADER_PATTERN, line)
        if header is not None:
            # 轮次头本身永远保留：先把上一个种子块落盘，再把头写回，
            # 绝不并入种子块（否则删掉该轮最后一个种子时会连头一起删）。
            flush()
            kept.append(line)
            round_removable = True
        elif line.strip().startswith("[[seeds]]"):
            flush()
            block = [line]
            block_removable = round_removable
        elif block is not None:
            block.append(line)
            match = re.match(r"^keyword\s*=\s*(.+?)\s*$", line)
            if match:
                try:
                    value = tomllib.loads(f"keyword = {match.group(1)}")["keyword"]
                except (tomllib.TOMLDecodeError, KeyError):
                    value = None
                if value:
                    block_keyword = str(value)
        else:
            kept.append(line)
    flush()
    if not removed:
        return False
    atomic_replace(config_path, ("\n".join(kept) + "\n").encode("utf-8"))
    return True


def display_text(value: str, limit: int = 120) -> str:
    compact = " ".join(value.split())
    return compact if len(compact) <= limit else compact[:limit - 1] + "…"


class GrowthRunner:
    def __init__(
        self, wiki_config_path: Path, project_config: Config, ledger: Ledger,
        llm: DeepSeekClient,
    ):
        self.wiki_config_path = wiki_config_path.resolve()
        self.config = project_config
        self.ledger = ledger
        self.llm = llm
        self.store = DiscoveryStore(ledger)
        self.verbose = False

    def run(
        self, max_rounds: int, limit_articles: int | None = None,
        verbose: bool = False,
    ) -> dict[str, int]:
        self.verbose = verbose
        totals = {
            "轮次": 0, "分析正文": 0, "发现失败": 0, "永久放弃": 0,
            "候选无效": 0, "候选重复": 0, "新增关键词": 0, "无关词条删除": 0,
            "爬取失败": 0, "无法解析删除": 0, "筛查通过": 0,
        }
        totals["爬取失败"] += self._collect_pending_seeds()
        self._scrub_texts()
        while True:
            active = self.store.active_round()
            if active is None:
                round_number = next_growth_round(self.wiki_config_path)
                if round_number > max_rounds:
                    print(f"\n== 已达到最大轮次{max_rounds}，停止 ==", flush=True)
                    totals = self._screen_pending(totals)
                    break
                pending = self.store.pending_articles(limit_articles)
                if not pending:
                    print(f"\n== 第{round_number}轮：没有尚未分析的正文，停止 ==", flush=True)
                    break
                self.store.start_round(
                    round_number, [row["resource_key"] for row in pending]
                )
                phase = "discovering"
                print(
                    f"\n== 第{round_number}轮：分析{len(pending)}篇 ==",
                    flush=True,
                )
            else:
                round_number = int(active["round_number"])
                if round_number > max_rounds:
                    print(
                        f"\n== 当前断点位于第{round_number}轮，超过最大轮次"
                        f"{max_rounds}，停止 ==",
                        flush=True,
                    )
                    totals = self._screen_pending(totals)
                    break
                phase = active["phase"]
                if phase == "discovering":
                    remaining = len(self.store.active_round_articles())
                    print(
                        f"\n== 继续第{round_number}轮：待分析{remaining}篇 ==",
                        flush=True,
                    )
                else:
                    print(
                        f"\n== 继续第{round_number}轮：统一采集阶段（断点续爬） ==",
                        flush=True,
                    )

            stats = {
                "分析正文": 0, "发现失败": 0, "永久放弃": 0, "候选无效": 0,
                "候选重复": 0, "新增关键词": 0, "无关词条删除": 0,
            }
            if phase == "discovering":
                stats = self._discover_round(
                    round_number, self.store.active_round_articles()
                )
                for key in (
                    "分析正文", "发现失败", "永久放弃", "候选无效", "候选重复",
                    "新增关键词", "无关词条删除",
                ):
                    totals[key] += stats[key]
                if stats["发现失败"]:
                    print(
                        f"\n== 第{round_number}轮尚未完成：仍有失败正文，"
                        "下次grow继续本轮，不提前采集新词条 ==",
                        flush=True,
                    )
                    break
                self.store.set_round_phase("collecting")

            round_seeds = seeds_for_round(self.wiki_config_path, round_number)
            print(
                f"\n== 第{round_number}轮关键词发现完成："
                f"共保存{len(round_seeds)}个新关键词，开始统一采集 ==",
                flush=True,
            )
            crawl_failures = 0
            unresolvable: list[str] = []
            if round_seeds:
                self.config = load_config(self.wiki_config_path)
                crawl_result = WikiCollector(self.config, self.ledger).crawl_seeds(
                    round_seeds, unresolvable,
                )
                crawl_failures = crawl_result["失败"]
                totals["爬取失败"] += crawl_failures
                print(
                    f"\n== 第{round_number}轮采集完成：正文新增{crawl_result['新增正文']}、"
                    f"图片新增{crawl_result['新增图片']}、失败{crawl_failures} ==",
                    flush=True,
                )
            if unresolvable:
                # Wiki确定无此词条的种子（LLM产生的幽灵关键词）自动删除，
                # 与A33的无关词条删除对称；只删轮次区间内的LLM种子，
                # 基础区/已结束轮次里的手工种子（A43明确不删）不受影响。
                removed = [
                    keyword for keyword in unresolvable
                    if remove_seed(self.wiki_config_path, keyword, only_rounds=True)
                ]
                totals["无法解析删除"] += len(removed)
                print(
                    f"\n== 删除{len(removed)}个无法解析词条"
                    f"（{display_text('、'.join(removed), 200)}） ==",
                    flush=True,
                )
                self.config = load_config(self.wiki_config_path)
            if crawl_failures:
                print(
                    f"\n== 第{round_number}轮采集尚未完成：下次grow从本轮采集阶段续跑 ==",
                    flush=True,
                )
                break

            self.store.finish_round()
            self._scrub_texts()
            totals["轮次"] += 1
            print(
                f"\n== 第{round_number}轮完成：本次分析{stats['分析正文']}篇，"
                f"本轮关键词{len(round_seeds)}，关键词重复{stats['候选重复']}，"
                f"无效{stats['候选无效']}，"
                f"发现失败{stats['发现失败']}，永久放弃{stats['永久放弃']} ==",
                flush=True,
            )
            if not round_seeds:
                break
        return totals

    def _collect_pending_seeds(self) -> int:
        """Collect not-yet-complete seeds outside the active round's section.

        覆盖基础区和任意已结束轮次区间中的手工补充种子（断点续爬口径：缓存解析、
        QID去重、已完成实体跳过）。活跃轮次区间内的种子仍由该轮统一采集阶段处理，
        不在这里提前采集。
        """
        excluded: set[str] = set()
        active = self.store.active_round()
        if active is not None:
            excluded = {
                normalized_search_text(seed.keyword)
                for seed in seeds_for_round(
                    self.wiki_config_path, int(active["round_number"]),
                )
            }
        self.config = load_config(self.wiki_config_path)
        needed = []
        for seed in self.config.seeds:
            if normalized_search_text(seed.keyword) in excluded:
                continue
            try:
                cached = self.ledger.cached_resolution(seed.keyword)
                if (
                    cached and cached["qid"]
                    and self.ledger.entity(cached["qid"])
                    and self.ledger.entity_is_complete(cached["qid"])
                ):
                    continue
            except (CrawlerError, OSError):
                pass
            needed.append(seed)
        if not needed:
            return 0
        print(f"\n== 补采尚未完成的种子：{len(needed)}个 ==", flush=True)
        result = WikiCollector(self.config, self.ledger).crawl_seeds(needed)
        print(
            f"== 补采完成：正文新增{result['新增正文']}、"
            f"图片新增{result['新增图片']}、失败{result['失败']} ==",
            flush=True,
        )
        return int(result["失败"])

    def _scrub_texts(self) -> None:
        """采集完成后自动执行正文清洗（scrub_text.REPLACEMENTS词表，幂等）。"""
        try:
            pairs = scrub_text.word_pairs()
        except ValueError as error:
            print(f"  跳过自动清洗：{error}", file=sys.stderr, flush=True)
            return
        target = self.config.data_root / "text"
        if not target.exists():
            return
        files = sorted(target.glob("*.json"))
        print("\n== 自动清洗正文（scrub_text.py） ==", flush=True)
        hit_files = 0
        total_hits = 0
        failed = 0
        for path in files:
            word_count, navbox_count, ok = scrub_text.process_file(
                path, pairs, dry_run=False,
            )
            if not ok:
                failed += 1
            elif word_count or navbox_count:
                hit_files += 1
                total_hits += word_count + navbox_count
                self._sync_text_hash(path)
        print(
            f"\n== 清洗完成：处理{len(files)}篇，命中{hit_files}篇，"
            f"替换{total_hits}处，失败{failed}篇 ==",
            flush=True,
        )

    def _sync_text_hash(self, path: Path) -> None:
        """清洗改写正文后同步resources.sha256：否则下次grow的补采会把哈希重新
        登记成清洗后值，与discovery_articles记录的清洗前哈希错位，导致已分析
        文章整批重分析/重筛查（重复烧LLM费用）。"""
        digest = sha256_file(path)
        row = self.ledger.connection.execute(
            "SELECT * FROM resources WHERE resource_type='text' AND local_path=?",
            (str(path),),
        ).fetchone()
        if row is not None and row["sha256"] != digest:
            self.ledger.resync_text_artifact(row, digest)

    def _quarantine_article_file(self, row: sqlite3.Row, error: Exception) -> None:
        """正文JSON损坏时的恢复动作（A29口径，重采优先于隔离）。

        删除读不出结构的正文文件并把该行resources置回pending：下次crawl的
        `is_complete`会因文件不存在而重下，重下成功后revision/sha256变化，
        pending_articles自然重新纳入这篇；本轮则记为失败跳过，轮次不再卡死。
        """
        self.store.mark_article(row, "failed", None, 0, 0, str(error))
        path = Path(row["local_path"]) if row["local_path"] else None
        if path is not None and path.exists():
            try:
                path.unlink()
            except OSError as unlink_error:
                print(
                    f"  删除损坏正文失败（忽略）：{path.name}：{unlink_error}",
                    file=sys.stderr, flush=True,
                )
        self.ledger.connection.execute(
            """UPDATE resources SET status='pending',
               last_error='正文文件无法解析，等待重新采集', updated_at=?
               WHERE resource_key=?""",
            (utc_now(), row["resource_key"]),
        )
        self.ledger.connection.commit()

    def _discard_irrelevant(self, row: sqlite3.Row, keyword: str, qid: str) -> None:
        """删除LLM判定无关的词条：种子块、本地正文/图片文件与SQLite采集记录。"""
        paths = []
        text = self.ledger.latest_text(qid)
        if text and text["local_path"]:
            paths.append(Path(text["local_path"]))
        paths.extend(
            Path(media["local_path"])
            for media in self.ledger.connection.execute(
                """SELECT r.local_path FROM entity_media em JOIN resources r
                   ON r.resource_key = em.media_resource_key
                   WHERE em.qid=? AND r.local_path IS NOT NULL""",
                (qid,),
            )
        )
        for path in paths:
            try:
                if path.exists():
                    path.unlink()
            except OSError as error:
                print(
                    f"  删除文件失败（忽略）：{path.name}：{error}",
                    file=sys.stderr, flush=True,
                )
        affected = {keyword, *self.ledger.remove_entity_data(qid)}
        for item in sorted(affected):
            # A43：自动清理只动轮次区间里的LLM种子。affected里除本篇文章关键词外还有
            # 该QID的全部解析别名，整表匹配会误删基础区的手工种子。
            remove_seed(self.wiki_config_path, item, only_rounds=True)
        self.config = load_config(self.wiki_config_path)
        WikiCollector(self.config, self.ledger)._refresh_image_source_csv()
        print(f"  已删除关键词：{'、'.join(sorted(affected))}", flush=True)

    def _report_phase_progress(
        self, label: str, processed: int, total: int, failed: int,
    ) -> None:
        """每50篇输出一行聚合进度，让长批次的整体完成度可见。"""
        if processed % 50 == 0:
            print(
                f"\n== {label}进度：已完成{processed}/{total}篇"
                f"（{processed / total:.0%}，失败{failed}） ==",
                flush=True,
            )

    def _discover_round(
        self, round_number: int, pending: list[sqlite3.Row],
    ) -> dict[str, int]:
        stats = {
            "分析正文": 0, "发现失败": 0, "永久放弃": 0, "候选无效": 0,
            "候选重复": 0, "新增关键词": 0, "无关词条删除": 0,
        }
        existing_keywords = {normalized_search_text(seed.keyword) for seed in self.config.seeds}
        total = len(pending)
        concurrency = max(
            1, int(getattr(self.config, "llm_concurrency", 500) or 500)
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures: dict = {}
            processed = 0
            for article_index, row in enumerate(pending, 1):
                try:
                    inputs = self._load_discovery_input(row)
                except ArticleFileError as error:
                    # A29：正文文件损坏不能当成本批次的致命错误——否则
                    # pending_articles每轮都包含它，grow零进展且只靠人工删文件才能恢复。
                    # 这里把它计为本次失败/跳过（轮次稍后停在断点），同时删掉坏文件并把
                    # 正文资源置回pending，让下次crawl重采一遍（重采优先于隔离）。
                    stats["发现失败"] += 1
                    processed += 1
                    self._quarantine_article_file(row, error)
                    print(
                        f"[{article_index}/{total}] {row['title']}：正文文件不可用"
                        f"（{display_text(str(error), 120)}），已标记重新采集",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "分析", processed, total, stats["发现失败"],
                    )
                    continue
                except (CrawlerError, OSError) as error:
                    stats["发现失败"] += 1
                    processed += 1
                    self.store.mark_article(row, "failed", None, 0, 0, str(error))
                    print(
                        f"[{article_index}/{total}] {row['title']}：失败（"
                        f"{display_text(str(error), 160)}，下次grow自动重试）",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "分析", processed, total, stats["发现失败"],
                    )
                    continue
                futures[pool.submit(self._analyze_article, inputs)] = (article_index, row)
            for future in concurrent.futures.as_completed(futures):
                index, row = futures[future]
                processed += 1
                try:
                    (
                        article, source_country, source_group, navboxes,
                        discovery_html, link_map, response, reclassify_response,
                        candidates, rejected, still_rejected, dropped_names,
                        final_invalid, elapsed,
                    ) = future.result()
                except (CrawlerError, OSError) as error:
                    if isinstance(error, LlmError) and error.permanent:
                        # A54：输入内容风控拒绝等确定性失败——永久放弃该篇，
                        # 不阻塞轮次，下次grow不再重试
                        stats["永久放弃"] += 1
                        self.store.mark_article(row, "aborted", None, 0, 0, str(error))
                        print(
                            f"[{index}/{total}] {row['title']}：内容风控拒绝，"
                            "永久放弃该篇（不再重试）",
                            flush=True,
                        )
                        self._report_phase_progress(
                            "分析", processed, total, stats["发现失败"],
                        )
                        continue
                    stats["发现失败"] += 1
                    self.store.mark_article(row, "failed", None, 0, 0, str(error))
                    print(
                        f"[{index}/{total}] {row['title']}：失败（"
                        f"{display_text(str(error), 160)}，下次grow自动重试）",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "分析", processed, total, stats["发现失败"],
                    )
                    continue
                # 以下全部在主线程串行执行：去重、落库、写配置、统计与输出
                if response.get("relevant") is False:
                    stats["分析正文"] += 1
                    stats["无关词条删除"] += 1
                    print(
                        f"[{index}/{total}] {row['title']}：LLM判定无关，"
                        "已删除该词条及采集数据",
                        flush=True,
                    )
                    self._save_discovery_result(
                        round_number, row, response, None, [], 0, navboxes, [],
                    )
                    self._discard_irrelevant(
                        row, str(article["entity"]["keyword"]), str(row["qid"]),
                    )
                    self._report_phase_progress(
                        "分析", processed, total, stats["发现失败"],
                    )
                    continue
                if rejected:
                    stats["候选无效"] += final_invalid
                    names = "、".join(
                        " ".join(str(item.get("keyword", "")).split()) or "（空）"
                        for item, _reason in rejected
                    )
                    print(
                        f"[{index}/{total}] {row['title']}：本地校验拒绝"
                        f"{len(rejected)}个候选，重新分类后仍拒绝"
                        f"{len(still_rejected)}个、自动删除{len(dropped_names)}个",
                        flush=True,
                    )
                    if self.verbose:
                        print(
                            f"    拒绝明细：{display_text(names, 300)}",
                            flush=True,
                        )
                seeds = self._evaluate_candidates(
                    row, candidates, existing_keywords, stats, link_map,
                )
                self._save_discovery_result(
                    round_number, row, response, reclassify_response,
                    candidates, final_invalid, navboxes, seeds,
                )
                existing_keywords.update(
                    normalized_search_text(seed.keyword) for seed in seeds
                )
                stats["新增关键词"] += len(seeds)
                stats["分析正文"] += 1
                extra = f"，无效{final_invalid}个" if final_invalid else ""
                print(
                    f"[{index}/{total}] {row['title']}：完成（"
                    f"LLM用时{elapsed:.1f}秒｜提取关键词{len(candidates)}个，"
                    f"写入{len(seeds)}个{extra}）",
                    flush=True,
                )
                self._report_phase_progress(
                    "分析", processed, total, stats["发现失败"],
                )
        return stats

    def _analyze_article(
        self, inputs,
    ) -> tuple:
        """仅做LLM分析与校验（并行安全，不触碰SQLite/wiki.toml）。"""
        (
            article, source_country, source_group, navboxes,
            discovery_html, link_map,
        ) = inputs
        started = time.monotonic()
        response = self.llm.discover(
            article, source_country, source_group, discovery_html,
        )
        if response.get("relevant") is False:
            return (
                article, source_country, source_group, navboxes,
                discovery_html, link_map, response, None, [], [], [], [], 0,
                time.monotonic() - started,
            )
        candidates, rejected = validate_candidates(response)
        reclassify_response: dict | None = None
        final_invalid = 0
        still_rejected: list[tuple[dict, str]] = []
        dropped_names: list[str] = []
        if rejected:
            try:
                reclassify_response, final_invalid, still_rejected, dropped_names = (
                    self._recover_rejected(candidates, rejected)
                )
            except (CrawlerError, OSError) as error:
                final_invalid = len(rejected)
                reclassify_response = None
                print(
                    f"  重新分类请求失败，按拒绝处理：{display_text(str(error), 120)}",
                    file=sys.stderr, flush=True,
                )
        return (
            article, source_country, source_group, navboxes,
            discovery_html, link_map, response, reclassify_response,
            candidates, rejected, still_rejected, dropped_names, final_invalid,
            time.monotonic() - started,
        )

    def _screen_article(self, inputs) -> tuple:
        """仅做相关性判断（并行安全，不触碰SQLite/wiki.toml）。"""
        article, _source_country, _source_group, navboxes, discovery_html, _link_map = inputs
        response = self.llm.screen(article, discovery_html)
        return article, navboxes, response

    def _screen_pending(self, totals: dict[str, int]) -> dict[str, int]:
        """达到最大轮次后的收尾：只筛查相关性（无关→删除，相关→标记完成），
        不挖掘新关键词、不写wiki.toml轮次头。每篇筛完立即标记，中断重跑自动续筛。"""
        pending = self.store.pending_articles()
        if not pending:
            print("\n== 筛查：没有尚未筛查的正文 ==", flush=True)
            return totals
        total = len(pending)
        print(
            f"\n== 达到最大轮次，收尾筛查{total}篇"
            "（只判断相关性，不再挖掘新关键词） ==",
            flush=True,
        )
        concurrency = max(
            1, int(getattr(self.config, "llm_concurrency", 500) or 500)
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures: dict = {}
            processed = 0
            for article_index, row in enumerate(pending, 1):
                try:
                    inputs = self._load_discovery_input(row)
                except ArticleFileError as error:
                    # 与发现阶段同口径：正文文件损坏跳过本篇并标记重新采集，
                    # 收尾筛查的其他篇继续筛完。
                    totals["发现失败"] += 1
                    processed += 1
                    self._quarantine_article_file(row, error)
                    print(
                        f"[{article_index}/{total}] {row['title']}：正文文件不可用"
                        f"（{display_text(str(error), 120)}），已标记重新采集",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "筛查", processed, total, totals["发现失败"],
                    )
                    continue
                except (CrawlerError, OSError) as error:
                    totals["发现失败"] += 1
                    processed += 1
                    self.store.mark_article(row, "failed", None, 0, 0, str(error))
                    print(
                        f"[{article_index}/{total}] {row['title']}：失败（"
                        f"{display_text(str(error), 160)}，下次grow自动重试）",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "筛查", processed, total, totals["发现失败"],
                    )
                    continue
                futures[pool.submit(self._screen_article, inputs)] = (article_index, row)
            for future in concurrent.futures.as_completed(futures):
                index, row = futures[future]
                processed += 1
                try:
                    article, navboxes, response = future.result()
                except (CrawlerError, OSError) as error:
                    if isinstance(error, LlmError) and error.permanent:
                        totals["永久放弃"] += 1
                        self.store.mark_article(row, "aborted", None, 0, 0, str(error))
                        print(
                            f"[{index}/{total}] {row['title']}：内容风控拒绝，"
                            "永久放弃该篇（不再重试）",
                            flush=True,
                        )
                        self._report_phase_progress(
                            "筛查", processed, total, totals["发现失败"],
                        )
                        continue
                    totals["发现失败"] += 1
                    self.store.mark_article(row, "failed", None, 0, 0, str(error))
                    print(
                        f"[{index}/{total}] {row['title']}：失败（"
                        f"{display_text(str(error), 160)}，下次grow自动重试）",
                        flush=True,
                    )
                    self._report_phase_progress(
                        "筛查", processed, total, totals["发现失败"],
                    )
                    continue
                # 以下全部在主线程串行执行：落库、删除与统计
                if response.get("relevant") is False:
                    totals["无关词条删除"] += 1
                    print(
                        f"[{index}/{total}] {row['title']}：筛查无关，"
                        "已删除该词条及采集数据",
                        flush=True,
                    )
                    self._save_discovery_result(
                        0, row, response, None, [], 0, navboxes, [],
                    )
                    self._discard_irrelevant(
                        row, str(article["entity"]["keyword"]), str(row["qid"]),
                    )
                else:
                    totals["筛查通过"] += 1
                    print(
                        f"[{index}/{total}] {row['title']}：筛查通过，已标记完成",
                        flush=True,
                    )
                    self._save_discovery_result(
                        0, row, response, None, [], 0, navboxes, [],
                    )
                self._report_phase_progress(
                    "筛查", processed, total, totals["发现失败"],
                )
        print(
            f"\n== 筛查完成：通过{totals['筛查通过']}篇，删除无关"
            f"{totals['无关词条删除']}篇，失败{totals['发现失败']}篇，"
            f"永久放弃{totals['永久放弃']}篇 ==",
            flush=True,
        )
        return totals

    def _load_discovery_input(
        self, row: sqlite3.Row,
    ) -> tuple[dict, str, str, list[dict[str, str]], str, dict[str, tuple[str, str]]]:
        local_path = Path(row["local_path"])
        if not local_path.exists():
            raise ArticleFileError("正文文件缺失")
        try:
            article = json.loads(local_path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ArticleFileError("正文文件不是有效JSON，需重新采集") from error
        if not isinstance(article, dict):
            raise ArticleFileError("正文JSON根节点不是对象，需重新采集")
        if article.get("schema_version") not in (None, 3):
            raise ArticleFileError(
                "正文格式版本不受支持，需按README约定重新采集该正文"
            )

        entity_row = self.ledger.entity(row["qid"])
        if entity_row is None:
            raise DataError(f"正文缺少实体记录：{row['qid']}")
        try:
            metadata = json.loads(entity_row["metadata_json"])
        except json.JSONDecodeError as error:
            raise DataError(f"实体元数据损坏：{row['qid']}") from error
        content = article.get("content")
        if not isinstance(content, dict):
            raise ArticleFileError("正文文件缺少content对象，需重新采集")
        if not isinstance(content.get("html"), str):
            raise ArticleFileError("正文文件缺少content.html，需重新采集")
        navboxes = content.get("navboxes")
        if not isinstance(navboxes, list):
            raise ArticleFileError("正文文件缺少content.navboxes列表，需重新采集")
        navboxes = self.store.pending_navboxes(navboxes)
        discovery_html = content["html"]
        for navbox in navboxes:
            title = navbox["title"] or "未命名导航框"
            discovery_html += f"<h2>导航框候选：{title}</h2>{navbox['html']}"
        # 链接地图：链接文字 → (目标词条标题, 语言)；跨语言链接（绿链）优先。
        link_map: dict[str, tuple[str, str]] = {}
        for match in re.finditer(r'<a(?: title="([^"]*)")?>([^<]*)</a>', discovery_html):
            target = (match.group(1) or "").strip()
            text = " ".join(match.group(2).split())
            key = normalized_search_text(text)
            if key and text and key not in link_map:
                link_map[key] = (target or text, "zh-cn")
        try:
            row_metadata = json.loads(row["metadata_json"] or "{}")
        except json.JSONDecodeError:
            row_metadata = {}
        for text, info in row_metadata.get("跨语言链接", {}).items():
            if isinstance(info, dict) and info.get("title"):
                key = normalized_search_text(str(text))
                if key:
                    link_map[key] = (str(info["title"]), str(info.get("lang") or "en"))
        return (
            article, metadata["国别"], metadata["所属范围"],
            navboxes, discovery_html, link_map,
        )

    def _evaluate_candidates(
        self, row: sqlite3.Row, candidates: list[Candidate],
        existing_keywords: set[str], stats: dict[str, int],
        link_map: dict[str, tuple[str, str]],
    ) -> list[Seed]:
        seeds: list[Seed] = []
        article_keywords: set[str] = set()
        source_qid = row["qid"]
        revision_id = int(row["revision_id"])
        for index, candidate in enumerate(candidates, 1):
            if self.verbose:
                print(
                    f"  {index}. {candidate.keyword} | {candidate.country} | {candidate.group}",
                    flush=True,
                )
            normalized = normalized_search_text(candidate.keyword)
            if normalized in existing_keywords or normalized in article_keywords:
                stats["候选重复"] += 1
                self.store.record_candidate(
                    source_qid, revision_id, candidate, None, "duplicate_keyword",
                )
                continue
            target = link_map.get(normalized)
            if target and target[1] in ("zh-cn", "en"):
                seeds.append(Seed(
                    candidate.keyword, candidate.country, candidate.group,
                    target[0], target[1],
                ))
            else:
                seeds.append(Seed(candidate.keyword, candidate.country, candidate.group))
            article_keywords.add(normalized)
            self.store.record_candidate(
                source_qid, revision_id, candidate, None, "queued",
            )
        return seeds

    def _recover_rejected(
        self, candidates: list[Candidate], rejected: list[tuple[dict, str]],
    ) -> tuple[dict, int, list[tuple[dict, str]], list[str]]:
        response = self.llm.reclassify(rejected)
        corrected, still_rejected = validate_candidates(response)
        seen = {normalized_search_text(item.keyword) for item in candidates}
        corrected_keys = {normalized_search_text(item.keyword) for item in corrected}
        recovered = 0
        for candidate in corrected:
            normalized = normalized_search_text(candidate.keyword)
            if normalized not in seen:
                candidates.append(candidate)
                seen.add(normalized)
                recovered += 1
        invalid = len(rejected) - recovered
        dropped_names = [
            " ".join(str(item.get("keyword", "")).split()) or "（空）"
            for item, _reason in rejected
            if normalized_search_text(" ".join(str(item.get("keyword", "")).split()))
            not in corrected_keys
        ]
        return response, invalid, still_rejected, dropped_names

    def _save_discovery_result(
        self, round_number: int, row: sqlite3.Row, response: dict,
        reclassify_response: dict | None, candidates: list[Candidate], invalid: int,
        navboxes: list[dict[str, str]], seeds: list[Seed],
    ) -> None:
        if seeds:
            append_seeds(self.wiki_config_path, seeds, round_number)
        self.store.complete_navboxes(navboxes, row["qid"], int(row["revision_id"]))
        stored = response
        if reclassify_response is not None:
            stored = {"发现响应": response, "重新分类响应": reclassify_response}
        self.store.mark_article(row, "completed", stored, len(candidates), invalid)
        # 写入数量已并入结果行（“写入N个”），此处不再单独打印
