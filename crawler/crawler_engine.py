from __future__ import annotations

import atexit
import hashlib
import http.client
import json
import multiprocessing
import os
import sqlite3
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_CONFIG_PATH = PROJECT_ROOT / "config.toml"
# DeepSeek官方并发上限，仅作防呆；日常调整并发只改根目录config.toml的[llm]concurrency。
MAX_LLM_CONCURRENCY = 2500
# A5“同一QID优先简体中文”的正文排序表达式：正文资源键为`text:<语言代码>:<QID>:<版本号>`，
# 中文（zh-cn）排在其他语言之前，同语言内仍取revision_id最大者。
TEXT_LANGUAGE_ORDER = (
    "CASE WHEN resource_key LIKE 'text:zh-cn:%' THEN 0 ELSE 1 END, revision_id DESC"
)


def _retry_after_seconds(value: str | None) -> float | None:
    """把Retry-After解析为本地等待秒数；秒数或HTTP日期均可，无法解析返回None。

    A25：服务器给的时间必须尽量用上，只有真的解析不出等待时长才按“未提供”处理
    （调用方`HttpClient._pause_for_rate_limit`会因此结束批次）。所以先按数字解析
    （容忍首尾空白、小数`120.0`和带正号`+120`——isdigit会把它们误判为不可解析），
    再按HTTP日期解析。
    """
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    now = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        now = now.replace(tzinfo=None)
    return max(0.0, (parsed - now).total_seconds())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_replace(path: Path, data: bytes) -> str:
    """Write through a temporary file so interrupted writes never look complete.

    Windows上杀毒实时扫描/网盘同步/编辑器可能瞬时占用目标文件或刚写完的
    临时文件，写盘或rename撞PermissionError时按0.5秒间隔重试（共3次），
    扛过瞬时锁（A53）。重试耗尽仍失败则原样抛出。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    last_error: PermissionError | None = None
    for _attempt in range(3):
        try:
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(path)
            return hashlib.sha256(data).hexdigest()
        except PermissionError as error:
            last_error = error
            time.sleep(0.5)
    raise last_error


@dataclass(frozen=True)
class Seed:
    keyword: str
    country: str
    group: str
    target: str | None = None
    target_language: str | None = None


ALLOWED_COUNTRIES = frozenset({"中国", "美国", "通用"})
ALLOWED_GROUPS = (
    "兵力与军事组织/军队、军种与兵种",
    "兵力与军事组织/部队与作战单位",
    "兵力与军事组织/兵力编制与部署",
    "兵力与军事组织/指挥机构",
    "兵力与军事组织/院校与科研机构",
    "兵力与军事组织/军工企业",
    "武器装备/地面装备",
    "武器装备/航空装备",
    "武器装备/海上装备",
    "武器装备/导弹与防空装备",
    "武器装备/信息与电子装备",
    "武器装备/单兵武器",
    "武器装备/保障装备",
    "武器装备/无人作战系统",
    "战略、条令与战术/军事战略",
    "战略、条令与战术/作战理论与条令",
    "战略、条令与战术/战术与作战方法",
    "战略、条令与战术/演习与训练",
    "军事任务与能力/作战任务",
    "军事任务与能力/支援保障任务",
    "军事任务与能力/作战与保障能力",
    "战场环境/陆地战场环境",
    "战场环境/海洋战场环境",
    "战场环境/空中与空间环境",
    "战场环境/电磁与网络环境",
)


class CrawlerError(RuntimeError):
    """Expected network, source-data, or crawler-state failure."""


class DataError(CrawlerError):
    pass


class ArticleFileError(DataError):
    """本地正文文件本身不可用（缺失/损坏/结构不符），重采即可恢复。

    与普通DataError区分开：调用方可以据此把正文资源置回pending、删掉坏文件，
    让下次crawl重新下载，而不是把整批轮次卡死在同一篇上。
    """


class NetworkError(CrawlerError):
    def __init__(
        self, message: str, code: int | None = None, retry_after: float | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class RateLimitError(NetworkError):
    pass


def _request_worker(
    url: str, data: bytes | None, method: str, headers: dict[str, str], timeout: int,
) -> tuple:
    request = urllib.request.Request(
        url, data=data, method=method, headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return "ok", int(response.status), response.read()
    except urllib.error.HTTPError as error:
        retry_after = error.headers.get("Retry-After")
        detail = error.read(500).decode("utf-8", errors="replace")
        return "http", error.code, str(error.reason), retry_after, detail
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
        return "network", str(getattr(error, "reason", error))


def _download_worker(
    url: str, part_path: str, headers: dict[str, str], timeout: int,
    max_media_bytes: int,
) -> tuple:
    path = Path(part_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.stat().st_size if path.exists() else 0
    request_headers = dict(headers)
    if existing:
        request_headers["Range"] = f"bytes={existing}-"
    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = int(response.status)
            append = bool(existing and status == 206)
            if not append:
                existing = 0
            declared = int(response.headers.get("Content-Length", "0") or 0)
            if existing + declared > max_media_bytes:
                return "too_large",
            total = existing
            with path.open("ab" if append else "wb") as handle:
                while chunk := response.read(1024 * 1024):
                    total += len(chunk)
                    if total > max_media_bytes:
                        return "too_large",
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            return "ok", status, total
    except urllib.error.HTTPError as error:
        retry_after = error.headers.get("Retry-After")
        return "http", error.code, str(error.reason), retry_after, ""
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as error:
        return "network", str(getattr(error, "reason", error))


class _NetworkWorker:
    def __init__(self) -> None:
        self.context = multiprocessing.get_context("spawn")
        self.pool = None

    def _get_pool(self):
        if self.pool is None:
            self.pool = self.context.Pool(processes=1)
        return self.pool

    def run(
        self, function: Callable, arguments: tuple, timeout: int,
    ) -> tuple:
        result = self._get_pool().apply_async(function, arguments)
        try:
            return result.get(timeout=timeout)
        except multiprocessing.TimeoutError:
            self._terminate()
            raise NetworkError(f"请求超过硬时限{timeout}秒")

    def _terminate(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def close(self) -> None:
        self._terminate()


_NETWORK_WORKER = _NetworkWorker()
atexit.register(_NETWORK_WORKER.close)


def _network_result(result: tuple) -> tuple[int, object]:
    kind = result[0]
    if kind == "ok":
        return int(result[1]), result[2]
    if kind == "too_large":
        raise DataError("图片超过配置的大小限制")
    if kind == "http":
        _, code, reason, retry_after, detail = result
        delay = _retry_after_seconds(retry_after)
        if int(code) == 429:
            snippet = " ".join(detail.split())[:200] if detail else ""
            suffix = f"：{snippet}" if snippet else ""
            raise RateLimitError(f"HTTP 429 {reason}{suffix}", int(code), delay)
        suffix = f"：{detail}" if detail else ""
        raise NetworkError(f"HTTP {code} {reason}{suffix}", int(code), delay)
    raise NetworkError(str(result[1]))


def request_bytes(
    url: str, *, data: bytes | None = None, method: str = "GET",
    headers: dict[str, str] | None = None, timeout: int,
) -> tuple[bytes, int]:
    result = _NETWORK_WORKER.run(
        _request_worker, (url, data, method, headers or {}, timeout), timeout,
    )
    status, payload = _network_result(result)
    return payload, status


def download_file(
    url: str, part_path: Path, headers: dict[str, str], timeout: int,
    max_media_bytes: int,
) -> tuple[int, int]:
    result = _NETWORK_WORKER.run(
        _download_worker,
        (url, str(part_path), headers, timeout, max_media_bytes),
        timeout,
    )
    status, total = _network_result(result)
    return status, int(total)


@dataclass(frozen=True)
class Config:
    data_root: Path
    db_path: Path
    user_agent: str
    timeout_seconds: int
    delay_seconds: float
    max_retries: int
    max_media_bytes: int
    thumbnail_width: int
    seeds: tuple[Seed, ...]
    llm_concurrency: int = 100


def load_config(path: str | Path) -> Config:
    config_path = Path(path).resolve()
    # utf-8-sig：编辑器/工具可能给TOML写入UTF-8 BOM，解析时统一剥离（D-110）。
    raw = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    project_concurrency = tomllib.loads(
        PROJECT_CONFIG_PATH.read_text(encoding="utf-8-sig")
    )["llm"].get("concurrency", 100)
    llm_concurrency = int(
        os.environ.get("MMKG_LLM_CONCURRENCY") or project_concurrency
    )
    settings = raw["settings"]
    data_root = (config_path.parent / settings["data_root"]).resolve()
    state_root = (config_path.parent / settings["state_root"]).resolve()
    seeds = tuple(Seed(**item) for item in raw["seeds"])
    if not seeds or any(not seed.keyword.strip() for seed in seeds):
        raise ValueError("配置中的检索关键词不能为空")
    if any(seed.country not in ALLOWED_COUNTRIES for seed in seeds):
        raise ValueError("配置中的国别只能是中国、美国或通用")
    if any(seed.group not in ALLOWED_GROUPS for seed in seeds):
        raise ValueError("配置中存在未定义的种子分类")
    seeds = tuple(
        Seed(seed.keyword, seed.country, seed.group, seed.target,
             seed.target_language or ("zh-cn" if seed.target else None))
        for seed in seeds
    )
    if any(
        seed.target_language not in {"zh-cn", "en"}
        for seed in seeds if seed.target_language
    ):
        raise ValueError("种子的target_language只能是zh-cn或en")
    config = Config(
        data_root=data_root,
        db_path=state_root / "wiki_acquisition.sqlite3",
        user_agent=settings["user_agent"],
        timeout_seconds=int(settings["timeout_seconds"]),
        delay_seconds=float(settings["delay_seconds"]),
        max_retries=int(settings["max_retries"]),
        max_media_bytes=int(settings["max_media_mb"]) * 1024 * 1024,
        thumbnail_width=int(settings["thumbnail_width"]),
        seeds=seeds,
        llm_concurrency=llm_concurrency,
    )
    if (
        not config.user_agent.strip() or config.timeout_seconds <= 0
        or config.delay_seconds < 0 or config.max_retries <= 0
        or config.max_media_bytes <= 0 or config.thumbnail_width <= 0
        or not 1 <= config.llm_concurrency <= MAX_LLM_CONCURRENCY
    ):
        raise ValueError(
            "采集配置中的名称、超时、间隔、重试、媒体大小、图片宽度和llm_concurrency必须有效"
        )
    return config


class HttpClient:
    def __init__(self, config: Config):
        self.config = config
        self.last_request = 0.0

    def _wait(self) -> None:
        remaining = self.config.delay_seconds - (time.monotonic() - self.last_request)
        if remaining > 0:
            time.sleep(remaining)
        self.last_request = time.monotonic()

    def _retry(self, url: str, error: Exception, attempt: int, delay: float) -> None:
        host = urllib.parse.urlsplit(url).netloc or url
        print(
            f"  网络请求失败（{host}）：{error}；"
            f"{delay:g}秒后重试（{attempt + 2}/{self.config.max_retries}）",
            file=sys.stderr,
            flush=True,
        )

    @staticmethod
    def _retry_delay(error: NetworkError, attempt: int) -> float:
        if error.code is not None and error.code not in {500, 502, 503, 504}:
            raise error
        if error.retry_after is not None:
            return error.retry_after
        return float(2**attempt)

    @staticmethod
    def _pause_for_rate_limit(error: RateLimitError, url: str) -> None:
        if error.retry_after is None:
            raise error
        host = urllib.parse.urlsplit(url).netloc or url
        retry_at = datetime.now().astimezone() + timedelta(seconds=error.retry_after)
        print(
            f"  Wikimedia限流（{host}，{error}，Retry-After={error.retry_after:g}秒），"
            f"暂停采集（预计继续：{retry_at:%Y-%m-%d %H:%M:%S}）",
            file=sys.stderr, flush=True,
        )
        time.sleep(error.retry_after)
        print("  限流等待结束，继续采集", file=sys.stderr, flush=True)

    def get(self, url: str, params: dict[str, object] | None = None) -> tuple[bytes, int]:
        if params:
            query = urllib.parse.urlencode(params)
            url = f"{url}{'&' if '?' in url else '?'}{query}"
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            while True:
                self._wait()
                try:
                    return request_bytes(
                        url,
                        headers={
                            "User-Agent": self.config.user_agent,
                            "Accept-Encoding": "identity",
                        },
                        timeout=self.config.timeout_seconds,
                    )
                except RateLimitError as error:
                    self._pause_for_rate_limit(error, url)
                except NetworkError as error:
                    last_error = error
                    delay = self._retry_delay(error, attempt)
                    break
            if attempt + 1 < self.config.max_retries:
                self._retry(url, last_error, attempt, delay)
                time.sleep(delay)
        raise NetworkError(f"请求重试后仍失败：{url}：{last_error}")

    def get_json(self, url: str, params: dict[str, object] | None = None) -> tuple[dict, int]:
        last_error: str | None = None
        for attempt in range(self.config.max_retries):
            data, status = self.get(url, params)
            try:
                value = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise DataError(f"接口返回的不是有效JSON：{url}") from error
            if not isinstance(value, dict):
                raise DataError(f"接口JSON根节点不是对象：{url}")
            api_error = value.get("error")
            if not api_error:
                return value, status
            last_error = f"{api_error.get('code')}: {api_error.get('info')}"
            if api_error.get("code") != "maxlag":
                raise DataError(f"MediaWiki接口错误：{last_error}")
            delay = float(api_error.get("lag") or 2**attempt)
            delay = min(max(delay, 1.0), 30.0)
            if attempt + 1 < self.config.max_retries:
                self._retry(url, DataError(f"MediaWiki {last_error}"), attempt, delay)
                time.sleep(delay)
        raise NetworkError(f"MediaWiki接口持续繁忙：{last_error}")

    def download(self, url: str, part_path: Path) -> tuple[int, int]:
        """Download an image and resume an existing .part file when supported."""
        part_path.parent.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries):
            while True:
                headers = {
                    "User-Agent": self.config.user_agent,
                    "Accept-Encoding": "identity",
                }
                self._wait()
                try:
                    return download_file(
                        url, part_path, headers, self.config.timeout_seconds,
                        self.config.max_media_bytes,
                    )
                except RateLimitError as error:
                    self._pause_for_rate_limit(error, url)
                except NetworkError as error:
                    last_error = error
                    delay = self._retry_delay(error, attempt)
                    break
            if attempt + 1 < self.config.max_retries:
                self._retry(url, last_error, attempt, delay)
                time.sleep(delay)
        raise NetworkError(f"图片下载重试后仍失败：{url}：{last_error}")


class Ledger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS entities (
                qid TEXT PRIMARY KEY,
                seed_group TEXT NOT NULL,
                seed_label TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS resources (
                id INTEGER PRIMARY KEY,
                resource_key TEXT NOT NULL UNIQUE,
                resource_type TEXT NOT NULL,
                source_url TEXT NOT NULL,
                qid TEXT NOT NULL,
                title TEXT NOT NULL,
                page_id INTEGER,
                revision_id INTEGER,
                status TEXT NOT NULL DEFAULT 'pending',
                local_path TEXT,
                sha256 TEXT,
                http_status INTEGER,
                attempts INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                last_error TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_resources_state
                ON resources(resource_type, status, qid);
            CREATE TABLE IF NOT EXISTS entity_media (
                qid TEXT NOT NULL,
                file_title TEXT NOT NULL,
                media_resource_key TEXT,
                selected INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY(qid, file_title)
            );
            CREATE TABLE IF NOT EXISTS seed_resolutions (
                keyword TEXT PRIMARY KEY,
                qid TEXT NOT NULL,
                seed_country TEXT NOT NULL,
                seed_group TEXT NOT NULL,
                resolved_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS unresolvable_keywords (
                keyword TEXT PRIMARY KEY,
                detected_at TEXT NOT NULL
            );
            """
        )
        self.connection.execute(
            "UPDATE resources SET status='pending', updated_at=? WHERE status='downloading'",
            (utc_now(),),
        )
        self.connection.commit()

    def __enter__(self) -> "Ledger":
        return self

    def __exit__(self, *_: object) -> None:
        self.connection.close()

    def upsert_entity(self, qid: str, seed: Seed, metadata: dict) -> bool:
        existed = self.connection.execute("SELECT 1 FROM entities WHERE qid=?", (qid,)).fetchone()
        self.connection.execute(
            """INSERT INTO entities(qid,seed_group,seed_label,metadata_json,updated_at)
               VALUES(?,?,?,?,?) ON CONFLICT(qid) DO UPDATE SET
               seed_group=excluded.seed_group, seed_label=excluded.seed_label,
               metadata_json=excluded.metadata_json, updated_at=excluded.updated_at""",
            (qid, seed.group, seed.keyword, json.dumps(metadata, ensure_ascii=False), utc_now()),
        )
        self.connection.commit()
        return existed is None

    def cached_resolution(self, keyword: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """SELECT r.keyword,r.qid,r.seed_country,r.seed_group,e.metadata_json
               FROM seed_resolutions r LEFT JOIN entities e ON e.qid=r.qid
               WHERE r.keyword=?""",
            (keyword,),
        ).fetchone()

    def record_resolution(self, seed: Seed, qid: str) -> None:
        self.connection.execute(
            """INSERT INTO seed_resolutions(keyword,qid,seed_country,seed_group,resolved_at)
               VALUES(?,?,?,?,?) ON CONFLICT(keyword) DO UPDATE SET
               qid=excluded.qid,seed_country=excluded.seed_country,
               seed_group=excluded.seed_group,
               resolved_at=excluded.resolved_at""",
            (seed.keyword, qid, seed.country, seed.group, utc_now()),
        )
        self.connection.commit()

    def resolution_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM seed_resolutions").fetchone()[0])

    def unresolvable_keywords(self) -> set[str]:
        """A55：已确认Wiki无此词条的关键词集合（断点续爬直接跳过，不再搜索）。"""
        return {
            row[0] for row in self.connection.execute(
                "SELECT keyword FROM unresolvable_keywords"
            )
        }

    def mark_unresolvable(self, keyword: str) -> None:
        self.connection.execute(
            """INSERT INTO unresolvable_keywords(keyword,detected_at) VALUES(?,?)
               ON CONFLICT(keyword) DO NOTHING""",
            (keyword, utc_now()),
        )
        self.connection.commit()

    def entity(self, qid: str) -> sqlite3.Row | None:
        return self.connection.execute("SELECT * FROM entities WHERE qid=?", (qid,)).fetchone()

    def register_resource(self, **values: object) -> None:
        now = utc_now()
        self.connection.execute(
            """INSERT INTO resources(resource_key,resource_type,source_url,qid,title,page_id,
               revision_id,metadata_json,created_at,updated_at)
               VALUES(:resource_key,:resource_type,:source_url,:qid,:title,:page_id,
               :revision_id,:metadata_json,:now,:now)
               ON CONFLICT(resource_key) DO UPDATE SET source_url=excluded.source_url,
               title=excluded.title, metadata_json=excluded.metadata_json,
               updated_at=excluded.updated_at""",
            {**values, "now": now},
        )
        self.connection.commit()

    def is_complete(self, resource_key: str) -> bool:
        row = self.connection.execute(
            "SELECT * FROM resources WHERE resource_key=?", (resource_key,)
        ).fetchone()
        if not row or row["status"] != "completed" or not row["local_path"]:
            return False
        path = Path(row["local_path"])
        if not path.exists():
            self.connection.execute(
                "UPDATE resources SET status='pending',last_error='文件缺失' WHERE resource_key=?",
                (resource_key,),
            )
            self.connection.commit()
            return False
        if row["resource_type"] == "text":
            # 正文文件存在即视为完成（A29）：人工修改不再触发重新下载；
            # 哈希与记录不一致时重新登记，保持账本与文件一致。
            # 例外：文件根本读不成JSON对象说明它不是一篇可用正文（截断/损坏/被写成
            # 别的格式），按“文件缺失”口径置回pending，交给下次crawl重采——否则
            # discovery每次grow都解析失败，轮次永远零进展（只有人工删文件才能恢复）。
            try:
                # 读成bytes再交给json.loads：解析非UTF-8的损坏文件同样按不可解析处理。
                parsed = json.loads(path.read_bytes())
                if not isinstance(parsed, dict):
                    raise ValueError("正文JSON根节点不是对象")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
                self.connection.execute(
                    "UPDATE resources SET status='pending',"
                    "last_error='正文文件无法解析' WHERE resource_key=?",
                    (resource_key,),
                )
                self.connection.commit()
                return False
            digest = sha256_file(path)
            if digest != row["sha256"]:
                self.resync_text_artifact(row, digest)
            return True
        if sha256_file(path) == row["sha256"]:
            return True
        self.connection.execute(
            "UPDATE resources SET status='pending',last_error='文件缺失或哈希不一致' WHERE resource_key=?",
            (resource_key,),
        )
        self.connection.commit()
        return False

    def resync_text_artifact(self, row: sqlite3.Row, digest: str) -> None:
        metadata_json = row["metadata_json"]
        try:
            metadata = json.loads(metadata_json or "{}")
        except json.JSONDecodeError:
            metadata = None
        if isinstance(metadata, dict):
            metadata["正文文件哈希"] = digest
            metadata_json = json.dumps(metadata, ensure_ascii=False)
        self.connection.execute(
            "UPDATE resources SET sha256=?, metadata_json=?, updated_at=? WHERE resource_key=?",
            (digest, metadata_json, utc_now(), row["resource_key"]),
        )
        self.connection.commit()

    def mark_downloading(self, resource_key: str) -> None:
        self.connection.execute(
            """UPDATE resources SET status='downloading',attempts=attempts+1,
               last_error=NULL,updated_at=? WHERE resource_key=?""",
            (utc_now(), resource_key),
        )
        self.connection.commit()

    def mark_complete(self, resource_key: str, path: Path, digest: str, status: int) -> None:
        self.connection.execute(
            """UPDATE resources SET status='completed',local_path=?,sha256=?,http_status=?,
               last_error=NULL,updated_at=? WHERE resource_key=?""",
            (str(path), digest, status, utc_now(), resource_key),
        )
        self.connection.commit()

    def mark_failed(self, resource_key: str, error: Exception) -> None:
        self.connection.execute(
            "UPDATE resources SET status='failed',last_error=?,updated_at=? WHERE resource_key=?",
            (str(error)[:2000], utc_now(), resource_key),
        )
        self.connection.commit()

    def latest_text(self, qid: str) -> sqlite3.Row | None:
        """同一QID取最新正文：A5要求中文优先，中文缺失才回退其他语言。

        正文资源键固定为`text:<语言代码>:<QID>:<版本号>`，语言可直接从键里读，
        不需要额外查元数据。原实现只按revision_id倒序，若同一QID同时存在中英
        两行正文，英文（revid通常大得多）会盖掉中文，绕过A5。
        """
        return self.connection.execute(
            f"""SELECT * FROM resources WHERE qid=? AND resource_type='text'
               AND status='completed' ORDER BY {TEXT_LANGUAGE_ORDER} LIMIT 1""",
            (qid,),
        ).fetchone()

    def path_claimed_by_other_qid(self, path: Path, qid: str) -> bool:
        """判断本地路径是否已被别的QID的采集记录占用（A31文件名撞车检测）。

        只用现有Ledger连接做一次等值查询；同一路径尚无记录（或只属于自己）时
        返回False，调用方沿用词条标题命名。
        """
        row = self.connection.execute(
            "SELECT 1 FROM resources WHERE local_path=? AND qid<>? LIMIT 1",
            (str(path), qid),
        ).fetchone()
        return row is not None

    def entity_is_complete(self, qid: str) -> bool:
        text = self.latest_text(qid)
        if not text or not self.is_complete(text["resource_key"]):
            return False
        images = list(self.connection.execute(
            """SELECT r.resource_key FROM entity_media em JOIN resources r
               ON r.resource_key=em.media_resource_key
               WHERE em.qid=? AND em.selected=1 AND r.status='completed'""",
            (qid,),
        ))
        if images:
            return all(self.is_complete(row["resource_key"]) for row in images)
        try:
            metadata = json.loads(text["metadata_json"])
        except json.JSONDecodeError as error:
            raise DataError(f"正文元数据损坏：{qid}") from error
        return metadata.get("正文图片列表") == []

    def add_media_candidates(self, qid: str, titles: list[str]) -> None:
        self.connection.executemany(
            "INSERT OR IGNORE INTO entity_media(qid,file_title) VALUES(?,?)",
            ((qid, title) for title in titles),
        )
        self.connection.commit()

    def reset_media_selection(self, qid: str) -> None:
        self.connection.execute(
            "UPDATE entity_media SET selected=0,media_resource_key=NULL WHERE qid=?", (qid,)
        )
        self.connection.commit()

    def select_media(self, qid: str, file_title: str, resource_key: str) -> None:
        self.connection.execute(
            """UPDATE entity_media SET selected=1,media_resource_key=?
               WHERE qid=? AND file_title=?""",
            (resource_key, qid, file_title),
        )
        self.connection.commit()

    def selected_media_all(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                """SELECT em.qid,em.file_title,r.* FROM entity_media em JOIN resources r
                   ON r.resource_key=em.media_resource_key
                   WHERE em.selected=1 AND r.status='completed'
                   ORDER BY r.title,em.file_title"""
            )
        )

    def entity_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM entities").fetchone()[0])

    def relation_count(self) -> int:
        return int(self.connection.execute("SELECT COUNT(*) FROM entity_media WHERE selected=1").fetchone()[0])

    def completed_text_count(self, language: str | None = None) -> int:
        if language:
            return int(
                self.connection.execute(
                    """SELECT COUNT(*) FROM resources WHERE resource_type='text'
                       AND status='completed' AND resource_key LIKE ?""",
                    (f"text:{language}:%",),
                ).fetchone()[0]
            )
        return int(
            self.connection.execute(
                "SELECT COUNT(*) FROM resources WHERE resource_type='text' AND status='completed'"
            ).fetchone()[0]
        )

    def selected_image_count(self) -> int:
        return int(
            self.connection.execute(
                """SELECT COUNT(*) FROM entity_media em JOIN resources r
                   ON r.resource_key=em.media_resource_key
                   WHERE em.selected=1 AND r.status='completed'"""
            ).fetchone()[0]
        )

    def stats_by_group(self) -> dict[str, dict[str, int]]:
        """Per-category diagnostics: resolved keywords, entities, texts and images."""
        stats: dict[str, dict[str, int]] = {}
        rows = self.connection.execute(
            """SELECT e.seed_group AS grp,
                      COUNT(DISTINCT e.qid) AS entities,
                      COUNT(DISTINCT t.resource_key) AS texts,
                      COUNT(DISTINCT r.resource_key) AS images
               FROM entities e
               LEFT JOIN resources t ON t.qid = e.qid
                  AND t.resource_type = 'text' AND t.status = 'completed'
               LEFT JOIN entity_media m ON m.qid = e.qid AND m.selected = 1
               LEFT JOIN resources r ON r.resource_key = m.media_resource_key
                  AND r.resource_type = 'image' AND r.status = 'completed'
               GROUP BY e.seed_group"""
        ).fetchall()
        for row in rows:
            stats[row["grp"]] = {
                "实体": int(row["entities"]),
                "正文": int(row["texts"]),
                "图片": int(row["images"]),
                "已解析": 0,
            }
        for row in self.connection.execute(
            "SELECT seed_group AS grp, COUNT(*) AS n FROM seed_resolutions GROUP BY seed_group"
        ):
            stats.setdefault(row["grp"], {"实体": 0, "正文": 0, "图片": 0, "已解析": 0})
            stats[row["grp"]]["已解析"] = int(row["n"])
        return stats

    def remove_entity_data(self, qid: str) -> list[str]:
        """Delete all acquisition rows for a QID and return the affected keywords."""
        keywords = [
            row["keyword"] for row in self.connection.execute(
                "SELECT keyword FROM seed_resolutions WHERE qid=?", (qid,)
            )
        ]
        self.connection.execute("DELETE FROM seed_resolutions WHERE qid=?", (qid,))
        self.connection.execute("DELETE FROM entity_media WHERE qid=?", (qid,))
        self.connection.execute("DELETE FROM resources WHERE qid=?", (qid,))
        self.connection.execute("DELETE FROM entities WHERE qid=?", (qid,))
        self.connection.commit()
        return keywords
