from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import threading
import time
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT_CONFIG = ROOT / "config.toml"
PROMPTS_PATH = Path(__file__).with_name("prompts.md")
# DeepSeek官方并发上限，仅作防呆；日常调整并发只改根目录config.toml的[llm]concurrency。
MAX_LLM_CONCURRENCY = 2500

ALLOWED_GROUPS = frozenset({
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
})
ALLOWED_RELATIONS = frozenset({
    "隶属", "装备", "运用", "对抗", "衍生", "承担",
    "研制", "搭载", "部署", "支援", "改编", "指挥", "协同", "具备",
})

# 关系类型域（domain/range）：头尾实体必须是所属类型族；集合元素可写完整类型
# 字符串以收紧约束（如研制头实体限军工企业/院校与科研机构两类子类型）。
def type_family(etype: str) -> str:
    for family, prefix in (
        ("组织", "兵力与军事组织/"),
        ("装备", "武器装备/"),
        ("战术", "战略、条令与战术/"),
        ("任务能力", "军事任务与能力/"),
        ("战场环境", "战场环境/"),
    ):
        if etype.startswith(prefix):
            return family
    return "其他"


def type_allowed(etype: str, allowed: frozenset[str]) -> bool:
    """etype是否属于allowed：集合元素可为类型族名或完整类型字符串。"""
    return type_family(etype) in allowed or etype in allowed


RELATION_DOMAINS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "隶属": (frozenset({"组织"}), frozenset({"组织"})),
    "装备": (frozenset({"组织"}), frozenset({"装备"})),
    "运用": (frozenset({"战术"}), frozenset({"装备"})),
    "对抗": (frozenset({"装备", "战术"}), frozenset({"装备"})),
    "衍生": (frozenset({"装备"}), frozenset({"装备"})),
    "承担": (frozenset({"组织"}), frozenset({"任务能力"})),
    "研制": (frozenset({
        "兵力与军事组织/军工企业", "兵力与军事组织/院校与科研机构",
    }), frozenset({"装备"})),
    "搭载": (frozenset({"装备"}), frozenset({"装备"})),
    "部署": (frozenset({"组织"}), frozenset({"战场环境"})),
    "支援": (frozenset({"组织"}), frozenset({"组织"})),
    "改编": (frozenset({"组织"}), frozenset({"组织"})),
    "指挥": (frozenset({"组织"}), frozenset({"组织"})),
    "协同": (frozenset({"组织"}), frozenset({"组织"})),
    "具备": (frozenset({"装备"}), frozenset({"任务能力"})),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CrawlerError(RuntimeError):
    """Expected network, source-data, or crawler-state failure."""


class DataError(CrawlerError):
    pass


class NetworkError(CrawlerError):
    def __init__(
        self, message: str, code: int | None = None, retry_after: float | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class RateLimitError(NetworkError):
    pass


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


EXTRACTION_PROMPT = render_prompt("实体关系抽取", {"GROUPS": groups_list_text()})


class LlmError(CrawlerError):
    pass


def parse_json_response(text: str) -> dict:
    try:
        result = json.loads(text)
    except json.JSONDecodeError as error:
        raise LlmError("LLM消息不是有效JSON") from error
    if not isinstance(result, dict):
        raise LlmError("LLM响应根节点必须是JSON对象")
    return result


@dataclass(frozen=True)
class LlmSettings:
    base_url: str
    model: str
    api_key_env: str
    timeout_seconds: int
    max_retries: int
    temperature: float
    reasoning_effort: str | None = None
    concurrency: int = 100


def load_llm_config(path: str | Path = DEFAULT_PROJECT_CONFIG) -> LlmSettings:
    config_path = Path(path).resolve()
    # utf-8-sig：编辑器/工具可能给TOML写入UTF-8 BOM，解析时统一剥离（D-110）。
    raw = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    llm = raw["llm"]
    reasoning_effort = os.environ.get("MMKG_REASONING_EFFORT") or llm.get("reasoning_effort")
    if reasoning_effort is not None and str(reasoning_effort) not in {"low", "high", "max"}:
        raise ValueError("LLM配置的reasoning_effort必须是low、high或max之一（可省略）")
    concurrency = os.environ.get("MMKG_LLM_CONCURRENCY") or llm.get("concurrency", 100)
    llm_settings = LlmSettings(
        base_url=str(llm["base_url"]).rstrip("/"),
        model=str(llm["model"]),
        api_key_env=str(llm["api_key_env"]),
        timeout_seconds=int(llm["timeout_seconds"]),
        max_retries=int(llm["max_retries"]),
        temperature=float(llm["temperature"]),
        reasoning_effort=str(reasoning_effort) if reasoning_effort is not None else None,
        concurrency=int(concurrency),
    )
    if (
        not llm_settings.base_url.startswith("https://")
        or llm_settings.timeout_seconds <= 0
        or llm_settings.max_retries <= 0
        or not 0 <= llm_settings.temperature <= 2
        or not 1 <= llm_settings.concurrency <= MAX_LLM_CONCURRENCY
    ):
        raise ValueError(
            "LLM配置必须使用有效HTTPS地址、正数超时/重试、0到2的temperature"
            f"和1到{MAX_LLM_CONCURRENCY}的concurrency"
        )
    return llm_settings


def load_api_key(variable: str, env_path: Path = ROOT / ".env") -> str:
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


class DeepSeekClient:
    def __init__(self, settings: LlmSettings, api_key: str):
        self.settings = settings
        self.api_key = api_key
        self._local = threading.local()

    @property
    def last_usage(self) -> dict | None:
        return getattr(self._local, "usage", None)

    def chat_json(self, system: str, user: str) -> dict:
        body_dict: dict = {
            "model": self.settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.settings.temperature,
            "response_format": {"type": "json_object"},
        }
        if self.settings.reasoning_effort:
            body_dict["reasoning_effort"] = self.settings.reasoning_effort
        body = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
        url = f"{self.settings.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "MMKG-KgExtraction/0.1",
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
                usage = value.get("usage")
                self._local.usage = usage if isinstance(usage, dict) else None
                # 用时由extract_articles的结果行统一显示，这里不再单独打印
                return parse_json_response(self._extract_content(value))
            except RateLimitError:
                raise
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
                    raise LlmError(f"DeepSeek请求失败：{last_error}") from last_error
            except (urllib.error.URLError, TimeoutError, OSError,
                    http.client.HTTPException) as error:
                last_error = NetworkError(str(getattr(error, "reason", error)))
            if attempt + 1 < self.settings.max_retries:
                retry_after = getattr(last_error, "retry_after", None)
                delay = retry_after if retry_after is not None else 2**attempt
                # 先清掉可能残留在当前行上的\r进度行，让重试提示独占一行（D-136）
                print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)
                print(
                    f"LLM请求失败：{last_error}；{delay:g}秒后重试"
                    f"（{attempt + 2}/{self.settings.max_retries}）",
                    file=sys.stderr, flush=True,
                )
                time.sleep(delay)
        raise NetworkError(f"DeepSeek请求重试后仍失败：{last_error}")

    @staticmethod
    def _extract_content(response: dict) -> str:
        choices = response.get("choices", [])
        content = choices[0].get("message", {}).get("content") if choices else None
        if not isinstance(content, str):
            raise LlmError("DeepSeek响应缺少message.content")
        return content
