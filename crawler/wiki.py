from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import statistics
import sys
import time
import urllib.parse
from html import escape
from html.parser import HTMLParser
from pathlib import Path

from crawler_engine import (
    CrawlerError, DataError, RateLimitError, Config, HttpClient, Ledger, Seed,
    atomic_replace, sha256_file, utc_now,
)


ZH_API = "https://zh.wikipedia.org/w/api.php"
EN_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"
WIKI_SOURCES = {
    "zh-cn": {
        "site": "zhwiki", "api": ZH_API, "host": "https://zh.wikipedia.org",
        "language_name": "简体中文（中文维基官方zh-cn转换）",
        "source_name": "中文维基百科",
    },
    "en": {
        "site": "enwiki", "api": EN_API, "host": "https://en.wikipedia.org",
        "language_name": "英文", "source_name": "英文维基百科",
    },
}
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".svg")
TEXT_SCHEMA_VERSION = 3


class NoWikiPageError(DataError):
    pass


class CleanArticleHtmlParser(HTMLParser):
    """Keep article semantics while removing MediaWiki UI and template noise."""

    VOID_TAGS = {
        "area", "base", "br", "col", "embed", "hr", "img", "input", "link",
        "meta", "param", "source", "track", "wbr",
    }
    SKIP_TAGS = {"script", "style", "noscript", "footer"}
    SKIP_CLASSES = {
        "ambox", "authority-control", "catlinks", "hatnote", "metadata",
        "mw-cite-backlink", "mw-collapsible-toggle", "mw-editsection",
        "mw-editsection-bracket", "navbar",
        "mw-empty-elt", "mw-references-wrap", "navbox", "navbox-styles",
        "nomobile", "noprint", "printfooter", "reference", "references",
        "reflist", "shortdescription", "sidebar", "sistersitebox", "toc",
        "vertical-navbox",
    }
    SKIP_IDS = {"catlinks", "mw-navigation", "toc"}
    ALLOWED_TAGS = {
        "a", "abbr", "b", "blockquote", "br", "caption", "cite", "code", "dd",
        "del", "dfn", "dl", "dt", "em", "figcaption", "figure", "h1", "h2",
        "h3", "h4", "h5", "h6", "hr", "i", "ins", "kbd", "li", "mark", "ol",
        "p", "pre", "q", "ruby", "rp", "rt", "s", "samp", "small", "strong",
        "sub", "sup", "table", "tbody", "td", "tfoot", "th", "thead", "time",
        "tr", "u", "ul", "var",
    }
    USEFUL_CLASSES = {"infobox", "multicol", "plainrowheaders", "sortable", "wikitable"}
    ALLOWED_ATTRIBUTES = {
        "abbr": {"title"},
        "ol": {"start"},
        "li": {"value"},
        "q": {"cite"},
        "table": {"class"},
        "td": {"colspan", "rowspan", "scope"},
        "th": {"colspan", "rowspan", "scope"},
        "time": {"datetime"},
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.skip_depth = 0
        self.link_active = False
        self.link_href = ""
        self.link_title = ""
        self.link_parts: list[str] = []
        self.link_text: list[str] = []

    @staticmethod
    def _attributes(attrs: list[tuple[str, str | None]]) -> dict[str, str]:
        return {name.casefold(): value or "" for name, value in attrs}

    def _should_skip(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        values = self._attributes(attrs)
        classes = set(values.get("class", "").casefold().split())
        return (
            tag in self.SKIP_TAGS
            or bool(classes & self.SKIP_CLASSES)
            or any(name.startswith("navbox") for name in classes)
            or values.get("id", "").casefold() in self.SKIP_IDS
            or values.get("role", "").casefold() == "navigation"
        )

    def _clean_attributes(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> str:
        allowed = self.ALLOWED_ATTRIBUTES.get(tag, set())
        cleaned = []
        for name, value in attrs:
            name = name.casefold()
            if name not in allowed or value is None:
                continue
            if name == "class":
                classes = [
                    item for item in value.casefold().split()
                    if item in self.USEFUL_CLASSES
                ]
                if not classes:
                    continue
                value = " ".join(classes)
            cleaned.append(f' {name}="{escape(value, quote=True)}"')
        return "".join(cleaned)

    def _append(self, markup: str) -> None:
        (self.link_parts if self.link_active else self.parts).append(markup)

    @staticmethod
    def _is_image_link(href: str) -> bool:
        return "/File:" in href or "/文件:" in href

    @staticmethod
    def _is_external_link(href: str) -> bool:
        return href.startswith(("http://", "https://", "//", "mailto:"))

    def _start_link(self, attrs: list[tuple[str, str | None]]) -> None:
        values = self._attributes(attrs)
        self.link_active = True
        self.link_href = values.get("href", "")
        self.link_title = " ".join(values.get("title", "").split())
        self.link_parts = []
        self.link_text = []

    def _end_link(self) -> None:
        self.link_active = False
        href = self.link_href
        title = self.link_title
        display = " ".join("".join(self.link_text).split())
        inner = "".join(self.link_parts)
        if not display or self._is_image_link(href):
            return
        if self._is_external_link(href):
            self.parts.append(f'<a href="{escape(href, quote=True)}">{inner}</a>')
        elif title and title != display:
            self.parts.append(f'<a title="{escape(title, quote=True)}">{inner}</a>')
        else:
            self.parts.append(f"<a>{inner}</a>")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        if self.skip_depth:
            if tag not in self.VOID_TAGS:
                self.skip_depth += 1
            return
        if self._should_skip(tag, attrs):
            if tag not in self.VOID_TAGS:
                self.skip_depth = 1
            return
        if tag == "a":
            self._start_link(attrs)
            return
        if tag in self.ALLOWED_TAGS:
            self._append(f"<{tag}{self._clean_attributes(tag, attrs)}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag.casefold() not in self.VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self.skip_depth:
            if tag not in self.VOID_TAGS:
                self.skip_depth -= 1
            return
        if tag == "a":
            self._end_link()
            return
        if tag in self.ALLOWED_TAGS and tag not in self.VOID_TAGS:
            self._append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        text = data.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
        if self.link_active:
            self.link_text.append(text)
            self.link_parts.append(escape(text, quote=False))
        else:
            self.parts.append(escape(text, quote=False))

    def clean_html(self) -> str:
        return re.sub(r"\s+", " ", "".join(self.parts)).strip()


def clean_article_html(article_html: str) -> str:
    parser = CleanArticleHtmlParser()
    parser.feed(article_html)
    parser.close()
    return parser.clean_html()


class NavboxFragmentParser(HTMLParser):
    """Capture complete top-level navbox tables before the article cleaner removes them."""

    VOID_TAGS = CleanArticleHtmlParser.VOID_TAGS

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.fragments: list[str] = []
        self.current: list[str] = []
        self.depth = 0

    @staticmethod
    def _is_navbox(tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        if tag.casefold() not in {"div", "table"}:
            return False
        values = CleanArticleHtmlParser._attributes(attrs)
        classes = set(values.get("class", "").casefold().split())
        return "navbox" in classes or "vertical-navbox" in classes

    @staticmethod
    def _start_markup(
        tag: str, attrs: list[tuple[str, str | None]], closed: bool = False,
    ) -> str:
        attributes = "".join(
            f' {name}="{escape(value or "", quote=True)}"' for name, value in attrs
        )
        return f"<{tag}{attributes}{' /' if closed else ''}>"

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        if not self.depth:
            if not self._is_navbox(tag, attrs):
                return
            self.current = [self.get_starttag_text() or self._start_markup(tag, attrs)]
            self.depth = 1
            return
        self.current.append(self.get_starttag_text() or self._start_markup(tag, attrs))
        if tag not in self.VOID_TAGS:
            self.depth += 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.depth:
            self.current.append(self._start_markup(tag.casefold(), attrs, True))

    def handle_endtag(self, tag: str) -> None:
        if not self.depth:
            return
        tag = tag.casefold()
        self.current.append(f"</{tag}>")
        if tag not in self.VOID_TAGS:
            self.depth -= 1
        if not self.depth:
            self.fragments.append("".join(self.current))
            self.current = []

    def handle_data(self, data: str) -> None:
        if self.depth:
            self.current.append(data)

    def handle_entityref(self, name: str) -> None:
        if self.depth:
            self.current.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self.depth:
            self.current.append(f"&#{name};")


class CleanNavboxHtmlParser(CleanArticleHtmlParser):
    """Keep a navbox's semantic table while dropping its maintenance controls."""

    SKIP_CLASSES = CleanArticleHtmlParser.SKIP_CLASSES - {
        "navbox", "vertical-navbox",
    }
    USEFUL_CLASSES = CleanArticleHtmlParser.USEFUL_CLASSES | {
        "navbox", "vertical-navbox", "navbox-title", "navbox-abovebelow",
        "navbox-group", "navbox-list", "navbox-subgroup",
    }
    ALLOWED_ATTRIBUTES = {
        **CleanArticleHtmlParser.ALLOWED_ATTRIBUTES,
        "td": CleanArticleHtmlParser.ALLOWED_ATTRIBUTES["td"] | {"class"},
        "th": CleanArticleHtmlParser.ALLOWED_ATTRIBUTES["th"] | {"class"},
    }

    def _should_skip(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        values = self._attributes(attrs)
        classes = set(values.get("class", "").casefold().split())
        return (
            tag in self.SKIP_TAGS
            or bool(classes & self.SKIP_CLASSES)
            or values.get("id", "").casefold() in self.SKIP_IDS
        )

    def _end_link(self) -> None:
        if self.link_title.casefold().startswith(("template:", "模板:", "special:", "特殊:")):
            self.link_title = ""
        super()._end_link()


class NavboxTitleParser(HTMLParser):
    VOID_TAGS = CleanArticleHtmlParser.VOID_TAGS

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0
        self.found = False
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        if self.depth:
            if tag not in self.VOID_TAGS:
                self.depth += 1
            return
        values = CleanArticleHtmlParser._attributes(attrs)
        classes = set(values.get("class", "").casefold().split())
        if not self.found and "navbox-title" in classes:
            self.found = True
            self.depth = 1

    def handle_endtag(self, tag: str) -> None:
        if self.depth and tag.casefold() not in self.VOID_TAGS:
            self.depth -= 1

    def handle_data(self, data: str) -> None:
        if self.depth:
            self.parts.append(data)

    def title(self) -> str:
        return " ".join("".join(self.parts).split())


def extract_navboxes(article_html: str) -> list[dict[str, str]]:
    fragments = NavboxFragmentParser()
    fragments.feed(article_html)
    fragments.close()
    navboxes: list[dict[str, str]] = []
    seen: set[str] = set()
    for fragment in fragments.fragments:
        cleaner = CleanNavboxHtmlParser()
        cleaner.feed(fragment)
        cleaner.close()
        cleaned = cleaner.clean_html()
        if not cleaned:
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        title_parser = NavboxTitleParser()
        title_parser.feed(cleaned)
        title_parser.close()
        navboxes.append({
            "title": title_parser.title(),
            "format": "text/html",
            "sha256": digest,
            "html": cleaned,
        })
    return navboxes


class ArticleImageParser(CleanArticleHtmlParser):
    """Collect representative article images and their visible captions."""

    CAPTION_CLASSES = {"infobox-caption", "thumbcaption", "gallerytext"}
    REPRESENTATIVE_CLASSES = {
        "infobox-image", "thumb", "thumbinner", "gallerybox", "mw-default-size",
    }

    def __init__(self) -> None:
        super().__init__()
        self.context: list[tuple[str, set[str]]] = []
        self.link_title: str | None = None
        self.candidates: list[dict] = []
        self.caption_depth = 0
        self.caption_parts: list[str] = []
        self.caption_index: int | None = None

    @staticmethod
    def _file_title(href: str) -> str | None:
        path = urllib.parse.unquote(urllib.parse.urlsplit(href).path)
        if path.startswith("/wiki/"):
            page = path.removeprefix("/wiki/")
        elif path.startswith("./"):
            page = path.removeprefix("./")
        else:
            return None
        page = page.replace("_", " ")
        namespace, separator, name = page.partition(":")
        if not separator or namespace.casefold() not in {"file", "文件"} or not name:
            return None
        title = f"File:{name}"
        return title if title.casefold().endswith(IMAGE_SUFFIXES) else None

    @staticmethod
    def _dimension(value: str) -> int:
        match = re.match(r"\d+", value)
        return int(match.group()) if match else 0

    def _is_representative_context(self) -> bool:
        return any(
            tag == "figure" or bool(classes & self.REPRESENTATIVE_CLASSES)
            for tag, classes in self.context
        )

    def _image_tier(self) -> int:
        """0=信息框表格内图片（优先），1=正文figure/缩略图，2=其余内容图片。"""
        if any(
            tag == "table" and "infobox" in classes
            for tag, classes in self.context
        ):
            return 0
        if self._is_representative_context():
            return 1
        return 2

    def _finish_caption(self) -> None:
        if self.caption_index is not None:
            caption = " ".join("".join(self.caption_parts).split())
            if caption:
                self.candidates[self.caption_index]["caption"] = caption
        self.caption_parts = []
        self.caption_index = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.casefold()
        if self.skip_depth:
            if tag not in self.VOID_TAGS:
                self.skip_depth += 1
            return
        if self._should_skip(tag, attrs):
            if tag not in self.VOID_TAGS:
                self.skip_depth = 1
            return
        values = self._attributes(attrs)
        classes = set(values.get("class", "").casefold().split())
        if self.caption_depth:
            if tag not in self.VOID_TAGS:
                self.caption_depth += 1
        elif tag == "figcaption" or bool(classes & self.CAPTION_CLASSES):
            self.caption_depth = 1
            self.caption_parts = []
            self.caption_index = len(self.candidates) - 1 if self.candidates else None
        if tag not in self.VOID_TAGS:
            self.context.append((tag, classes))
        if tag == "a":
            self.link_title = self._file_title(values.get("href", ""))
        elif tag == "img" and self.link_title:
            self.candidates.append({
                "title": self.link_title,
                "caption": "",
                "tier": self._image_tier(),
                "width": self._dimension(values.get("width", "")),
                "height": self._dimension(values.get("height", "")),
            })

    def handle_endtag(self, tag: str) -> None:
        tag = tag.casefold()
        if self.skip_depth:
            if tag not in self.VOID_TAGS:
                self.skip_depth -= 1
            return
        if self.caption_depth and tag not in self.VOID_TAGS:
            self.caption_depth -= 1
            if not self.caption_depth:
                self._finish_caption()
        if tag == "a":
            self.link_title = None
        if tag not in self.VOID_TAGS and self.context:
            self.context.pop()

    def handle_data(self, data: str) -> None:
        if self.caption_depth:
            self.caption_parts.append(data)

    def images(self) -> list[dict[str, str]]:
        ordered = sorted(
            enumerate(self.candidates),
            key=lambda pair: (pair[1]["tier"], pair[0]),
        )
        images: list[dict[str, str]] = []
        seen: set[str] = set()
        for _, candidate in ordered:
            size = max(candidate["width"], candidate["height"])
            if candidate["tier"] != 1 and size < 100 and not candidate["caption"]:
                continue
            if candidate["title"] in seen:
                continue
            seen.add(candidate["title"])
            images.append({
                "title": candidate["title"],
                "caption": candidate["caption"],
            })
        return images


def article_images(article_html: str) -> list[dict[str, str]]:
    parser = ArticleImageParser()
    parser.feed(article_html)
    parser.close()
    return parser.images()


_GREEN_LINK_SPAN = re.compile(r'<span\b[^>]*data-foreign-title="[^"]*"[^>]*>')
_GREEN_LINK_ANCHOR = re.compile(r"<a\b[^>]*>([^<]+)</a>")


def green_links(article_html: str) -> dict[str, dict[str, str]]:
    """提取跨语言链接（ilh绿链）：链接文字 → 外文词条标题与语言代码。"""
    links: dict[str, dict[str, str]] = {}
    for match in _GREEN_LINK_SPAN.finditer(article_html):
        tag = match.group(0)
        title_match = re.search(r'data-foreign-title="([^"]+)"', tag)
        if not title_match:
            continue
        lang_match = re.search(r'data-lang-code="([^"]+)"', tag)
        anchor = _GREEN_LINK_ANCHOR.search(
            article_html[match.end():match.end() + 800]
        )
        if not anchor:
            continue
        text = " ".join(anchor.group(1).split())
        if text:
            links[text] = {
                "title": title_match.group(1),
                "lang": lang_match.group(1) if lang_match else "en",
            }
    return links


def safe_name(value: str) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", value)
    return re.sub(r"\s+", " ", value).strip(" ._")[:80] or "未命名装备"


def ext_value(ext: object, key: str) -> str | None:
    if not isinstance(ext, dict):
        return None
    value = ext.get(key, {})
    if not isinstance(value, dict):
        return None
    return value.get("value")


def file_page_url(language: str, file_title: str) -> str:
    name = file_title.split(":", 1)[-1].replace(" ", "_")
    path = urllib.parse.quote(f"File:{name}", safe=":")
    return f"{WIKI_SOURCES[language]['host']}/wiki/{path}"


def select_wiki_sitelink(entity: dict) -> tuple[str, str]:
    sitelinks = entity.get("sitelinks", {})
    for language in ("zh-cn", "en"):
        site = WIKI_SOURCES[language]["site"]
        title = sitelinks.get(site, {}).get("title")
        if title:
            return language, title
    raise NoWikiPageError("实体既没有中文维基词条，也没有英文维基词条")


def normalized_search_text(value: str) -> str:
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE).casefold()


def rank_search_results(keyword: str, results: list[dict]) -> list[dict]:
    target = normalized_search_text(keyword)

    def score(item: dict) -> tuple[int, int, float, int]:
        texts = [item.get("label", ""), item.get("match", {}).get("text", "")]
        normalized = [normalized_search_text(text) for text in texts if text]
        exact = any(text == target for text in normalized)
        similarity = max(
            (difflib.SequenceMatcher(None, target, text).ratio() for text in normalized),
            default=0.0,
        )
        return (
            0 if exact else 1,
            item["_result_rank"],
            -similarity,
            item["_language_rank"],
        )

    return sorted(results, key=score)


def format_duration(seconds: float) -> str:
    """tqdm风格时长：不足1小时显示M:SS，1小时以上显示H:MM:SS。"""
    total = max(int(seconds), 0)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


class TimeEstimator:
    """滑窗中位数剩余时长估计器：从第1格起算、窗口≤50、阶段切换重置。

    按“条目首行”采样：同一关键词的多行输出不重复采样，条目切换时才计入
    上一个条目的完整耗时。瞬时条目（缓存命中/重复QID/已完成跳过等无网络
    请求的条目）以`count=False`标记，不采样、不计进度，避免≈0秒样本把
    中位数拖向零。剩余时长=剩余计入条目数×样本中位数；无样本时用阶段
    平均耗时兜底（保证第1行就有估计值）。
    """

    def __init__(self, window: int = 50, clock=time.monotonic) -> None:
        self.window = window
        self._clock = clock
        self._run_start = clock()
        self._phase_start = self._run_start
        self._samples: list[float] = []
        self._last_tick_at: float | None = None
        self._last_item: int | None = None
        self._items_done = 0
        self._phase_total = 0

    def begin_phase(self, total_items: int) -> None:
        """切换阶段：清空样本窗口与条目计数，设置本阶段计入条目总数。"""
        self._samples = []
        self._last_tick_at = None
        self._last_item = None
        self._items_done = 0
        self._phase_total = max(int(total_items), 0)
        self._phase_start = self._clock()

    def tick(self, item_no: int, count: bool = True) -> None:
        """条目推进时采样：新条目出现才记录上一个条目耗时。

        count=False表示瞬时条目：只推进_last_item（同条目后续行早退），
        不采样、不推进_last_tick_at、不计入_items_done。
        """
        if item_no == self._last_item:
            return
        now = self._clock()
        if count:
            if self._last_tick_at is not None:
                self._samples.append(now - self._last_tick_at)
                if len(self._samples) > self.window:
                    self._samples.pop(0)
            self._last_tick_at = now
            self._items_done += 1
        self._last_item = item_no

    def _rate(self) -> float:
        if self._samples:
            return statistics.median(self._samples)
        if self._items_done:
            elapsed = self._clock() - self._phase_start
            return max(elapsed / self._items_done, 1e-6)
        return 1.0

    def eta_seconds(self) -> float:
        """本阶段剩余秒数（剩余条目×中位数耗时）。"""
        remaining = max(self._phase_total - self._items_done, 0)
        return remaining * self._rate()

    def elapsed_seconds(self) -> float:
        """本次采集从开始到现在的总耗时。"""
        return max(self._clock() - self._run_start, 0.0)


def progress_line(
    index: int, total: int, keyword: str, status: str,
    estimator: TimeEstimator | None = None, item_no: int | None = None,
    count: bool = True,
) -> None:
    if estimator is None:
        print(f"[{index}/{total}] {keyword}：{status}", file=sys.stderr, flush=True)
        return
    estimator.tick(item_no if item_no is not None else index, count)
    prefix = (
        f"[{index}/{total} {format_duration(estimator.elapsed_seconds())}"
        f"<{format_duration(estimator.eta_seconds())}]"
    )
    print(f"{prefix} {keyword}：{status}", file=sys.stderr, flush=True)


class WikiCollector:
    def __init__(self, config: Config, ledger: Ledger):
        self.config = config
        self.ledger = ledger
        self.http = HttpClient(config)

    def _selected_seeds(self, limit: int | None) -> tuple:
        return self.config.seeds if limit is None else self.config.seeds[:limit]

    def _search_keyword(self, keyword: str) -> list[dict]:
        hits: list[dict] = []
        for language_rank, language in enumerate(("zh-cn", "en")):
            source = WIKI_SOURCES[language]
            params = {
                "action": "query", "format": "json", "formatversion": 2,
                "generator": "search", "gsrsearch": keyword, "gsrnamespace": 0,
                "gsrlimit": 10, "prop": "pageprops", "redirects": 1, "maxlag": 5,
            }
            if language == "zh-cn":
                params["variant"] = "zh-cn"
            response, _ = self.http.get_json(
                source["api"], params,
            )
            pages = sorted(
                response.get("query", {}).get("pages", []),
                key=lambda page: page.get("index", 10_000),
            )
            for result_rank, page in enumerate(pages):
                qid = page.get("pageprops", {}).get("wikibase_item", "")
                if qid:
                    title = page.get("title", "")
                    hits.append({
                        "id": qid,
                        "label": title,
                        "match": {"text": title},
                        "_language": language,
                        "_language_rank": language_rank,
                        "_result_rank": result_rank,
                    })
            if hits:
                break
        merged: list[dict] = []
        by_qid: dict[str, dict] = {}
        for hit in rank_search_results(keyword, hits):
            candidate = by_qid.get(hit["id"])
            if candidate is None:
                candidate = {**hit, "_titles": {}}
                by_qid[hit["id"]] = candidate
                merged.append(candidate)
            candidate["_titles"][hit["_language"]] = hit["label"]
        return merged

    def _resolve_seed(self, seed) -> tuple[str, dict]:
        cached = self.ledger.cached_resolution(seed.keyword)
        if cached and cached["metadata_json"]:
            try:
                metadata = json.loads(cached["metadata_json"])
            except json.JSONDecodeError as error:
                raise DataError(f"关键词缓存损坏：{seed.keyword}") from error
            metadata["国别"] = seed.country
            metadata["所属范围"] = seed.group
            metadata["检索关键词"] = seed.keyword
            return cached["qid"], metadata

        candidates = self._search_keyword(seed.keyword)
        if not candidates:
            raise NoWikiPageError(f"Wiki未搜索到候选：{seed.keyword}")
        selected = candidates[0]
        qid = selected["id"]
        titles = selected["_titles"]
        if "zh-cn" in titles:
            language, sitelink, qid = self._wikidata_fallback(
                seed.keyword, "zh-cn", titles["zh-cn"], qid,
            )
        else:
            language, sitelink = "en", titles["en"]
            try:
                response, _ = self.http.get_json(
                    WIKIDATA_API,
                    {
                        "action": "wbgetentities", "format": "json", "formatversion": 2,
                        "ids": qid, "props": "sitelinks", "maxlag": 5,
                    },
                )
                entity = response.get("entities", {}).get(qid, {})
                language, sitelink = select_wiki_sitelink(entity)
            except CrawlerError as error:
                print(
                    f"  Wikidata跨语言确认失败，使用英文Wikipedia结果：{error}",
                    file=sys.stderr, flush=True,
                )
        metadata = {
            "实体名称": seed.keyword,
            "检索关键词": seed.keyword,
            "国别": seed.country,
            "所属范围": seed.group,
            "维基站点": WIKI_SOURCES[language]["site"],
            "维基词条": sitelink,
            "原文语言代码": language,
            "实体标识": qid,
        }
        return qid, metadata

    def _wikidata_fallback(
        self, keyword: str, language: str, sitelink: str, qid: str,
    ) -> tuple[str, str, str]:
        """中文搜索弱匹配时用Wikidata反查：无中文词条但有英文词条则改采英文。

        “弱匹配”只是“值得多花1-2个Wikidata请求”的开关：非完全一致、互不为子串、
        相似度低于0.5。最终选中文还是英文由实体的sitelinks决定（有中文仍采中文）。
        """
        if language != "zh-cn":
            return language, sitelink, qid
        target = normalized_search_text(keyword)
        title = normalized_search_text(sitelink)
        if target == title or target in title or title in target:
            return language, sitelink, qid
        if difflib.SequenceMatcher(None, target, title).ratio() >= 0.5:
            return language, sitelink, qid
        try:
            response, _ = self.http.get_json(
                WIKIDATA_API,
                {
                    "action": "wbsearchentities", "format": "json",
                    "formatversion": 2, "search": keyword, "language": "zh",
                    "limit": 5, "type": "item", "maxlag": 5,
                },
            )
        except CrawlerError:
            return language, sitelink, qid
        best_qid = None
        for entity in response.get("search", []):
            candidate_id = str(entity.get("id", "") or "")
            if not candidate_id:
                continue
            names = [str(entity.get("label", "")), str(entity.get("description", ""))]
            names += [str(alias) for alias in entity.get("aliases", [])]
            names = [name for name in names if name]
            if any(normalized_search_text(name) == target for name in names):
                best_qid = candidate_id
                break
            if max(
                (difflib.SequenceMatcher(None, target, normalized_search_text(name)).ratio()
                 for name in names),
                default=0.0,
            ) >= 0.8:
                best_qid = candidate_id
                break
        if not best_qid:
            return language, sitelink, qid
        try:
            response, _ = self.http.get_json(
                WIKIDATA_API,
                {
                    "action": "wbgetentities", "format": "json", "formatversion": 2,
                    "ids": best_qid, "props": "sitelinks", "maxlag": 5,
                },
            )
        except CrawlerError:
            return language, sitelink, qid
        entity = response.get("entities", {}).get(best_qid, {})
        sitelinks = entity.get("sitelinks", {})
        en_title = sitelinks.get("enwiki", {}).get("title")
        if en_title and not sitelinks.get("zhwiki", {}).get("title"):
            return "en", en_title, best_qid
        return language, sitelink, qid

    def _resolve_direct_batch(self, seeds: list[Seed]) -> dict[str, dict[str, str]]:
        """按链接目标标题批量直查QID（50标题/请求），查不到的不返回（回退搜索）。"""
        result: dict[str, dict[str, str]] = {}
        by_language: dict[str, list[Seed]] = {}
        for seed in seeds:
            language = seed.target_language or "zh-cn"
            if language not in WIKI_SOURCES:
                continue
            by_language.setdefault(language, []).append(seed)
        for language, group in by_language.items():
            source = WIKI_SOURCES[language]
            resolved: dict[str, dict] = {}

            def normalized(value: str) -> str:
                return value.replace("_", " ").casefold()

            for start in range(0, len(group), 50):
                chunk = [seed.target for seed in group[start:start + 50]]
                try:
                    response, _ = self.http.get_json(
                        source["api"],
                        {
                            "action": "query", "format": "json", "formatversion": 2,
                            "prop": "pageprops|info", "titles": "|".join(chunk),
                            "redirects": 1, "maxlag": 5,
                        },
                    )
                except (CrawlerError, OSError):
                    continue
                query = response.get("query", {})
                redirect_map = {
                    normalized(item.get("from", "")): normalized(item.get("to", ""))
                    for item in query.get("redirects", [])
                }
                pages = {
                    normalized(page.get("title", "")): page
                    for page in query.get("pages", [])
                }
                for seed in group[start:start + 50]:
                    key = normalized(seed.target)
                    page = pages.get(key) or pages.get(redirect_map.get(key, ""))
                    if page:
                        resolved[seed.keyword] = page
            for seed in group:
                page = resolved.get(seed.keyword)
                qid = page.get("pageprops", {}).get("wikibase_item") if page else None
                if page and qid:
                    result[seed.keyword] = {
                        "qid": qid, "title": page["title"], "language": language,
                    }
        return result

    def _fetch_revisions_batch(
        self, language: str, titles: list[str],
    ) -> dict[str, dict]:
        """Fetch current revision metadata for up to 50 titles per request."""
        source = WIKI_SOURCES[language]
        found: dict[str, dict] = {}

        def normalized(value: str) -> str:
            return value.replace("_", " ")

        for start in range(0, len(titles), 50):
            chunk = titles[start:start + 50]
            response, _ = self.http.get_json(
                source["api"],
                {
                    "action": "query", "format": "json", "formatversion": 2,
                    "prop": "revisions|info", "titles": "|".join(chunk),
                    "redirects": 1, "rvprop": "ids|timestamp|sha1",
                    "inprop": "url", "maxlag": 5,
                },
            )
            query = response.get("query", {})
            redirect_map = {
                normalized(item.get("from", "")): item.get("to", "")
                for item in query.get("redirects", [])
            }
            pages = {
                normalized(page.get("title", "")): page
                for page in query.get("pages", [])
            }
            for title in chunk:
                key = normalized(title)
                target = redirect_map.get(key, title)
                page = pages.get(normalized(target))
                if page and page.get("revisions"):
                    found[key] = page
        return found

    def _collect_one_text(
        self, qid: str, entity: dict, revision_page: dict | None = None,
    ) -> str:
        language = entity["原文语言代码"]
        source = WIKI_SOURCES[language]
        title = entity["维基词条"]
        if revision_page is None:
            revision_response, status = self.http.get_json(
                source["api"],
                {
                    "action": "query", "format": "json", "formatversion": 2,
                    "prop": "revisions|info", "titles": title, "redirects": 1,
                    "rvprop": "ids|timestamp|sha1", "inprop": "url", "maxlag": 5,
                },
            )
            query = revision_response.get("query")
            pages = (query or {}).get("pages")
            page = pages[0] if pages else None
        else:
            page = revision_page
            status = 200
        # A22：搜索与revision查询之间页面可能被删除/移动，无权限版本或被隐藏的版本
        # 也会让revisions为空。这些都属于“源数据不可用”的确定性失败，必须转成
        # NoWikiPageError/DataError，让crawl_seeds按单篇失败处理，而不是让
        # KeyError/IndexError穿透整个批次。
        if not isinstance(page, dict) or page.get("missing") is not None:
            raise NoWikiPageError(f"Wiki词条不存在或已删除：{title}")
        revisions = page.get("revisions")
        if not revisions:
            raise DataError(f"Wiki词条没有可用版本（可能已被隐藏）：{title}")
        revision = revisions[0]
        revision_id = int(revision["revid"])
        key = f"text:{language}:{qid}:{revision_id}"
        name = entity["实体名称"]
        article_title = page["title"]
        # A31：文件按实际词条标题命名；但两个不同QID可能解析到同一个页面标题/重定向
        # 目标，若仍共用词条标题名，后采的会覆盖先采的，落败方DB行留着旧sha256，
        # is_complete只看文件是否存在，图片路径则来回重下。这里只做前向修复：
        # 目标名空闲或已属于同一QID时沿用词条标题，被别人占用才确定性加`.<QID>`。
        article_path = self._available_artifact_path(
            self.config.data_root / "text", safe_name(article_title), ".json", qid,
        )
        source_url = f"{source['host']}/w/index.php?oldid={revision_id}"
        if language == "zh-cn":
            source_url += "&variant=zh-cn"
        if self.ledger.is_complete(key):
            return "跳过"
        self.ledger.register_resource(
            resource_key=key, resource_type="text",
            source_url=source_url,
            qid=qid, title=name, page_id=int(page["pageid"]),
            revision_id=revision_id, metadata_json="{}",
        )
        self.ledger.mark_downloading(key)
        try:
            parse_params = {
                "action": "parse", "format": "json", "formatversion": 2,
                "oldid": revision_id, "prop": "text|displaytitle", "maxlag": 5,
            }
            if language == "zh-cn":
                parse_params["variant"] = "zh-cn"
            parsed, _ = self.http.get_json(source["api"], parse_params)
            article = parsed["parse"]
            images = article_images(article["text"])
            collected_at = utc_now()
            record = {
                "schema_version": TEXT_SCHEMA_VERSION,
                "entity": {
                    "name": name,
                    "keyword": entity["检索关键词"],
                    "qid": qid,
                },
                "source": {
                    "site": source["site"],
                    "source_name": source["source_name"],
                    "language": language,
                    "language_name": source["language_name"],
                    "requested_title": title,
                    "article_title": page["title"],
                    "page_id": int(page["pageid"]),
                    "revision_id": revision_id,
                    "revision_time": revision.get("timestamp"),
                    "revision_sha1": revision.get("sha1"),
                    "url": source_url,
                    "collected_at": collected_at,
                },
                "content": {
                    "format": "text/html",
                    "article_body_only": True,
                    "display_title_html": article.get("displaytitle", ""),
                    "html": clean_article_html(article["text"]),
                    "navboxes": extract_navboxes(article["text"]),
                },
            }
            payload = (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            digest = atomic_replace(article_path, payload)
            source_metadata = {
                "实体名称": name,
                "实体标识": qid,
                "国别": entity["国别"],
                "正文语言": source["language_name"],
                "正文语言代码": language,
                "正文来源": source["source_name"],
                "原词条标题": page["title"],
                "页面编号": int(page["pageid"]),
                "版本编号": revision_id,
                "版本时间": revision.get("timestamp"),
                "维基版本哈希": revision.get("sha1"),
                "固定版本链接": source_url,
                "正文文件格式": "application/json",
                "正文内容格式": "text/html",
                "数据格式版本": TEXT_SCHEMA_VERSION,
                "正文图片列表": images,
                "正文文件哈希": digest,
                "采集时间": collected_at,
            }
            green = green_links(article["text"])
            if green:
                source_metadata["跨语言链接"] = green
            self.ledger.connection.execute(
                "UPDATE resources SET metadata_json=? WHERE resource_key=?",
                (json.dumps(source_metadata, ensure_ascii=False), key),
            )
            self.ledger.connection.commit()
            self.ledger.mark_complete(key, article_path, digest, status)
            return "新增正文"
        except (CrawlerError, OSError) as error:
            self.ledger.mark_failed(key, error)
            raise

    def _available_artifact_path(
        self, directory: Path, stem: str, suffix: str, qid: str,
    ) -> Path:
        """按A31给正文/图片选文件名：标题名空闲或属于同一QID则沿用，
        已被别的QID占用时追加`.<QID>`（确定性、幂等，重跑仍选同一个名字）。

        占用判断只查一次resources.local_path，不加载整张表；本函数只保证此后
        不再共用同一文件，已有撞车数据的文件保持原样（不批量改名、不动DB）。
        """
        candidate = directory / f"{stem}{suffix}"
        if not self.ledger.path_claimed_by_other_qid(candidate, qid):
            return candidate
        disambiguated = directory / f"{stem}.{qid}{suffix}"
        print(
            f"  文件名已被其他实体占用，改用：{disambiguated.name}",
            file=sys.stderr, flush=True,
        )
        return disambiguated

    def _collect_one_image(self, qid: str, metadata: dict) -> dict[str, int]:
        text = self.ledger.latest_text(qid)
        if not text:
            raise DataError("请先采集正文")
        try:
            text_metadata = json.loads(text["metadata_json"])
        except json.JSONDecodeError as error:
            raise DataError("正文元数据损坏，请重新采集该正文") from error
        language = text_metadata["正文语言代码"]
        images = text_metadata.get("正文图片列表")
        if not isinstance(images, list):
            raise DataError("正文元数据缺少图片列表，请重新采集该正文")
        if images and not all(isinstance(item, dict) and "title" in item for item in images):
            raise DataError("正文图片列表是旧格式，请删除crawler/state后重新采集该正文")
        self.ledger.add_media_candidates(qid, [image["title"] for image in images])
        first_image, selected_item = self._first_available_image(images, language)
        self.ledger.reset_media_selection(qid)
        result = {"新增图片": 0, "跳过": 0}
        if first_image and selected_item:
            article_title = text_metadata.get("原词条标题") or metadata["实体名称"]
            outcome = self._download_image(
                qid, metadata, selected_item, first_image, article_title,
            )
            result[outcome] += 1
        self._refresh_image_source_csv()
        return result

    def crawl(self, limit: int | None) -> dict[str, int]:
        return self.crawl_seeds(self._selected_seeds(limit))

    def crawl_seeds(
        self, seeds, unresolvable: list[str] | None = None,
    ) -> dict[str, int]:
        """按断点续爬口径采集全部种子；unresolvable传入时，Wiki无此词条的确定性
        失败不再计入失败，而是把关键词收集进该列表（供grow删除LLM产生的死种子）。"""
        result = {
            "关键词": 0, "词条新增": 0, "词条已有": 0, "QID重复": 0,
            "新增正文": 0, "跳过正文": 0, "新增图片": 0, "跳过图片": 0, "失败": 0,
        }
        selected = list(seeds)
        total = len(selected)
        seen_qids: set[str] = set()
        pending: list[tuple[int, Seed, str, dict]] = []
        cached_map = {
            seed.keyword: self.ledger.cached_resolution(seed.keyword)
            for seed in selected
        }
        # 已有可用解析缓存的种子不走链接直达批量查询（A20：缓存优先，
        # 避免重复运行对带target种子重复发起50标题/请求的批量直查）。
        direct_map = self._resolve_direct_batch(
            [
                seed for seed in selected
                if seed.target and not (
                    cached_map[seed.keyword]
                    and cached_map[seed.keyword]["metadata_json"]
                )
            ]
        )
        # A48：剩余时长只按“需发网络请求”的条目估计——缓存命中/链接直达
        # 命中的瞬时条目≈0秒，若计入会把中位数拖向零，造成ETA大幅低估。
        known_unresolvable = self.ledger.unresolvable_keywords()
        network_keywords = {
            seed.keyword
            for seed in selected
            if not (
                cached_map[seed.keyword]
                and cached_map[seed.keyword]["metadata_json"]
            )
            and not (seed.target and seed.keyword in direct_map)
            and seed.keyword not in known_unresolvable
        }
        estimator = TimeEstimator()
        estimator.begin_phase(len(network_keywords))
        silent_qid_dup = 0
        silent_complete = 0
        silent_unresolvable = 0
        for index, seed in enumerate(selected, 1):
            result["关键词"] += 1
            cached = cached_map[seed.keyword]
            usable_cache = bool(cached and cached["metadata_json"])
            # A55：已确认Wiki无此词条的关键词直接跳过（断点续爬不再重复搜索）
            if seed.keyword in known_unresolvable:
                if unresolvable is not None:
                    silent_unresolvable += 1
                    unresolvable.append(seed.keyword)
                else:
                    result["失败"] += 1
                    progress_line(
                        index, total, seed.keyword,
                        "失败（Wiki无此词条，已记录，跳过）", estimator=estimator,
                    )
                continue
            # A51修订：可用缓存命中的种子在解析阶段静默处理（不逐条打印
            # "读取缓存/重复QID/已完成"），只在循环后打印一行汇总标记，
            # 避免断点续爬把几千上万条跳过行再滚一遍。
            if not usable_cache:
                progress_line(
                    index, total, seed.keyword,
                    "搜索词条" if not seed.target else "链接直达",
                    estimator=estimator,
                    count=seed.keyword in network_keywords,
                )
            try:
                direct_hit = direct_map.get(seed.keyword) if seed.target else None
                if direct_hit:
                    qid = direct_hit["qid"]
                    language = direct_hit["language"]
                    metadata = {
                        "实体名称": seed.keyword,
                        "检索关键词": seed.keyword,
                        "国别": seed.country,
                        "所属范围": seed.group,
                        "维基站点": WIKI_SOURCES[language]["site"],
                        "维基词条": direct_hit["title"],
                        "原文语言代码": language,
                        "实体标识": qid,
                    }
                else:
                    qid, metadata = self._resolve_seed(seed)
                self.ledger.record_resolution(seed, qid)
                if qid in seen_qids:
                    result["QID重复"] += 1
                    if usable_cache:
                        silent_qid_dup += 1
                    else:
                        progress_line(index, total, seed.keyword, f"重复QID {qid}，跳过", estimator=estimator)
                    continue
                seen_qids.add(qid)
                was_created = self.ledger.upsert_entity(qid, seed, metadata)
                result["词条新增" if was_created else "词条已有"] += 1
                entity = self.ledger.entity(qid)
                if not entity:
                    raise DataError(f"词条确认后未找到内部实体记录：{qid}")
                try:
                    metadata = json.loads(entity["metadata_json"])
                except json.JSONDecodeError as error:
                    raise DataError(f"实体元数据损坏：{qid}") from error
                if self.ledger.entity_is_complete(qid):
                    result["跳过正文"] += 1
                    result["跳过图片"] += 1
                    if usable_cache:
                        silent_complete += 1
                    else:
                        progress_line(index, total, seed.keyword, "已完成，跳过", estimator=estimator)
                    continue
                pending.append((index, seed, qid, metadata))
            except RateLimitError:
                result["失败"] += 1
                progress_line(index, total, seed.keyword, "Wikimedia限流，停止本轮", estimator=estimator)
                break
            except NoWikiPageError as error:
                self.ledger.mark_unresolvable(seed.keyword)
                if unresolvable is not None:
                    unresolvable.append(seed.keyword)
                    progress_line(
                        index, total, seed.keyword,
                        "无法解析（Wiki无此词条），交由grow清理",
                        estimator=estimator,
                    )
                else:
                    result["失败"] += 1
                    progress_line(index, total, seed.keyword, f"失败（{error}）", estimator=estimator)
            except (CrawlerError, OSError) as error:
                result["失败"] += 1
                progress_line(index, total, seed.keyword, f"失败（{error}）", estimator=estimator)
        if silent_qid_dup or silent_complete or silent_unresolvable:
            print(
                f"\n== 解析静默跳过{silent_qid_dup + silent_complete + silent_unresolvable}个"
                f"（重复QID {silent_qid_dup}、已完成 {silent_complete}、"
                f"已知无此词条 {silent_unresolvable}），待爬正文 {len(pending)} ==",
                file=sys.stderr, flush=True,
            )

        revision_map: dict[tuple[str, str], dict] = {}
        try:
            by_language: dict[str, list[tuple[int, Seed, str, dict]]] = {}
            for entry in pending:
                by_language.setdefault(entry[3]["原文语言代码"], []).append(entry)
            for language, entries in by_language.items():
                titles: list[str] = []
                for entry in entries:
                    title = entry[3]["维基词条"]
                    if title not in titles:
                        titles.append(title)
                for key, page in self._fetch_revisions_batch(language, titles).items():
                    revision_map[(language, key)] = page
        except (CrawlerError, OSError):
            revision_map = {}

        # 正文+图片阶段：清空解析阶段的样本窗口，按待爬实体数重新估计（A48）。
        # 进度显示按待爬实体计数（[k/待爬N]），不再用全量种子的原始编号（A51修订），
        # 否则静默跳过上线后 [805/3982] 会让人误以为要爬到3982才完成。
        pending_total = len(pending)
        estimator.begin_phase(pending_total)
        for position, (_index, seed, qid, metadata) in enumerate(pending, 1):
            try:
                title_key = metadata["维基词条"].replace("_", " ")
                revision_page = revision_map.get((metadata["原文语言代码"], title_key))
                progress_line(position, pending_total, seed.keyword, f"采集正文 {qid}", estimator=estimator, item_no=position)
                text_outcome = self._collect_one_text(qid, metadata, revision_page)
                if text_outcome == "新增正文":
                    result["新增正文"] += 1
                else:
                    result["跳过正文"] += 1
                progress_line(position, pending_total, seed.keyword, "采集图片", estimator=estimator, item_no=position)
                image_result = self._collect_one_image(qid, metadata)
                result["新增图片"] += image_result["新增图片"]
                result["跳过图片"] += image_result["跳过"]
                text_summary = "正文+1" if text_outcome == "新增正文" else "正文跳过"
                if image_result["新增图片"]:
                    image_summary = f"图片+{image_result['新增图片']}"
                elif image_result["跳过"]:
                    image_summary = "图片跳过"
                else:
                    image_summary = "无可用图片"
                progress_line(
                    position, pending_total, seed.keyword,
                    f"完成（{text_summary}，{image_summary}）",
                    estimator=estimator, item_no=position,
                )
            except RateLimitError:
                result["失败"] += 1
                progress_line(position, pending_total, seed.keyword, "Wikimedia限流，停止本轮", estimator=estimator, item_no=position)
                break
            except (CrawlerError, OSError) as error:
                result["失败"] += 1
                progress_line(position, pending_total, seed.keyword, f"失败（{error}）", estimator=estimator, item_no=position)
        parts = self.config.db_path.parent / "wiki_parts"
        if parts.exists() and not any(parts.iterdir()):
            parts.rmdir()
        return result

    def _first_available_image(
        self, images: list[dict[str, str]], language: str
    ) -> tuple[dict[str, str] | None, dict | None]:
        def normalized(value: str) -> str:
            return value.replace("_", " ").casefold()

        for start in range(0, len(images), 20):
            candidates = images[start:start + 20]
            available = {
                normalized(item["file_title"]): item
                for item in self._image_metadata(
                    [candidate["title"] for candidate in candidates], language
                )
            }
            for candidate in candidates:
                item = available.get(normalized(candidate["title"]))
                if item:
                    return candidate, item
        return None, None

    def _image_metadata(self, titles: list[str], language: str) -> list[dict]:
        items = []
        source = WIKI_SOURCES[language]
        response, _ = self.http.get_json(
            source["api"],
            {"action": "query", "format": "json", "formatversion": 2,
             "prop": "imageinfo", "titles": "|".join(titles),
             "iiprop": "url|extmetadata",
             "iiextmetadatafilter": "LicenseShortName|UsageTerms",
             "iiurlwidth": self.config.thumbnail_width,
             "maxlag": 5},
        )
        for page in response.get("query", {}).get("pages", []):
            if not page.get("imageinfo"):
                continue
            info = page["imageinfo"][0]
            original_url = info.get("url")
            download_url = info.get("thumburl") or original_url
            if not download_url:
                continue
            ext = info.get("extmetadata", {})
            items.append({
                "file_title": page["title"], "page_id": page.get("pageid"),
                "source_url": file_page_url(language, page["title"]),
                "download_url": download_url,
                "original_url": original_url,
                "license": ext_value(ext, "LicenseShortName") or ext_value(ext, "UsageTerms"),
            })
        return items

    def _download_image(
        self, qid: str, entity: dict, item: dict, image: dict[str, str],
        article_title: str,
    ) -> str:
        key = f"image:{qid}:{item['file_title']}"
        directory = self.config.data_root / "img"
        suffix = Path(urllib.parse.urlsplit(item["download_url"]).path).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            suffix = ".jpg"
        name = entity["实体名称"]
        # A31续：图片同样按实际词条标题命名；多个QID解析到同一标题时图片文件名
        # 会互相覆盖，共用路径还会让`_remove_unselected_image_files`把对方刚下好的
        # 文件删掉，形成永久重复下载。撞车时确定性改用`{标题}.{QID}{后缀}`。
        final_path = self._available_artifact_path(
            directory, safe_name(article_title), suffix, qid,
        )
        resource_metadata = {
            "实体名称": name,
            "实体标识": qid,
            "正文原文语言代码": entity["原文语言代码"],
            "图片来源": item["source_url"],
            "原始文件URL": item.get("original_url"),
            "图注": image["caption"],
            "许可证": item.get("license"),
        }
        self.ledger.register_resource(
            resource_key=key, resource_type="image", source_url=item["source_url"],
            qid=qid, title=name, page_id=item["page_id"], revision_id=None,
            metadata_json=json.dumps(resource_metadata, ensure_ascii=False),
        )
        self.ledger.select_media(qid, image["title"], key)
        if self.ledger.is_complete(key):
            return "跳过"
        self.ledger.mark_downloading(key)
        token = hashlib.sha256(item["file_title"].encode()).hexdigest()[:20]
        part = self.config.db_path.parent / "wiki_parts" / f"{token}.part"
        try:
            status, _ = self.http.download(item["download_url"], part)
            digest = sha256_file(part)
            final_path.parent.mkdir(parents=True, exist_ok=True)
            part.replace(final_path)
            resource_metadata["本地文件哈希"] = digest
            self.ledger.connection.execute(
                "UPDATE resources SET metadata_json=? WHERE resource_key=?",
                (json.dumps(resource_metadata, ensure_ascii=False), key),
            )
            self.ledger.connection.commit()
            self.ledger.mark_complete(key, final_path, digest, status)
            return "新增图片"
        except (CrawlerError, OSError) as error:
            self.ledger.mark_failed(key, error)
            raise

    def _refresh_image_source_csv(self) -> None:
        rows = []
        for image in self.ledger.selected_media_all():
            local_path = Path(image["local_path"])
            if not local_path.exists():
                continue
            metadata = json.loads(image["metadata_json"])
            language = metadata["正文原文语言代码"]
            rows.append({
                "local_file": local_path.name,
                "entity": metadata["实体名称"],
                "qid": metadata["实体标识"],
                "text_language": language,
                "image_url": file_page_url(language, image["file_title"]),
                "caption": metadata.get("图注", ""),
                "license": metadata["许可证"] or "",
                "sha256": image["sha256"] or "",
            })
        csv_path = self.config.data_root / "img" / "image_sources.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = csv_path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            fieldnames = [
                "local_file", "entity", "qid", "text_language", "image_url", "caption",
                "license", "sha256",
            ]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(csv_path)
        self._remove_unselected_image_files({row["local_file"] for row in rows})

    def _remove_unselected_image_files(self, selected_files: set[str]) -> None:
        image_dir = self.config.data_root / "img"
        if not image_dir.exists():
            return
        for path in image_dir.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and path.name not in selected_files:
                # Windows上杀毒实时扫描/网盘同步/索引器可能瞬时锁住文件，
                # 删除失败只跳过这个文件，不能中断grow（与_discard_irrelevant同口径）。
                try:
                    path.unlink()
                except OSError as error:
                    print(
                        f"  删除未选中图片失败（忽略）：{path.name}：{error}",
                        file=sys.stderr, flush=True,
                    )
