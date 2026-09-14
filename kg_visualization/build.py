from __future__ import annotations

"""kg_visualization/build.py — 静态导出。

- portable：完整离线目录（HTML+data.js+媒体文件），双击 index.html 即开，
  可整体压缩交付；媒体文件按 --images 选择复制（默认 core=仅核心子图实体）。
- single：单HTML演示版（内联JS/CSS+核心子图+少量缩略图base64），适合直接发送。

两种产物复用同一套前端（web/app.js），数据经 window.__KG_DATA__ 注入，
前端据 window.__KG_MODE__ 区分静态/在线模式。
"""

import base64
import io
import json
import shutil
from pathlib import Path
from urllib.parse import quote

from data_access import KgReader
from graph_data import build_graph

try:  # 可选依赖：仅single模式生成缩略图用；缺失时single不含图片（不阻断构建）
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

SINGLE_THUMB_MAX = 150
SINGLE_THUMB_SIZE = 180
SINGLE_OUT_NAME = "mmkg知识图谱演示.html"

WEB_FILES = ("index.html", "app.js", "litegraph.js", "style.css", "vendor/g6.min.js")
CSS_TAG = '<link rel="stylesheet" href="style.css">'
VENDOR_TAG = '<script src="vendor/g6.min.js"></script>'
LITE_TAG = '<script src="litegraph.js"></script>'
APP_TAG = '<script src="app.js"></script>'


def _entity_details(reader: KgReader, entity_ids: list[int]) -> dict[int, dict]:
    details: dict[int, dict] = {}
    for index, entity_id in enumerate(entity_ids, start=1):
        detail = reader.entity_detail(entity_id)
        if detail is not None:
            details[entity_id] = detail
    return details


def _relation_sources_map(
    reader: KgReader, edges: list[dict],
) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {}
    for edge in edges:
        key = f"{edge['source']}|{edge['target']}|{edge['relation']}"
        result[key] = reader.relation_sources(
            edge["source"], edge["relation"], edge["target"],
        )
    return result


def collect_snapshot(
    reader: KgReader, limit: int, include_full: bool,
) -> tuple[dict, list[int]]:
    """返回(snapshot, 核心节点id列表)。snapshot为前端window.__KG_DATA__内容。"""
    overview = build_graph(reader, "overview", limit)
    core_ids = [node["id"] for node in overview["nodes"]]
    snapshot: dict = {
        "stats": reader.stats(),
        "overview": overview,
        "full": build_graph(reader, "full") if include_full else None,
        "entities": _entity_details(reader, core_ids),
        "relation_sources": _relation_sources_map(reader, overview["edges"]),
    }
    if include_full:
        # portable：全量实体详情与关系溯源一并嵌入（离线可浏览全部实体）
        all_ids = [row["id"] for row in reader.canonical_entities()]
        snapshot["entities"] = _entity_details(reader, all_ids)
        snapshot["relation_sources"] = _relation_sources_map(
            reader, build_graph(reader, "full")["edges"],
        )
    return snapshot, core_ids


def _rewrite_portable_media_urls(
    snapshot: dict, core_ids: set[int], images: str,
) -> None:
    """portable模式：可复制图片的详情改写为相对URL，其余置空。"""
    for entity_id, detail in snapshot["entities"].items():
        image = detail.get("image")
        if not image:
            continue
        copy = images == "all" or (images == "core" and entity_id in core_ids)
        if copy:
            image["url"] = "media/image/" + quote(image["local_path"], safe="/")
        else:
            image["url"] = None


def _thumbnail_data_uri(reader: KgReader, image: dict, budget: list[int] | None = None) -> str | None:
    if Image is None:
        return None
    if budget is not None:
        if budget[0] >= SINGLE_THUMB_MAX:
            return None
        budget[0] += 1
    resolved = reader.resolve_media_path("image", image["local_path"])
    if resolved is None:
        return None
    try:
        with Image.open(resolved) as source:
            source.thumbnail((SINGLE_THUMB_SIZE, SINGLE_THUMB_SIZE))
            if source.mode not in ("RGB", "L"):
                source = source.convert("RGB")
            buffer = io.BytesIO()
            source.save(buffer, format="JPEG", quality=72)
    except OSError:
        return None
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"


def _copy_media(
    snapshot: dict, reader: KgReader, dist_dir: Path, images: str,
) -> int:
    copied_paths: set[str] = set()
    for detail in snapshot["entities"].values():
        image = detail.get("image")
        if not image or not image.get("url"):
            continue
        local = image["local_path"]
        if local in copied_paths:
            continue
        resolved = reader.resolve_media_path("image", local)
        if resolved is None:
            image["url"] = None
            continue
        target = dist_dir / "media" / "image" / local
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved, target)
        copied_paths.add(local)
    return len(copied_paths)


def build(
    reader: KgReader,
    web_dir: Path,
    out_dir: Path,
    mode: str = "portable",
    limit: int = 600,
    images: str = "core",
) -> None:
    web_dir = Path(web_dir)
    out_dir = Path(out_dir)
    snapshot, core_ids = collect_snapshot(reader, limit, include_full=(mode == "portable"))
    if mode == "single":
        budget = [0]
        for detail in snapshot["entities"].values():
            image = detail.get("image")
            if image:
                image["url"] = _thumbnail_data_uri(reader, image, budget)
        _write_single(web_dir, out_dir, snapshot)
        return
    if images not in ("core", "all", "none"):
        raise ValueError("--images必须是core、all或none之一")
    dist_dir = out_dir / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)
    dist_dir.mkdir(parents=True, exist_ok=True)
    for name in WEB_FILES:
        target = dist_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(web_dir / name, target)
    # 注入data.js引用（在线版index.html不引用data.js）
    index_path = dist_dir / "index.html"
    html = index_path.read_text(encoding="utf-8")
    if APP_TAG not in html:
        raise ValueError("web/index.html缺少app.js标签，无法生成portable产物")
    index_path.write_text(
        html.replace(APP_TAG, '<script src="data.js"></script>\n' + APP_TAG),
        encoding="utf-8",
    )
    _rewrite_portable_media_urls(snapshot, set(core_ids), images)
    copied = _copy_media(snapshot, reader, dist_dir, images)
    data_js = (
        "window.__KG_DATA__ = " + json.dumps(snapshot, ensure_ascii=False)
        + ";\nwindow.__KG_MODE__ = 'portable';\n"
    )
    data_path = dist_dir / "data.js"
    data_path.write_text(data_js, encoding="utf-8")
    total = sum(f.stat().st_size for f in dist_dir.rglob("*") if f.is_file())
    print(f"portable 已构建：{dist_dir}")
    print(f"  data.js：{data_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"  复制图片：{copied} 张；目录总大小：{total / 1024 / 1024:.1f} MB")
    print("  双击 dist/index.html 即可离线浏览（可整体压缩交付）")


def _write_single(web_dir: Path, out_dir: Path, snapshot: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    css = (web_dir / "style.css").read_text(encoding="utf-8")
    vendor = (web_dir / "vendor" / "g6.min.js").read_text(encoding="utf-8")
    lite = (web_dir / "litegraph.js").read_text(encoding="utf-8")
    app = (web_dir / "app.js").read_text(encoding="utf-8")
    data_js = (
        "window.__KG_DATA__ = " + json.dumps(snapshot, ensure_ascii=False)
        + ";\nwindow.__KG_MODE__ = 'single';\n"
    )
    if CSS_TAG not in html or VENDOR_TAG not in html or APP_TAG not in html \
            or LITE_TAG not in html:
        raise ValueError("web/index.html缺少可替换的style/script标签，无法生成single文件")
    html = html.replace(CSS_TAG, f"<style>{css}</style>")
    html = html.replace(VENDOR_TAG, f"<script>{vendor}</script>")
    html = html.replace(LITE_TAG, f"<script>{lite}</script>")
    html = html.replace(
        APP_TAG, f"<script>{data_js}</script>\n<script>{app}</script>"
    )
    target = out_dir / SINGLE_OUT_NAME
    target.write_text(html, encoding="utf-8")
    print(f"single 已构建：{target}（{target.stat().st_size / 1024 / 1024:.1f} MB，双击即开）")
    if Image is None:
        print("  提示：环境缺少Pillow，缩略图未嵌入（不影响其余内容）")
