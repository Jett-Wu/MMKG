from __future__ import annotations

"""kg_visualization/run.py — MMKG 知识图谱可视化入口。

命令：
  serve        [--port N] [--open] [--kg/--text/--img 路径]   启动本地Web门户
  check        [--kg/--text/--img 路径]                       数据/媒体/溯源诊断
  copy-images  [--src 目录] [--out 目录] [--kg 库]            按merge结果复制实体图片
  layout       [--kg/--text/--img 路径]                       离线预计算全量图与核心子图布局
  build        [--mode portable|single] [--limit N]
               [--images core|all|none] [--out-dir 路径]      静态导出
"""

import argparse
import sys
from pathlib import Path

from data_access import (
    DEFAULT_AUDIO_DIR, DEFAULT_IMG_DIR, DEFAULT_KG_PATH, DEFAULT_RAW_KG_PATH,
    DEFAULT_TEXT_DIR, DEFAULT_VIDEO_DIR, KgReader,
)
from server import serve

WEB_DIR = Path(__file__).resolve().parent / "web"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "dist"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("参数必须是正整数")
    return number


def port_int(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("端口必须在1到65535之间")
    return number


def add_reader_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--kg", default=DEFAULT_KG_PATH, help="合并结果库（kg_merged.sqlite3）")
    parser.add_argument("--raw-kg", default=DEFAULT_RAW_KG_PATH,
                        help="原始抽取库（kg_extract.sqlite3，供来源溯源）")
    parser.add_argument("--text", default=DEFAULT_TEXT_DIR, help="正文目录")
    parser.add_argument("--img", default=DEFAULT_IMG_DIR, help="图片目录")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MMKG军事知识图谱可视化")
    commands = parser.add_subparsers(dest="command", required=True)
    serve_cmd = commands.add_parser("serve", help="启动本地Web门户")
    serve_cmd.add_argument("--port", type=port_int, default=8000)
    serve_cmd.add_argument("--open", action="store_true", help="自动打开浏览器")
    add_reader_args(serve_cmd)
    check_cmd = commands.add_parser("check", help="数据/媒体/溯源诊断")
    add_reader_args(check_cmd)
    copy_cmd = commands.add_parser(
        "copy-images", help="按merge结果把实体图片复制到 data/img/（独立交付用）")
    copy_cmd.add_argument("--src", type=Path, default=None,
                          help="源图片目录（默认 crawler/data/wiki/img）")
    copy_cmd.add_argument("--out", type=Path, default=None,
                          help="目标目录（默认 data/img）")
    copy_cmd.add_argument("--kg", type=Path, default=None,
                          help="合并结果库（默认 data/kg_merged.sqlite3）")
    layout_cmd = commands.add_parser(
        "layout", help="离线预计算全量图与核心子图力导向布局（写 data/*_layout_*.json，前端零等待）")
    add_reader_args(layout_cmd)
    build_cmd = commands.add_parser("build", help="静态导出（portable目录/single单文件）")
    build_cmd.add_argument("--mode", choices=("portable", "single"), default="portable")
    build_cmd.add_argument("--limit", type=positive_int, default=600,
                           help="核心子图节点数上限（默认600）")
    build_cmd.add_argument("--images", choices=("core", "all", "none"), default="core",
                           help="portable复制哪些实体图片（默认core）")
    build_cmd.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="导出目录")
    add_reader_args(build_cmd)
    return parser


def make_reader(args: argparse.Namespace) -> KgReader:
    return KgReader(
        kg_path=Path(args.kg), raw_kg_path=Path(args.raw_kg),
        text_dir=Path(args.text), img_dir=Path(args.img),
        video_dir=DEFAULT_VIDEO_DIR, audio_dir=DEFAULT_AUDIO_DIR,
    )


def print_check(result: dict) -> None:
    print(f"合并结果库：{result['kg_db']}（存在：{'是' if result['kg_db_exists'] else '否'}）")
    print(f"原始抽取库：{result['raw_kg_db']}（存在：{'是' if result['raw_kg_db_exists'] else '否'}）")
    if not result["kg_db_exists"] or not result["has_canonical"]:
        print("尚未得到canonical数据：请把 kg_merged.sqlite3 与 kg_extract.sqlite3")
        print("复制到 data/ 目录（来源见 data/README.md），或执行")
        print("python kg_visualization/run.py check 诊断")
        return
    total = result["merged_entities"]
    print(f"唯一实体：{total}；唯一关系：{result['merged_relations']}；"
          f"已抽取文章：{result['processed_articles']}")
    print(f"图片：路径登记 {result['entities_with_image']}、磁盘存在 "
          f"{result['images_on_disk']}、缺失 {result['images_missing_on_disk']}")
    if total:
        orphan_ratio = result["orphan_entities"] / total
        source_ratio = result["entities_with_sources"] / total
        print(f"孤立实体：{result['orphan_entities']}（{orphan_ratio:.1%}）；"
              f"有来源文章的实体：{result['entities_with_sources']}（{source_ratio:.1%}）")
    print(f"视频目录：{'存在' if result['video_dir_present'] else '尚未接入（预留）'}；"
          f"音频目录：{'存在' if result['audio_dir_present'] else '尚未接入（预留）'}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass
    args = build_parser().parse_args(argv)
    if args.command == "layout":
        from graph_data import MAX_OVERVIEW_NODES, build_graph
        reader = make_reader(args)
        try:
            if not reader.kg_path.is_file():
                print(f"错误：{reader.kg_path} 不存在。请先把库复制到 data/（见 data/README.md）。",
                      file=sys.stderr)
                return 2
            import time
            started = time.perf_counter()
            graph = build_graph(reader, "full")
            print(f"布局完成：{graph['total_nodes']} 实体（关系图 "
                  f"{len(graph['nodes'])} 节点 + 孤立 {graph['isolated_count']}）、"
                  f"{graph['total_edges']} 关系，耗时 {time.perf_counter() - started:.1f}s")
            # 核心子图坐标同样预计算：默认前8000，首次算约十几秒，落盘后浏览器零等待
            started = time.perf_counter()
            core = build_graph(reader, "overview", MAX_OVERVIEW_NODES)
            print(f"核心子图完成：度数前{MAX_OVERVIEW_NODES}中 {len(core['nodes'])} 实体、"
                  f"{len(core['edges'])} 关系，耗时 {time.perf_counter() - started:.1f}s")
            print("坐标缓存已写入 data/*_layout_<hash>.json（前端打开零等待）")
        finally:
            reader.close()
        return 0
    if args.command == "copy-images":
        from copy_images import DEFAULT_KG, DEFAULT_OUT, DEFAULT_SRC, copy_images
        src = Path(args.src) if args.src else DEFAULT_SRC
        out = Path(args.out) if args.out else DEFAULT_OUT
        kg = Path(args.kg) if args.kg else DEFAULT_KG
        if not src.is_dir():
            print(f"错误：源图片目录不存在：{src}", file=sys.stderr)
            print("请用 --src 指定图片所在目录（如 crawler/data/wiki/img）。",
                  file=sys.stderr)
            return 2
        if not kg.is_file():
            print(f"错误：{kg} 不存在。请先把库复制到 data/（见 data/README.md）。",
                  file=sys.stderr)
            return 2
        result = copy_images(src, out, kg)
        print(f"库内引用图片：{result['referenced']} 张；新复制 {result['copied']} 张；"
              f"已存在跳过 {result['skipped']} 张；源目录缺失 {len(result['missing'])} 张")
        if result["missing"]:
            preview = "、".join(result["missing"][:10])
            more = "" if len(result["missing"]) <= 10 else f" 等共{len(result['missing'])}张"
            print(f"缺失示例：{preview}{more}")
        print(f"目标目录：{out}")
        return 0
    if args.command == "check":
        reader = make_reader(args)
        try:
            print_check(reader.check())
        finally:
            reader.close()
        return 0
    if args.command == "serve":
        reader = make_reader(args)
        try:
            if not reader.kg_path.is_file():
                print(f"错误：{reader.kg_path} 不存在。请把 kg_merged.sqlite3 复制"
                      f"到 data/ 目录（来源见 data/README.md），"
                      f"或先执行 python kg_visualization/run.py check 诊断。",
                      file=sys.stderr)
                return 2
            serve(reader, WEB_DIR, port=args.port, open_browser=args.open)
        finally:
            reader.close()
        return 0
    # build
    from build import build
    reader = make_reader(args)
    try:
        if not reader.has_canonical():
            print("错误：尚无canonical数据（未运行merge），无法构建导出。",
                  file=sys.stderr)
            return 2
        build(reader, WEB_DIR, Path(args.out_dir),
              mode=args.mode, limit=args.limit, images=args.images)
    finally:
        reader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
