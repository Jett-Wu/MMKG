from __future__ import annotations

"""kg_visualization/copy_images.py — 按 merge 结果复制实体图片到 data/img/。

为什么需要：kg_merged.sqlite3 里每个实体的 canonical_entities.image 记录着
代表图的绝对路径（指向 crawler/data/wiki/img/）。把 kg_visualization 拷贝出去
独立使用时，需要把**库里实际引用到的图片**一并带走；1.3GB 的全量 img 目录
没必要整体复制。

用法（可单独运行，也可经 run.py copy-images 调用）：
  python copy_images.py [--src 源图片目录] [--out data/img] [--kg data/kg_merged.sqlite3]

- 源目录默认为 MMKG 仓库的 crawler/data/wiki/img（不存在时需显式传 --src）；
- 复制范围 = kg_merged.sqlite3 中 image 字段引用的文件名（去重）；
- 同时把源目录的 image_sources.csv（caption/license/image_url 元数据）一并
  复制到 --out 下；
- 幂等：目标已存在且大小一致则跳过；源只读，不修改任何上游文件。
"""

import argparse
import shutil
import sqlite3
import sys
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_KG = PACKAGE_DIR / "data" / "kg_merged.sqlite3"
DEFAULT_OUT = PACKAGE_DIR / "data" / "img"
# 仓库内运行时的默认源（独立交付后不存在，需用户传 --src）
DEFAULT_SRC = PACKAGE_DIR.parent / "crawler" / "data" / "wiki" / "img"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("参数必须是正整数")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按merge结果复制实体图片到 data/img/")
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC,
                        help="源图片目录（默认 crawler/data/wiki/img）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="目标目录（默认 data/img）")
    parser.add_argument("--kg", type=Path, default=DEFAULT_KG,
                        help="合并结果库（默认 data/kg_merged.sqlite3）")
    return parser


def referenced_image_names(kg_path: Path) -> list[str]:
    """kg_merged.sqlite3 中 image 字段引用的文件名（去重、保序）。"""
    if not kg_path.is_file():
        return []
    connection = sqlite3.connect(kg_path)
    try:
        rows = connection.execute(
            "SELECT image FROM canonical_entities WHERE image IS NOT NULL "
            "AND image != ''"
        )
    except sqlite3.OperationalError as error:
        print(f"读取 {kg_path} 失败：{error}（是否已把库复制到 data/？）",
              file=sys.stderr)
        raise SystemExit(2) from error
    names: list[str] = []
    seen: set[str] = set()
    for (raw,) in rows:
        name = Path(raw).name
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    connection.close()
    return names


def copy_images(src_dir: Path, out_dir: Path, kg_path: Path) -> dict:
    names = referenced_image_names(kg_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    missing: list[str] = []
    for name in names:
        source = src_dir / name
        target = out_dir / name
        if not source.is_file():
            missing.append(name)
            continue
        if target.is_file() and target.stat().st_size == source.stat().st_size:
            skipped += 1
            continue
        shutil.copy2(source, target)
        copied += 1
    # 元数据CSV（caption/license/image_url）：整份拷贝，按文件名命中
    csv_source = src_dir / "image_sources.csv"
    csv_target = out_dir / "image_sources.csv"
    if csv_source.is_file():
        shutil.copy2(csv_source, csv_target)
    return {
        "referenced": len(names), "copied": copied, "skipped": skipped,
        "missing": missing,
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass
    args = build_parser().parse_args(argv)
    if not args.src.is_dir():
        print(f"错误：源图片目录不存在：{args.src}", file=sys.stderr)
        print("请用 --src 指定图片所在目录（如 crawler/data/wiki/img）。",
              file=sys.stderr)
        return 2
    if not args.kg.is_file():
        print(f"错误：{args.kg} 不存在。请先把库复制到 data/（见 data/README.md）。",
              file=sys.stderr)
        return 2
    result = copy_images(args.src, args.out, args.kg)
    print(f"库内引用图片：{result['referenced']} 张；新复制 {result['copied']} 张；"
          f"已存在跳过 {result['skipped']} 张；源目录缺失 {len(result['missing'])} 张")
    if result["missing"]:
        preview = "、".join(result["missing"][:10])
        more = "" if len(result["missing"]) <= 10 else f" 等共{len(result['missing'])}张"
        print(f"缺失示例：{preview}{more}")
    print(f"目标目录：{args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
