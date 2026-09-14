"""批量替换正文 JSON 中的指定词语和导航框内容。

运行：
  python crawler/scrub_text.py
  python crawler/scrub_text.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


REPLACEMENTS: dict[str, str] = {
    "<a>六四事件</a>": "XX事件",
    "六四事件": "XX事件",

    "<a>六四清场</a>": "XX清场",
    "六四清场": "XX清场",

    "<a>六四戒严</a>": "XX戒严",
    "六四戒严": "XX戒严",

    "<a>六四天安门事件</a>": "XXXXX事件",
    "六四天安门事件": "XXXXX事件",
}


NAVBOX_HTML_REPLACEMENTS: dict[str, str] = {
    "六四事件": "XXX",
}


DEFAULT_DIR = Path(__file__).resolve().parent / "data" / "wiki" / "text"


def word_pairs() -> list[tuple[str, str]]:
    if not REPLACEMENTS:
        raise ValueError("REPLACEMENTS 词表为空")

    pairs = []
    for word, replacement in REPLACEMENTS.items():
        if not word.strip():
            raise ValueError("REPLACEMENTS 中存在空原词")
        pairs.append((word, replacement))

    return pairs


def scrub_navboxes(data: dict) -> int:
    navboxes = data.get("content", {}).get("navboxes", [])
    if not isinstance(navboxes, list):
        return 0

    count = 0

    for box in navboxes:
        if not isinstance(box, dict):
            continue

        title = box.get("title")

        if title in NAVBOX_HTML_REPLACEMENTS:
            replacement = NAVBOX_HTML_REPLACEMENTS[title]

            if box.get("html") != replacement:
                box["html"] = replacement
                count += 1

    return count


def scrub_value(value, pairs: list[tuple[str, str]]) -> tuple[object, int]:
    if isinstance(value, str):
        count = 0

        for word, replacement in pairs:
            count += value.count(word)
            value = value.replace(word, replacement)

        return value, count

    if isinstance(value, list):
        result = []
        total = 0

        for item in value:
            scrubbed, count = scrub_value(item, pairs)
            result.append(scrubbed)
            total += count

        return result, total

    if isinstance(value, dict):
        result = {}
        total = 0

        for key, item in value.items():
            scrubbed, count = scrub_value(item, pairs)
            result[key] = scrubbed
            total += count

        return result, total

    return value, 0


def refresh_navbox_hashes(data: dict) -> None:
    navboxes = data.get("content", {}).get("navboxes", [])

    if not isinstance(navboxes, list):
        return

    for box in navboxes:
        if isinstance(box, dict) and isinstance(box.get("html"), str):
            box["sha256"] = hashlib.sha256(
                box["html"].encode("utf-8")
            ).hexdigest()


def process_file(
    path: Path,
    pairs: list[tuple[str, str]],
    dry_run: bool,
) -> tuple[int, int, bool]:

    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        print(f"  失败：{path.name}：{error}", file=sys.stderr)
        return 0, 0, False

    if not isinstance(data, dict):
        print(f"  失败：{path.name}：JSON 根节点不是对象", file=sys.stderr)
        return 0, 0, False

    # 必须先处理导航框，否则 title 会先被普通替换修改
    navbox_count = scrub_navboxes(data)

    scrubbed, word_count = scrub_value(data, pairs)

    if not (navbox_count or word_count):
        return 0, 0, True

    refresh_navbox_hashes(scrubbed)

    if not dry_run:
        payload = (
            json.dumps(scrubbed, ensure_ascii=False, indent=2) + "\n"
        ).encode("utf-8")

        temporary = path.with_suffix(path.suffix + ".tmp")

        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, path)

    return word_count, navbox_count, True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="批量替换正文 JSON 中的词语和导航框内容"
    )

    parser.add_argument(
        "--dir",
        default=str(DEFAULT_DIR),
        help="正文目录（默认 crawler/data/wiki/text）",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只统计，不写入文件",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        pairs = word_pairs()
    except ValueError as error:
        print(f"词表错误：{error}", file=sys.stderr)
        return 2

    target = Path(args.dir)
    files = sorted(target.glob("*.json"))

    if not files:
        print(f"目录中没有 JSON 文件：{target}", file=sys.stderr)
        return 2

    print("== 批量替换正文内容 ==")
    print(f"文件：{len(files)}")
    print(f"普通替换：{len(pairs)} 条")
    print(f"导航框替换：{len(NAVBOX_HTML_REPLACEMENTS)} 条")

    if args.dry_run:
        print("模式：dry-run")

    hit_files = 0
    total_words = 0
    total_navboxes = 0
    failed = 0

    for index, path in enumerate(files, 1):
        word_count, navbox_count, ok = process_file(
            path,
            pairs,
            args.dry_run,
        )

        if not ok:
            failed += 1
            continue

        if word_count or navbox_count:
            hit_files += 1
            total_words += word_count
            total_navboxes += navbox_count

            print(
                f"  [{index}/{len(files)}] {path.name}："
                f"词语 {word_count} 处，导航框 {navbox_count} 个"
            )

    print(
        f"== 完成：命中 {hit_files}/{len(files)} 篇，"
        f"词语替换 {total_words} 处，"
        f"导航框替换 {total_navboxes} 个，"
        f"失败 {failed} 篇 =="
    )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())