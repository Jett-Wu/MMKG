from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from crawler_engine import ALLOWED_GROUPS, Config, Ledger, load_config
from discovery import (
    DEFAULT_PROJECT_CONFIG, DeepSeekClient, GrowthRunner, load_api_key, load_llm_config,
)
from wiki import WikiCollector


DEFAULT_CONFIG = Path(__file__).parent / "config" / "wiki.toml"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("参数必须是正整数")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MMKG维基战场领域正文与图片采集器")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="配置文件路径")
    parser.add_argument("--project-config", default=DEFAULT_PROJECT_CONFIG, help="根目录项目配置")
    commands = parser.add_subparsers(dest="command", required=True)
    crawl = commands.add_parser("crawl", help="一键确认词条、采集正文、采集图片并显示摘要")
    crawl.add_argument("--limit", type=positive_int, default=None, help="调试用；默认采集配置中的全部词条")
    grow = commands.add_parser("grow", help="逐篇发现并保存关键词、每轮结束统一增量采集")
    grow.add_argument(
        "--max-rounds", type=positive_int, required=True,
        help="增量生长允许达到的全局最大轮次",
    )
    grow.add_argument(
        "--limit-articles", type=positive_int, default=None,
        help="调试用；每轮最多分析的新增正文数",
    )
    grow.add_argument(
        "--verbose", action="store_true",
        help="显示候选明细（默认每篇只显示一行摘要）",
    )
    commands.add_parser("status", help="显示采集数量")
    return parser


def count_files(path: Path, suffixes: tuple[str, ...]) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.iterdir() if item.is_file() and item.suffix.lower() in suffixes)


def print_group_stats(config: Config, ledger: Ledger) -> None:
    stats = ledger.stats_by_group()
    keyword_counts: dict[str, int] = {}
    for seed in config.seeds:
        keyword_counts[seed.group] = keyword_counts.get(seed.group, 0) + 1
    domain_totals: dict[str, dict[str, int]] = {}
    for group in ALLOWED_GROUPS:
        domain, _, _sub = group.partition("/")
        totals = domain_totals.setdefault(
            domain, {"关键词": 0, "已解析": 0, "实体": 0, "正文": 0, "图片": 0},
        )
        row = stats.get(group, {})
        totals["关键词"] += keyword_counts.get(group, 0)
        totals["已解析"] += row.get("已解析", 0)
        totals["实体"] += row.get("实体", 0)
        totals["正文"] += row.get("正文", 0)
        totals["图片"] += row.get("图片", 0)
    print("\n== 各分类数据 ==")
    current_domain: str | None = None
    for group in ALLOWED_GROUPS:
        domain, _, sub = group.partition("/")
        if domain != current_domain:
            if current_domain is not None:
                print()
            totals = domain_totals[domain]
            print(
                f"-- {domain} -- 小计：关键词{totals['关键词']} "
                f"已解析{totals['已解析']} 实体{totals['实体']} "
                f"正文{totals['正文']} 图片{totals['图片']}"
            )
            current_domain = domain
        row = stats.get(group, {})
        print(
            f"  {sub}：关键词{keyword_counts.get(group, 0)} "
            f"已解析{row.get('已解析', 0)} 实体{row.get('实体', 0)} "
            f"正文{row.get('正文', 0)} 图片{row.get('图片', 0)}"
        )


def print_status(config: Config, ledger: Ledger) -> None:
    resolved_keywords = {
        row["keyword"]
        for row in ledger.connection.execute("SELECT keyword FROM seed_resolutions")
    }
    resolved_count = sum(
        1 for seed in config.seeds if seed.keyword in resolved_keywords
    )
    try:
        no_page = {
            row["keyword"]
            for row in ledger.connection.execute(
                "SELECT keyword FROM unresolvable_keywords"
            )
        }
    except sqlite3.OperationalError:
        no_page = set()  # 旧状态库无此表（D-108之前）
    known_no_page = sum(1 for seed in config.seeds if seed.keyword in no_page)
    print(f"配置关键词：{len(config.seeds)}")
    print(f"中国关键词：{sum(seed.country == '中国' for seed in config.seeds)}")
    print(f"美国关键词：{sum(seed.country == '美国' for seed in config.seeds)}")
    print(f"通用关键词：{sum(seed.country == '通用' for seed in config.seeds)}")
    print(f"已解析关键词：{resolved_count}")
    print(f"已知无此词条：{known_no_page}")
    print(f"未解析关键词：{len(config.seeds) - resolved_count - known_no_page}")
    print(f"实体数量：{ledger.entity_count()}")
    print(f"已完成正文：{ledger.completed_text_count()}")
    print(f"简体中文正文：{ledger.completed_text_count('zh-cn')}")
    print(f"英文正文：{ledger.completed_text_count('en')}")
    print(f"当前选中图片：{ledger.selected_image_count()}")
    print(f"正文—图片关系：{ledger.relation_count()}")
    print(f"本地JSON文章：{count_files(config.data_root / 'text', ('.json',))}")
    print(f"本地img图片：{count_files(config.data_root / 'img', ('.jpg', '.jpeg', '.png', '.webp', '.svg'))}")
    print_group_stats(config, ledger)


def format_crawl_summary(result: dict[str, int]) -> str:
    parts = [f"关键词{result['关键词']}"]
    optional = (
        ("词条新增", "新增词条"),
        ("词条已有", "已有词条"),
        ("QID重复", "重复QID"),
        ("新增正文", "正文+"),
        ("跳过正文", "跳过正文"),
        ("新增图片", "图片+"),
        ("跳过图片", "跳过图片"),
    )
    for key, label in optional:
        if result[key]:
            parts.append(f"{label}{result[key]}")
    parts.append(f"失败{result['失败']}")
    return "，".join(parts)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        llm_bundle = None
        if args.command == "grow":
            llm_settings = load_llm_config(args.project_config)
            env_path = Path(args.project_config).resolve().parent / ".env"
            api_key = load_api_key(llm_settings.api_key_env, env_path)
            llm_bundle = DeepSeekClient(llm_settings, api_key)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 2
    with Ledger(config.db_path) as ledger:
        if args.command == "crawl":
            total = len(config.seeds) if args.limit is None else min(args.limit, len(config.seeds))
            print(f"== 采集Wiki词条：{total}个 ==\n")
            result = WikiCollector(config, ledger).crawl(args.limit)
            print(f"\n== 采集完成：{format_crawl_summary(result)} ==")
            return 1 if result["失败"] else 0
        if args.command == "grow":
            print("== LLM增量发现与采集 ==")
            result = GrowthRunner(
                Path(args.config), config, ledger, llm_bundle,
            ).run(args.max_rounds, args.limit_articles, verbose=args.verbose)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
            print("== 当前状态 ==")
            print_status(load_config(args.config), ledger)
            return 1 if result["发现失败"] or result["爬取失败"] else 0
        print_status(config, ledger)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
