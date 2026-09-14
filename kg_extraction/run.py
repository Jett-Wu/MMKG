from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from core import DeepSeekClient, ROOT, load_api_key, load_llm_config
from dedup import run_dedup
from extractor import extract_articles, iter_article_files
from merge import CanonicalMerger, export_csv
from store import CanonicalStore, KgStore


DEFAULT_DATA_DIR = ROOT / "crawler" / "data" / "wiki" / "text"
DEFAULT_IMG_DIR = ROOT / "crawler" / "data" / "wiki" / "img"
DEFAULT_SEEDS_PATH = ROOT / "crawler" / "config" / "wiki.toml"
DEFAULT_CRAWLER_STATE = ROOT / "crawler" / "state" / "wiki_acquisition.sqlite3"
DEFAULT_STATE_PATH = Path(__file__).resolve().parent / "state" / "kg_extract.sqlite3"
DEFAULT_MERGED_PATH = Path(__file__).resolve().parent / "state" / "kg_merged.sqlite3"


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("参数必须是正整数")
    return number


def similarity_arg(value: str) -> float:
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError("相似度必须在0到1之间（不含端点）")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MMKG军事知识图谱LLM抽取器")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="逐篇抽取正文中的军事实体与关系")
    extract.add_argument("--limit", type=positive_int, default=None, help="调试用；只抽取前N篇")
    extract.add_argument("--force", action="store_true", help="忽略已完成记录，重新抽取（用于提示词/模型对比实验）")
    extract.add_argument("--max-failures", type=positive_int, default=3,
                         help="连续失败达到该次数后跳过重试（断点续抽不反复烧钱），默认3；--force 仍可重试")
    extract.add_argument("--only", action="append", default=None,
                         help="只抽取文件名包含该文本的正文（可多次指定，用于抽查指定篇目）")
    extract.add_argument("--data", default=DEFAULT_DATA_DIR, help="正文目录（crawler/data/wiki/text）")
    extract.add_argument("--img", default=DEFAULT_IMG_DIR, help="本地图片目录（crawler/data/wiki/img）")
    extract.add_argument("--seeds", default=DEFAULT_SEEDS_PATH,
                         help="种子配置wiki.toml（决定抽取顺序=关键词诞生顺序）")
    extract.add_argument("--crawler-state", default=DEFAULT_CRAWLER_STATE,
                         help="爬虫状态SQLite（轮次内容须已过增量发现/自检才抽取）")
    extract.add_argument("--state", default=DEFAULT_STATE_PATH, help="原始抽取SQLite路径（kg_extract.sqlite3）")
    merge = commands.add_parser("merge", help="跨篇合并实体与关系（QID优先+名称/别名归一）")
    merge.add_argument("--state", default=DEFAULT_STATE_PATH, help="原始抽取SQLite路径（读取）")
    merge.add_argument("--merged", default=DEFAULT_MERGED_PATH,
                       help="合并结果SQLite路径（可随时删除重建，默认kg_merged.sqlite3）")
    merge.add_argument("--img", default=DEFAULT_IMG_DIR,
                       help="本地图片目录（crawler/data/wiki/img，按文章QID取实体代表图）")
    merge.add_argument("--text", default=DEFAULT_DATA_DIR,
                       help="正文目录（crawler/data/wiki/text，用于消歧义页检测）")
    merge.add_argument("--generic-keys", default=None,
                       help="通用词排除清单（默认kg_extraction/generic_keys.txt）")
    merge.add_argument("--no-dedup", action="store_true",
                       help="跳过疑似重复的LLM判定（纯本地确定性合并）")
    merge.add_argument("--dedup-limit", type=positive_int, default=300,
                       help="每次merge最多新判定的疑似重复对数（成本闸门，默认300）")
    merge.add_argument("--dedup-min-sim", type=similarity_arg, default=0.6,
                       help="只收相似度不低于该值的候选对（默认0.6；要极致召回可降到0.5或0.35）")
    merge.add_argument("--drain", action=argparse.BooleanOptionalAction, default=True,
                       help="一次判完当前门槛下全部未判定候选（默认开；--no-drain则每轮只判--dedup-limit个）")
    merge.add_argument("--dedup-workers", type=positive_int, default=100,
                       help="消歧判定的并发批数（默认100；网络不稳可调小，1=串行）")
    stats = commands.add_parser("stats", help="显示实体与关系统计")
    stats.add_argument("--state", default=DEFAULT_STATE_PATH, help="原始抽取SQLite路径")
    stats.add_argument("--merged", default=DEFAULT_MERGED_PATH, help="合并结果SQLite路径")
    json_cmd = commands.add_parser(
        "json", help="按当前raw库重新生成可读JSON镜像kg_extract.json"
    )
    json_cmd.add_argument("--state", default=DEFAULT_STATE_PATH, help="原始抽取SQLite路径")
    export = commands.add_parser("export", help="导出合并后的实体与关系CSV")
    export.add_argument("--merged", default=DEFAULT_MERGED_PATH, help="合并结果SQLite路径")
    export.add_argument("--out-dir", default=None, help="导出目录（默认kg_extraction/state/export）")
    return parser


def print_stats(store: KgStore, canonical: CanonicalStore) -> None:
    print(f"已抽取文章：{store.processed_articles()}")
    print(f"原始实体提及：{store.entity_count()}")
    print(f"原始关系提及：{store.relation_count()}")
    merged_entities = canonical.merged_entity_count()
    merged_relations = canonical.merged_relation_count()
    if not merged_entities:
        print("\n尚未运行merge；先执行 python kg_extraction/run.py merge")
        return
    print(f"合并后唯一实体：{merged_entities}")
    print(f"合并后唯一关系：{merged_relations}")
    print("\n实体按类型（合并后）：")
    for row in canonical.merged_entities_by_type():
        print(f"  {row['count']:>6}  {row['type']}")
    print("\n关系按类型（合并后）：")
    for row in canonical.merged_relations_by_type():
        print(f"  {row['count']:>6}  {row['relation']}")


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass
    args = build_parser().parse_args(argv)
    if args.command == "stats":
        store = KgStore(Path(args.state))
        canonical = CanonicalStore(Path(args.merged))
        try:
            print_stats(store, canonical)
        finally:
            store.close()
            canonical.close()
        return 0
    if args.command == "merge":
        started = time.monotonic()
        mode = "drain一次判完" if args.drain else f"每轮{args.dedup_limit}对"
        print(
            f"== merge：门槛{args.dedup_min_sim} ｜ 并发{args.dedup_workers} "
            f"｜ {mode} ==",
            flush=True,
        )
        store = KgStore(Path(args.state))
        canonical = CanonicalStore(Path(args.merged))
        try:
            raw_entities = store.entity_count()
            raw_relations = store.relation_count()
            generic_keys_path = (
                Path(args.generic_keys) if args.generic_keys else None
            )
            print("== [1/3] 确定性合并（QID锚定+S归附） ==", flush=True)
            result = CanonicalMerger(store, canonical).run(
                img_dir=Path(args.img),
                text_dir=Path(args.text),
                generic_keys_path=generic_keys_path,
            )
            print(
                f"实体 {raw_entities:,} → {result['唯一实体']:,} ｜ "
                f"关系 {raw_relations:,} → {result['唯一关系']:,} ｜ "
                f"自环 {result['自环关系丢弃']:,}",
                flush=True,
            )
            dedup_client = None
            if not args.no_dedup:
                try:
                    settings = load_llm_config()
                    api_key = load_api_key(settings.api_key_env)
                    dedup_client = DeepSeekClient(settings, api_key)
                except (FileNotFoundError, KeyError, ValueError) as error:
                    print(
                        f"警告：疑似重复判定需要LLM配置：{error}"
                        f"（本次只应用已缓存的判定）",
                        file=sys.stderr, flush=True,
                    )
            # --no-dedup 只跳过"新候选对的LLM判定"，缓存判定照旧应用（且--no-dedup
            # 下不加载LLM配置）：否则已付费的判定被丢弃，图谱从50,207退回53,757实体。
            result.update(
                run_dedup(
                    canonical, dedup_client, limit=args.dedup_limit,
                    min_similarity=args.dedup_min_sim, drain=args.drain,
                    workers=args.dedup_workers,
                    generic_keys_path=generic_keys_path,
                    judge=not args.no_dedup,
                )
            )
        finally:
            store.close()
            canonical.close()
        elapsed = time.monotonic() - started
        minutes, seconds = divmod(int(elapsed), 60)
        print("== 结果 ==", flush=True)
        print(
            f"图谱  {result['唯一实体']:,} 实体 ｜ {result['唯一关系']:,} 关系 "
            f"｜ 自环 {result['自环关系丢弃']:,}",
            flush=True,
        )
        if "本次判定" in result:
            judged = result.get("本次判定") or 0
            same_rate = f"（{result['判同'] / judged:.1%}）" if judged else ""
            print(
                f"消歧  送审 {result['候选对']:,} ｜ 判同 {result['判同']:,}{same_rate} "
                f"｜ 合并 {result['合并组']:,} ｜ 调用 {result['LLM调用']:,} "
                f"｜ 剩 {result['剩余未判定']:,} 对",
                flush=True,
            )
        else:
            print("消歧  已跳过（--no-dedup）", flush=True)
        print(f"耗时  {minutes}分{seconds:02d}秒", flush=True)
        if result.get("剩余未判定"):
            print(
                f"提示  仍有 {result['剩余未判定']:,} 对未判定（失败批），"
                f"再跑 merge 可补判",
                flush=True,
            )
        return 0
    if args.command == "export":
        canonical = CanonicalStore(Path(args.merged))
        try:
            out_dir = Path(args.out_dir) if args.out_dir else (
                Path(args.merged).parent / "export"
            )
            export_csv(canonical, out_dir)
        finally:
            canonical.close()
        return 0
    if args.command == "json":
        store = KgStore(Path(args.state))
        try:
            json_path = Path(args.state).with_name("kg_extract.json")
            store.export_json(json_path)
            print(f"已导出：{json_path}")
        finally:
            store.close()
        return 0
    # --data 不存在（或目录里没有任何正文JSON）时先报错退出：否则会打印"共0篇"
    # 并返回0，却已经无条件重建64.8MB镜像——错误路径白花8秒且状态看起来成功。
    data_dir = Path(args.data)
    if not data_dir.is_dir():
        print(f"错误：正文目录不存在：{data_dir}", file=sys.stderr, flush=True)
        return 2
    if not iter_article_files(data_dir, only=args.only):
        print(
            f"错误：正文目录里没有可抽取的JSON文章：{data_dir}", file=sys.stderr,
            flush=True,
        )
        return 2
    try:
        settings = load_llm_config()
        api_key = load_api_key(settings.api_key_env)
    except (FileNotFoundError, KeyError, ValueError) as error:
        print(f"配置错误：{error}", file=sys.stderr)
        return 2
    store = KgStore(Path(args.state))
    try:
        total = extract_articles(
            data_dir, store, DeepSeekClient(settings, api_key),
            args.limit, force=args.force, img_dir=Path(args.img),
            max_failures=args.max_failures, only=args.only,
            seeds_path=Path(args.seeds), crawler_state_path=Path(args.crawler_state),
        )
        json_path = Path(args.state).with_name("kg_extract.json")
        store.export_json(json_path)
        print(f"已同步导出：{json_path}")
    finally:
        store.close()
    summary = "，".join(f"{key}{value}" for key, value in total.items())
    print(f"\n== 抽取完成：{summary} ==")
    return 1 if total["失败"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
