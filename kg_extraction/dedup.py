from __future__ import annotations

"""kg_extraction/dedup.py — 疑似重复实体的 LLM 消歧（Cascade ER 的残余层）。

merge 的确定性层（QID/名称归一）免费合并后，用本地字符 bigram 相似度生成
“疑似重复”候选对（同类型族、相似度达标、且未判定过），批量交给 LLM 判定是否
同一实体；判定结果缓存进 kg_merged 的 dedup_pairs 表——重跑 merge 时已判定的
对子直接复用，不重复调用 API。全自动、无人工复核环节。
"""

import concurrent.futures
import json
import math
import re
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

from core import load_prompt_sections, utc_now
from merge import load_generic_keys, normalize_name
from store import CanonicalStore

# 提示词模板（含 {{PAIRS}} 占位符，判定时逐批替换）
DEDUP_TEMPLATE = load_prompt_sections()["疑似重复实体判定"]

DEFAULT_BATCH = 30          # 每次LLM请求判定的对子数
DEFAULT_LIMIT = 300         # 每次merge最多新判定的候选对数（成本闸门）


def _ensure_dedup_name_columns(canonical: CanonicalStore) -> None:
    """旧库补齐a_name/b_name两列并按当前实体名回填（D-111）。

    回填只做尽力而为：名字对不上（raw重抽导致实体id漂移）的行会留给
    _valid_verdicts作废清理并重新判定，绝不会套用错误缓存。
    """
    columns = {
        row[1] for row in canonical.connection.execute("PRAGMA table_info(dedup_pairs)")
    }
    for column in ("a_name", "b_name"):
        if column not in columns:
            canonical.connection.execute(
                f"ALTER TABLE dedup_pairs ADD COLUMN {column} TEXT"
            )
    names = {
        row["id"]: normalize_name(row["name"])
        for row in canonical.connection.execute(
            "SELECT id,name FROM canonical_entities"
        )
    }
    for row in canonical.connection.execute(
        "SELECT entity_a,entity_b FROM dedup_pairs WHERE a_name IS NULL"
    ):
        canonical.connection.execute(
            "UPDATE dedup_pairs SET a_name=?,b_name=? WHERE entity_a=? AND entity_b=?",
            (
                names.get(row["entity_a"]), names.get(row["entity_b"]),
                row["entity_a"], row["entity_b"],
            ),
        )
    canonical.connection.commit()


def _valid_verdicts(
    canonical: CanonicalStore, generic_keys_path: Path | None = None,
) -> list[sqlite3.Row]:
    """只返回与当前实体名一致的缓存判定；漂移/缺失/涉及通用词实体的行作废删除。

    （D-111 名称一致性 + R6：主名为通用词的实体不再允许消歧合并，
    已缓存的判定一并作废。generic_keys_path 必须与阶段一同源，否则
    `merge --generic-keys 自定义.txt` 只会作用于确定性层，消歧层仍在用默认清单。）
    """
    _ensure_dedup_name_columns(canonical)
    connection = canonical.connection
    generic = load_generic_keys(generic_keys_path)
    names = {
        row["id"]: normalize_name(row["name"])
        for row in connection.execute("SELECT id,name FROM canonical_entities")
    }
    valid: list[sqlite3.Row] = []
    stale: list[tuple[int, int]] = []
    for row in connection.execute(
        "SELECT entity_a,entity_b,same,a_name,b_name FROM dedup_pairs"
    ):
        if (
            row["entity_a"] in names and row["entity_b"] in names
            and row["a_name"] == names[row["entity_a"]]
            and row["b_name"] == names[row["entity_b"]]
            and names[row["entity_a"]] not in generic
            and names[row["entity_b"]] not in generic
        ):
            valid.append(row)
        else:
            stale.append((row["entity_a"], row["entity_b"]))
    for left, right in stale:
        connection.execute(
            "DELETE FROM dedup_pairs WHERE entity_a=? AND entity_b=?", (left, right)
        )
    connection.commit()
    return valid


def _bigrams(text: str) -> set[str]:
    if len(text) < 2:
        return {text} if text else set()
    return {text[i:i + 2] for i in range(len(text) - 1)}


def _set_jaccard(left: set[str], right: set[str]) -> float:
    """直接对已缓存的大gram集合求Jaccard（D-126：避免逐对重建集合）。"""
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


_DIGIT_TRANSLATE = str.maketrans("〇一二三四五六七八九", "0123456789")


def _number_gate_blocks(left: str, right: str) -> bool:
    """编号硬闸门（D-121）：同骨架、但嵌入编号不同 → 不同实体，不送LLM。

    例："第37野战炮兵团第1营" vs "第133野战炮兵团第1营"（骨架相同、
    编号37≠133）直接排除；"第八十集团军" vs "第80集团军"（编号都是80）
    不排除，留给LLM判定同一实体。输入须已数字归一化。
    """
    left_runs = re.findall(r"\d+", left)
    right_runs = re.findall(r"\d+", right)
    if not left_runs or not right_runs or left_runs == right_runs:
        return False
    return re.sub(r"\d+", "#", left) == re.sub(r"\d+", "#", right)


def _entity_rows(canonical: CanonicalStore) -> list[sqlite3.Row]:
    return list(canonical.connection.execute(
        "SELECT id,qid,name,type,types_json,aliases_json,country,status,"
        "description,image,attributes_json,mention_count,ambiguous "
        "FROM canonical_entities"
    ))


def generate_candidates(
    canonical: CanonicalStore, min_similarity: float = 0.35,
    generic_keys_path: Path | None = None,
) -> list[dict]:
    """本地相似度生成候选对：同类型族 + 名称bigram Jaccard≥阈值 + 未被确定性层合并。

    性能（D-126/D-127）：每个实体的bigram集合只构建一次并缓存；QID/国别/编号/
    已判定四道闸门与Jaccard校验在枚举阶段内联完成。配对用PPJoin前缀过滤——
    任何Jaccard≥t的对子必共享至少一个"前缀bigram"（罕见bigram优先），因此只
    枚举前缀桶内的对子，热门大桶（如"军""部"）里的天文数字两两配对被整体跳过，
    候选集合与全量枚举完全一致（零漏网）。
    """
    rows = [
        row for row in _entity_rows(canonical)
        if not int(row["ambiguous"])
    ]  # R8：歧义孤儿（确定性层判定的线索冲突行）不参与消歧，避免被LLM并回
    generic = load_generic_keys(generic_keys_path)
    rows = [
        row for row in rows
        if normalize_name(row["name"]) not in generic
    ]  # R6：主名是通用词的实体（如"第1装甲旅级战斗队"）不参与消歧，避免被LLM并回
    family_of = {}
    name_of = {}
    digit_name_of: dict[int, str] = {}
    name_bigrams: dict[int, set[str]] = {}
    digit_bigrams: dict[int, set[str]] = {}
    index: dict[str, list[int]] = defaultdict(list)
    digit_index: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        family = row["type"].split("/")[0]
        family_of[row["id"]] = family
        norm = normalize_name(row["name"])
        name_of[row["id"]] = norm
        digit_name = norm.translate(_DIGIT_TRANSLATE)
        digit_name_of[row["id"]] = digit_name
        seen: set[str] = set()
        digit_seen: set[str] = set()
        for key in {row["name"], *json.loads(row["aliases_json"] or "[]")}:
            key = normalize_name(key)
            for bigram in _bigrams(key):
                if bigram not in seen:
                    seen.add(bigram)
                    index[bigram].append(row["id"])
            for bigram in _bigrams(key.translate(_DIGIT_TRANSLATE)):
                if bigram not in digit_seen:
                    digit_seen.add(bigram)
                    digit_index[bigram].append(row["id"])
        name_bigrams[row["id"]] = _bigrams(norm)
        digit_bigrams[row["id"]] = _bigrams(digit_name)
    judged = {
        (row["entity_a"], row["entity_b"])
        for row in _valid_verdicts(canonical, generic_keys_path)
    }
    info = {row["id"]: row for row in rows}
    # PPJoin前缀索引：按bigram频率升序（罕见优先）取前缀，前缀长度按阈值t推导
    freq: dict[str, int] = {g: len(ids) for g, ids in index.items()}
    digit_freq: dict[str, int] = {g: len(ids) for g, ids in digit_index.items()}
    prefix_index: dict[str, list[int]] = defaultdict(list)
    digit_prefix_index: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        rid = row["id"]
        bigrams = name_bigrams[rid]
        prefix_len = max(1, len(bigrams) - math.ceil(min_similarity * len(bigrams)) + 1)
        ordered = sorted(bigrams, key=lambda g: (freq.get(g, 0), g))[:prefix_len]
        for g in ordered:
            prefix_index[g].append(rid)
        d_bigrams = digit_bigrams[rid]
        d_prefix_len = max(
            1, len(d_bigrams) - math.ceil(min_similarity * len(d_bigrams)) + 1
        )
        d_ordered = sorted(
            d_bigrams, key=lambda g: (digit_freq.get(g, 0), g)
        )[:d_prefix_len]
        for g in d_ordered:
            digit_prefix_index[g].append(rid)
    candidates: list[tuple[int, int, float]] = []
    seen_pairs: set[tuple[int, int]] = set()
    total_buckets = len(prefix_index) + len(digit_prefix_index)
    bucket_no = 0
    last_bucket_update = 0.0
    for bucket in (prefix_index, digit_prefix_index):
        for ids in bucket.values():
            bucket_no += 1
            now = time.monotonic()
            if now - last_bucket_update >= 2:
                print(
                    f"\r索引 {bucket_no:,}/{total_buckets:,} 桶 ｜ "
                    f"已收 {len(candidates):,} 对",
                    end="", file=sys.stderr, flush=True,
                )
                last_bucket_update = now
            uniq = sorted(set(ids))
            for i in range(len(uniq)):
                for j in range(i + 1, len(uniq)):
                    left, right = uniq[i], uniq[j]
                    if family_of[left] != family_of[right]:
                        continue
                    left, right = min(left, right), max(left, right)
                    if (left, right) in seen_pairs or (left, right) in judged:
                        continue
                    seen_pairs.add((left, right))
                    a, b = info[left], info[right]
                    left_qid, right_qid = a["qid"], b["qid"]
                    if left_qid and right_qid and left_qid != right_qid:
                        continue
                    left_country, right_country = a["country"], b["country"]
                    if left_country and right_country and left_country != right_country:
                        continue
                    if _number_gate_blocks(
                        digit_name_of[left], digit_name_of[right]
                    ):
                        continue
                    if name_of[left] == name_of[right]:
                        continue
                    similarity = max(
                        _set_jaccard(name_bigrams[left], name_bigrams[right]),
                        _set_jaccard(digit_bigrams[left], digit_bigrams[right]),
                    )
                    if similarity < min_similarity:
                        continue
                    candidates.append((left, right, similarity))
    if total_buckets:
        print("\r" + " " * 70 + "\r", end="", file=sys.stderr, flush=True)
        print(
            f"索引完成：达标 {len(candidates):,} 对",
            file=sys.stderr, flush=True,
        )
    candidates.sort(key=lambda item: (-item[2], item[0], item[1]))
    out = []
    for left, right, similarity in candidates:
        a, b = info[left], info[right]
        out.append({
            "a": left, "b": right, "similarity": round(similarity, 3),
            "a_name": a["name"], "b_name": b["name"],
            "a_type": a["type"], "b_type": b["type"],
            "a_qid": a["qid"] or "", "b_qid": b["qid"] or "",
            "a_country": a["country"] or "", "b_country": b["country"] or "",
            "a_aliases": json.loads(a["aliases_json"] or "[]"),
            "b_aliases": json.loads(b["aliases_json"] or "[]"),
        })
    return out


def judge_candidates(
    client, candidates: list[dict], batch_size: int, workers: int = 4,
) -> list[dict]:
    """批量LLM判定；返回 [{"a","b","same","a_name","b_name"}]。

    单批失败丢弃该批（下次重跑重新判定）；LLM报出本批候选之外的对子一律
    丢弃（D-111：防止编造id造成错并）。批间无依赖，按workers并发发送
    （D-131：判定内容与串行一致，仅省墙钟；批内重试一次抗网络抖动）。
    """
    batches = [
        candidates[start:start + batch_size]
        for start in range(0, len(candidates), batch_size)
    ]
    if not batches:
        return []

    def warn_once(message: str) -> None:
        # 计数器在多线程worker里被读写，无锁时两个批次可能同时通过"<3"判断，
        # 打印出超过3条重复警告（并丢失计数）；锁把判断+打印+自增合成一步。
        with warning_lock:
            if warnings_shown[0] >= 3:
                return
            print("\r" + " " * 60 + "\r", end="", file=sys.stderr, flush=True)
            print(message, file=sys.stderr, flush=True)
            warnings_shown[0] += 1

    def judge_one(batch: list[dict]) -> list[dict]:
        valid_pairs = {
            (min(c["a"], c["b"]), max(c["a"], c["b"])): c for c in batch
        }
        payload = json.dumps(batch, ensure_ascii=False)
        for _attempt in range(2):  # 批内重试一次（客户端本身已重试3次/调用）
            try:
                response = client.chat_json(
                    DEDUP_TEMPLATE.replace("{{PAIRS}}", payload), "",
                )
                break
            except Exception as error:  # noqa: BLE001 - 判定失败降级，不阻断merge
                last_error = error
        else:
            warn_once(f"警告：疑似重复判定一批失败（{last_error}），该批留待下次重跑")
            return None
        pairs = response.get("pairs")
        if not isinstance(pairs, list):
            warn_once("警告：疑似重复判定响应缺少pairs数组，该批留待下次重跑")
            return None
        out: list[dict] = []
        for item in pairs:
            if (
                isinstance(item, dict)
                and isinstance(item.get("a"), int)
                and isinstance(item.get("b"), int)
                and isinstance(item.get("same"), bool)
            ):
                key = (min(item["a"], item["b"]), max(item["a"], item["b"]))
                candidate = valid_pairs.get(key)
                if candidate is None:
                    continue
                out.append(
                    {
                        "a": key[0], "b": key[1], "same": item["same"],
                        "a_name": candidate["a_name"],
                        "b_name": candidate["b_name"],
                    }
                )
        return out

    warnings_shown = [0]
    warning_lock = threading.Lock()
    verdicts: list[dict] = []
    failures = 0
    total = len(batches)
    pool_workers = min(total, max(1, workers))
    judge_started = time.monotonic()

    def eta_text(seconds: float) -> str:
        if seconds >= 60:
            minutes, secs = divmod(int(seconds), 60)
            return f"{minutes}分{secs:02d}秒"
        return f"{int(seconds)}秒"

    def show_progress(done: int) -> None:
        elapsed = time.monotonic() - judge_started
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (total - done) / rate if rate > 0 else 0.0
        print(
            f"\r进度 {done:,}/{total:,} 批 ｜ 已判 {len(verdicts):,} 对 ｜ "
            f"剩约 {eta_text(eta)}",
            end="", file=sys.stderr, flush=True,
        )

    if pool_workers == 1:
        for batch_no, batch in enumerate(batches, 1):
            result = judge_one(batch)
            if result is None:
                failures += 1
            else:
                verdicts.extend(result)
            show_progress(batch_no)
    else:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=pool_workers
        ) as pool:
            futures = [pool.submit(judge_one, batch) for batch in batches]
            done = 0
            last_update = 0.0
            for future in concurrent.futures.as_completed(futures):
                done += 1
                result = future.result()
                if result is None:
                    failures += 1
                else:
                    verdicts.extend(result)
                now = time.monotonic()
                if now - last_update >= 0.5 or done == total:
                    show_progress(done)
                    last_update = now
    print("\r" + " " * 70 + "\r", end="", file=sys.stderr, flush=True)
    failure_note = f"，失败 {failures} 批留待重跑" if failures else ""
    print(
        f"完成：判 {len(verdicts):,} 对{failure_note}",
        file=sys.stderr, flush=True,
    )
    return verdicts


def record_verdicts(canonical: CanonicalStore, verdicts: list[dict]) -> int:
    """落库判定；返回**真正新增**的行数。

    INSERT OR IGNORE 遇到已缓存的对子什么都不做，按attempts计数会把重复返回
    （同一对子被LLM在批内/跨批返回两次）算成新判定，使"剩余未判定"偏小；
    因此以 cursor.rowcount 为准。
    """
    recorded = 0
    names = {
        row["id"]: normalize_name(row["name"])
        for row in canonical.connection.execute(
            "SELECT id,name FROM canonical_entities"
        )
    }
    for verdict in verdicts:
        left, right = min(verdict["a"], verdict["b"]), max(verdict["a"], verdict["b"])
        a_name = (
            normalize_name(verdict["a_name"]) if verdict.get("a_name")
            else names.get(left)
        )
        b_name = (
            normalize_name(verdict["b_name"]) if verdict.get("b_name")
            else names.get(right)
        )
        if a_name is None or b_name is None:
            continue
        cursor = canonical.connection.execute(
            """INSERT OR IGNORE INTO dedup_pairs(entity_a,entity_b,same,judged_at,
               a_name,b_name) VALUES(?,?,?,?,?,?)""",
            (left, right, int(verdict["same"]), utc_now(), a_name, b_name),
        )
        recorded += max(0, cursor.rowcount)
    canonical.connection.commit()
    return recorded


def apply_merges(
    canonical: CanonicalStore, generic_keys_path: Path | None = None,
) -> int:
    """按缓存里 same=1 且名称仍匹配的判定合并canonical实体（并查集传递闭包），返回合并组数。"""
    pairs = [
        (row["entity_a"], row["entity_b"])
        for row in _valid_verdicts(canonical, generic_keys_path)
        if row["same"]
    ]
    parent: dict[int, int] = {}

    def find(node: int) -> int:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in pairs:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left
    groups: dict[int, list[int]] = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    remap: dict[int, int] = {}
    merged_groups = 0
    qids = {
        row["id"]: row["qid"]
        for row in canonical.connection.execute(
            "SELECT id,qid FROM canonical_entities"
        )
    }
    for members in groups.values():
        # 幸存者优先保留带QID的实体（D-144）：否则无QID的变体并掉有QID的
        # 主实体后，组会丢失QID/维基链接/代表图
        survivor = min(
            members, key=lambda node: (0 if qids.get(node) else 1, node)
        )
        for other in members:
            if other == survivor:
                continue
            remap[other] = survivor
            if _merge_pair(canonical, survivor, other):
                merged_groups += 1
    # 关系整体重建：先按remap重定向并合并source_count，再一次性回写（D-120）。
    # 不能逐行UPDATE：两个实体合并后其同向关系会叠成同一三元组，中途撞UNIQUE约束。
    connection = canonical.connection
    aggregated: dict[tuple[int, str, int], int] = {}
    for row in connection.execute(
        "SELECT head,relation,tail,source_count FROM canonical_relations"
    ):
        head = remap.get(row["head"], row["head"])
        tail = remap.get(row["tail"], row["tail"])
        if head == tail:
            continue
        key = (head, row["relation"], tail)
        aggregated[key] = aggregated.get(key, 0) + row["source_count"]
    connection.execute("DELETE FROM canonical_relations")
    connection.executemany(
        "INSERT INTO canonical_relations(head,relation,tail,source_count) "
        "VALUES(?,?,?,?)",
        [(head, relation, tail, count)
         for (head, relation, tail), count in aggregated.items()],
    )
    canonical.connection.commit()
    return merged_groups


def _merge_pair(canonical: CanonicalStore, survivor: int, other: int) -> bool:
    connection = canonical.connection
    keep = connection.execute(
        "SELECT * FROM canonical_entities WHERE id=?", (survivor,)
    ).fetchone()
    gone = connection.execute(
        "SELECT * FROM canonical_entities WHERE id=?", (other,)
    ).fetchone()
    if keep is None or gone is None:
        return False
    aliases = sorted({
        *json.loads(keep["aliases_json"] or "[]"),
        *json.loads(gone["aliases_json"] or "[]"),
        gone["name"],
    })
    attributes = dict(json.loads(gone["attributes_json"] or "{}"))
    attributes.update(json.loads(keep["attributes_json"] or "{}"))  # 幸存者优先
    description = keep["description"] or gone["description"]
    image = keep["image"] or gone["image"]
    connection.execute(
        """UPDATE canonical_entities SET aliases_json=?,attributes_json=?,
           description=?,image=?,mention_count=mention_count+?
           WHERE id=?""",
        (
            json.dumps(aliases, ensure_ascii=False),
            json.dumps(attributes, ensure_ascii=False),
            description, image, int(gone["mention_count"]), survivor,
        ),
    )
    # 关系重定向不在这里做：apply_merges统一按remap整体重建（D-120）
    connection.execute("DELETE FROM canonical_entities WHERE id=?", (other,))
    return True


def run_dedup(
    canonical: CanonicalStore, client, limit: int = DEFAULT_LIMIT,
    batch_size: int = DEFAULT_BATCH, min_similarity: float = 0.35,
    drain: bool = False, workers: int = 4,
    generic_keys_path: Path | None = None, judge: bool = True,
) -> dict[str, int]:
    """generate → judge → record → apply；已判定对子自动复用，不重复调用LLM。

    drain=True（D-130）：一次性判完当前门槛下全部未判定候选（判定期间不应用
    合并，候选id全程有效；全部判定后统一应用一次），适合"跑一次就完"。
    失败批照旧跳过，`剩余未判定`会如实反映。
    generic_keys_path：与阶段一同源的通用词清单（run.py 的 --generic-keys），
    候选生成与缓存判定复核共用，否则自定义清单只影响确定性层。
    judge=False（run.py 的 --no-dedup）：不调用LLM，但仍应用缓存判定——
    跳过判定不等于丢弃已付费的判定结果，否则图谱会退回到未合并状态。
    """
    print("== [2/3] 生成疑似重复候选（bigram+数字归一索引） ==", flush=True)
    full_candidates = generate_candidates(canonical, min_similarity, generic_keys_path)
    queue = full_candidates if drain else full_candidates[:limit]
    if len(queue) < len(full_candidates):
        print(
            f"送审上限：本轮只判前 {len(queue):,} 对（--no-drain）", flush=True,
        )
    verdicts: list[dict] = []
    calls = 0
    if queue and judge and client is not None:
        calls = math.ceil(len(queue) / batch_size)
        print(
            f"== [3/3] 消歧判定（{calls:,} 批 × {batch_size} 对，并发{workers}） ==",
            flush=True,
        )
        verdicts = judge_candidates(client, queue, batch_size, workers=workers)
    elif not judge:
        print("已跳过新判定（--no-dedup）：只应用已缓存判定", file=sys.stderr, flush=True)
    elif queue:
        print("无LLM客户端：跳过判定，仅应用已缓存判定", file=sys.stderr, flush=True)
    recorded = record_verdicts(canonical, verdicts)
    same_count = sum(1 for verdict in verdicts if verdict["same"])
    print("应用合并与关系重建…", flush=True)
    merged = apply_merges(canonical, generic_keys_path)
    return {
        "候选对": len(queue),
        "本次判定": recorded,
        "判同": same_count,
        "LLM调用": calls,
        "合并组": merged,
        "剩余未判定": len(full_candidates) - recorded,
    }
