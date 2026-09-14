from __future__ import annotations

"""kg_visualization/graph_data.py — 图构建与确定性全局力导向布局。

- overview：按度数自然取核心子图（默认前8000，不配平类型分布，见A47），坐标同样
  由服务端算一次并缓存（T-081/T-099）；
- full：全量关系图。**一个全局拓扑布局**（大道至简，D-150）：所有 degree>0
  的节点和全部关系交给同一个力导向算法（边吸引+网格桶斥力+弱gravity），
  坐标只由真实图拓扑决定——不按领域/国家分区、不拆连通分量、不设计任何
  组件形状。degree=0 的孤立节点不渲染进关系图（仍保留在库、统计、搜索、
  详情中，见 D-150）。

布局为确定性纯函数（固定种子）；计算结果按 (canonical库签名, 算法版本)
做内存+磁盘缓存（data/full_layout.json），也可用 `run.py layout` 离线
预计算。零第三方依赖（网格桶空间哈希近似，避免 O(N²) 斥力）。
"""

import hashlib
import json
import math
import random
from collections import Counter

from data_access import FAMILY_ORDER, KgReader, type_family

FAMILY_COLORS = {
    "组织": "#3B6FD8",
    "装备": "#B97836",
    "战术": "#718E45",
    "任务能力": "#8067C9",
    "战场环境": "#32988F",
    "其他": "#98A2B3",
}

MAX_OVERVIEW_NODES = 8000
MAX_NODE_LIMIT = 20000

# 全局力导向参数（Fruchterman-Reingold 风格 + 网格桶空间哈希；观感可在实测后微调）
LAYOUT_SEED = 20260820
FORCE_ITERATIONS = 45         # 迭代轮数（略少：保留更多有机不规则性，避免收敛成均匀网格）
FORCE_K = 88.0                # 理想边长（标准FR：f_rep=k²/d、f_att=d²/k，平衡边长=k）
FORCE_GRAVITY = 0.045         # 弱中心引力（防图无限发散；更弱=外围更舒展）
FORCE_MAX_DISP = 60.0         # 每轮最大位移（随冷却线性衰减）
FORCE_INIT_SPREAD = 1600.0    # 初始均匀散布半径
FORCE_EDGE_WEIGHT = True      # 边吸引按source_count温和加权（真实关系强度→社区聚团）
ALGORITHM_VERSION = "force-v4"  # 布局算法版本：参数/算法变更时递增，使缓存自动失效
# 载荷结构版本（T-081）：节点/边的**字段**变化时递增。递增只让"载荷缓存"失效、
# 坐标继续复用（一次请求内重建，约几秒），不会触发分钟级的力导向重算。
PAYLOAD_VERSION = 2
LAYOUT_CACHE_PATH = None      # 磁盘缓存路径（import后由包初始化，见 _cache_path()）

# full 布局内存缓存：只保留最近一份（单槽），签名变化后旧键自然弃用
_FULL_LAYOUT_CACHE: dict[tuple, dict] = {}
# 核心子图布局内存缓存（同样单槽）：{id: {"x":..,"y":..}}
_OVERVIEW_LAYOUT_CACHE: dict[tuple, dict] = {}
# 核心子图结果内存缓存（单槽）：避免每次切换视图重算全量度数统计
_OVERVIEW_GRAPH_CACHE: dict[tuple, dict] = {}


def _cache_path_for(kg_path_str: str, kind: str = "full") -> "object":
    """磁盘缓存文件：按库路径哈希派生，不同库互不覆盖（避免测试/临时库
    覆盖真实库缓存，D-150）。kind=full 为全量图布局，overview<limit> 为核心
    子图布局（T-081）。"""
    import pathlib
    digest = hashlib.sha1(kg_path_str.encode("utf-8")).hexdigest()[:12]
    return pathlib.Path(__file__).resolve().parent / "data" / \
        f"{kind}_layout_{digest}.json"


def node_size(degree: int) -> float:
    """节点半径按度数对数增长（6~22px），全图一致、可复现。

    普通节点大小接近一致，仅高degree节点略大（log压缩+D-150）。"""
    return round(6.0 + min(16.0, 3.0 * math.log1p(degree)), 1)


def edge_payload(row) -> dict:
    return {
        "id": row["id"], "source": row["head"], "target": row["tail"],
        "relation": row["relation"], "source_count": int(row["source_count"]),
    }


def force_layout(
    node_ids: list[int],
    relation_rows,
    degree: Counter,
    node_radius=None,
) -> dict[int, dict[str, float]]:
    """全局力导向布局（确定性、网格桶+桶质心近似斥力）。

    所有 degree>0 节点一次性参与同一布局：边吸引让关联节点靠近、空间哈希
    斥力避免堆叠（远桶用质心一次近似、近桶逐节点，避免O(N²)）、弱gravity
    防止发散。不拆分量、不分区、不设计形状（D-150）。
    """
    if node_radius is None:
        node_radius = node_size
    rng = random.Random(LAYOUT_SEED)
    count = len(node_ids)
    if count == 0:
        return {}
    index_of: dict[int, int] = {node_id: i for i, node_id in enumerate(node_ids)}
    # 初始位置：均匀随机散布（不环形、不分区）
    xs = [rng.uniform(-FORCE_INIT_SPREAD, FORCE_INIT_SPREAD) for _ in range(count)]
    ys = [rng.uniform(-FORCE_INIT_SPREAD, FORCE_INIT_SPREAD) for _ in range(count)]
    # 边列表（两端索引 + 温和权重：source_count高的关系吸引更强→社区聚团）
    edge_h: list[int] = []
    edge_t: list[int] = []
    edge_w: list[float] = []
    for rel in relation_rows:
        h = index_of.get(rel["head"])
        t = index_of.get(rel["tail"])
        if h is not None and t is not None:
            edge_h.append(h)
            edge_t.append(t)
            edge_w.append(
                1.0 if not FORCE_EDGE_WEIGHT
                else min(2.5, 1.0 + 0.6 * math.log1p(int(rel["source_count"] or 0)))
            )
    k = FORCE_K
    k2 = k * k  # 标准FR斥力系数
    temperature = FORCE_MAX_DISP
    cooling = temperature / FORCE_ITERATIONS
    # 纯逐节点斥力（D-156）：取消桶质心近似——质心把斥力方向量化到规则
    # 网格，形成蜂窝状规则间距/横竖排痕迹；每节点确定性斥力变异±15%
    # （打破FR均匀平衡间距，间距分布自然变宽）
    cell = 60.0
    repulse_var = [
        1.0 + 0.15 * (((node_ids[i] * 2654435761) % 2000) / 1000.0 - 1.0)
        for i in range(count)
    ]
    for _iteration in range(FORCE_ITERATIONS):
        # 网格桶（空间哈希；key编码为单整数避免元组开销）
        min_x = min(xs)
        min_y = min(ys)
        inv_cell = 1.0 / cell
        buckets: dict[int, list[int]] = {}
        for i in range(count):
            key = (int((xs[i] - min_x) * inv_cell) + 4096) * 8192 + \
                (int((ys[i] - min_y) * inv_cell) + 4096)
            buckets.setdefault(key, []).append(i)
        disp_x = [0.0] * count
        disp_y = [0.0] * count
        # 斥力：±1桶邻域逐节点（f_rep=k²/d，覆盖半径约90px≈1.6k）
        for i in range(count):
            cx = int((xs[i] - min_x) * inv_cell)
            cy = int((ys[i] - min_y) * inv_cell)
            fx = 0.0
            fy = 0.0
            rv = repulse_var[i]
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    members = buckets.get((gx + 4096) * 8192 + (gy + 4096))
                    if members is None:
                        continue
                    for j in members:
                        if j == i:
                            continue
                        dx = xs[i] - xs[j]
                        dy = ys[i] - ys[j]
                        d2 = dx * dx + dy * dy
                        if d2 < 1.0:
                            d2 = 1.0
                        d = math.sqrt(d2)
                        f = k2 / d * rv
                        fx += dx / d * f
                        fy += dy / d * f
            disp_x[i] += fx
            disp_y[i] += fy
        # 边吸引（FR弹簧：d²/k × 关系权重——强关系更短，社区聚团打破均匀环）
        for ei in range(len(edge_h)):
            h = edge_h[ei]
            t = edge_t[ei]
            dx = xs[h] - xs[t]
            dy = ys[h] - ys[t]
            d2 = dx * dx + dy * dy
            if d2 < 1.0:
                d2 = 1.0
            d = math.sqrt(d2)
            f = d2 / k * edge_w[ei]
            ux = dx / d
            uy = dy / d
            disp_x[h] -= ux * f
            disp_y[h] -= uy * f
            disp_x[t] += ux * f
            disp_y[t] += uy * f
        # gravity + 位移应用（按温度截断）
        for i in range(count):
            px = xs[i]
            py = ys[i]
            d = math.sqrt(px * px + py * py) or 1.0
            disp_x[i] -= px / d * FORCE_GRAVITY * d
            disp_y[i] -= py / d * FORCE_GRAVITY * d
            dx = disp_x[i]
            dy = disp_y[i]
            d = math.sqrt(dx * dx + dy * dy)
            if d > temperature:
                scale = temperature / d
                dx *= scale
                dy *= scale
            xs[i] += dx
            ys[i] += dy
        temperature -= cooling
    # 归一化：包围盒中心移到原点
    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    return {
        node_ids[i]: {"x": round(xs[i] - cx, 1), "y": round(ys[i] - cy, 1)}
        for i in range(count)
    }


def build_graph(reader: KgReader, mode: str = "overview", limit: int = MAX_OVERVIEW_NODES) -> dict:
    """构建图JSON。mode: overview（核心子图，无坐标）/ full（全量关系图，带坐标）。

    full 模式：只渲染 degree>0 的节点（孤立节点保留在库/统计/搜索/详情，
    见 D-150），坐标由全局力导向一次算好；结果按 (canonical库签名, 算法
    版本) 做内存+磁盘缓存，数据变化自动失效。
    """
    cached_positions: dict | None = None
    if mode == "full":
        reader._ensure_fresh()
        key = (str(reader.kg_path), reader._kg_sig, ALGORITHM_VERSION)
        cached = _FULL_LAYOUT_CACHE.get(key)
        if cached is not None:
            return cached
        disk = _load_disk_cache(reader, key)
        if disk is not None:
            graph, payload_version = disk
            if payload_version == PAYLOAD_VERSION:
                # 载荷结构也没变：直接复用整份结果（秒开）
                _FULL_LAYOUT_CACHE.clear()
                _FULL_LAYOUT_CACHE[key] = graph
                return graph
            # 只复用**坐标**，节点/边字段仍从库里重建（T-081）：布局是分钟级的，
            # 不能因为新增了一个字段（如 has_content）就整张重算；而旧缓存里的
            # payload 会把新字段吃掉，所以缓存只当"坐标表"用。
            cached_positions = {
                node["id"]: {"x": node["x"], "y": node["y"]}
                for node in graph.get("nodes", [])
                if node.get("x") is not None
            }
    if mode != "full":
        # 核心子图结果整体缓存（T-081）：构建一次要全量加载5万实体/6万关系
        # （约1s），缓存后切视图零等待（布局坐标另有自己的缓存）。
        reader._ensure_fresh()
        overview_key = (
            str(reader.kg_path), reader._kg_sig,
            max(1, min(int(limit), MAX_NODE_LIMIT)), ALGORITHM_VERSION,
        )
        memo = _OVERVIEW_GRAPH_CACHE.get(overview_key)
        if memo is not None:
            return memo
    entity_rows = reader.canonical_entities()
    relation_rows = reader.canonical_relations()
    content_flags = reader.content_flags()
    degree = Counter()
    for row in relation_rows:
        degree[row["head"]] += 1
        degree[row["tail"]] += 1

    def node_payload(row) -> dict:
        has_description, has_image = content_flags.get(row["id"], (False, False))
        payload = {
            "id": row["id"], "name": row["name"],
            "family": type_family(row["type"]), "type": row["type"],
            "country": row["country"], "status": row["status"],
            "degree": int(degree.get(row["id"], 0)),
            "mention_count": int(row["mention_count"]),
            "has_image": bool(row["image"]) or has_image,
            "has_description": has_description,
            # 资料完整度（T-081）：全量图里 42% 的入图实体既无简介也无图片，
            # 点开只有"暂无"占位；前端据此提供"仅有资料实体"筛选与提示。
            "has_content": has_description or bool(row["image"]) or has_image,
            # 视频/音频探测：采集阶段尚未接入（恒False），接入后自动生效
            "has_video": bool(reader._media_items(row["id"], "video")),
            "has_audio": bool(reader._media_items(row["id"], "audio")),
            "size": node_size(degree.get(row["id"], 0)),
        }
        return payload

    base = {
        "total_nodes": len(entity_rows),
        "total_edges": len(relation_rows),
    }
    if mode == "full":
        connected = [row for row in entity_rows if degree.get(row["id"], 0) > 0]
        isolated_count = len(entity_rows) - len(connected)
        # 复用磁盘坐标；出现缓存里没有的新实体时才退回完整力导向计算
        if cached_positions and all(row["id"] in cached_positions for row in connected):
            positions = cached_positions
        else:
            positions = force_layout(
                [row["id"] for row in connected], relation_rows, degree)
        result = {
            **base, "mode": "full",
            "isolated_count": isolated_count,
            "nodes": [
                {**node_payload(row), **positions[row["id"]]}
                for row in connected
            ],
            "edges": [edge_payload(row) for row in relation_rows],
        }
        _FULL_LAYOUT_CACHE.clear()
        _FULL_LAYOUT_CACHE[key] = result
        _save_disk_cache(reader, key, result)
        return result
    # overview（核心子图）：坐标同样走"服务端算一次+内存/磁盘缓存"（T-081）。
    # 之前核心图无坐标、由客户端跑G6 d3-force，2000节点实测首屏约6.5s（其中
    # 布局4.2s）；服务端本布局2000节点实测1.7s、8000节点实测18s（更慢但只在
    # 首次：坐标落盘后二次请求零等待），客户端只负责画（T-099：核心子图与全量图
    # 共用同一个自绘canvas引擎，不再走G6）。
    capped = max(1, min(int(limit), MAX_NODE_LIMIT))
    ranked = sorted(
        entity_rows,
        key=lambda row: (-degree.get(row["id"], 0), -row["mention_count"], row["id"]),
    )[:capped]
    selected = {row["id"] for row in ranked}
    sub_relations = [
        row for row in relation_rows
        if row["head"] in selected and row["tail"] in selected
    ]
    nodes = [node_payload(row) for row in ranked]
    positions = _overview_layout(reader, ranked, sub_relations, degree, capped)
    if positions is not None:
        for node in nodes:
            point = positions.get(node["id"])
            if point is not None:
                node["x"] = point["x"]
                node["y"] = point["y"]
    result = {
        **base, "mode": "overview", "limit": capped,
        "nodes": nodes,
        "edges": [edge_payload(row) for row in sub_relations],
    }
    _OVERVIEW_GRAPH_CACHE.clear()
    _OVERVIEW_GRAPH_CACHE[overview_key] = result
    return result


def _overview_layout(
    reader: KgReader, ranked: list, relations: list, degree: Counter, limit: int,
) -> dict | None:
    """核心子图坐标：内存缓存 → 磁盘缓存 → 现算并缓存（纯函数、固定种子可复现）。"""
    reader._ensure_fresh()
    key = (str(reader.kg_path), reader._kg_sig, f"{ALGORITHM_VERSION}-overview{limit}")
    kind = f"overview{limit}"
    cached = _OVERVIEW_LAYOUT_CACHE.get(key)
    if cached is not None:
        return cached
    disk = _load_disk_cache(reader, key, kind)
    if disk is not None:
        graph, _payload_version = disk
        positions = {
            node["id"]: {"x": node["x"], "y": node["y"]}
            for node in graph.get("nodes", [])
            if node.get("x") is not None
        }
        _store_overview_layout(key, positions)
        return positions
    positions = force_layout([row["id"] for row in ranked], relations, degree)
    _save_disk_cache(
        reader, key,
        {"nodes": [{"id": entity_id, "x": point["x"], "y": point["y"]}
                   for entity_id, point in positions.items()]},
        # 只有真实规模的核心图才落盘（默认8000）；测试/临时库常以 limit=600 等
        # 小图构建，门槛1000可避免在 data/ 里留下无意义的缓存文件
        kind, min_nodes=1000,
    )
    _store_overview_layout(key, positions)
    return positions


def _store_overview_layout(key: tuple, positions: dict) -> None:
    _OVERVIEW_LAYOUT_CACHE.clear()
    _OVERVIEW_LAYOUT_CACHE[key] = positions


def _load_disk_cache(reader: KgReader, key: tuple, kind: str = "full") -> tuple[dict, int] | None:
    """读磁盘缓存（签名+版本匹配才有效）。返回 (graph, 载荷结构版本)。"""
    try:
        payload = json.loads(
            _cache_path_for(str(key[0]), kind).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    payload_key = payload.get("key")
    # JSON序列化把签名tuple变list，比较前先转回tuple
    if not payload_key or (payload_key[0], tuple(payload_key[1]), payload_key[2]) != key:
        return None
    graph = payload.get("graph")
    if not isinstance(graph, dict) or "nodes" not in graph:
        return None
    return graph, int(payload.get("payload_version") or 0)


def _save_disk_cache(
    reader: KgReader, key: tuple, graph: dict,
    kind: str = "full", min_nodes: int = 30000,
) -> None:
    """写磁盘缓存（全量图约十几MB JSON，核心子图只存坐标）。"""
    if len(graph.get("nodes", [])) < min_nodes:
        # 小图不写磁盘缓存（测试/临时库避免残留缓存文件）
        return
    try:
        path = _cache_path_for(str(key[0]), kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(
            json.dumps(
                {"key": list(key), "payload_version": PAYLOAD_VERSION, "graph": graph},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)
        # 清理**同一个库、同一个kind**的旧缓存（算法版本/参数变化后旧文件不再命中，
        # 避免累积）。kind 里含 limit（overview8000 等），所以**不同 limit 的缓存
        # 互不干扰**——早先按 "overview*" 通配删除，会让一次 limit=2000 的请求
        # 把 overview8000 的布局缓存删掉，下一次 8000 请求就得重算十几秒（T-099）。
        # 只匹配当前库的哈希，否则会把别的库（如备份目录、临时库）的缓存一起删掉
        # （T-081 实测踩过）。
        digest = path.name.rsplit("_", 1)[-1]        # "<hash>.json"
        for old in path.parent.glob(f"{kind}_layout_{digest}"):
            if old.name != path.name:
                try:
                    old.unlink()
                except OSError:
                    pass
    except OSError:
        pass  # 磁盘不可写不影响在线计算路径
