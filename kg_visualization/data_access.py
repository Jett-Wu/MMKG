from __future__ import annotations

"""kg_visualization/data_access.py — 只读数据访问层。

所有对 kg.sqlite3、正文JSON、图片/媒体目录的读取与路径解析集中在本模块；
其余模块不直接写SQL或上游路径。对上游（crawler/kg_extraction）零耦合、零写入。

与 kg_extraction 保持一致的约定（同步修改时对照 kg_extraction/core.py 与
merge.py，见 DEVLOG D-082 的双份常量先例）：
- 5个类型族与25个二级分类的映射；
- 名称归一 normalize_name（NFKC+casefold+空白归一）。
"""

import csv
import json
import sqlite3
import sys
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

# 自包含交付（D-145）：kg_visualization 目录拷走即用，不依赖MMKG仓库其他目录。
# 默认数据全部落在包内 data/ 下（可从 kg_extraction/state、crawler/data/wiki
# 复制进来，见 data/README.md）。
ROOT = Path(__file__).resolve().parent
# 合并层（merge产出，可随时删了重建）与原始抽取层（extract产出）已分库（D-102）：
# 图数据读canonical库；关系/实体溯源与已抽取文章数读raw库。
DEFAULT_KG_PATH = ROOT / "data" / "kg_merged.sqlite3"
DEFAULT_RAW_KG_PATH = ROOT / "data" / "kg_extract.sqlite3"
DEFAULT_TEXT_DIR = ROOT / "data" / "text"
DEFAULT_IMG_DIR = ROOT / "data" / "img"
# 视频/音频尚未采集：目录约定仅为将来预留（crawler 落地后自动生效，见A47）。
DEFAULT_VIDEO_DIR = ROOT / "data" / "video"
DEFAULT_AUDIO_DIR = ROOT / "data" / "audio"

FAMILY_ORDER = ("组织", "装备", "战术", "任务能力", "战场环境")

_FAMILY_PREFIXES = (
    ("组织", "兵力与军事组织/"),
    ("装备", "武器装备/"),
    ("战术", "战略、条令与战术/"),
    ("任务能力", "军事任务与能力/"),
    ("战场环境", "战场环境/"),
)


def type_family(etype: str) -> str:
    """25个二级分类 → 5个类型族（与kg_extraction/core.py的type_family一致）。"""
    for family, prefix in _FAMILY_PREFIXES:
        if etype.startswith(prefix):
            return family
    return "其他"


def normalize_name(value: str) -> str:
    """与kg_extraction/merge.py的normalize_name一致。"""
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True)
class MediaItem:
    """统一媒体项。media_type: image/video/audio；local_path为相对媒体根目录路径。"""

    entity_id: int
    media_type: str
    local_path: str
    source_url: str | None = None
    caption: str | None = None
    license: str | None = None

    def to_dict(self, url_base: str = "/media/") -> dict:
        quoted = quote(self.local_path, safe="/")
        return {
            "entity_id": self.entity_id,
            "media_type": self.media_type,
            "local_path": self.local_path,
            "url": f"{url_base}{self.media_type}/{quoted}",
            "source_url": self.source_url,
            "caption": self.caption,
            "license": self.license,
        }


class KgReader:
    """只读访问 kg.sqlite3 与本地语料/媒体目录。"""

    def __init__(
        self,
        kg_path: str | Path = DEFAULT_KG_PATH,
        raw_kg_path: str | Path | None = None,
        text_dir: str | Path = DEFAULT_TEXT_DIR,
        img_dir: str | Path = DEFAULT_IMG_DIR,
        video_dir: str | Path = DEFAULT_VIDEO_DIR,
        audio_dir: str | Path = DEFAULT_AUDIO_DIR,
    ):
        self.kg_path = Path(kg_path)
        # 溯源/原始提及读raw库；未显式给出时回退到kg_path（兼容单库测试数据）
        self.raw_kg_path = Path(raw_kg_path) if raw_kg_path else self.kg_path
        self.text_dir = Path(text_dir)
        self.img_dir = Path(img_dir)
        self.video_dir = Path(video_dir)
        self.audio_dir = Path(audio_dir)
        # 只读连接：即使上游正在写入（WAL）也可安全并发读；
        # 数据库文件缺失时退化为内存空库，由check()诊断提示。
        # 连接按线程创建（ThreadingHTTPServer每请求一线程，sqlite连接不跨线程）。
        self._unavailable = not self.kg_path.is_file()
        self._raw_unavailable = not self.raw_kg_path.is_file()
        self._kg_sig = self._signature(self.kg_path)
        self._raw_sig = self._signature(self.raw_kg_path)
        self._thread_local = threading.local()
        self._image_meta = self._load_image_sources()
        # 惰性索引（首次需要时构建）
        self._canonical_index: dict[int, dict] | None = None
        self._entity_sources: dict[int, set[tuple[str, int]]] | None = None
        self._relation_sources: dict[tuple[int, str, int], set[tuple[str, int]]] | None = None
        self._degrees: dict[int, int] | None = None
        self._content_flags: dict[int, tuple[bool, bool]] | None = None
        self._search_rows: list[sqlite3.Row] | None = None
        self._article_cache: dict[str, dict] = {}

    @staticmethod
    def _signature(path: Path) -> tuple[int, int, int, int] | None:
        """库文件签名：主库 + 同目录 `-wal` 的 (mtime_ns, size)。

        只看主库的 (mtime, size) 会漏掉**只写在 WAL 里的提交**：按 README 推荐的
        "sqlite backup 复制到 data/" 覆盖库时，主库文件的大小与时间戳都可能原样不动，
        而新数据全在 `-wal` 里——此时运行中的服务会继续复用磁盘布局缓存，图谱停在
        旧规模（T-104 实测：`/api/stats` 已是 50,266 实体，全量图却仍是
        40,141 节点/61,220 关系的旧缓存；主库 26.72MB 未变、`-wal` 26.88MB 是新的）。
        没有 wal 时补 (0, 0)，保持"文件没变就命中缓存"的语义。
        """
        try:
            stat = path.stat()
        except OSError:
            return None
        try:
            wal = path.with_name(path.name + "-wal").stat()
            return (stat.st_mtime_ns, stat.st_size, wal.st_mtime_ns, wal.st_size)
        except OSError:
            return (stat.st_mtime_ns, stat.st_size, 0, 0)

    def _ensure_fresh(self) -> None:
        """库文件被上游merge/extract重建后，自动丢弃Python层惰性缓存与旧只读
        连接（D-140）：搜索/索引/度数等缓存必须随库文件变化失效，否则会出现
        "搜索列表旧名、详情新名"的错位。两个库**分别**失效（D-141）：raw库
        变化只关raw连接、清raw缓存，不再误杀kg库正在迭代的光标（曾导致
        portable构建中途"Cannot operate on a closed database"）。"""
        kg_sig = self._signature(self.kg_path)
        raw_sig = (kg_sig if self.raw_kg_path == self.kg_path
                   else self._signature(self.raw_kg_path))
        if (kg_sig, raw_sig) == (self._kg_sig, self._raw_sig):
            return
        kg_changed = kg_sig != self._kg_sig
        raw_changed = raw_sig != self._raw_sig
        if kg_changed:
            self._kg_sig = kg_sig
            self._unavailable = not self.kg_path.is_file()
            self._search_rows = None
            self._canonical_index = None
            self._degrees = None
            self._content_flags = None
            self._close_connection("connection")
        if raw_changed:
            self._raw_sig = raw_sig
            self._raw_unavailable = not self.raw_kg_path.is_file()
            self._entity_sources = None
            self._relation_sources = None
            self._close_connection("raw_connection")
        if kg_changed or raw_changed:
            self._article_cache.clear()

    def _db(self) -> sqlite3.Connection:
        """当前线程的只读连接（canonical库，惰性创建）。"""
        self._ensure_fresh()
        conn = getattr(self._thread_local, "connection", None)
        if conn is None:
            if self._unavailable:
                conn = sqlite3.connect(":memory:")
            else:
                uri = f"file:{self.kg_path.resolve().as_posix()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                conn.execute("PRAGMA query_only=ON")
            conn.row_factory = sqlite3.Row
            self._thread_local.connection = conn
        return conn

    def _raw_db(self) -> sqlite3.Connection:
        """当前线程的只读连接（raw库：entities/relations/extraction_runs，惰性创建）。"""
        self._ensure_fresh()
        conn = getattr(self._thread_local, "raw_connection", None)
        if conn is None:
            if self._raw_unavailable:
                conn = sqlite3.connect(":memory:")
            else:
                uri = f"file:{self.raw_kg_path.resolve().as_posix()}?mode=ro"
                conn = sqlite3.connect(uri, uri=True)
                conn.execute("PRAGMA query_only=ON")
            conn.row_factory = sqlite3.Row
            self._thread_local.raw_connection = conn
        return conn

    def _close_connection(self, attribute: str) -> None:
        """丢弃本线程的指定只读连接（下次访问重开），不触碰另一库的连接。"""
        conn = getattr(self._thread_local, attribute, None)
        if conn is not None:
            conn.close()
            setattr(self._thread_local, attribute, None)

    def close(self) -> None:
        for attribute in ("connection", "raw_connection"):
            self._close_connection(attribute)

    # ---------- 基础读取 ----------

    def canonical_entities(self) -> list[sqlite3.Row]:
        if self._unavailable:
            return []
        return list(self._db().execute(
            "SELECT id,qid,name,type,country,status,image,mention_count "
            "FROM canonical_entities ORDER BY id"
        ))

    def canonical_relations(self) -> list[sqlite3.Row]:
        if self._unavailable:
            return []
        return list(self._db().execute(
            "SELECT id,head,relation,tail,source_count "
            "FROM canonical_relations ORDER BY id"
        ))

    def has_canonical(self) -> bool:
        if self._unavailable:
            return False
        return int(self._db().execute(
            "SELECT COUNT(*) FROM canonical_entities"
        ).fetchone()[0]) > 0

    def content_flags(self) -> dict[int, tuple[bool, bool]]:
        """实体资料完整度：{id: (有简介, 有图片)}（T-081）。

        单独一条轻量SQL（只取布尔标记，不把5万条简介读进内存），随库签名失效。
        全量图/核心子图的节点要带 has_description/has_content 供前端筛选与"无资料"提示。
        """
        if self._unavailable:
            return {}
        if self._content_flags is None:
            rows = self._db().execute(
                "SELECT id, "
                "CASE WHEN description IS NOT NULL AND TRIM(description) <> '' "
                "THEN 1 ELSE 0 END AS has_desc, "
                "CASE WHEN image IS NOT NULL THEN 1 ELSE 0 END AS has_img "
                "FROM canonical_entities"
            )
            self._content_flags = {
                int(row["id"]): (bool(row["has_desc"]), bool(row["has_img"]))
                for row in rows
            }
        return self._content_flags

    # ---------- 统计 ----------

    def stats(self) -> dict:
        if self._unavailable:
            return {
                "has_canonical": False, "merged_entities": 0,
                "merged_relations": 0, "processed_articles": 0,
                "entities_with_image": 0, "isolated_entities": 0,
                "video_count": 0, "audio_count": 0,
                "by_family": {family: 0 for family in (*FAMILY_ORDER, "其他")},
                "by_type": {}, "by_relation": {},
            }
        merged = int(self._db().execute(
            "SELECT COUNT(*) FROM canonical_entities").fetchone()[0])
        merged_rel = int(self._db().execute(
            "SELECT COUNT(*) FROM canonical_relations").fetchone()[0])
        processed = int(self._raw_db().execute(
            "SELECT COUNT(*) FROM extraction_runs WHERE status='completed'"
        ).fetchone()[0])
        with_image = int(self._db().execute(
            "SELECT COUNT(*) FROM canonical_entities WHERE image IS NOT NULL"
        ).fetchone()[0])
        # 孤立实体（degree=0，不渲染进关系图但保留在库/统计/搜索/详情，D-150）
        isolated = max(0, merged - len(self._degree_map()))
        # 视频/音频数量：统计目录内媒体文件数（尚未采集时为0，接入后自动变化）
        video_count = sum(
            1 for p in self.video_dir.iterdir() if p.is_file()
        ) if self.video_dir.is_dir() else 0
        audio_count = sum(
            1 for p in self.audio_dir.iterdir() if p.is_file()
        ) if self.audio_dir.is_dir() else 0
        by_family: dict[str, int] = {family: 0 for family in FAMILY_ORDER}
        by_family["其他"] = 0
        by_type: dict[str, int] = {}
        for row in self._db().execute(
            "SELECT type,COUNT(*) AS n FROM canonical_entities GROUP BY type"
        ):
            by_type[row["type"]] = int(row["n"])
            by_family[type_family(row["type"])] += int(row["n"])
        by_relation: dict[str, int] = {}
        for row in self._db().execute(
            "SELECT relation,COUNT(*) AS n FROM canonical_relations "
            "GROUP BY relation ORDER BY n DESC"
        ):
            by_relation[row["relation"]] = int(row["n"])
        return {
            "has_canonical": merged > 0,
            "merged_entities": merged,
            "merged_relations": merged_rel,
            "processed_articles": processed,
            "entities_with_image": with_image,
            "isolated_entities": isolated,
            "video_count": video_count,
            "audio_count": audio_count,
            "by_family": by_family,
            "by_type": by_type,
            "by_relation": by_relation,
        }

    # ---------- 搜索 ----------

    def _load_search_rows(self) -> None:
        self._ensure_fresh()
        if self._search_rows is None:
            self._search_rows = list(self._db().execute(
                "SELECT id,qid,name,aliases_json,type,country,status,mention_count "
                "FROM canonical_entities"
            ))

    def search(self, query: str, limit: int = 30) -> list[dict]:
        if self._unavailable:
            return []
        needle = normalize_name(query)
        if not needle:
            return []
        self._load_search_rows()
        flags = self.content_flags()   # {id: (有简介, 有图片)}，T-081
        scored: list[tuple[int, int, dict]] = []
        for row in self._search_rows:
            name = row["name"]
            name_key = normalize_name(name)
            aliases = json.loads(row["aliases_json"] or "[]")
            if needle == name_key:
                score = 0
            elif needle in name_key:
                # 前缀与中部包含同档：避免"坦克xxx"整档挤掉"xxx坦克"
                score = 1
            elif any(needle in normalize_name(alias) for alias in aliases):
                score = 2
            else:
                continue
            has_desc, has_img = flags.get(int(row["id"]), (False, False))
            scored.append((score, -int(row["mention_count"]), row["id"], {
                "id": row["id"], "name": name, "qid": row["qid"],
                "type": row["type"], "family": type_family(row["type"]),
                "country": row["country"], "status": row["status"],
                "mention_count": int(row["mention_count"]),
                # 资料完整度（T-081）：搜索结果里直接标出"无资料"，
                # 避免用户点进去才发现是空壳实体。
                "has_content": has_desc or has_img,
            }))
        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in scored[:limit]]

    # ---------- 类名录检索（T-096：问答的"有哪些/同类"能力） ----------

    def class_members(self, keyword: str, country: str | None = None,
                      limit: int = 40) -> list[dict]:
        """按"类关键词"（如 步兵战车、主战坦克、合成旅）找同类实体（前 limit 个）。

        排序见 `_class_rows`。计数类问题请用 `class_size()` 取真实总数——
        名录是被 limit 截断的，拿条数当总数会答错（T-098 评测用例 10 实测）。
        """
        return self._class_rows(keyword, country)[:limit]

    def class_size(self, keyword: str, country: str | None = None,
                   min_score: int | None = None) -> int:
        """该类关键词在库中的**匹配总数**（与 class_members 同一套过滤口径）。

        min_score 可只数"名称直接命中"（≥80）的部分——图谱里番号常是分词式命名
        （合成第一二七旅），逐字命中会把它们算进来，因此"名称命中"比"总候选"更
        贴近用户心里的那个数（T-098）。
        """
        rows = self._class_rows(keyword, country)
        if min_score is None:
            return len(rows)
        return sum(1 for row in rows if row["score"] >= min_score)

    def _class_rows(self, keyword: str, country: str | None = None) -> list[dict]:
        """类关键词检索的完整实现（返回全部按相关度排序的候选）。

        为什么需要：问答里"某类装备有哪些型号""某类部队下辖什么"这类问题，
        大模型不可能预先报出图谱里的具体实体名，只能按**类别**检索。
        数据实测：类型词表很粗（武器装备只有8个二级类），但**简介/属性里带具体车型**
        （"步兵战车"命中167个实体：中国101/美国46）。

        命中强度分四档（实测噪声分布决定）：
          120 = 名称与关键词完全相同（类实体本身："合成旅"词条自带定义与上级关系）
          100 = 名称含关键词（最可靠：ZBD-04步兵战车、M2A2步兵战车）
           80 = 名称含关键词的全部字（"合成旅"→名字同时含"合成"与"旅"：154个）
           60 = 任意属性值含关键词（信息框"类型：步兵战车"）
           20 = 简介含关键词（弱：美国陆军/第1装甲师/联合防务工业都会命中）
        再用**强命中的类型前缀**过滤弱命中（丢掉"美国陆军"这类只在简介里提到该词的
        实体），最后按 分数→度数→提及次数 排序并附简介片段供模型判别。
        """
        if self._unavailable:
            return []
        kw = (keyword or "").strip()
        if len(kw) < 2:
            return []
        like = f"%{kw}%"
        name_like = f"%{kw}%"
        # 名称"逐字命中"：把关键词按字拆开，要求名称同时包含各字（"合成旅"→合成+旅）
        chars = [ch for ch in kw if ch.strip()]
        char_clauses = " AND ".join("name LIKE ?" for _ in chars)
        char_params = [f"%{ch}%" for ch in chars]
        sql = (
            "SELECT id,name,type,country,status,mention_count,description,"
            " CASE WHEN name = ? THEN 120 "
            "      WHEN name LIKE ? THEN 100 "
            f"     WHEN ({char_clauses}) THEN 80 "
            "     WHEN IFNULL(attributes_json,'') LIKE ? THEN 60 "
            "     WHEN IFNULL(description,'') LIKE ? THEN 20 ELSE 0 END AS score "
            "FROM canonical_entities "
            # 候选池必须包含"逐字命中"：图谱里部队番号常是分词式命名
            # （合成第一二七旅、重型合成第一一二旅），只匹配连续的"合成旅"
            # 会把它们整个漏掉（实测 154 → 105，T-098）。
            # 三个 OR 条件还要整体加括号，否则 AND country=? 只会约束最后一项
            # （SQL 的 AND 优先级高于 OR），国家过滤形同虚设（T-096 实测踩过）。
            "WHERE (name LIKE ? OR IFNULL(attributes_json,'') LIKE ? "
            f"   OR IFNULL(description,'') LIKE ? OR ({char_clauses}))"
        )
        params = [kw, name_like, *char_params, like, like,
                  like, like, like, *char_params]
        if country:
            sql += " AND country = ?"
            params.append(country)
        rows = self._db().execute(sql, params).fetchall()
        if not rows:
            return []
        # 强命中决定"该类别属于哪个类型前缀"，据此过滤弱命中噪声
        strong = [row for row in rows if row["score"] >= 80]
        if not strong:
            strong = [row for row in rows if row["score"] >= 60]
        prefixes = Counter(
            str(row["type"] or "").split("/")[0] for row in strong
        )
        dominant = prefixes.most_common(1)[0][0] if prefixes else None
        degrees = self._degree_map()
        kept: list[tuple[int, int, int, dict]] = []
        for row in rows:
            score = int(row["score"])
            if score < 60 and dominant is not None:
                # 弱命中必须与强命中同属一个一级领域，否则视为"只是提到过该词"
                if str(row["type"] or "").split("/")[0] != dominant:
                    continue
            snippet = " ".join((row["description"] or "").split())[:60]
            kept.append((
                -score, -int(degrees.get(row["id"], 0)), -int(row["mention_count"] or 0),
                {
                    "id": row["id"], "name": row["name"], "type": row["type"],
                    "family": type_family(row["type"]), "country": row["country"],
                    "status": row["status"], "score": score,
                    "mention_count": int(row["mention_count"] or 0),
                    "degree": int(degrees.get(row["id"], 0)),
                    "snippet": snippet,
                },
            ))
        kept.sort(key=lambda item: (item[0], item[1], item[2], item[3]["id"]))
        return [item[3] for item in kept]

    def relation_targets(self, entity_id: int, relation: str, direction: str,
                         limit: int = 40) -> list[dict]:
        """按方向取某类关系的对端实体（"下辖/上级/装备/研制"等聚合用）。

        direction='in'：对端 -relation→ 本实体（如"下辖单位"= 子单位 -隶属→ 本实体）
        direction='out'：本实体 -relation→ 对端（如"上级"= 本实体 -隶属→ 上级）
        """
        if self._unavailable:
            return []
        if direction == "out":
            sql = ("SELECT e.id,e.name,e.type,e.country, r.source_count "
                   "FROM canonical_relations r JOIN canonical_entities e ON e.id = r.tail "
                   "WHERE r.head = ? AND r.relation = ? ORDER BY r.source_count DESC, e.id LIMIT ?")
        else:
            sql = ("SELECT e.id,e.name,e.type,e.country, r.source_count "
                   "FROM canonical_relations r JOIN canonical_entities e ON e.id = r.head "
                   "WHERE r.tail = ? AND r.relation = ? ORDER BY r.source_count DESC, e.id LIMIT ?")
        return [
            {"id": row["id"], "name": row["name"], "type": row["type"],
             "country": row["country"], "source_count": int(row["source_count"] or 0)}
            for row in self._db().execute(sql, (entity_id, relation, limit))
        ]

    # ---------- 索引（来源/关系溯源，惰性构建） ----------

    def _build_indexes(self) -> None:
        """按merge.py口径（QID优先+名称/别名归一）把raw提及映射回canonical实体。"""
        self._ensure_fresh()
        key_to_ids: dict[str, set[int]] = {}
        qid_to_ids: dict[str, set[int]] = {}
        self._canonical_index = {}
        for row in self._db().execute(
            "SELECT id,qid,name,aliases_json FROM canonical_entities"
        ):
            aliases = json.loads(row["aliases_json"] or "[]")
            self._canonical_index[row["id"]] = {
                "name": row["name"], "aliases": aliases, "qid": row["qid"],
            }
            if row["qid"]:
                qid_to_ids.setdefault(row["qid"], set()).add(row["id"])
            for key in {normalize_name(name) for name in [row["name"], *aliases] if name}:
                key_to_ids.setdefault(key, set()).add(row["id"])
        entity_sources: dict[int, set[tuple[str, int]]] = {}
        for row in self._raw_db().execute(
            "SELECT qid,name,aliases_json,source_path,source_revision FROM entities"
        ):
            ids: set[int] = set()
            if row["qid"] and row["qid"] in qid_to_ids:
                ids |= qid_to_ids[row["qid"]]
            for key in {normalize_name(name)
                        for name in [row["name"], *json.loads(row["aliases_json"] or "[]")]
                        if name}:
                ids |= key_to_ids.get(key, set())
            source_path = sys.intern(row["source_path"])
            for entity_id in ids:
                entity_sources.setdefault(entity_id, set()).add(
                    (source_path, int(row["source_revision"]))
                )
        relation_sources: dict[tuple[int, str, int], set[tuple[str, int]]] = {}
        for row in self._raw_db().execute(
            "SELECT head,relation,tail,source_path,source_revision FROM relations"
        ):
            heads = key_to_ids.get(normalize_name(row["head"]), set())
            tails = key_to_ids.get(normalize_name(row["tail"]), set())
            if not heads or not tails:
                continue
            source_path = sys.intern(row["source_path"])
            for head in heads:
                for tail in tails:
                    relation_sources.setdefault(
                        (head, row["relation"], tail), set()
                    ).add((source_path, int(row["source_revision"])))
        self._entity_sources = entity_sources
        self._relation_sources = relation_sources

    def _degree_map(self) -> dict[int, int]:
        self._ensure_fresh()
        if self._degrees is None:
            degrees: dict[int, int] = {}
            for row in self.canonical_relations():
                degrees[row["head"]] = degrees.get(row["head"], 0) + 1
                degrees[row["tail"]] = degrees.get(row["tail"], 0) + 1
            self._degrees = degrees
        return self._degrees

    def _article_info(self, source_path: str) -> dict:
        """正文文件缺失/损坏时降级为文件名，不阻断详情展示。"""
        cached = self._article_cache.get(source_path)
        if cached is not None:
            return cached
        info: dict = {"title": Path(source_path).stem, "url": None, "revision": None}
        try:
            article = json.loads(Path(source_path).read_text(encoding="utf-8"))
            source = article.get("source")
            if isinstance(source, dict):
                title = source.get("article_title")
                if isinstance(title, str) and title.strip():
                    info["title"] = title.strip()
                url = source.get("url")
                if isinstance(url, str) and url.strip():
                    info["url"] = url.strip()
                revision = source.get("revision_id")
                if isinstance(revision, int):
                    info["revision"] = revision
        except (OSError, ValueError):
            pass
        self._article_cache[source_path] = info
        return info

    def _sources_for(self, source_set: set[tuple[str, int]]) -> list[dict]:
        """同一来源文章去重（保留首个revision），按标题排序。"""
        by_path: dict[str, int] = {}
        for source_path, revision in source_set:
            by_path.setdefault(source_path, revision)
        items = []
        for source_path, revision in sorted(by_path.items()):
            info = self._article_info(source_path)
            items.append({
                "title": info["title"], "url": info["url"], "revision": revision,
            })
        return sorted(items, key=lambda item: item["title"])

    # ---------- 实体详情 ----------

    def entity_detail(self, entity_id: int) -> dict | None:
        if self._unavailable:
            return None
        row = self._db().execute(
            "SELECT id,qid,name,type,types_json,aliases_json,country,status,"
            "description,image,attributes_json,mention_count "
            "FROM canonical_entities WHERE id=?", (entity_id,)
        ).fetchone()
        if row is None:
            return None
        degrees = self._degree_map()
        neighbors = []
        for rel in self._db().execute(
            "SELECT id,head,relation,tail,source_count "
            "FROM canonical_relations WHERE head=? OR tail=? ORDER BY relation",
            (entity_id, entity_id),
        ):
            direction = "out" if rel["head"] == entity_id else "in"
            other_id = rel["tail"] if direction == "out" else rel["head"]
            other = self._db().execute(
                "SELECT id,name,type,country,status,image,mention_count "
                "FROM canonical_entities WHERE id=?", (other_id,)
            ).fetchone()
            if other is None:
                continue
            neighbors.append({
                "relation_id": rel["id"], "id": other["id"], "name": other["name"],
                "family": type_family(other["type"]), "type": other["type"],
                "country": other["country"], "status": other["status"],
                "relation": rel["relation"], "direction": direction,
                "source_count": int(rel["source_count"]),
                "degree": int(degrees.get(other["id"], 0)),
                "mention_count": int(other["mention_count"]),
                "has_image": bool(other["image"]),
            })
        if self._entity_sources is None:
            self._build_indexes()
        source_set = self._entity_sources.get(entity_id, set())
        image_item = self._image_item(row)
        description = row["description"]
        return {
            "id": row["id"], "qid": row["qid"], "name": row["name"],
            "type": row["type"], "family": type_family(row["type"]),
            "types": json.loads(row["types_json"] or "[]"),
            "aliases": json.loads(row["aliases_json"] or "[]"),
            "country": row["country"], "status": row["status"],
            "description": description,
            "attributes": json.loads(row["attributes_json"] or "{}"),
            "mention_count": int(row["mention_count"]),
            "degree": int(degrees.get(entity_id, 0)),
            "image": image_item,
            "video": self._media_items(entity_id, "video"),
            "audio": self._media_items(entity_id, "audio"),
            "sources": self._sources_for(source_set),
            "neighbors": neighbors,
            # 资料完整度（T-081）：抽屉据此把"只有关系数据"的实体讲清楚，
            # 而不是堆四行"暂无"占位。
            "has_description": bool((description or "").strip()),
            "has_content": bool((description or "").strip()) or image_item is not None,
        }

    def relation_sources(self, head_id: int, relation: str, tail_id: int) -> list[dict]:
        if self._unavailable:
            return []
        if self._relation_sources is None:
            self._build_indexes()
        source_set = self._relation_sources.get((head_id, relation, tail_id), set())
        return self._sources_for(source_set)

    # ---------- 媒体 ----------

    def _load_image_sources(self) -> dict[str, dict]:
        csv_path = self.img_dir / "image_sources.csv"
        meta: dict[str, dict] = {}
        if not csv_path.is_file():
            return meta
        try:
            with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    local = (row.get("local_file") or "").strip()
                    if not local:
                        continue
                    meta[Path(local).name] = {
                        "image_url": (row.get("image_url") or "").strip() or None,
                        "caption": (row.get("caption") or "").strip() or None,
                        "license": (row.get("license") or "").strip() or None,
                    }
        except (OSError, csv.Error):
            return {}
        return meta

    def _image_item(self, row: sqlite3.Row) -> dict | None:
        raw = row["image"]
        if not raw:
            return None
        rel = self._image_rel_path(raw)
        if rel is None:
            return None
        meta = self._image_meta.get(Path(raw).name, {})
        return MediaItem(
            row["id"], "image", rel,
            meta.get("image_url"), meta.get("caption"), meta.get("license"),
        ).to_dict()

    def _image_rel_path(self, raw: str) -> str | None:
        path = Path(raw)
        try:
            rel = path.resolve().relative_to(self.img_dir.resolve())
            return rel.as_posix()
        except (OSError, ValueError):
            # 老数据可能存相对路径或目录迁移过：按文件名在img根下回退查找
            if path.name and (self.img_dir / path.name).is_file():
                return path.name
            return None

    def _media_items(self, entity_id: int, media_type: str) -> list[dict]:
        """视频/音频预留：采集阶段尚未接入，恒返回空列表。

        约定（供未来crawler落地时对照，勿硬编码）：媒体文件放在
        video/audio目录下，来源清单仿image_sources.csv（local_file, entity,
        qid, source_url, caption, license）；可视化按QID/名称探测到即自动显示。
        """
        return []

    def resolve_media_path(self, media_type: str, rel: str) -> Path | None:
        """路径安全解析：仅允许媒体根目录内的现存文件（防目录穿越）。"""
        roots = {"image": self.img_dir, "video": self.video_dir, "audio": self.audio_dir}
        root = roots.get(media_type)
        if root is None:
            return None
        try:
            candidate = (root / rel).resolve()
            candidate.relative_to(root.resolve())
        except (OSError, ValueError):
            return None
        return candidate if candidate.is_file() else None

    # ---------- 诊断 ----------

    def check(self) -> dict:
        stats = self.stats()
        missing_images = 0
        images_on_disk = 0
        orphans = 0
        with_sources = 0
        if self.has_canonical():
            # 孤立实体用度数映射统计（O(N+E)），不用NOT EXISTS子查询——
            # 合并库没有head/tail索引，45K实体下NOT EXISTS要全表扫描约130秒
            degrees = self._degree_map()
            if self._entity_sources is None:
                self._build_indexes()
            for row in self.canonical_entities():
                if row["image"]:
                    if self._image_rel_path(row["image"]) is not None:
                        images_on_disk += 1
                    else:
                        missing_images += 1
                if degrees.get(row["id"], 0) == 0:
                    orphans += 1
                if row["id"] in self._entity_sources:
                    with_sources += 1
        return {
            "kg_db": str(self.kg_path),
            "kg_db_exists": self.kg_path.is_file(),
            "raw_kg_db": str(self.raw_kg_path),
            "raw_kg_db_exists": self.raw_kg_path.is_file(),
            "has_canonical": stats["has_canonical"],
            "merged_entities": stats["merged_entities"],
            "merged_relations": stats["merged_relations"],
            "processed_articles": stats["processed_articles"],
            "entities_with_image": stats["entities_with_image"],
            "images_on_disk": images_on_disk,
            "images_missing_on_disk": missing_images,
            "orphan_entities": orphans,
            "entities_with_sources": with_sources,
            "video_dir_present": self.video_dir.is_dir(),
            "audio_dir_present": self.audio_dir.is_dir(),
        }
