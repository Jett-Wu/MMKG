# kg_visualization — MMKG 知识图谱可视化门户

只读的本地浏览、检索、溯源与问答门户（不修改任何上游数据）。零第三方 Python 依赖（Python 3.11+），前端为 vendored 的 G6 v5.1.1（`web/vendor/g6.min.js`，离线可用，只用于邻居视图这种小图），**全量图谱与核心子图共用自研 canvas 渲染器** `web/litegraph.js`。

**自包含交付**：整个 `kg_visualization` 文件夹拷走即可运行，不依赖 MMKG 项目其它代码；数据全部放在 `data/` 目录（准备方法见下文"快速开始"）。

## 快速开始

1. 数据就位：把 `kg_merged.sqlite3` 与 `kg_extract.sqlite3` 从 `kg_extraction/state/` 复制到 `data/`（推荐 sqlite 备份方式，自动合并 WAL）；实体图片用 `run.py copy-images` 按需复制；视频/音频放入 `data/video|audio` 后自动生效。更新库时先删旧库再重拷，服务器运行中重拷后门户会自动检测库变化并刷新缓存，无需重启。
   > 库变更检测同时看主库与同目录的 `-wal`（T-104）：用 sqlite backup 覆盖时主库文件的大小/时间戳可能原样不动、新数据全在 WAL 里，只看主库会继续复用旧布局缓存。另外 `*.sqlite3-wal` 不入库——**交付或提交前先 `PRAGMA wal_checkpoint(TRUNCATE)` 把数据落回主库文件**，否则别人拿到的是旧库。

```python
import sqlite3
src = sqlite3.connect(r"kg_extraction\state\kg_merged.sqlite3")
dst = sqlite3.connect(r"kg_visualization\data\kg_merged.sqlite3")
with dst:
    src.backup(dst)
dst.close(); src.close()
```

2. 启动：

```powershell
python run.py check                 # 诊断数据完整性
python run.py layout                # （可选）预计算全量图与核心子图布局，前端打开零等待
python run.py serve --open          # 打开门户（默认 http://127.0.0.1:8000）
```

`data/full_layout_*.json`（全量图）与 `data/overview<limit>_layout_*.json`（核心子图，如
`overview8000_layout_*.json`）是布局坐标缓存，可随时删除并由 `run.py layout` 重算；
不同 `limit` 的缓存各自独立，互不覆盖。

## 命令

```powershell
python run.py serve [--port 8000] [--open]                  # 本地Web门户（只绑127.0.0.1）
python run.py check                                        # 数据/媒体/溯源诊断
python run.py copy-images [--src 源图片目录] [--out data/img]  # 按merge结果复制实体图片
python run.py layout                                       # 预计算全量图与核心子图力导向布局（写磁盘缓存）
python run.py build [--mode portable|single] [--limit 600] # 静态导出（离线演示版）
```

各命令均可用 `--kg/--raw-kg/--text/--img` 覆盖默认路径（默认指向包内 `data/`）。

## 页面功能

- **统计卡片**：实体/关系/图片/视频/音频数量。口径随视图：全量图且未动筛选芯片时显示**库口径**
  （含 8,089 个未入图的孤立实体），切到核心子图/邻居视图或动过筛选芯片后显示**当前视图规模**；
  芯片筛选只改变可见性，不会改动卡片上的数字（"当前在画面里有多少"由芯片与图本身体现）。
- **全量图谱**（默认）：4.2 万节点全局力导向布局（服务端预计算，位置只由关系决定、颜色按五领域区分）；节点按各自阈值随缩放逐个淡入出现，坐标固定不变；标签按视口网格取各格度数最高者分级显示；8,089 个无关系实体不渲染进图，但保留在统计、搜索与详情中。
- **核心子图**（按度数取前 8000，与全量图**同一套度数次级显示**：默认画度数最高的一批、放大逐个显现）/ **邻居视图**（选中实体后可选）与**全量图谱**构成三种视图。
- **搜索与筛选**：按名称或别名（含简繁与中英文）搜索定位实体；按五领域、14 种关系、国别、状态筛选，点击"重置筛选"一键恢复。
- **实体详情抽屉**：类型/国别/状态/简介/属性键值表/代表图片/邻居关系/来源文章；每条关系可溯源到固定版本链接。点击实体时高亮其一跳邻居与相关边，并把该局部网络平滑聚焦到画布可视区中心。
- **图谱问答**：右下角"问"按钮打开聊天面板（仅 serve 模式，静态导出隐藏）。
- **失败可见**：详情/来源/取数/问答任一接口失败都会给中文提示（网络类错误提示去启动服务），
  切视图失败会退回上一个视图而不是留下错位的单选钮与永久"加载中"。

## 图谱问答（LLM）

需要 `DEEPSEEK_API_KEY`，读取顺序：环境变量 → `kg_visualization/.env` → 上级目录 `.env`（密钥只放 `.env` 或环境变量，不写 config.toml 或代码；仓库根有 `.env.example` 模板，`.env` 本身不入库）。两段式链路：LLM 从问题识别实体提及 → 程序从图谱检索装配资料 → LLM 仅依据图谱资料流式回答（不足明说、不编造），答案中【实体名】可点击跳详情、`[n]` 标注来源文章。

## API 一览（serve 模式）

| 路径 | 说明 |
|---|---|
| `/api/stats` | 统计（实体/关系/类型分布/图片/孤立实体/音视频数量） |
| `/api/graph?mode=overview`（默认度数前8000，可加 `&limit=N`）/ `mode=full` | 图数据（两者都带布局坐标） |
| `/api/search?q=&limit=100` | 名称/别名子串搜索（精确优先，前缀与包含同级） |
| `/api/entity/{id}` | 实体详情 + 邻居 + 来源文章 + 媒体 |
| `/api/relation/sources?head=&tail=&relation=` | 关系来源文章列表 |
| `POST /api/qa` `{question}` | 图谱问答（SSE 流式） |
| `/media/image\|video\|audio/{相对路径}` | 媒体文件（根目录内校验、防目录穿越） |

## 目录结构

```text
kg_visualization/
├── run.py            # CLI入口（serve/check/copy-images/layout/build）
├── data_access.py    # 唯一数据访问层（只读SQLite、媒体路径安全、库变更自动刷新缓存）
├── graph_data.py     # 图构建 + 全局力导向布局（离线预计算 + 磁盘缓存）
├── qa.py             # 图谱问答（DeepSeek客户端 + 检索装配 + SSE）
├── server.py         # 标准库HTTP服务与路由
├── build.py          # portable目录 / single单文件 双档静态导出
├── copy_images.py    # 按merge引用复制实体图片
├── prompts.md        # 问答提示词
└── web/              # 前端：index.html / app.js / litegraph.js / style.css / vendor/g6.min.js
```

## 维护提示

- 配色在 `app.js` 顶部 `FAMILY_COLORS`/`RELATION_COLORS`；力导向参数在 `graph_data.py` 顶部（改后需重跑 `run.py layout`）；连续显示与标签参数（REVEAL_*、LABEL_*、HIT_CELL、MAX_SCREEN_R）在 `litegraph.js` 顶部常量区；美观调整只动这几处和 `style.css`。
- G6 v5.1.1 实测坑位：①不要显式传 `renderer:'canvas'/'svg'`（走坏路径）；②节点/边元素 id 必须全局唯一（代码用 `node-`/`edge-` 前缀）；③不要用 `autoFit` 配 d3-force 异步布局（视野 NaN），用 render 后 + `afterlayout` 事件里 `fitView()`；④销毁图前先 `stopLayout()`；⑤`zoomTo(zoom, origin)` 的 origin 语义不可靠，缩放锚定用经验公式 `zoomTo(z)` 后 `translateBy([(C-A)*z], false)`（C 为 `getViewportCenter()`）；⑥动态改节点样式用 `updateNodeData([{id, style}])`（v5 数组签名）；⑦**规模红线**：G6 每节点/边一个显示对象，`@antv/g` 每次渲染都要 `syncHierarchy` 遍历整棵显示对象树（脏矩形渲染默认关闭），代价随元素数线性增长——实测 200 节点 6.1ms/帧（无感）、**2000 节点/6662 边空闲就 18.2ms/帧**，8000 节点按线性外推不可用。所以"服务端已给坐标"的图（全量、核心子图）一律走 `litegraph.js`，G6 只画邻居视图这种几十个节点的小图（T-099）。
- 引擎分派只有一条规则：**数据带坐标（`mode` 为 `full`/`overview`）→ 自绘引擎**，无坐标（邻居视图）→ G6 现场力导；两张坐标图共用**同一条** Zoom+degree 渐进显示曲线（全量图与核心子图不得各自开特例：核心子图曾试过"全显8000个"，默认视图一次画满6703个、近邻间距中位数仅5.2世界单位 ⇒ 93.6%的节点互相压住，比全量图更糊，T-100 已撤销）。
- 问答提示词在 `prompts.md` 两小节，口径收紧与拒答话术只改这里（`test_qa.py` 有合规句断言锁定）。

## 已知限制

- 实体/关系溯源按"QID+名称/别名匹配"反查原始提及（与 merge 口径一致，个别跨链别名成员可能不列出）。
- single 单文件导出只含核心子图与少量缩略图（演示用途），完整交付用 portable。
