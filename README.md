# MMKG 某领域知识图谱

MMKG 用 DeepSeek 从中英文维基百科词条中抽取实体与关系，构建可在本地浏览和检索的知识图谱。

仓库附带 4,400 篇词条正文和 3,747 张图片。现有图谱包含 **50,266 个节点和 61,767 条关系**。

## 浏览图谱

在仓库根目录用 Python 3.11 或更高版本启动本地服务。

```sh
python kg_visualization/run.py serve --open --img crawler/data/wiki/img
```

浏览器会打开 `http://127.0.0.1:8000`。可以在全量图谱和核心子图之间切换，也可以按名称或别名查找实体。点开节点能看到简介和图片，切到“邻居视图”可浏览相邻实体。

要使用右下角的图谱问答，把根目录的 [`.env.example`](.env.example) 复制为 `.env`，填入 `DEEPSEEK_API_KEY`。词条发现和实体抽取也使用这个密钥。

## 更新与导出

仓库里的种子词表已扩充到第 3 轮。`--max-rounds` 指累计轮数，上限设为 4 可继续采集第 4 轮，再逐篇抽取并合并新数据。

```sh
python crawler/run.py grow --max-rounds 4
python kg_extraction/run.py extract
python kg_extraction/run.py merge
```

合并结果保存在 `kg_extraction/state/kg_merged.sqlite3`。用 `python kg_extraction/run.py stats` 查看图谱统计，用 `python kg_extraction/run.py export` 导出 `entities.csv` 和 `relations.csv`。

网页默认读取 `kg_visualization/data/` 下的数据库。加载新图谱和导出离线页面的方法见[可视化说明](kg_visualization/README.md)。
