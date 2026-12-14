# Mini-RAG：本地大模型法规问答系统

一个**完全跑在本机**的 RAG 系统：Ollama 本地模型 + Chroma 向量库 + 多知识库路由 + 向量/关键词混合检索。不依赖任何云端 API，数据不出本机。

> 面向公安法规咨询场景：6 部现行有效法规、24.4 万字、590 个向量分块；回答强制标注条文出处；端到端延迟 3.9s（RTX 5060 8GB 笔记本显卡）。

![界面截图](docs/screenshot.png)

左侧控制台可实时切换路由策略、召回条数、混合检索开关；回答附引用编号与来源卡片（文件、知识库、融合分数）。

## 关键指标（均为实测，可复现）

| 指标 | 数值 | 复现方式 |
|---|---|---|
| 语料规模 | 6 部法规 / 244,353 字 / 590 块 | `python -m scripts.build_index` |
| 端到端延迟 | 3.9s（规则路由）/ 4.9s（LLM 路由） | `POST /ask` 返回的 `latency_ms` |
| 检索 Recall@4 | 纯向量 89.4% → 混合检索 91.5% | `python -m scripts.evaluate` |
| 精确条文查询 Recall@4 | 62.5% → **75.0%（+12.5pp）**，MRR 0.438→0.573 | 同上，按查询类型分组 |

## 设计取舍：为什么这么做

| 问题 | 做法 | 实测结论 |
|---|---|---|
| 知识分散在多个库，不知该查哪个 | LLM 分类路由 + 关键词规则路由双策略 | LLM 路由更准但多 4s；规则路由需维护关键词表，且易被"多久/怎么"等泛词误判 |
| 纯向量对条文编号不敏感 | 向量 + BM25 全库打分 + 加权 RRF 融合 | **BM25 必须扫全库**（早期只在向量候选内重排，导致向量没召回的条文永远进不来）；权重 1.0 反而掉点，0.5 才转正 |
| 小模型容易编造 | 强制引用标注 + "资料未提及"约束 | 答案可逐句回溯到原文块 |
| 本地推理慢 | 定位到 localhost→IPv6 回退，改绑 127.0.0.1；上下文 8192→4096；模型常驻 | 12.4s → 3.9s（-69%），其中 IPv6 回退每次调用白等 3s |

## 系统架构

```
用户问题
   │
   ├─► 路由层 router.py
   │     ├─ 规则路由（关键词表，零成本，~40ms）
   │     └─ LLM 路由（qwen2.5:7b 分类，返回 JSON 知识库列表）
   │     路由前过滤空知识库；异常时回退全部非空库
   │
   ├─► 检索层 retriever.py
   │     ├─ 向量路：bge-m3 embedding + Chroma cosine（候选 30）
   │     ├─ 关键词路：BM25 全库打分（590 块内存计算）
   │     └─ 加权 RRF 融合（关键词权重 0.5）
   │
   ├─► 编排层 pipeline.py
   │     ├─ 拼装带来源标注的上下文（受 MAX_CONTEXT_CHARS 限制）
   │     └─ 生成约束 prompt：只依据资料作答、强制引用、缺依据要说"未提及"
   │
   └─► 生成层 llm.py（Ollama / qwen2.5:7b）
         └─► 回答 + 来源列表 + 路由结果 + 耗时
```

## 目录结构

```
mini-rag/
├── app/
│   ├── config.py        # 全局配置（.env 驱动）
│   ├── llm.py           # 模型工厂（chat / embedding，含 keep_alive、num_ctx）
│   ├── store.py         # 向量库：每个知识库一个 collection；全库取块 + 缓存
│   ├── ingest.py        # 入库：切分 → 向量化 → 写入；文件级增量更新 + 残留清理
│   ├── router.py        # 路由：规则 / LLM，仅在有内容的库中选择
│   ├── retriever.py     # 检索：向量 + BM25 + 加权 RRF
│   ├── pipeline.py      # 编排：端到端问答
│   └── api.py           # 服务：FastAPI + 静态前端
├── web/index.html       # 单文件前端（无构建），可调路由/TopK/混合检索开关
├── scripts/
│   ├── fetch_corpus.py  # 从政府网站抓取法规全文（带来源/版本/日期标注）
│   ├── build_index.py   # 建索引（增量）
│   └── evaluate.py      # 检索评测（Recall@K / MRR）
├── data/
│   ├── raw/laws/        # 法规语料（Markdown，文件头带来源与版本）
│   ├── eval/qa_set.json # 47 条评测集（39 语义型 + 8 精确条文型）
│   └── chroma/          # 向量库（不入库，可重建）
├── docs/
│   ├── screenshot.png   # 界面截图
│   └── dify/README.md   # Dify 对照环境配置与技巧
├── tests/test_core.py   # 纯函数单元测试（7 项，不依赖模型）
├── Dockerfile
└── docker-compose.yml
```

## 快速开始

前置：[Ollama](https://ollama.com) 已安装，并拉取模型：

```bash
ollama pull qwen2.5:7b
ollama pull bge-m3
```

本地运行：

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows；macOS/Linux 用 source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Windows；macOS/Linux 用 cp

python -m scripts.build_index     # 入库（可重复执行，同名文件自动覆盖）
uvicorn app.api:app --port 8000
```

打开 <http://127.0.0.1:8000> 使用前端界面，或 <http://127.0.0.1:8000/docs> 在线调试接口。

Docker 运行：

```bash
docker compose up -d --build
docker compose exec api python -m scripts.build_index   # 首次需建索引
```

> 容器内通过 `host.docker.internal:11434` 访问宿主机 Ollama（compose 已配 `extra_hosts`）。

## 接口示例

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"结伙殴打他人怎么处罚？","router_strategy":"rule","top_k":4,"use_keyword":true}'
```

```json
{
  "question": "结伙殴打他人怎么处罚？",
  "answer": "结伙殴打他人的，处十日以上十五日以下拘留，并处一千元以上二千元以下罚款 [3]。",
  "routed_kbs": ["laws"],
  "sources": [{"index": 3, "kb": "laws", "source": "laws/治安管理处罚法-2026.md", "score": 0.0325}],
  "latency_ms": 3862
}
```

## 评测方法

`scripts/evaluate.py` 的判定标准是**可复核的机械判定**，不依赖人工打分：

- 评测项 = 问题 + 期望来源文件 + 答案关键词（如"结伙殴打"）
- 命中 = TopK 返回块中存在「来源文件匹配 且 文本含该关键词」的块
- 指标：Recall@1 / Recall@4 / MRR@4

```bash
python -m scripts.evaluate            # 默认 TopK=4
```

结果（n=47，TopK=4）：

| 配置 | Recall@1 | Recall@4 | MRR@4 |
|---|---|---|---|
| 纯向量 | 61.7% | 89.4% | 0.745 |
| 混合检索（权重 1.0） | 66.0% | 89.4% | 0.759 |
| **混合检索（权重 0.5，默认）** | 61.7% | **91.5%** | 0.732 |

按查询类型分组：

| 问题类型 | 纯向量 Recall@4 | 混合检索 Recall@4 |
|---|---|---|
| 语义型（39 条） | 94.9% | 94.9% |
| 精确条文查询（8 条） | 62.5% | **75.0%** |

**结论**：bge-m3 对语义型问法已接近召回上限，混合检索的增益集中在"第 X 条"类精确查询。中文 2-gram 分词下 BM25 噪声偏大，等权融合会挤掉向量命中的正确块，权重下调至 0.5 才转为正增益。

## 语料说明与合规

- 语料均为**政府网站公开发布的法规全文**，法律法规依《著作权法》第五条不受著作权保护
- 每个文件头部标注**来源 URL、版本、抓取日期**，可追溯时效性
- 不含任何真实案件、个人信息或涉密数据
- ⚠️ 法规版本会变：如《治安管理处罚法》2025 年修订后，殴打他人条文由第 43 条移至第 51 条、罚则幅度调整。**用旧语料会得到自信但错误的答案**，这比检索不准更危险

## 已知限制与下一步

- [ ] BM25 用 2-gram 粗分词，替换 jieba 可进一步降噪
- [ ] 接入 bge-reranker 做二阶段精排，并对比引入前后的 Recall
- [ ] 切块改为按"第 X 条"结构切分，解决条号引用跨块偏移
- [ ] 补充司法解释（诈骗数额标准、醉驾立案标准等），当前只有法律无解释
- [ ] Agent 化：法条检索 / 办案时限校验 / 处罚幅度计算三类工具调用
- [ ] 答案正确率的人工标注评测（当前只覆盖检索层）

## 技术栈

Python 3.12 · FastAPI · Chroma · LangChain · Ollama（qwen2.5:7b / bge-m3）· BM25 + 加权 RRF · Docker
