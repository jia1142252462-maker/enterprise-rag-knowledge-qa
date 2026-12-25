# 知溯 · 基于 RAG 的企业智能知识问答系统

> 把分散在多个系统中的内部制度、产品手册和技术文档，变成 **可对话、可重排、可追溯** 的企业知识入口。

知溯是一套可以直接运行和二次开发的 RAG 全栈项目。后端使用 FastAPI 与 LangGraph 编排「路由 → 问题改写 → 混合检索 → 精排 → 受约束生成」，前端提供中文问答工作台和知识库管理界面。

项目默认启用 **离线演示引擎**：不下载模型、不配置 API Key，执行一条启动命令即可体验文档上传、混合召回、Top-3 引用回链和多轮追问。配置 Ollama 后，可以切换到 `Qwen2.5-7B + BGE-M3 + ChromaDB` 的真实模型链路。

## 功能亮点

- **完整可运行**：FastAPI API、响应式 Web 界面、示例知识库、入库脚本、评估脚本和测试全部包含在仓库内。
- **双路混合检索**：中文友好的 BM25 精确词项召回与稠密向量召回合并，补足型号、制度编号等专有名词匹配。
- **独立精排阶段**：默认对最多 20 个候选进行重排，只把 Top-3 证据交给生成器；真实模式可启用 `BAAI/bge-reranker-v2-m3`。
- **答案引用回链**：最终证据块生成 `[1]`、`[2]` 引用，点击可查看原文并高亮对应片段。
- **多轮指代理解**：会话默认记忆最近 6 轮，用于补全“那餐费呢”这类追问；历史只辅助检索，不作为回答事实。
- **知识运营闭环**：支持 Markdown、TXT、文本型 PDF、DOCX 上传、同名校验替换、文档筛选和删除。
- **运行模式透明**：界面始终显示当前引擎、真实文档数和实测耗时；没有数据不会展示虚构指标。
- **离线优先**：前端没有 CDN、远程字体或外部图片依赖，内网环境也能完整加载。

## 界面

打开服务后访问 `http://localhost:8000`：

1. **知识问答**：输入问题或点击示例问题，查看路由、检索、重排、生成阶段及引用。
2. **知识库**：拖拽上传文档、查看知识片段数量、定位原文或删除文档。
3. **API 文档**：访问 `/api/docs` 查看和调试 OpenAPI 接口。

## 技术架构

```mermaid
flowchart LR
    U[员工 / 管理员] --> W[Web 工作台]
    W --> A[FastAPI]
    A --> G[LangGraph]
    G --> R[意图路由]
    R --> Q[追问改写]
    Q --> H[混合召回]
    H --> B[BM25 关键词]
    H --> V[BGE-M3 + ChromaDB]
    B --> F[Top-20 候选融合]
    V --> F
    F --> C[Cross-Reranker / 轻量重排]
    C --> L[Qwen2.5-7B / 证据摘要]
    L --> E[答案 + Top-3 引用]
    E --> S[(会话记忆)]
    E --> U
```

### 默认演示模式

`APP_MODE=demo` 时，各组件保持相同接口，底层替换为不需模型下载的本地实现：

| 链路 | 演示模式 | Ollama 模式 |
| --- | --- | --- |
| 编排 | LangGraph | LangGraph |
| 向量 | 中文词项哈希嵌入 | Ollama `bge-m3` |
| 向量存储 | 本地内存索引 | ChromaDB 持久化 |
| 关键词召回 | BM25 | BM25 |
| 重排 | 术语覆盖 + 短语重排 | 启发式或 `bge-reranker-v2-m3` |
| 生成 | 证据句抽取摘要 | Ollama `qwen2.5:7b` |
| 引用 | 证据块回链 | 证据块回链 |

演示嵌入用于零依赖体验功能与 UI，不等同于语义模型效果。真实业务评估应切换到 Ollama 模式并用自己的金标集运行评估脚本。

## 快速开始

### 方式一：Docker Compose

```bash
docker compose up --build
```

访问 <http://localhost:8000>。首次启动会自动导入 `knowledge_base/` 中的 8 份示例文档，运行数据保存在 Docker 命名卷 `zhisu-data` 中。

### 方式二：本地 Python

需要 Python 3.11 或更高版本。

```bash
python -m venv .venv
```

Windows：

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

macOS / Linux：

```bash
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

访问 <http://localhost:8000>，健康检查位于 <http://localhost:8000/api/health>。

## 接入 Ollama 真实模型

### 1. 准备模型

```bash
ollama pull qwen2.5:7b
ollama pull bge-m3
```

### 2. 安装真实索引依赖

```bash
pip install -r requirements-real.txt
```

`requirements-real.txt` 增加 ChromaDB、PDF/DOCX 解析和 Cross-Encoder 依赖。只想使用 PDF/DOCX 与 ChromaDB 时，也可以不启用 Cross-Encoder，继续使用启发式重排。

### 3. 配置环境

```bash
cp .env.example .env
```

编辑 `.env`：

```dotenv
APP_MODE=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_LLM_MODEL=qwen2.5:7b
OLLAMA_EMBED_MODEL=bge-m3

# 需要额外下载模型时再启用；仅支持 CPU 也能运行，但速度取决于机器算力
RERANKER_BACKEND=cross-encoder
CROSS_ENCODER_MODEL=BAAI/bge-reranker-v2-m3
```

重启服务后，界面左上角会显示“Ollama 模式”，`/api/health` 会返回真实组件名称。

### 用 Docker 运行 Ollama 模式

先在本机准备模型，然后执行：

```powershell
$env:APP_MODE="ollama"
$env:OLLAMA_BASE_URL="http://host.docker.internal:11434"
docker compose up --build
```

如需在容器内使用 Cross-Encoder，再设置：

```powershell
$env:REQUIREMENTS_FILE="requirements-real.txt"
$env:RERANKER_BACKEND="cross-encoder"
docker compose up --build
```

该镜像会包含 PyTorch 和 Cross-Encoder 依赖，体积明显大于演示镜像。首次加载重排模型时还会下载模型权重。

## 导入自己的文档

可以直接在“知识库”页面上传，也可以在命令行批量入库：

```bash
python scripts/ingest.py ./your_documents
python scripts/ingest.py ./one_policy.pdf --no-seed
```

支持的格式：

- `.md` / `.markdown` / `.txt`：UTF-8 或 GB18030
- `.pdf`：需要 `requirements-real.txt`，仅支持含可提取文本的 PDF
- `.docx`：需要 `requirements-real.txt`

同名文件重新上传时会替换旧索引。上传内容写入 `data/runtime/sources/`，元数据与切片写入 `data/runtime/index.json`。这些运行时文件默认不会提交到 Git。

## 检索与验证

### 金标评估

仓库提供 12 条示例问题和 `evaluation/questions.json`。运行：

```bash
python scripts/evaluate.py
```

脚本报告 Top-3 内是否命中预期文档、文档级 Top-1/Top-3 与 MRR。它如实评估“文档是否找回”，不等于答案事实正确率。业务上线前应扩充包含困难负例、同义问法和权限隔离问题的内部金标集。

### 切分策略对照

`app/chunking.py` 实现三种策略：

- `fixed`：固定长度窗口，适合作基线；
- `heading`：按标题划分，保留清晰结构；
- `recursive`：标题分区内递归按段落、句子和硬边界切分，并保留小比例重叠，是默认策略。

`compare_strategies()` 可在自己的文档上比较切片数量、平均长度和词项命中，再决定分块参数。

### 自动化测试

```bash
pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
```

测试覆盖标题提取、切分策略、混合检索、追问改写、受约束生成、引用回链、文档替换/删除和 HTTP API。CI 在 Python 3.11、3.12 上执行同一套测试与 Ruff 检查。

## 项目结构

```text
.
├── app/
│   ├── main.py            # FastAPI 路由与静态站点
│   ├── service.py         # 文档解析、入库、问答与指标
│   ├── pipeline.py        # LangGraph 状态机
│   ├── retriever.py       # BM25 + 向量候选融合
│   ├── rerank.py          # 启发式与 Cross-Encoder 重排
│   ├── generator.py       # 摘要与 Ollama 受约束生成
│   ├── embeddings.py      # 本地嵌入与 Ollama BGE-M3
│   ├── vectorstores.py    # 本地向量与 ChromaDB
│   ├── chunking.py        # 递归/标题/固定窗口切分
│   ├── store.py           # 文档元数据与原文件持久化
│   └── static/            # 无远程依赖的中文 Web 界面
├── knowledge_base/        # 8 份可替换示例制度与手册
├── evaluation/            # 金标问题
├── scripts/               # 入库与评估脚本
├── tests/                 # 单元与 API 测试
├── compose.yaml
└── Dockerfile
```

## API 摘要

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `GET` | `/api/health` | 当前模式、向量库、重排器和模型状态 |
| `GET` | `/api/stats` | 当前文档、切片、查询和平均耗时 |
| `POST` | `/api/ask` | 提问并返回答案、引用与阶段耗时 |
| `GET` | `/api/documents` | 文档列表 |
| `POST` | `/api/documents/upload` | 上传并入库 |
| `GET` | `/api/documents/{id}/source` | 打开原文；`?download=true` 下载 |
| `DELETE` | `/api/documents/{id}` | 删除文档及索引 |
| `GET` | `/api/sessions/{id}` | 查看服务端会话记忆 |
| `DELETE` | `/api/sessions/{id}` | 清空会话记忆 |

请求示例：

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"P1 重大故障多久必须响应？","session_id":"demo-user"}'
```

## 主要配置

所有配置都可以通过 `.env` 或系统环境变量传入，完整示例见 `.env.example`。

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_MODE` | `demo` | `demo` 或 `ollama` |
| `APP_DATA_DIR` | `data/runtime` | 索引和原文持久化目录 |
| `APP_KNOWLEDGE_DIR` | `knowledge_base` | 首次启动自动导入目录 |
| `RETRIEVAL_TOP_K` | `20` | 进入重排的候选数 |
| `RERANK_TOP_K` | `3` | 交给生成器的证据数 |
| `CHUNK_SIZE` | `520` | 单片段目标字符数 |
| `CHUNK_OVERLAP` | `80` | 同章节相邻片段重叠字符数 |
| `MEMORY_TURNS` | `6` | 会话保留轮数 |
| `MAX_UPLOAD_MB` | `20` | 单文件上限 |
| `RERANKER_BACKEND` | `heuristic` | `heuristic` 或 `cross-encoder` |

## 业务背景与指标口径

需求材料描述的业务目标是：将分散的制度、产品手册和技术文档统一为可溯源问答入口，并给出「500+ 文档、日均 200+ 查询、单轮 3 秒内、Top-3 准确率 78% → 92%」等生产场景口径。

这些数字属于需求方的业务背景，仓库不内置对应的生产语料，因此不会在界面或 README 中把它们伪装成本项目的实测结果。本仓库能够复现的是：

- 同一套可运行的检索、重排、生成与引用流程；
- 8 份示例文档和 12 条金标问题的可重复评估；
- 运行后动态计算的文档数、片段数、查询数与单机耗时；
- 用真实内部文档和标注问题重新测量上述指标的能力。

若用于论文、答辩或对外展示，建议将本方评估结果、测试环境和原始日志一并归档，并明确区分“需求材料口径”和“本机复现结果”。

## 上线前建议

本项目定位为可独立运行的技术作品和业务原型。正式进入企业生产环境前，还应补充：

- 对接企业 SSO，并在检索前执行文档级访问控制；
- 将 JSON 索引迁移到事务数据库或对象存储，为 ChromaDB 配置备份与恢复；
- 对上传文件增加病毒扫描、OCR、解析队列与失败重试；
- 增加模型调用限流、超时、熔断、审计日志和敏感信息脱敏；
- 用真实业务金标集评估召回率、引用正确率、拒答率和 P95 延迟；
- 对生成的制度结论展示文档版本与生效日期，并建立内容责任人机制。

## License

[MIT](LICENSE)

