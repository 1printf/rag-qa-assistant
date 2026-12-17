# 本地离线 RAG 知识库问答系统

基于检索增强生成（RAG）构建的全离线本地知识库问答工具，文档解析、向量检索与大模型生成均在本机完成，适用于对数据隐私敏感的内网文档检索与问答场景。

## 系统架构

```mermaid
flowchart LR
    subgraph IDX["离线建库与增量更新"]
        DOC["多格式文档<br/>PDF · Word · MD · 扫描件"]
        LOAD["document_loader.py<br/>pypdf · pdfplumber · PaddleOCR"]
        SPLIT["text_splitter.py<br/>段落边界 + 语义相似度切分"]
        INC["MD5 变更检测 + 向量化<br/>Ollama / BGE Embedding"]
        STORE[("本地持久化索引<br/>FAISS + BM25 + manifest")]
        DOC --> LOAD --> SPLIT --> INC --> STORE
    end

    subgraph QA["在线多轮问答与评测"]
        Q["用户提问 + 历史对话"]
        RW["query_rewriter.py<br/>指代消解查询改写"]
        VEC["FAISS 语义召回<br/>权重 0.6"]
        BM["BM25 关键词召回<br/>权重 0.4"]
        RR["bge-reranker 精排<br/>Top-20 → Top-5"]
        GEN["generator.py<br/>Ollama Qwen2.5 溯源生成"]
        OUT["带来源引用回答<br/>+ RAGEvaluator 评测"]
        Q --> RW
        RW --> VEC
        RW --> BM
        STORE -.-> VEC
        STORE -.-> BM
        VEC --> RR
        BM --> RR
        RR --> GEN --> OUT
    end

    classDef idx fill:#1e293b,stroke:#38bdf8,color:#f8fafc
    classDef qa fill:#172554,stroke:#818cf8,color:#f8fafc
    classDef store fill:#0f291e,stroke:#34d399,color:#f8fafc
    class DOC,LOAD,SPLIT,INC idx
    class Q,RW,VEC,BM,RR,GEN,OUT qa
    class STORE store
```

## 核心特性

### 混合检索 + 重排序
- **BM25 关键词检索**（默认权重 `0.4`）：擅长专有名词、编号、术语精确匹配
- **FAISS 向量检索**（默认权重 `0.6`）：擅长语义相似度召回
- **bge-reranker 重排序**：对混合召回的 Top-20 候选片段精排，最终返回 Top-5

### 多格式文档解析
- 支持普通 PDF（`pypdf`）、扫描件 PDF（`PaddleOCR` 自动识别）
- 支持表格提取（`pdfplumber` / `python-docx`），保留 Markdown 表格结构
- 支持 Word（`.docx`）、TXT（多编码自动检测）、Markdown
- 扫描件自动判定：平均每页提取文本 `< 50` 字符时自动触发 OCR

### 语义感知切分
- 采用「段落边界 + 语义相似度」二级切分策略
- 先按段落粗切，对超长段落利用嵌入模型计算相邻句子余弦相似度，在语义断裂处（默认阈值 `< 0.75`）细切，减少长文本上下文截断

### 多轮查询改写
- 在多轮对话中基于 LLM 将含指代词（“它”“这个”“该方法”等）的追问改写为独立检索查询

### 工程化特性
- 向量库本地持久化缓存 + 基于文件 MD5 哈希的增量索引更新，仅重算新增与变更文档
- 回答自动附带来源文件名与原文片段，支持追溯核验
- 支持相似度阈值过滤低相关片段与检索调试视图

### 内置评测模块
- `src/evaluator.py` 支持检索命中率评测（`Hit@K`、`MRR`，按问题类型分组统计）、可选 RAGAS 自动化评测及失败原因分类
- 仓库内置 10 条示例评测题（`data/eval/eval_questions.json`），用于快速验证流程；实际效果请结合业务文档自行扩充测试集后评测

## 技术栈

| 层级 | 技术 |
|---|---|
| 文档解析 | `pypdf`, `pdfplumber`, `python-docx`, `PaddleOCR`, `PyMuPDF` |
| 文本切分 | 段落边界 + 嵌入相似度二级语义切分 |
| 嵌入模型 | `nomic-embed-text` (Ollama) / `BAAI/bge-small-zh-v1.5` |
| 检索与重排 | `FAISS` + `rank_bm25` + `BAAI/bge-reranker-base` |
| 生成模型 | `qwen2.5:7b` (Ollama 本地部署) |
| 交互界面 | `Streamlit` |
| 评测工具 | 自定义检索评测 / `RAGAS`（可选） |

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> `PaddleOCR` 体积较大，如不需要扫描件 OCR，可注释掉 `requirements.txt` 中的 `paddleocr` / `paddlepaddle`。

### 2. 启动 Ollama 并拉取模型

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
ollama serve
```

### 3. 启动问答界面

```bash
streamlit run app.py
```

### 4. 使用流程

1. 在左侧栏上传知识库文档（PDF / Word / TXT / Markdown）
2. 点击「构建索引」（首次全量构建，后续更新文档可点「增量更新」）
3. 在对话区输入问题，系统自动完成查询改写、混合检索、重排与生成
4. 展开「参考来源」核对引用片段，或在侧边栏使用「检索调试」与「系统评测」

## 项目结构

```text
rag-qa-assistant/
├── app.py                  # Streamlit 前端入口
├── config.py               # 全局参数配置
├── requirements.txt
├── README.md
├── src/
│   ├── document_loader.py  # 多格式文档加载（含扫描件 OCR、表格提取）
│   ├── text_splitter.py    # 段落 + 语义相似度切分器
│   ├── embedding.py        # 嵌入模型封装（Ollama / sentence-transformers）
│   ├── retriever.py        # FAISS + BM25 混合检索与 Reranker 重排
│   ├── query_rewriter.py   # 多轮对话查询改写
│   ├── generator.py        # Ollama LLM 生成封装
│   ├── pipeline.py         # RAG 主流程与增量索引管理
│   └── evaluator.py        # 检索命中率 / RAGAS 评测与失败分析
├── data/
│   ├── documents/          # 知识库文档目录
│   └── eval/
│       └── eval_questions.json  # 示例评测题（10 条）
└── vector_store/           # 索引与 manifest 持久化目录
```

## 运行评测示例

在界面侧边栏点击「运行检索评测」，或通过 Python 脚本调用：

```python
from src.pipeline import RAGPipeline
from src.evaluator import RAGEvaluator

pipe = RAGPipeline()
pipe.build_index()
evaluator = RAGEvaluator(pipe, "data/eval/eval_questions.json")
print(evaluator.evaluate_retrieval())
```

## License

MIT
