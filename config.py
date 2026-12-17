# -*- coding: utf-8 -*-
"""全局配置"""
import os

# ============ 路径 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(BASE_DIR, "data", "documents")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")
EVAL_DIR = os.path.join(BASE_DIR, "data", "eval")

# ============ LLM (Ollama) ============
OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "qwen2.5:7b"           # 生成模型
EMBED_MODEL = "nomic-embed-text"   # 默认嵌入模型（Ollama）
# 备选嵌入模型（需要 sentence-transformers）
# EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"  # 重排序模型

# ============ 切分参数 ============
CHUNK_SIZE = 500          # 基础切分长度（字符）
CHUNK_OVERLAP = 80        # 重叠长度
SEMANTIC_THRESHOLD = 0.75 # 语义相似度切分阈值（低于此值则在段落边界切分）

# ============ 检索参数 ============
RETRIEVE_TOP_K = 20       # 混合检索初始召回数
RERANK_TOP_N = 5          # 重排序后保留数
SIMILARITY_THRESHOLD = 0.45  # 相似度过滤阈值
BM25_WEIGHT = 0.4         # BM25 分数权重
VECTOR_WEIGHT = 0.6       # 向量分数权重

# ============ 生成参数 ============
TEMPERATURE = 0.1
MAX_TOKENS = 1024

# ============ OCR ============
OCR_LANG = "ch"           # PaddleOCR 语言
OCR_CONF_THRESHOLD = 0.7  # OCR 置信度阈值，低于此值的扫描件标记为低质量

# 确保目录存在
for d in [DOCUMENTS_DIR, VECTOR_STORE_DIR, EVAL_DIR]:
    os.makedirs(d, exist_ok=True)
