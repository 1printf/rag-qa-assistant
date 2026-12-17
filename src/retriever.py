# -*- coding: utf-8 -*-
"""
检索模块：混合检索（BM25 关键词 + FAISS 向量）+ bge-reranker 重排序
- BM25：擅长专有名词、编号、术语等精确匹配
- FAISS：擅长语义相似度匹配
- 两者分数加权融合后，用 reranker 做精排
"""
import os
import json
import pickle
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    text: str
    metadata: dict
    score: float          # 最终融合分数
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0


class BM25Retriever:
    """轻量 BM25 实现（基于 rank_bm25）"""

    def __init__(self):
        self._corpus = []       # List[str]，原始 chunk 文本
        self._metadata = []     # List[dict]
        self._bm25 = None

    def fit(self, chunks: List[str], metadata: List[dict]):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise ImportError("需要 rank_bm25: pip install rank-bm25")
        # 中文按字分词（简单有效），也可以用 jieba
        tokenized = [list(chunk) for chunk in chunks]
        self._bm25 = BM25Okapi(tokenized)
        self._corpus = chunks
        self._metadata = metadata

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """返回 (chunk_index, bm25_score) 列表，按分数降序"""
        if self._bm25 is None:
            return []
        tokenized_query = list(query)
        scores = self._bm25.get_scores(tokenized_query)
        # 归一化到 [0,1]
        if scores.max() > 0:
            scores = scores / scores.max()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]


class FAISSRetriever:
    """FAISS 向量检索，支持持久化"""

    def __init__(self, index_path: str = None):
        self._index = None
        self._chunks = []
        self._metadata = []
        self._index_path = index_path
        self._dimension = None

    def fit(self, embeddings: List[List[float]], chunks: List[str], metadata: List[dict]):
        try:
            import faiss
        except ImportError:
            raise ImportError("需要 faiss-cpu: pip install faiss-cpu")
        self._dimension = len(embeddings[0])
        arr = np.array(embeddings, dtype="float32")
        # 归一化后用内积索引（等价于余弦相似度）
        faiss.normalize_L2(arr)
        self._index = faiss.IndexFlatIP(self._dimension)
        self._index.add(arr)
        self._chunks = chunks
        self._metadata = metadata

    def search(self, query_embedding: List[float], top_k: int = 20) -> List[Tuple[int, float]]:
        if self._index is None:
            return []
        import faiss
        arr = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(arr)
        scores, indices = self._index.search(arr, top_k)
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx >= 0:
                # 内积归一化后分数在 [-1,1]，转到 [0,1]
                norm_score = (float(score) + 1) / 2
                results.append((int(idx), norm_score))
        return results

    def save(self, path: str):
        import faiss
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(self._index, path + ".faiss")
        with open(path + ".meta.pkl", "wb") as f:
            pickle.dump({"chunks": self._chunks, "metadata": self._metadata,
                         "dimension": self._dimension}, f)

    def load(self, path: str) -> bool:
        try:
            import faiss
            self._index = faiss.read_index(path + ".faiss")
            with open(path + ".meta.pkl", "rb") as f:
                data = pickle.load(f)
            self._chunks = data["chunks"]
            self._metadata = data["metadata"]
            self._dimension = data["dimension"]
            return True
        except Exception as e:
            logger.warning(f"加载 FAISS 索引失败: {e}")
            return False


class Reranker:
    """bge-reranker 重排序"""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = None):
        self.model_name = model_name
        self._model = None
        self._device = device

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
            import torch
            if self._device is None:
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = CrossEncoder(self.model_name, device=self._device)
            logger.info(f"Reranker 加载完成: {self.model_name} ({self._device})")
        except ImportError:
            logger.warning("sentence-transformers 未安装，跳过重排序")
            self._model = None

    def rerank(self, query: str, candidates: List[RetrievedChunk], top_n: int = 5) -> List[RetrievedChunk]:
        self._load()
        if self._model is None or not candidates:
            return candidates[:top_n]
        pairs = [(query, c.text) for c in candidates]
        scores = self._model.predict(pairs)
        for c, s in zip(candidates, scores):
            c.rerank_score = float(s)
        # 按 rerank 分数降序
        candidates.sort(key=lambda x: x.rerank_score, reverse=True)
        return candidates[:top_n]


class HybridRetriever:
    """混合检索器：BM25 + FAISS 融合 → Reranker 精排"""

    def __init__(
        self,
        embedding_model,
        index_path: str = None,
        bm25_weight: float = 0.4,
        vector_weight: float = 0.6,
        retrieve_top_k: int = 20,
        rerank_top_n: int = 5,
        similarity_threshold: float = 0.45,
        reranker_model: str = "BAAI/bge-reranker-base",
    ):
        self.embedding = embedding_model
        self.bm25 = BM25Retriever()
        self.faiss = FAISSRetriever(index_path)
        self.reranker = Reranker(reranker_model)
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.retrieve_top_k = retrieve_top_k
        self.rerank_top_n = rerank_top_n
        self.similarity_threshold = similarity_threshold
        self._chunks = []
        self._metadata = []

    def build_index(self, chunks: List[str], metadata: List[dict]):
        """构建索引（BM25 + FAISS）"""
        logger.info(f"构建索引，共 {len(chunks)} 个 chunk")
        self._chunks = chunks
        self._metadata = metadata
        # BM25
        self.bm25.fit(chunks, metadata)
        # FAISS
        embeddings = self.embedding.embed_batch(chunks)
        self.faiss.fit(embeddings, chunks, metadata)
        logger.info("索引构建完成")

    def retrieve(self, query: str) -> List[RetrievedChunk]:
        """执行混合检索 + 重排序"""
        # 1. BM25 检索
        bm25_results = dict(self.bm25.search(query, self.retrieve_top_k))
        # 2. FAISS 检索
        query_emb = self.embedding.embed(query)
        faiss_results = dict(self.faiss.search(query_emb, self.retrieve_top_k))
        # 3. 融合
        all_indices = set(bm25_results.keys()) | set(faiss_results.keys())
        candidates = []
        for idx in all_indices:
            bm25_s = bm25_results.get(idx, 0.0)
            vec_s = faiss_results.get(idx, 0.0)
            fused = self.bm25_weight * bm25_s + self.vector_weight * vec_s
            candidates.append(RetrievedChunk(
                text=self._chunks[idx],
                metadata=self._metadata[idx],
                score=fused,
                bm25_score=bm25_s,
                vector_score=vec_s,
            ))
        # 按融合分数降序
        candidates.sort(key=lambda x: x.score, reverse=True)
        candidates = candidates[:self.retrieve_top_k]
        # 4. 相似度阈值过滤
        candidates = [c for c in candidates if c.score >= self.similarity_threshold]
        # 5. Reranker 精排
        final = self.reranker.rerank(query, candidates, self.rerank_top_n)
        return final

    def save(self, path: str):
        self.faiss.save(path)
        # 保存 BM25
        with open(path + ".bm25.pkl", "wb") as f:
            pickle.dump({"corpus": self.bm25._corpus, "metadata": self.bm25._metadata}, f)

    def load(self, path: str) -> bool:
        if not self.faiss.load(path):
            return False
        try:
            with open(path + ".bm25.pkl", "rb") as f:
                data = pickle.load(f)
            self.bm25._corpus = data["corpus"]
            self.bm25._metadata = data["metadata"]
            # 重建 BM25 索引
            from rank_bm25 import BM25Okapi
            tokenized = [list(c) for c in data["corpus"]]
            self.bm25._bm25 = BM25Okapi(tokenized)
            self._chunks = data["corpus"]
            self._metadata = data["metadata"]
            return True
        except Exception as e:
            logger.warning(f"加载 BM25 失败: {e}")
            return False
