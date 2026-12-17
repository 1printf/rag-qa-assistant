# -*- coding: utf-8 -*-
"""
嵌入模型封装
支持两种后端：
1. Ollama 本地嵌入（nomic-embed-text 等）—— 无需额外下载模型，轻量
2. sentence-transformers（bge-small-zh 等）—— 中文效果更好
"""
import logging
from typing import List
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseEmbedding(ABC):
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        ...

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        ...


class OllamaEmbedding(BaseEmbedding):
    """通过 Ollama 本地 API 获取嵌入向量"""

    def __init__(self, model: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import requests
                self._client = requests
            except ImportError:
                raise ImportError("需要 requests: pip install requests")
        return self._client

    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        client = self._get_client()
        results = []
        for text in texts:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=60,
            )
            resp.raise_for_status()
            results.append(resp.json()["embedding"])
        return results


class SentenceTransformerEmbedding(BaseEmbedding):
    """通过 sentence-transformers 获取嵌入向量（中文推荐 bge-small-zh-v1.5）"""

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", device: str = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("需要 sentence-transformers: pip install sentence-transformers")
        import torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

    def embed(self, text: str) -> List[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        vecs = self.model.encode(texts, normalize_embeddings=True, batch_size=32)
        return vecs.tolist()


def get_embedding(model: str = "nomic-embed-text", base_url: str = "http://localhost:11434") -> BaseEmbedding:
    """
    工厂函数：根据模型名自动选择后端
    - 模型名包含 'bge' / 'm3e' / 'gte' → sentence-transformers
    - 其他 → Ollama
    """
    st_keywords = ("bge", "m3e", "gte", "paraphrase", "all-MiniLM")
    if any(k in model.lower() for k in st_keywords):
        logger.info(f"使用 sentence-transformers 后端: {model}")
        return SentenceTransformerEmbedding(model_name=model)
    else:
        logger.info(f"使用 Ollama 嵌入后端: {model}")
        return OllamaEmbedding(model=model, base_url=base_url)
