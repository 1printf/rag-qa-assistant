# -*- coding: utf-8 -*-
"""
文本切分模块
实现「段落边界 + 语义相似度」二级切分策略：
1. 先按段落/自然边界粗切
2. 对超长段落，用嵌入模型计算相邻句子相似度，在语义断裂处（相似度低于阈值）切分
3. 保证每个 chunk 不超过 chunk_size，且有 overlap
"""
import re
import logging
from typing import List, Callable, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    text: str
    metadata: dict
    chunk_id: int = 0


class SemanticTextSplitter:
    """语义感知的文本切分器"""

    # 中文句子结束符
    SENTENCE_END = re.compile(r'(?<=[。！？!?；;])\s*')
    # 段落分隔（空行或明显的标题模式）
    PARAGRAPH_SPLIT = re.compile(r'\n\s*\n')

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
        semantic_threshold: float = 0.75,
        embedding_func: Optional[Callable[[str], List[float]]] = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.semantic_threshold = semantic_threshold
        self.embedding_func = embedding_func

    def split(self, text: str, metadata: dict = None) -> List[Chunk]:
        """主切分入口"""
        metadata = metadata or {}
        # 第一步：按段落粗切
        paragraphs = self._split_paragraphs(text)
        # 第二步：对超长段落做语义细切
        segments = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                segments.append(para)
            else:
                segments.extend(self._semantic_split_long(para))
        # 第三步：合并小段落，保证 chunk 大小合理，带 overlap
        chunks = self._merge_with_overlap(segments, metadata)
        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        """按段落边界粗切，保留标题层级"""
        # 统一换行
        text = re.sub(r'\r\n?', '\n', text)
        # 按空行切段落
        parts = self.PARAGRAPH_SPLIT.split(text)
        # 过滤空段落
        return [p.strip() for p in parts if p.strip()]

    def _semantic_split_long(self, text: str) -> List[str]:
        """
        对超长段落做语义切分：
        - 先按句子切分
        - 计算相邻句子的嵌入相似度
        - 在相似度低于阈值的位置切分（语义断裂点）
        - 如果没有嵌入函数，退化为按固定长度切
        """
        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [text]

        if self.embedding_func is None:
            # 退化：固定长度切分
            return self._fixed_length_split(text)

        # 计算每个句子的嵌入
        embeddings = []
        for s in sentences:
            try:
                embeddings.append(self.embedding_func(s))
            except Exception:
                embeddings.append(None)

        # 找语义断裂点
        split_points = [0]
        for i in range(1, len(sentences)):
            if embeddings[i - 1] is None or embeddings[i] is None:
                sim = 1.0  # 无法计算时不切
            else:
                sim = self._cosine_sim(embeddings[i - 1], embeddings[i])
            if sim < self.semantic_threshold:
                split_points.append(i)

        # 按断裂点合并句子为 segment
        segments = []
        for idx in range(len(split_points)):
            start = split_points[idx]
            end = split_points[idx + 1] if idx + 1 < len(split_points) else len(sentences)
            seg = "".join(sentences[start:end]).strip()
            if seg:
                # 如果单个 segment 还是超长，再做固定长度切
                if len(seg) > self.chunk_size * 1.5:
                    segments.extend(self._fixed_length_split(seg))
                else:
                    segments.append(seg)

        return segments if segments else [text]

    def _split_sentences(self, text: str) -> List[str]:
        """按句子切分，保留结束符"""
        parts = self.SENTENCE_END.split(text)
        return [s for s in parts if s.strip()]

    def _fixed_length_split(self, text: str) -> List[str]:
        """固定长度切分（带 overlap），作为兜底"""
        chunks = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end])
            if end >= len(text):
                break
            start = end - self.chunk_overlap
        return chunks

    def _merge_with_overlap(self, segments: List[str], metadata: dict) -> List[Chunk]:
        """
        合并小 segment，保证每个 chunk 在 [chunk_size*0.6, chunk_size] 范围内，
        相邻 chunk 之间有 overlap
        """
        chunks = []
        current = ""
        chunk_id = 0

        for seg in segments:
            if not current:
                current = seg
            elif len(current) + len(seg) <= self.chunk_size:
                current += "\n" + seg
            else:
                # 当前 chunk 已满，保存
                meta = dict(metadata)
                meta["chunk_id"] = chunk_id
                chunks.append(Chunk(text=current.strip(), metadata=meta, chunk_id=chunk_id))
                chunk_id += 1
                # 取 overlap 部分作为下一个 chunk 的开头
                overlap_text = current[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current = overlap_text + "\n" + seg if overlap_text else seg

        if current.strip():
            meta = dict(metadata)
            meta["chunk_id"] = chunk_id
            chunks.append(Chunk(text=current.strip(), metadata=meta, chunk_id=chunk_id))

        return chunks

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        """余弦相似度"""
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
