# -*- coding: utf-8 -*-
"""
RAG 主流程 Pipeline
串联：文档加载 → 语义切分 → 混合检索索引 → 查询改写 → 检索 → 重排序 → 生成
支持向量库持久化与增量重建（文档更新时仅重算变更 chunk）
"""
import os
import json
import hashlib
import logging
from typing import List, Dict, Optional

from .document_loader import DocumentLoader
from .text_splitter import SemanticTextSplitter
from .embedding import get_embedding
from .retriever import HybridRetriever
from .query_rewriter import QueryRewriter
from .generator import LLGenerator

logger = logging.getLogger(__name__)


class RAGPipeline:
    """RAG 完整流水线"""

    def __init__(self, config: dict = None):
        import config as cfg
        self.config = config or {}
        # 路径
        self.documents_dir = self.config.get("documents_dir", cfg.DOCUMENTS_DIR)
        self.vector_store_dir = self.config.get("vector_store_dir", cfg.VECTOR_STORE_DIR)
        self.index_path = os.path.join(self.vector_store_dir, "index")
        self.manifest_path = os.path.join(self.vector_store_dir, "manifest.json")

        # 组件
        self.loader = DocumentLoader(
            ocr_lang=cfg.OCR_LANG,
            ocr_conf_threshold=cfg.OCR_CONF_THRESHOLD,
        )
        self.embedding = get_embedding(
            model=cfg.EMBED_MODEL,
            base_url=cfg.OLLAMA_BASE_URL,
        )
        self.splitter = SemanticTextSplitter(
            chunk_size=cfg.CHUNK_SIZE,
            chunk_overlap=cfg.CHUNK_OVERLAP,
            semantic_threshold=cfg.SEMANTIC_THRESHOLD,
            embedding_func=self.embedding.embed,
        )
        self.retriever = HybridRetriever(
            embedding_model=self.embedding,
            index_path=self.index_path,
            bm25_weight=cfg.BM25_WEIGHT,
            vector_weight=cfg.VECTOR_WEIGHT,
            retrieve_top_k=cfg.RETRIEVE_TOP_K,
            rerank_top_n=cfg.RERANK_TOP_N,
            similarity_threshold=cfg.SIMILARITY_THRESHOLD,
            reranker_model=cfg.RERANKER_MODEL,
        )
        self.rewriter = QueryRewriter(
            ollama_url=cfg.OLLAMA_BASE_URL,
            model=cfg.LLM_MODEL,
        )
        self.generator = LLGenerator(
            ollama_url=cfg.OLLAMA_BASE_URL,
            model=cfg.LLM_MODEL,
            temperature=cfg.TEMPERATURE,
            max_tokens=cfg.MAX_TOKENS,
        )

        self._chunks = []
        self._metadata = []
        self._manifest = {}  # {filename: {hash, chunk_count, chunk_indices}}

    # ----------------------------------------------------------------
    # 索引构建
    # ----------------------------------------------------------------
    def build_index(self, force_rebuild: bool = False):
        """
        构建/增量更新索引
        - 首次：全量构建
        - 增量：对比文件 hash，仅处理新增/变更的文档，删除已移除文档的 chunk
        """
        self._load_manifest()

        # 扫描文档目录
        current_files = self._scan_documents()
        file_hashes = {f: self._file_hash(os.path.join(self.documents_dir, f))
                        for f in current_files}

        if not force_rebuild and self._manifest:
            # 增量更新
            new_files = [f for f in current_files if f not in self._manifest]
            changed_files = [f for f in current_files
                             if f in self._manifest and self._manifest[f]["hash"] != file_hashes[f]]
            removed_files = [f for f in self._manifest if f not in current_files]

            if not new_files and not changed_files and not removed_files:
                logger.info("无文档变更，跳过索引构建")
                self._load_existing_index()
                return

            logger.info(f"增量更新：新增 {len(new_files)}，变更 {len(changed_files)}，移除 {len(removed_files)}")
            self._incremental_update(new_files, changed_files, removed_files, file_hashes)
        else:
            # 全量构建
            logger.info(f"全量构建索引，共 {len(current_files)} 个文档")
            self._full_build(current_files, file_hashes)

        self._save_manifest()

    def _full_build(self, files: List[str], file_hashes: Dict[str, str]):
        self._chunks = []
        self._metadata = []
        self._manifest = {}
        idx = 0
        for filename in files:
            start_idx = idx
            filepath = os.path.join(self.documents_dir, filename)
            try:
                doc = self.loader.load(filepath)
                chunks = self.splitter.split(doc.text, doc.metadata)
                for c in chunks:
                    self._chunks.append(c.text)
                    self._metadata.append(c.metadata)
                    idx += 1
                self._manifest[filename] = {
                    "hash": file_hashes[filename],
                    "chunk_count": len(chunks),
                    "start_index": start_idx,
                    "is_scanned": doc.is_scanned,
                }
                logger.info(f"  {filename}: {len(chunks)} chunks (scanned={doc.is_scanned})")
            except Exception as e:
                logger.error(f"处理失败 {filename}: {e}")
        self.retriever.build_index(self._chunks, self._metadata)
        self.retriever.save(self.index_path)

    def _incremental_update(self, new_files, changed_files, removed_files, file_hashes):
        # 加载现有索引数据
        if not self._load_existing_index():
            self._full_build(list(file_hashes.keys()), file_hashes)
            return

        # 统一移除已删除和变更文档的旧 chunk，避免分次删除导致 start_index 偏移
        stale_files = list(removed_files) + list(changed_files)
        if stale_files:
            remove_indices = set()
            for f in stale_files:
                info = self._manifest.pop(f, None)
                if info:
                    remove_indices.update(
                        range(info["start_index"], info["start_index"] + info["chunk_count"])
                    )
            self._chunks = [c for i, c in enumerate(self._chunks) if i not in remove_indices]
            self._metadata = [m for i, m in enumerate(self._metadata) if i not in remove_indices]
            self._reindex_manifest()

        # 添加新/变更文档的 chunk
        for filename in new_files + changed_files:
            start_idx = len(self._chunks)
            filepath = os.path.join(self.documents_dir, filename)
            try:
                doc = self.loader.load(filepath)
                chunks = self.splitter.split(doc.text, doc.metadata)
                for c in chunks:
                    self._chunks.append(c.text)
                    self._metadata.append(c.metadata)
                self._manifest[filename] = {
                    "hash": file_hashes[filename],
                    "chunk_count": len(chunks),
                    "start_index": start_idx,
                    "is_scanned": doc.is_scanned,
                }
                logger.info(f"  {filename}: {len(chunks)} chunks")
            except Exception as e:
                logger.error(f"处理失败 {filename}: {e}")

        # 重建索引
        self.retriever.build_index(self._chunks, self._metadata)
        self.retriever.save(self.index_path)

    def _reindex_manifest(self):
        """删除 chunk 后按顺序重新计算 manifest 中的 start_index"""
        cursor = 0
        for _, info in sorted(self._manifest.items(), key=lambda x: x[1]["start_index"]):
            info["start_index"] = cursor
            cursor += info["chunk_count"]

    def _load_existing_index(self) -> bool:
        if self.retriever.load(self.index_path):
            self._chunks = self.retriever._chunks
            self._metadata = self.retriever._metadata
            return True
        return False

    # ----------------------------------------------------------------
    # 问答
    # ----------------------------------------------------------------
    def query(self, question: str, history: Optional[List[Dict[str, str]]] = None) -> Dict:
        """
        执行一次问答
        返回: {answer, sources, rewritten_query, retrieved_chunks}
        """
        # 1. 查询改写（多轮对话）
        rewritten = self.rewriter.rewrite(question, history)
        # 2. 混合检索 + 重排序
        retrieved = self.retriever.retrieve(rewritten)
        # 3. 生成回答
        answer = self.generator.generate(rewritten, retrieved)

        return {
            "answer": answer.text,
            "sources": answer.sources,
            "rewritten_query": rewritten,
            "retrieved_chunks": [
                {"text": c.text, "metadata": c.metadata, "score": c.score,
                 "bm25": c.bm25_score, "vector": c.vector_score, "rerank": c.rerank_score}
                for c in retrieved
            ],
        }

    # ----------------------------------------------------------------
    # 工具方法
    # ----------------------------------------------------------------
    def _scan_documents(self) -> List[str]:
        supported = (".pdf", ".docx", ".doc", ".txt", ".md")
        if not os.path.exists(self.documents_dir):
            return []
        return [f for f in os.listdir(self.documents_dir)
                if f.lower().endswith(supported) and os.path.isfile(os.path.join(self.documents_dir, f))]

    @staticmethod
    def _file_hash(filepath: str) -> str:
        h = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def _load_manifest(self):
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, "r", encoding="utf-8") as f:
                self._manifest = json.load(f)

    def _save_manifest(self):
        os.makedirs(self.vector_store_dir, exist_ok=True)
        with open(self.manifest_path, "w", encoding="utf-8") as f:
            json.dump(self._manifest, f, ensure_ascii=False, indent=2)

    def get_index_stats(self) -> Dict:
        return {
            "document_count": len(self._manifest),
            "chunk_count": len(self._chunks),
            "documents": {k: {"chunks": v["chunk_count"], "scanned": v.get("is_scanned", False)}
                          for k, v in self._manifest.items()},
        }
