# -*- coding: utf-8 -*-
"""
Streamlit 前端：本地离线 RAG 知识库问答系统
功能：文档上传 → 建库 → 问答（多轮对话）→ 来源溯源 → 检索调试
"""
import os
import sys
import json
import shutil
import logging
import streamlit as st

# 确保项目根目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import RAGPipeline
from src.evaluator import RAGEvaluator
import config as cfg

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="本地离线 RAG 知识库问答", page_icon="📚", layout="wide")

# 初始化 session state
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "index_built" not in st.session_state:
    st.session_state.index_built = False


def init_pipeline():
    """懒加载 pipeline"""
    if st.session_state.pipeline is None:
        with st.spinner("正在初始化 RAG 系统（首次加载模型可能需要几分钟）..."):
            st.session_state.pipeline = RAGPipeline()
    return st.session_state.pipeline


def sidebar():
    with st.sidebar:
        st.title("📚 知识库管理")

        # 文档上传
        st.subheader("上传文档")
        uploaded_files = st.file_uploader(
            "支持 PDF / Word / TXT / Markdown",
            type=["pdf", "docx", "doc", "txt", "md"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            for f in uploaded_files:
                save_path = os.path.join(cfg.DOCUMENTS_DIR, f.name)
                with open(save_path, "wb") as out:
                    out.write(f.getbuffer())
            st.success(f"已上传 {len(uploaded_files)} 个文档")

        # 文档列表
        st.subheader("已上传文档")
        docs = [f for f in os.listdir(cfg.DOCUMENTS_DIR)
                if os.path.isfile(os.path.join(cfg.DOCUMENTS_DIR, f)) and not f.startswith(".")]
        if docs:
            for d in docs:
                col1, col2 = st.columns([4, 1])
                col1.text(d)
                if col2.button("删除", key=f"del_{d}"):
                    os.remove(os.path.join(cfg.DOCUMENTS_DIR, d))
                    st.rerun()
        else:
            st.info("暂无文档")

        # 建库按钮
        st.divider()
        col1, col2 = st.columns(2)
        if col1.button("🔨 构建索引", use_container_width=True):
            pipe = init_pipeline()
            with st.spinner("正在构建索引..."):
                pipe.build_index(force_rebuild=True)
                st.session_state.index_built = True
                stats = pipe.get_index_stats()
            st.success(f"索引构建完成：{stats['document_count']} 个文档，{stats['chunk_count']} 个 chunk")

        if col2.button("🔄 增量更新", use_container_width=True):
            pipe = init_pipeline()
            with st.spinner("正在增量更新..."):
                pipe.build_index(force_rebuild=False)
                st.session_state.index_built = True
                stats = pipe.get_index_stats()
            st.success(f"增量更新完成：{stats['document_count']} 个文档，{stats['chunk_count']} 个 chunk")

        # 索引状态
        if st.session_state.index_built and st.session_state.pipeline:
            stats = st.session_state.pipeline.get_index_stats()
            st.divider()
            st.subheader("索引状态")
            st.metric("文档数", stats["document_count"])
            st.metric("Chunk 数", stats["chunk_count"])

        # 检索调试
        st.divider()
        with st.expander("🔍 检索调试"):
            debug_query = st.text_input("输入查询，查看检索详情")
            if debug_query and st.session_state.pipeline:
                pipe = st.session_state.pipeline
                retrieved = pipe.retriever.retrieve(debug_query)
                for i, c in enumerate(retrieved, 1):
                    st.markdown(f"**{i}. 分数: {c.score:.4f}** (BM25={c.bm25_score:.3f}, "
                                f"Vector={c.vector_score:.3f}, Rerank={c.rerank_score:.3f})")
                    st.text(c.text[:200] + "...")
                    st.caption(f"来源: {c.metadata.get('source', '?')}")
                    st.divider()

        # 评测
        st.divider()
        with st.expander("📊 系统评测"):
            if st.button("运行检索评测"):
                pipe = init_pipeline()
                eval_file = os.path.join(cfg.EVAL_DIR, "eval_questions.json")
                evaluator = RAGEvaluator(pipe, eval_file)
                with st.spinner("正在评测..."):
                    report = evaluator.evaluate_retrieval()
                st.json(report)


def chat_interface():
    st.title("💬 知识库问答")
    st.caption("基于混合检索（BM25+向量）+ Reranker 重排序 + 查询改写的本地离线 RAG 系统")

    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 参考来源"):
                    for s in msg["sources"]:
                        st.markdown(f"- **{s['source']}** (相关度: {s['score']:.3f})")
                        st.text(s["text"][:150] + "...")

    # 输入框
    if question := st.chat_input("输入你的问题..."):
        if not st.session_state.index_built:
            st.warning("请先在左侧上传文档并构建索引")
            return

        pipe = init_pipeline()
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("正在检索并生成回答..."):
                # 构造历史（不含当前问题）
                history = [m for m in st.session_state.messages if m["role"] in ("user", "assistant")]
                history = [{"role": m["role"], "content": m["content"]} for m in history[:-1]]
                result = pipe.query(question, history=history)

            st.markdown(result["answer"])

            # 显示改写后的查询
            if result["rewritten_query"] != question:
                st.caption(f"🔄 查询改写: \"{result['rewritten_query']}\"")

            # 显示来源
            if result["sources"]:
                with st.expander("📎 参考来源"):
                    for s in result["sources"]:
                        st.markdown(f"- **{s['source']}** (相关度: {s['score']:.3f})")
                        st.text(s["text"][:200] + "...")

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
        })

    # 清空对话
    if st.session_state.messages:
        if st.button("🗑️ 清空对话"):
            st.session_state.messages = []
            st.rerun()


def main():
    sidebar()
    chat_interface()


if __name__ == "__main__":
    main()
