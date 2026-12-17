# -*- coding: utf-8 -*-
"""
查询改写模块
多轮对话中，用户的后续问题常包含指代（"它""这个""上面说的"），
需要结合历史对话把问题改写为独立、完整的查询，再送去检索。
"""
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# 改写 Prompt：要求模型基于对话历史把当前问题改写为独立查询
REWRITE_PROMPT = """你是一个查询改写助手。给定对话历史和当前用户问题，
请将当前问题改写为一个不依赖上下文、语义完整的独立查询。

要求：
1. 补全省略的主语和指代（如"它""这个""该方法"等）
2. 保留原始问题的核心意图和关键词
3. 只输出改写后的查询，不要解释，不要加引号

对话历史：
{history}

当前问题：{question}

改写后的查询："""


class QueryRewriter:
    """基于 LLM 的查询改写器"""

    def __init__(self, ollama_url: str = "http://localhost:11434", model: str = "qwen2.5:7b"):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                import requests
                self._client = requests
            except ImportError:
                raise ImportError("需要 requests")
        return self._client

    def rewrite(self, question: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """
        改写当前问题
        history: [{"role": "user"/"assistant", "content": "..."}]
        """
        if not history:
            return question

        # 只保留最近 3 轮，避免上下文过长
        recent = history[-6:] if len(history) > 6 else history
        history_text = "\n".join(
            f"{'用户' if h['role'] == 'user' else '助手'}: {h['content']}"
            for h in recent
        )

        prompt = REWRITE_PROMPT.format(history=history_text, question=question)

        try:
            client = self._get_client()
            resp = client.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.0, "num_predict": 200},
                },
                timeout=30,
            )
            resp.raise_for_status()
            rewritten = resp.json()["response"].strip()
            # 清理可能的引号
            rewritten = rewritten.strip('"').strip("'").strip()
            logger.info(f"查询改写: '{question}' -> '{rewritten}'")
            return rewritten if rewritten else question
        except Exception as e:
            logger.warning(f"查询改写失败，使用原问题: {e}")
            return question
