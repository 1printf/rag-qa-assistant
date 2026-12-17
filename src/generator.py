# -*- coding: utf-8 -*-
"""
LLM 生成模块
基于检索上下文生成回答，强制要求"仅基于资料回答"，并附来源引用。
"""
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一个严谨的知识库问答助手。请严格遵循以下规则：
1. 只能基于提供的参考资料回答问题，不得编造资料中没有的信息
2. 如果参考资料中没有相关内容，明确回答"根据现有资料无法回答该问题"
3. 回答要简洁准确，分点说明时使用序号
4. 在回答末尾用 [来源: 文件名] 标注引用的资料来源
"""

USER_PROMPT_TEMPLATE = """参考资料：
{context}

问题：{question}

请基于以上参考资料回答问题。"""


@dataclass
class Answer:
    text: str
    sources: List[Dict]
    context_chunks: List[str]


class LLGenerator:
    """基于 Ollama 的生成器"""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

    def _get_client(self):
        if self._client is None:
            import requests
            self._client = requests
        return self._client

    def generate(self, question: str, context_chunks: List) -> Answer:
        """
        基于检索到的上下文生成回答
        context_chunks: List[RetrievedChunk]
        """
        if not context_chunks:
            return Answer(
                text="根据现有资料无法回答该问题（未检索到相关内容）。",
                sources=[],
                context_chunks=[],
            )

        # 组装上下文
        context_parts = []
        sources = []
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk.metadata.get("source", "未知")
            context_parts.append(f"[资料{i} | 来源: {source}]\n{chunk.text}")
            sources.append({"source": source, "score": chunk.score, "text": chunk.text[:200]})

        context = "\n\n".join(context_parts)
        user_prompt = USER_PROMPT_TEMPLATE.format(context=context, question=question)

        try:
            client = self._get_client()
            resp = client.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            answer_text = resp.json()["message"]["content"].strip()
        except Exception as e:
            logger.error(f"LLM 生成失败: {e}")
            answer_text = f"生成失败: {e}"

        return Answer(
            text=answer_text,
            sources=sources,
            context_chunks=[c.text for c in context_chunks],
        )
