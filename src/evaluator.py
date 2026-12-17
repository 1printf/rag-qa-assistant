# -*- coding: utf-8 -*-
"""
RAG 系统评测模块
支持：
1. 基于 RAGAS 的自动评测（答案相关性、忠实度、上下文相关性）
2. 基于人工标注测试集的检索命中率评测（Top-K Hit Rate, MRR）
3. 失败案例分类与分析
"""
import os
import json
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class EvalQuestion:
    question: str
    answer: str           # 参考答案
    question_type: str    # single_hop / multi_hop / coreference / negation
    source_doc: str       # 答案所在文档


@dataclass
class EvalResult:
    question: str
    question_type: str
    retrieved_sources: List[str]
    hit: bool             # 检索是否命中正确文档
    hit_at_k: Dict[int, bool]
    answer: str
    reference_answer: str
    ragas_scores: Dict[str, float]
    failure_type: Optional[str]  # retrieval_miss / split_fracture / context_too_long / None


class RAGEvaluator:
    """RAG 系统评测器"""

    def __init__(self, pipeline, eval_file: str = None):
        self.pipeline = pipeline
        self.eval_file = eval_file
        self.questions = self._load_questions()

    def _load_questions(self) -> List[EvalQuestion]:
        if not self.eval_file or not os.path.exists(self.eval_file):
            logger.warning(f"评测集不存在: {self.eval_file}")
            return []
        with open(self.eval_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [EvalQuestion(**q) for q in data]

    def evaluate_retrieval(self, top_ks: List[int] = None) -> Dict:
        """
        评测检索质量：Hit Rate @ K, MRR
        """
        top_ks = top_ks or [1, 3, 5]
        if not self.questions:
            return {"error": "无评测数据"}

        hits = {k: 0 for k in top_ks}
        mrr_sum = 0.0
        type_stats = {}  # 按问题类型统计

        for q in self.questions:
            result = self.pipeline.retriever.retrieve(q.question)
            retrieved_sources = [c.metadata.get("source", "") for c in result]

            # 找正确答案的位置
            rank = None
            for i, src in enumerate(retrieved_sources, 1):
                if q.source_doc in src:
                    rank = i
                    break

            for k in top_ks:
                if rank is not None and rank <= k:
                    hits[k] += 1

            if rank is not None:
                mrr_sum += 1.0 / rank

            # 按类型统计
            qt = q.question_type
            if qt not in type_stats:
                type_stats[qt] = {"total": 0, "hit@5": 0}
            type_stats[qt]["total"] += 1
            if rank is not None and rank <= 5:
                type_stats[qt]["hit@5"] += 1

        n = len(self.questions)
        return {
            "total_questions": n,
            "hit_rate": {f"hit@{k}": hits[k] / n for k in top_ks},
            "mrr": mrr_sum / n,
            "by_type": {
                qt: {"total": s["total"], "hit@5": s["hit@5"] / s["total"] if s["total"] else 0}
                for qt, s in type_stats.items()
            },
        }

    def evaluate_ragas(self, sample_size: int = None) -> Dict:
        """
        使用 RAGAS 评测答案质量（faithfulness, answer_relevancy, context_relevancy）
        """
        try:
            from ragas import evaluate
            from ragas.metrics import faithfulness, answer_relevancy, context_relevancy
            from datasets import Dataset
        except ImportError:
            logger.warning("RAGAS 未安装，跳自动评测。pip install ragas datasets")
            return {"error": "ragas not installed"}

        questions = self.questions[:sample_size] if sample_size else self.questions
        if not questions:
            return {"error": "无评测数据"}

        data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
        for q in questions:
            result = self.pipeline.query(q.question)
            data["question"].append(q.question)
            data["answer"].append(result["answer"])
            data["contexts"].append([c["text"] for c in result["retrieved_chunks"]])
            data["ground_truth"].append(q.answer)

        dataset = Dataset.from_dict(data)
        score = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_relevancy])
        return score.to_dict()

    def analyze_failures(self) -> List[EvalResult]:
        """
        对每个问题做完整评测，并分类失败原因
        """
        results = []
        for q in self.questions:
            result = self.pipeline.query(q.question)
            retrieved_sources = [c["metadata"].get("source", "") for c in result["retrieved_chunks"]]
            hit = any(q.source_doc in s for s in retrieved_sources)

            # 失败分类
            failure_type = None
            if not hit:
                failure_type = "retrieval_miss"
            elif not result["retrieved_chunks"]:
                failure_type = "retrieval_miss"
            else:
                # 检查是否切分断裂（上下文太短或不完整）
                total_context_len = sum(len(c["text"]) for c in result["retrieved_chunks"])
                if total_context_len < 100:
                    failure_type = "split_fracture"
                # 检查答案是否回避问题
                if "无法回答" in result["answer"] or "没有相关" in result["answer"]:
                    failure_type = "context_too_long" if total_context_len > 2000 else "retrieval_miss"

            results.append(EvalResult(
                question=q.question,
                question_type=q.question_type,
                retrieved_sources=retrieved_sources,
                hit=hit,
                hit_at_k={},
                answer=result["answer"],
                reference_answer=q.answer,
                ragas_scores={},
                failure_type=failure_type,
            ))
        return results

    def run_full_evaluation(self, output_file: str = None) -> Dict:
        """运行完整评测并输出报告"""
        report = {
            "retrieval": self.evaluate_retrieval(),
            "failure_analysis": [asdict(r) for r in self.analyze_failures()],
        }
        # 统计失败类型
        failures = [r for r in report["failure_analysis"] if r["failure_type"]]
        report["failure_summary"] = {}
        for r in failures:
            ft = r["failure_type"]
            report["failure_summary"][ft] = report["failure_summary"].get(ft, 0) + 1

        if output_file:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            logger.info(f"评测报告已保存: {output_file}")

        return report
