"""知识库（kb = knowledge base）。

职责：笔记按条目切块、向量化（embedding.py）、重排序（rerank.py）、Chroma 向量化入库、
BM25（jieba）、混合检索、按材料 / 时间范围过滤。
不做什么：不生成笔记（pipeline/），不做评测（eval/）。
"""

from __future__ import annotations

from ..config import load_kb_config
from ..llm import LLMClient


def _build_client() -> LLMClient:
    """按 KbConfig 建一个走知识库服务（向量 / rerank）的模型网关。"""
    cfg = load_kb_config()
    return LLMClient(cfg)
