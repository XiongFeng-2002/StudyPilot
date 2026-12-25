"""重排序：基于 LLMClient 的领域封装。

rerank 不是 OpenAI 标准端点，走 llm.LLMClient.request 的通用路径拿原始 JSON，这里负责
把结果解析成"与输入文档顺序一致的相关性分数"。鉴权 / 网络 / 错误归一都在 LLMClient。
不传 client / model 时，用 KbConfig 自建网关、取默认 rerank 模型。
"""

from __future__ import annotations

import math

from ..config import load_kb_config
from ..errors import DataError
from ..llm import LLMClient
from . import _build_client


def rerank(client: LLMClient | None, query: str, documents, *, model: str | None = None) -> list[float]:
    """给一组文档打分；返回顺序与 documents 一致。"""
    documents = list(documents)
    if not documents:
        return []
    if client is None:
        client = _build_client()
    if model is None:
        model = load_kb_config().rerank_model
    body = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": len(documents),
    }
    result = client.request("/rerank", body=body)
    # 端点形态以服务商文档为准；这里按 Jina / SiliconFlow 的兼容形态解析
    try:
        items = result["results"]
        if not isinstance(items, list) or len(items) != len(documents):
            raise ValueError("评分数量不匹配")
        for item in items:
            if not isinstance(item, dict) or type(item["index"]) is not int:
                raise ValueError("评分序号非法")
            score = item["relevance_score"]
            if type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("评分数值非法")
        items = sorted(items, key=lambda d: d["index"])
        if [d["index"] for d in items] != list(range(len(documents))):
            raise ValueError("评分序号缺失、重复或越界")
        return [float(d["relevance_score"]) for d in items]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise DataError("rerank 返回缺失、重复或非法评分", service="模型服务") from exc
