"""向量化：基于 LLMClient 的领域封装。

这里只管"把一组文本变成按输入顺序对应的浮点向量"，不碰鉴权 / 网络 / 错误归一——
那些都在 llm.LLMClient 里。不传 client / model 时，用 KbConfig 自建网关、取默认向量模型。
"""

from __future__ import annotations

import math

from ..config import load_kb_config
from ..errors import DataError
from ..llm import LLMClient
from . import _build_client


def embed(client: LLMClient | None, texts, *, model: str | None = None) -> list[list[float]]:
    """批量向量化；返回顺序与 texts 一致。"""
    texts = list(texts)
    if not texts:
        return []
    if client is None:
        client = _build_client()
    if model is None:
        model = load_kb_config().embedding_model
    response = client._embeddings(texts, model=model)
    try:
        items = sorted(response.data, key=lambda d: d.index)
    except (AttributeError, TypeError, IndexError) as exc:
        raise DataError(f"embeddings 返回结构不符：{exc}", service="模型服务") from exc
    try:
        vectors = [d.embedding for d in items]
        if ([d.index for d in items] != list(range(len(texts))) or not vectors or not vectors[0]
                or any(len(v) != len(vectors[0]) or not any(v)
                       or any(type(x) not in (int, float) or not math.isfinite(x) for x in v) for v in vectors)):
            raise ValueError("向量数量、序号、维数或数值非法")
        return vectors
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise DataError("embeddings 返回缺失、重复或非法向量", service="知识库") from exc
