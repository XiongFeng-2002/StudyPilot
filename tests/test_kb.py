"""Embed / rerank 基于 LLMClient 的解析正确性。

这里不测网络与错误归一（那是 LLMClient 的职责，见 test_llm.py），只测结果解析与顺序。
"""

import pytest
from openai.types import CreateEmbeddingResponse

from studypilot.errors import DataError
from studypilot.kb.embedding import embed
from studypilot.kb.rerank import rerank
from studypilot.net.retry import call_with_retry


def _embed_result(pairs):
    """pairs: [(index, embedding), ...]，故意乱序，验证按 index 重排。"""
    return CreateEmbeddingResponse(
        object="list",
        data=[{"index": i, "object": "embedding", "embedding": v} for i, v in pairs],
        model="emb-m",
        usage={"prompt_tokens": 1, "total_tokens": 1},
    )


class _FakeLLM:
    def __init__(self):
        self.embeddings_result = _embed_result([(0, [1.0])])
        self.embeddings_calls = []
        self.request_result = {"results": [{"index": 0, "relevance_score": 0.9}]}
        self.request_calls = []

    def _embeddings(self, texts, *, model):
        self.embeddings_calls.append({"texts": list(texts), "model": model})
        return self.embeddings_result

    def request(self, path, body=None):
        self.request_calls.append({"path": path, "body": body})
        return self.request_result


def test_embed_sorts_by_index():
    client = _FakeLLM()
    client.embeddings_result = _embed_result([(2, [0.2, 0.3]), (0, [1.0, 0.0]), (1, [0.5, 0.5])])

    result = embed(client, ["a", "b", "c"], model="emb-m")
    assert result == [[1.0, 0.0], [0.5, 0.5], [0.2, 0.3]]
    assert client.embeddings_calls[-1] == {"texts": ["a", "b", "c"], "model": "emb-m"}


def test_embed_bad_shape_raises_data_error():
    client = _FakeLLM()
    client.embeddings_result = CreateEmbeddingResponse(
        object="list", data=[], model="emb-m", usage={"prompt_tokens": 0, "total_tokens": 0}
    )
    # data 为空 → sorted 后取不到 embedding，走 DataError
    with pytest.raises(DataError):
        embed(client, ["a"], model="emb-m")


def test_rerank_sorts_by_index():
    client = _FakeLLM()
    client.request_result = {
        "results": [
            {"index": 1, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.3},
        ]
    }

    result = rerank(client, "q", ["d0", "d1"], model="rerank-m")
    assert result == [0.3, 0.9]
    assert client.request_calls[-1]["path"] == "/rerank"
    assert client.request_calls[-1]["body"] == {
        "model": "rerank-m", "query": "q", "documents": ["d0", "d1"], "top_n": 2,
    }


def test_rerank_bad_shape_raises_data_error():
    client = _FakeLLM()
    client.request_result = {"unexpected": True}
    with pytest.raises(DataError):
        rerank(client, "q", ["d0"], model="rerank-m")


@pytest.mark.parametrize("response", [None, [], {}, {"results": None}, {"results": {}},
                                     {"results": []}, {"results": [None]},
                                     {"results": [{}]}, {"results": [{"index": 0}]},
                                     {"results": [{"relevance_score": 0.5}]}])
def test_rerank_rejects_malformed_response(response):
    client = _FakeLLM()
    client.request_result = response
    with pytest.raises(DataError, match="rerank 返回"):
        rerank(client, "q", ["d0"], model="rerank-m")
    assert len(client.request_calls) == 1


@pytest.mark.parametrize("indices", [[0], [0, 1, 2], [0, 0], [-1, 0], [0, 2],
                                     [False, 1], [0, True], [0.0, 1], ["0", 1], [None, 1]])
def test_rerank_rejects_inexact_indices(indices):
    client = _FakeLLM()
    client.request_result = {"results": [{"index": i, "relevance_score": 0.5} for i in indices]}
    with pytest.raises(DataError):
        rerank(client, "q", ["d0", "d1"], model="rerank-m")


@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf"),
                                  True, False, "0.9", None, [], {}, 10 ** 400])
def test_rerank_rejects_invalid_scores(score):
    client = _FakeLLM()
    client.request_result = {"results": [{"index": 0, "relevance_score": score}]}
    with pytest.raises(DataError):
        rerank(client, "q", ["d0"], model="rerank-m")


def test_rerank_accepts_finite_scores_without_range_assumption():
    client = _FakeLLM()
    client.request_result = {"results": [
        {"index": 2, "relevance_score": 12.5}, {"index": 0, "relevance_score": -2},
        {"index": 1, "relevance_score": 0},
    ]}
    assert rerank(client, "q", iter(["d0", "d1", "d2"]), model="rerank-m") == [-2.0, 0.0, 12.5]
    assert client.request_calls[0]["body"]["documents"] == ["d0", "d1", "d2"]
    assert client.request_calls[0]["body"]["top_n"] == 3


def test_rerank_empty_does_not_load_config_or_build_client(monkeypatch):
    def unexpected():
        pytest.fail("empty input must not load config or build client")

    monkeypatch.setattr("studypilot.kb.rerank.load_kb_config", unexpected)
    monkeypatch.setattr("studypilot.kb.rerank._build_client", unexpected)
    assert rerank(None, "q", iter([])) == []
    client = _FakeLLM()
    assert rerank(client, "q", [], model="rerank-m") == []
    assert client.request_calls == []


def test_rerank_invalid_response_is_not_retried():
    client = _FakeLLM()
    client.request_result = {"results": [{"index": 0, "relevance_score": float("nan")}]}
    with pytest.raises(DataError):
        call_with_retry(lambda: rerank(client, "q", ["d0"], model="rerank-m"), attempts=2)
    assert len(client.request_calls) == 1
