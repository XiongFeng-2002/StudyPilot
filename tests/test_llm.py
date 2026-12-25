"""LLMClient 的请求构造、流式/非流式结果、错误分类。

只测外部行为，不测实现细节。mock 的是 openai SDK 的 chat.completions.create，
因为 llm.py 已切到官方 SDK。
"""

from dataclasses import replace

import httpx2
import openai
import pytest
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

from studypilot.config import KbConfig, LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.llm import LLMClient, _classify_openai_error
from studypilot.net.retry import call_with_retry


def _cfg():
    return LlmConfig(
        base_url="http://test.local/v1",
        api_key="secret-key",
        text_model="text-m",
        vlm_model="vlm-m",
    )


def _chat_result(content="hi"):
    return ChatCompletion(
        id="chat-1",
        choices=[{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        created=0,
        model="text-m",
        object="chat.completion",
    )


def _chunk(content):
    return ChatCompletionChunk(
        id="chunk-1",
        choices=[{"index": 0, "delta": {"content": content}, "finish_reason": None}],
        created=0,
        model="text-m",
        object="chat.completion.chunk",
    )


class _CompletionsStub:
    def __init__(self):
        self.calls = []
        self.respond = lambda calls: _chat_result()

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.respond(self.calls)


class _FakeClient:
    def __init__(self):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _CompletionsStub()


def _client_with_fake(monkeypatch):
    fake = _FakeClient()
    client = LLMClient(_cfg())
    monkeypatch.setattr(client, "_client", fake)
    return client, fake


def _req(method="POST", url="http://test.local/v1/chat/completions"):
    return httpx2.Request(method, url)


def _resp(status_code=200):
    return httpx2.Response(status_code, request=_req())


def test_invoke_returns_text(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    result = client.invoke([{"role": "user", "content": "hello"}])

    assert result == "hi"
    assert fake.chat.completions.calls[-1]["model"] == "text-m"
    assert fake.chat.completions.calls[-1]["messages"] == [{"role": "user", "content": "hello"}]


def test_invoke_passes_temperature_when_given(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    client.invoke([{"role": "user", "content": "x"}], temperature=0.2)
    assert fake.chat.completions.calls[-1]["temperature"] == 0.2


def test_invoke_omits_temperature_when_none(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    client.invoke([{"role": "user", "content": "x"}])
    assert "temperature" not in fake.chat.completions.calls[-1]


def test_invoke_forwards_explicit_extra_body_without_mutating_it(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    options = {"enable_thinking": False}
    client.invoke([{"role": "user", "content": "x"}], extra_body=options)
    forwarded = fake.chat.completions.calls[-1]["extra_body"]
    assert forwarded == options and forwarded is not options
    assert options == {"enable_thinking": False}


def test_default_calls_do_not_apply_answer_options_to_other_capabilities(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    client._cfg = replace(_cfg(), enable_thinking=None, summary_enable_thinking=True)
    for model in (client._cfg.text_model, client._cfg.vlm_model):
        client.invoke([{"role": "user", "content": "x"}], model=model)
        assert "extra_body" not in fake.chat.completions.calls[-1]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("global_value,override,expected", [
    (False, None, {"enable_thinking": False}),
    (False, {"enable_thinking": True}, {"enable_thinking": True}),
    (True, {"enable_thinking": False}, {"enable_thinking": False}),
    (None, None, None),
    (None, {"enable_thinking": True}, {"enable_thinking": True}),
    (False, {"enable_thinking": None}, None),
    (False, {"top_k": 20}, {"enable_thinking": False, "top_k": 20}),
    (False, {"enable_thinking": None, "top_k": 20}, {"top_k": 20}),
])
def test_chat_thinking_default_override_and_omission(monkeypatch, streaming, global_value, override, expected):
    client, fake = _client_with_fake(monkeypatch)
    client._cfg = replace(_cfg(), enable_thinking=global_value)
    saved = dict(override) if override is not None else None
    if streaming:
        fake.chat.completions.respond = lambda calls: iter([_chunk("ok")])
        assert list(client.invoke_stream([], extra_body=override)) == ["ok"]
    else:
        assert client.invoke([], extra_body=override) == "hi"
    assert fake.chat.completions.calls[-1].get("extra_body") == expected
    assert override == saved


@pytest.mark.parametrize("value", ["false", 0, 1, [], {}])
@pytest.mark.parametrize("streaming", [False, True])
def test_bad_explicit_thinking_is_rejected_before_request(monkeypatch, value, streaming):
    client, fake = _client_with_fake(monkeypatch)
    with pytest.raises(ParamError, match="enable_thinking"):
        if streaming:
            list(client.invoke_stream([], extra_body={"enable_thinking": value}))
        else:
            client.invoke([], extra_body={"enable_thinking": value})
    assert fake.chat.completions.calls == []


def test_non_chat_endpoints_do_not_receive_chat_defaults(monkeypatch):
    calls = []
    client = LLMClient(_cfg())
    fake = _FakeClient()
    fake.post = lambda *args, **kwargs: calls.append((args, kwargs)) or {"ok": True}
    fake.embeddings = type("Embeddings", (), {"create": lambda self, **kwargs: calls.append(((), kwargs)) or "vectors"})()
    monkeypatch.setattr(client, "_client", fake)
    assert client.request("/rerank", {"query": "q"}) == {"ok": True}
    assert client._embeddings(["text"], model="embed") == "vectors"
    assert calls[0][1]["body"] == {"query": "q"}
    assert calls[1][1] == {"model": "embed", "input": ["text"]}
    client._cfg = KbConfig("https://test.local", "stub", "embed", "rank")
    assert client.invoke([], model="explicit-chat-model") == "hi"
    assert "extra_body" not in fake.chat.completions.calls[-1]


def test_invoke_stream_yields_text_deltas(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    fake.chat.completions.respond = lambda calls: iter([_chunk("你"), _chunk("好"), _chunk("")])

    chunks = list(client.invoke_stream([{"role": "user", "content": "x"}]))
    assert chunks == ["你", "好"]
    assert fake.chat.completions.calls[-1]["stream"] is True


def test_bad_response_shape_raises_data_error(monkeypatch):
    client, fake = _client_with_fake(monkeypatch)
    fake.chat.completions.respond = lambda calls: ChatCompletion(
        id="x", choices=[], created=0, model="m", object="chat.completion"
    )
    with pytest.raises(DataError):
        client.invoke([{"role": "user", "content": "x"}])


def test_error_classification_mapping():
    cases = [
        (openai.APITimeoutError(_req()), NetworkError),
        (openai.APIConnectionError(message="boom", request=_req()), NetworkError),
        (openai.InternalServerError("bad gateway", response=_resp(500), body=None), NetworkError),
        (openai.RateLimitError("rate limit", response=_resp(429), body=None), QuotaError),
        (openai.BadRequestError("bad", response=_resp(400), body=None), ParamError),
        (openai.AuthenticationError("unauth", response=_resp(401), body=None), ParamError),
        (openai.PermissionDeniedError("denied", response=_resp(403), body=None), ParamError),
        (openai.NotFoundError("missing", response=_resp(404), body=None), ParamError),
        (openai.APIResponseValidationError(_resp(200), body=None), DataError),
    ]
    for exc, kind in cases:
        assert isinstance(_classify_openai_error(exc), kind), f"{exc!r} 应归类为 {kind.__name__}"


def test_retryable_error_has_retryable_flag():
    assert _classify_openai_error(openai.APITimeoutError(_req())).retryable is True
    assert _classify_openai_error(openai.RateLimitError("rl", response=_resp(429), body=None)).retryable is False


def test_conflict_error_is_param_not_retryable():
    err = _classify_openai_error(openai.ConflictError("conflict", response=_resp(409), body=None))
    assert isinstance(err, ParamError)
    assert err.retryable is False


def test_integrates_with_call_with_retry(monkeypatch):
    """客户端错误分类正确 → call_with_retry 会重试网络类错误、恢复后成功。"""
    client, fake = _client_with_fake(monkeypatch)
    state = {"count": 0}

    def flaky(calls):
        state["count"] += 1
        if state["count"] < 3:
            raise openai.InternalServerError("flaky", response=_resp(503), body=None)
        return _chat_result("recovered")

    fake.chat.completions.respond = flaky
    result = call_with_retry(
        lambda: client.invoke([{"role": "user", "content": "x"}]),
        attempts=3, base_delay=0.0,
    )
    assert result == "recovered"
    assert state["count"] == 3
