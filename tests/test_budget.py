"""Tests: deadlines without real network or sleeping."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from studypilot.config import LlmConfig
from studypilot.errors import NetworkError, QuotaError
from studypilot.llm import LLMClient
from studypilot.net.budget import BudgetExceeded, bounded_timeout, execution_budget, remaining_seconds
from studypilot.net.retry import call_with_retry


@pytest.fixture
def clock(monkeypatch):
    value = [100.0]
    monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: value[0])
    return value


def test_scope_restores_parent_even_on_error(clock):
    assert remaining_seconds() is None and bounded_timeout(30) == 30
    with execution_budget(10):
        clock[0] += 2
        assert bounded_timeout(30) == 8
        with pytest.raises(ValueError), execution_budget(100):
            assert remaining_seconds() == 8
            raise ValueError("exit")
        assert remaining_seconds() == 8
        with execution_budget(1):
            assert remaining_seconds() == 1
        assert remaining_seconds() == 8
    assert remaining_seconds() is None


def test_threads_do_not_inherit_the_agent_deadline(clock):
    with execution_budget(2), ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(remaining_seconds).result() is None
        assert remaining_seconds() == 2


def test_retry_clips_backoff_and_does_not_call_or_fallback_after_deadline(clock, monkeypatch):
    calls, sleeps, fallbacks = [], [], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    def fail():
        calls.append(1)
        clock[0] += 0.8
        raise NetworkError("offline")

    monkeypatch.setattr("studypilot.net.retry.time.sleep", sleep)
    with execution_budget(1), pytest.raises(BudgetExceeded):
        call_with_retry(fail, attempts=3, base_delay=10, jitter=0,
                        fallback=lambda: fallbacks.append(1))
    assert calls == [1] and fallbacks == [] and sleeps == pytest.approx([0.2])


def test_refusal_is_not_retried_with_remaining_budget(clock):
    calls = []

    def fail():
        calls.append(1)
        raise QuotaError("refused")

    with execution_budget(5), pytest.raises(QuotaError):
        call_with_retry(fail, attempts=3)
    assert calls == [1]


def test_model_retry_recomputes_timeout_after_call_and_backoff(clock, monkeypatch):
    calls = []
    client = LLMClient(LlmConfig("https://unused.invalid", "unused", "text", "vlm"), timeout=30)

    def create(**kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) == 1:
            clock[0] += 8
            raise NetworkError("timeout")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="recovered"))])

    monkeypatch.setattr(client, "_client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with execution_budget(10):
        assert call_with_retry(lambda: client.invoke([]), attempts=2, base_delay=0.5, jitter=0) == "recovered"
    assert calls == [10, 1.5]


def test_stream_is_closed_when_deadline_expires(clock, monkeypatch):
    closed = []

    class Stream:
        def __iter__(self):
            clock[0] += 2
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="late"))])

        def close(self):
            closed.append(1)

    client = LLMClient(LlmConfig("https://unused.invalid", "unused", "text", "vlm"))
    monkeypatch.setattr(client, "_client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs: Stream()))))
    with execution_budget(1), pytest.raises(BudgetExceeded):
        list(client.invoke_stream([]))
    assert closed == [1]


@pytest.mark.parametrize("operation", ["chat", "stream", "request", "embedding"])
def test_gateway_short_calls_share_remaining_timeout(clock, monkeypatch, operation):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if operation == "stream":
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))])])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))])

    def post(path, **kwargs):
        calls.append(kwargs)
        return {"ok": True}

    client = LLMClient(LlmConfig("https://unused.invalid", "unused", "text", "vlm"), timeout=30)
    monkeypatch.setattr(client, "_client", SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        embeddings=SimpleNamespace(create=create), post=post))
    with execution_budget(10):
        clock[0] += 7
        if operation == "chat":
            assert client.invoke([]) == "hi"
        elif operation == "stream":
            assert list(client.invoke_stream([])) == ["hi"]
        elif operation == "request":
            assert client.request("/rerank") == {"ok": True}
        else:
            client._embeddings(["text"], model="embed")
        assert (calls[0]["options"]["timeout"] if operation == "request" else calls[0]["timeout"]) == 3
        clock[0] += 3
        with pytest.raises(BudgetExceeded):
            client.invoke([])
    assert len(calls) == 1
