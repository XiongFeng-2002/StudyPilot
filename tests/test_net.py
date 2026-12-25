"""超时 / 可重试 / 不可重试 / 重试耗尽四种情形，降级留痕与队列。"""

import pytest

from studypilot.errors import NetworkError, QuotaError
from studypilot.net.retry import FallbackLog, call_with_retry


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda s: None)


def test_success_returns_without_retry():
    calls = []

    def fn():
        calls.append(1)
        return "ok"

    assert call_with_retry(fn) == "ok"
    assert calls == [1]


def test_timeout_retries_then_falls_back():
    log = FallbackLog()
    calls = []

    def fn():
        calls.append(1)
        raise TimeoutError("slow")

    result = call_with_retry(
        fn,
        attempts=3,
        base_delay=0.0,
        fallback=lambda: "fallback",
        detail="该片标记失败",
        step="asr.transcribe",
        service="语音转写",
        log=log,
    )
    assert result == "fallback"
    assert len(calls) == 3
    assert len(log) == 1
    rec = log.entries()[0]
    assert rec.step == "asr.transcribe"
    assert rec.service == "语音转写"
    assert rec.kind == "网络类"
    assert rec.detail == "该片标记失败"


def test_server_error_is_retryable():
    calls = []

    def fn():
        calls.append(1)
        raise NetworkError("503 bad gateway")

    call_with_retry(fn, attempts=4, base_delay=0.0, fallback=lambda: None, log=FallbackLog())
    assert len(calls) == 4


def test_quota_error_not_retried():
    calls = []

    def fn():
        calls.append(1)
        raise QuotaError("今日额度用尽")

    call_with_retry(fn, attempts=5, base_delay=0.0, fallback=lambda: None, log=FallbackLog())
    assert len(calls) == 1  # 限额类不重试


def test_recovers_after_transient_failure():
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise TimeoutError("transient")
        return "recovered"

    assert call_with_retry(fn, attempts=3, base_delay=0.0) == "recovered"
    assert len(calls) == 2


def test_exhaustion_without_fallback_raises_classified_error():
    def fn():
        raise TimeoutError("boom")

    with pytest.raises(NetworkError):
        call_with_retry(fn, attempts=2, base_delay=0.0)


def test_backoff_increases_and_caps(monkeypatch):
    sleeps = []
    monkeypatch.setattr("studypilot.net.retry.time.sleep", sleeps.append)
    calls = []

    def fn():
        calls.append(1)
        raise TimeoutError("x")

    call_with_retry(
        fn, attempts=5, base_delay=1.0, max_delay=2.0, jitter=0.0,
        fallback=lambda: None, log=FallbackLog(),
    )
    assert len(calls) == 5
    assert sleeps == [1.0, 2.0, 2.0, 2.0]
