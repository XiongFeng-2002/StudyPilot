"""错误归一函数对四类错误的分类正确。"""

from studypilot.errors import (
    DataError,
    NetworkError,
    ParamError,
    QuotaError,
    StudyPilotError,
    classify_exception,
    classify_http,
    error_summary,
)


def test_rate_limit_is_quota():
    assert isinstance(classify_http(429, "too many requests"), QuotaError)


def test_payment_required_is_quota():
    assert isinstance(classify_http(402, "payment required"), QuotaError)


def test_quota_message_overrides_4xx():
    assert isinstance(classify_http(400, "今日额度已用尽"), QuotaError)


def test_server_error_is_network_and_retryable():
    err = classify_http(503, "bad gateway")
    assert isinstance(err, NetworkError)
    assert err.retryable is True


def test_client_error_is_param_and_not_retryable():
    err = classify_http(401, "unauthorized")
    assert isinstance(err, ParamError)
    assert err.retryable is False


def test_timeout_is_network():
    assert isinstance(classify_exception(TimeoutError("read timed out")), NetworkError)


def test_connection_error_is_network():
    assert isinstance(classify_exception(ConnectionError("refused")), NetworkError)


def test_file_not_found_is_data_not_retryable():
    err = classify_exception(FileNotFoundError("no such file"))
    assert isinstance(err, DataError)
    assert err.retryable is False


def test_broken_response_shape_is_data():
    assert isinstance(classify_exception(KeyError("choices")), DataError)


def test_studypilot_error_passes_through():
    err = ParamError("already classified")
    assert classify_exception(err) is err


def test_summary_shows_kind_step_service_and_message():
    err = NetworkError("连接超时", step="asr.transcribe", service="语音转写")
    summary = error_summary(err)
    for part in ("网络类", "asr.transcribe", "语音转写", "连接超时", "可重试"):
        assert part in summary


def test_summary_handles_plain_exception():
    summary = error_summary(ValueError("boom"))
    assert "未知类" in summary and "boom" in summary


def test_base_error_defaults():
    err = StudyPilotError("x")
    assert err.kind == "未知类" and err.retryable is False
