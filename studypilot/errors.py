"""统一错误类型与错误归一。

每个出网调用都要能回答"超时 / 重试 / 降级 / 留痕"，
而留痕的第一件事就是把错误分成四类，因为四类的后续动作完全不同：

    网络类 NetworkError   超时、连接失败、5xx              → 可重试
    参数类 ParamError     请求或输入非法、配置缺失          → 不重试，改输入
    限额类 QuotaError     额度或速率耗尽                    → 不重试，退避或换天
    数据类 DataError      返回结构不符、字段缺失、状态不符  → 不重试，走降级路径

每条错误都可以带"哪一步、哪个外部服务"，这是日志与轨迹留痕的要求。
"""

from __future__ import annotations


class StudyPilotError(Exception):
    """所有自定义错误的基类。"""

    kind = "未知类"
    retryable = False

    def __init__(
        self,
        message: str,
        *,
        step: str | None = None,
        service: str | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.step = step
        self.service = service
        if cause is not None:
            self.__cause__ = cause


class NetworkError(StudyPilotError):
    """超时、连接失败、服务端 5xx。"""

    kind = "网络类"
    retryable = True


class ParamError(StudyPilotError):
    """请求或输入非法、配置缺失。"""

    kind = "参数类"


class QuotaError(StudyPilotError):
    """额度或速率耗尽。"""

    kind = "限额类"


class DataError(StudyPilotError):
    """返回结构与预期不符、字段缺失、状态不允许。"""

    kind = "数据类"


# 命中这些词的错误信息，即使状态码像参数错误，也按限额处理
_QUOTA_HINTS = (
    "quota", "额度", "余额", "balance", "insufficient",
    "rate limit", "rate_limit", "限流", "限速", "too many requests",
)


def classify_http(status: int, message: str = "") -> StudyPilotError:
    """把一次失败的 HTTP 响应归到四类之一。只在失败时调用。"""
    text = f"{message}".lower()
    detail = f"HTTP {status}" + (f"：{message}" if message else "")
    if status in (402, 429) or any(h in text for h in _QUOTA_HINTS):
        return QuotaError(detail)
    if status >= 500:
        return NetworkError(detail)
    if status >= 400:
        return ParamError(detail)
    return DataError(f"{detail}（本函数只应在失败时调用）")


def classify_exception(exc: BaseException) -> StudyPilotError:
    """把任意异常归到四类之一。HTTP 层请优先用 classify_http。"""
    if isinstance(exc, StudyPilotError):
        return exc
    if isinstance(exc, TimeoutError):
        return NetworkError(str(exc) or "超时", cause=exc)
    if isinstance(exc, ConnectionError):
        return NetworkError(str(exc) or "连接失败", cause=exc)
    if isinstance(exc, (KeyError, IndexError, ValueError, TypeError)):
        return DataError(f"{exc.__class__.__name__}: {exc}", cause=exc)
    return DataError(f"未归类错误：{exc.__class__.__name__}: {exc}", cause=exc)


def error_summary(
    err: BaseException,
    *,
    step: str | None = None,
    service: str | None = None,
) -> str:
    """一行摘要，必须能看出"哪一步、哪个外部服务、什么错误"。"""
    if isinstance(err, StudyPilotError):
        step = step or err.step
        service = service or err.service
        kind, message = err.kind, str(err)
        retry = "可重试" if err.retryable else "不重试"
    else:
        kind = "未知类"
        message = f"{err.__class__.__name__}: {err}"
        retry = "不重试"

    parts = [f"[{kind}]"]
    if step:
        parts.append(f"步骤={step}")
    if service:
        parts.append(f"服务={service}")
    parts.append(f"错误={message}")
    parts.append(f"({retry})")
    return " ".join(parts)
