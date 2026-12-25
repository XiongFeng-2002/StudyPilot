"""网络调用的重试与降级包装。

只做"包装"这一件事：给定一个真正发请求的函数 fn，按配置重试（指数退避 + 抖动）、
区分可重试与不可重试错误、耗尽后走降级钩子并记一条留痕。

不做什么：
  · 不实现任何具体服务调用（fn 由调用方传进来）；
  · 不设墙钟超时——真正的超时是各 HTTP 客户端自己的事，这里只负责
    "超时这种网络类错误该不该重试、重试几次"；
  · 不决定各调用各自的超时 / 重试参数（具体参数由各调用方传入）。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable

from ..errors import StudyPilotError, classify_exception
from .budget import BudgetExceeded, remaining_seconds


@dataclass(frozen=True)
class FallbackRecord:
    """一条降级留痕：哪一步、哪个服务、哪类错误、缺了什么、何时。"""

    step: str | None
    service: str | None
    kind: str
    detail: str
    at: float


class FallbackLog:
    """调用内的可查询留痕；持久审计由工具结果、产物状态和现有轨迹承担。"""

    def __init__(self) -> None:
        self._entries: list[FallbackRecord] = []

    def record(
        self,
        *,
        step: str | None,
        service: str | None,
        kind: str,
        detail: str,
    ) -> None:
        self._entries.append(
            FallbackRecord(step=step, service=service, kind=kind, detail=detail, at=time.time())
        )

    def entries(self) -> list[FallbackRecord]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)


def _backoff(attempt: int, base_delay: float, max_delay: float, jitter: float) -> float:
    delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
    if jitter:
        delay *= 1 + random.uniform(-jitter, jitter)
    return max(delay, 0.0)


def call_with_retry(
    fn: Callable[[], Any],
    *,
    attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    jitter: float = 0.1,
    fallback: Callable[[], Any] | None = None,
    step: str | None = None,
    service: str | None = None,
    detail: str | None = None,
    log: FallbackLog | None = None,
) -> Any:
    """按配置调用 fn；失败按错误类别决定重试与否；耗尽后走 fallback 并记留痕。

    可重试的只有网络类错误（超时、连接失败、5xx）；参数类 / 限额类 / 数据类不重试——
    尤其限额类，无意义地重试只会更快把额度烧光。

    返回 fn 的结果；重试耗尽且给了 fallback 时返回 fallback()；
    没给 fallback 时抛出归一后的 StudyPilotError（原始异常挂在 __cause__ 上）。
    """
    if attempts < 1:
        raise ValueError("attempts 必须 >= 1")

    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        remaining_seconds()
        try:
            return fn()
        except BudgetExceeded:
            raise
        except Exception as exc:
            last = exc
            err = exc if isinstance(exc, StudyPilotError) else classify_exception(exc)
            if not err.retryable or attempt == attempts:
                break
            remaining = remaining_seconds()
            delay = _backoff(attempt, base_delay, max_delay, jitter)
            time.sleep(delay if remaining is None else min(delay, remaining))

    err = (
        last
        if isinstance(last, StudyPilotError)
        else classify_exception(last if last is not None else RuntimeError("未知错误"))
    )
    if log is not None:
        log.record(
            step=step,
            service=service,
            kind=err.kind,
            detail=detail if detail is not None else (fallback.__name__ if fallback else "无降级"),
        )
    remaining_seconds()
    if fallback is not None:
        return fallback()
    raise err
