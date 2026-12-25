"""A scoped deadline shared by short calls in one active agent turn."""

from contextlib import contextmanager
from contextvars import ContextVar
import time

from ..errors import DataError


class BudgetExceeded(DataError):
    """Non-retryable; a caller must not replace exhaustion with a fallback call."""


_deadline: ContextVar[float | None] = ContextVar("agent_deadline", default=None)


def remaining_seconds() -> float | None:
    deadline = _deadline.get()
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise BudgetExceeded("问答执行时间预算已耗尽", step="agent.budget")
    return remaining


def bounded_timeout(timeout: float) -> float:
    remaining = remaining_seconds()
    return timeout if remaining is None else min(timeout, remaining)


@contextmanager
def execution_budget(seconds: float):
    deadline = time.monotonic() + seconds
    parent = _deadline.get()
    token = _deadline.set(deadline if parent is None else min(parent, deadline))
    try:
        yield
    finally:
        _deadline.reset(token)
