"""Short request boundary; the trusted local client supplies budget, never model arguments."""
import math
import time

import anyio

from ..errors import error_summary
from ..net.budget import BudgetExceeded, execution_budget, remaining_seconds
from ..tools.contract import ToolResult


async def run_short(ctx, allowed, operation):
    arguments = (ctx.request_context.params or {}).get("arguments", {})
    metadata = (ctx.request_context.meta or {}).get("studypilot", {})
    if set(arguments) - set(allowed):
        return ToolResult.incomplete("工具参数不在声明中，不接受路径、授权或预算参数").to_dict()
    seconds = metadata.get("budget_s", 60.0) if isinstance(metadata, dict) else None
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 60:
        return ToolResult.incomplete("调用预算必须是 0 到 60 秒之间的有限数值").to_dict()

    deadline = time.monotonic() + seconds

    def run():
        with execution_budget(deadline - time.monotonic()):
            remaining_seconds()
            result = operation()
            remaining_seconds()
            return ToolResult.from_dict(result.to_dict()).to_dict()

    try:
        return await anyio.to_thread.run_sync(run, abandon_on_cancel=True)
    except BudgetExceeded as exc:
        return ToolResult.incomplete(str(exc), {"state": "budget_exceeded"}).to_dict()
    except Exception as exc:
        return ToolResult.incomplete(error_summary(exc, step="mcp.short_call")).to_dict()
