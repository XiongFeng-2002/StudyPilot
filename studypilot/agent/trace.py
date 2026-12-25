"""One durable row per turn, structured reads and diagnostic replay."""

import json
import math
import time

from ..errors import DataError, ParamError
from ..storage.repository import list_traces
from ..tools.contract import ToolResult
from .context import preview_text, public_data


VERSION = "agent-trace-v1"


def _dump(value):
    try:
        return json.dumps(public_data(value), ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError) as exc:
        raise DataError("轨迹内容不是合法公开 JSON", step="agent.trace") from exc


def _digest(text):
    try:
        value = json.loads(text or "null")
    except ValueError:
        value = None
    if isinstance(value, dict) and value.get("version") == VERSION:
        return value
    return {"version": "legacy", "result": preview_text(text or "", 2000)}


class TraceRecorder:
    """Pass as on_event; use a connection owned by the runtime's driving thread."""

    def __init__(self, conn, task_id: str):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ParamError("轨迹任务 ID 必须是非空文本", step="agent.trace")
        self.conn, self.task_id = conn, task_id

    def __call__(self, event: dict):
        kind, turn = event.get("event"), event.get("turn")
        if event.get("task_id") != self.task_id or kind not in ("turn", "resume", "stop") or type(turn) is not int or turn < 1:
            raise ParamError("轨迹事件类型、轮次或任务绑定不合法", step="agent.trace")
        status = event.get("status")
        if status not in ("ready", "waiting", "done", "failed") or (kind == "resume" and status != "ready") or (kind == "stop" and status != "done"):
            raise ParamError("轨迹事件状态不合法", step="agent.trace")
        if kind == "turn" and status == "waiting":
            pending = event.get("waiting") or {}
            if (pending.get("task_id"), pending.get("turn"), pending.get("tool_name")) != (self.task_id, turn, event.get("tool_name")) or not pending.get("wait_id"):
                raise DataError("等待轨迹缺少本轮绑定", step="agent.trace")
        latency = event.get("latency_ms", 0)
        if type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0:
            raise ParamError("轨迹耗时必须是有限非负数", step="agent.trace")
        with self.conn:
            # Obtain the write lock before reading, so duplicate callbacks cannot race.
            self.conn.execute("UPDATE agent_trace SET turn=turn WHERE session_id=? AND turn=?", (self.task_id, turn))
            rows = self.conn.execute("SELECT * FROM agent_trace WHERE session_id=? AND turn=?", (self.task_id, turn)).fetchall()
            if len(rows) > 1:
                raise DataError("已有重复轮次轨迹，不能猜测应更新哪条", step="agent.trace")
            old = dict(rows[0]) if rows else None
            previous = _digest(old["result_digest"]) if old else {}
            if kind != "turn" and (old is None or previous.get("version") != VERSION):
                raise DataError("恢复/停止事件缺少对应的新格式轨迹", step="agent.trace")
            payload = dict(previous) if kind != "turn" else {"version": VERSION}
            for key in ("status", "answer", "stop_reason", "prompt_version", "prompt_sha256", "action_protocol_version", "reused_from_turn"):
                if key in event:
                    value = event[key]
                    payload[key] = preview_text(value, 2000) if key == "answer" and value is not None else value
            payload["event"] = kind
            if kind == "turn":
                payload.update(model_calls=event.get("model_calls", 0), result_reused=event.get("result_reused", False),
                               waiting=event.get("waiting"))
                if event.get("corrects_turn") is not None:
                    payload["corrects_turn"] = event["corrects_turn"]
            elif kind == "resume":
                payload.update(waiting=None, resumed_wait=event.get("resumed_wait"))
            if event.get("result") is not None:
                result = ToolResult.from_dict(event["result"])
                payload["result"] = {"outcome": result.outcome.value,
                    "reason": preview_text(result.reason, 2000) if result.reason else None,
                    "data": preview_text(_dump(result.data), 2000)}
                if "found" in result.data:
                    payload["result"]["found"] = result.data["found"]
                if event.get("tool_name") == "load_skill" and result.is_ok:
                    payload["result"]["skill"] = {key: result.data[key] for key in ("name", "version")}
            name = event.get("tool_name", old["tool_name"] if old else None)
            arguments = _dump(event["arguments"]) if "arguments" in event else old["arguments_json"] if old else "{}"
            error = event.get("error", old["error"] if old else None)
            error = error[:2000] if error else None
            elapsed = round(latency) if kind == "turn" else old["latency_ms"]
            values = (name, arguments, _dump(payload), error, elapsed)
            if old and values == tuple(old[k] for k in ("tool_name", "arguments_json", "result_digest", "error", "latency_ms")):
                return
            if kind == "turn" and old:
                raise DataError("同轮轨迹内容冲突，不覆盖已提交记录", step="agent.trace")
            if kind != "turn":
                if name != old["tool_name"] or arguments != old["arguments_json"]:
                    raise DataError("恢复/停止事件更换了原工具或参数", step="agent.trace")
                if kind == "resume" and (previous.get("status") != "waiting" or
                        _dump(previous.get("waiting")) != _dump(event.get("resumed_wait"))):
                    raise DataError("恢复事件不匹配原等待", step="agent.trace")
                if kind == "stop" and previous.get("status") != "ready":
                    raise DataError("停止事件不能覆盖尚未恢复或已结束的轮次", step="agent.trace")
                self.conn.execute("UPDATE agent_trace SET tool_name=?, arguments_json=?, result_digest=?, error=?, latency_ms=? WHERE id=?",
                                  (*values, old["id"]))
            else:
                self.conn.execute("INSERT INTO agent_trace (tool_name, arguments_json, result_digest, error, latency_ms, session_id, turn, created_at)"
                                  " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (*values, self.task_id, turn, time.time()))


def read_traces(conn, task_id: str) -> list[dict]:
    """Read-only view for UI/evaluation; legacy free-text digests remain readable."""
    output = []
    for row in list_traces(conn, task_id):
        try:
            arguments = json.loads(row["arguments_json"] or "{}")
        except ValueError as exc:
            raise DataError("轨迹参数 JSON 损坏", step="agent.trace") from exc
        output.append({"id": row["id"], "task_id": row["session_id"], "turn": row["turn"],
                       "tool_name": row["tool_name"], "arguments": arguments, "error": row["error"],
                       "created_at": row["created_at"], "latency_ms": row["latency_ms"], **_digest(row["result_digest"])})
    return output


def format_replay(rows: list[dict]) -> str:
    if not rows:
        return "暂无轨迹。"
    lines = []
    for row in rows:
        result = row.get("result") or {}
        preview = result.get("data", result)
        detail = preview.get("text", "") + ("（摘要已截断）" if preview.get("truncated") else "")
        response = row.get("answer") or {}
        answer = response.get("text", "") + ("（回复已截断）" if response.get("truncated") else "")
        name = row['tool_name'] or ("reply" if row.get("status") == "done" and not result else "model")
        lines.append(f"第{row['turn']}轮 {name} | 状态={row.get('status', 'legacy')}"
                     f" | 耗时={row['latency_ms']}ms | 事件={row.get('event', 'legacy')}"
                     f" | 复用结果={row.get('result_reused', False)} | 参数={_dump(row['arguments'])}"
                     f" | 结果={detail} | 回复={answer} | 错误={row['error'] or ''}"
                     f" | 收口={row.get('stop_reason') or ''}"
                     + (f" | 纠正轮次={row['corrects_turn']}" if "corrects_turn" in row else "")
                     + (" | Skill=" + _dump(result["skill"]) if "skill" in result else ""))
    return "\n".join(lines)
