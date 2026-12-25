"""In-memory turns, waiting/resume, bounds and trace hooks.

No material pipeline bindings, UI or checkpoints.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from enum import Enum
import json
import math
import re
import threading
import time
from typing import Any

from ..config import ContextConfig, LlmConfig
from ..errors import DataError, ParamError, StudyPilotError, classify_exception, error_summary
from ..llm import LLMClient
from ..net.retry import call_with_retry
from ..net.budget import BudgetExceeded, execution_budget, remaining_seconds
from ..tools.contract import STAGE_TOOL_SPECS, ToolResult
from .context import TaskContext, ToolObservation, preview_text
from .prompt import build_agent_input
from .registry import ToolRegistry


ACTION_PROTOCOL_VERSION = "agent-action-v2"
_STAGE_TOOLS = frozenset(spec.name for spec in STAGE_TOOL_SPECS)
ACTION_PROTOCOL = """[动作协议：agent-action-v2]
每轮只输出一个 JSON 对象，不输出解释或多个动作。
调用工具：{"type":"tool","name":"工具名","arguments":{}}
向用户回复并结束本轮任务：{"type":"reply","text":"回复正文"}
工具动作可另附 material_ids 正整数数组，表示本轮选定的材料；它不是授权。
工具参数必须来自工具清单，不能填写确认/授权参数绕过运行时检查。

以下是互相独立的场景示例，只示范动作格式，不是必须依次执行的流程。示例中的材料与文字不代表当前任务事实。
场景：用户想知道库里有哪些材料，当前工具清单有 list_materials。
输出：{"type":"tool","name":"list_materials","arguments":{}}
场景：已确认需要补齐材料7的笔记，尚未获得处理授权，需要用户确认。费用无法准确估计。
输出：{"type":"tool","name":"ask_user","arguments":{"question":"是否确认补齐材料7的笔记？本次费用目前无法准确估计。"},"material_ids":[7]}
场景：用户只要求列出材料，list_materials 已成功返回空清单，可以交付结果并结束。
输出：{"type":"reply","text":"材料库当前没有材料。"}
所有工具都使用相同的 type=tool、name、arguments 结构，工具名不是 type。
格式校验失败时，未执行该动作；根据校验反馈重新输出一个合法动作。连续第二次格式错误即停止；纠正占用原轮数和时间预算，不是网络重试。
"""


def _invalid_output_preview(raw, api_key: str, *, position: int | None = None) -> dict:
    text = raw if isinstance(raw, str) else f"<非文本输出：{type(raw).__name__}>"
    # Positioned excerpts retain offsets while masking the entire output before slicing.
    mask = lambda value: "*" * len(value) if position is not None else "[REDACTED]"
    if api_key:
        text = text.replace(api_key, mask(api_key))
    text = re.sub(r'(?i)("(?:api_?key|access_token|authorization(?:_token)?|credentials)"\s*:\s*)"((?:\\.|[^"\\])*)"',
                  lambda match: match[1] + '"' + mask(match[2]) + '"', text)
    text = re.sub(r"(?i)(Bearer\s+)([^\s\",}]+)", lambda match: match[1] + mask(match[2]), text)
    if position is not None:
        start, end = max(0, position - 120), min(len(text), position + 120)
        return {"text": text[start:end], "truncated": start > 0 or end < len(text)}
    return preview_text(text, 400)


def _comparable_arguments(name, arguments):
    """Only the nullable QA material filter treats explicit null as omission."""
    return {key: value for key, value in arguments.items()
            if not (name == "search_notes" and key == "material_id" and value is None)}


class RuntimeStatus(str, Enum):
    READY = "ready"
    WAITING = "waiting"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class PendingWait:
    task_id: str
    wait_id: str
    turn: int
    tool_name: str
    wait_for: str
    material_ids: tuple[int, ...]


@dataclass(frozen=True)
class RuntimeState:
    task: TaskContext
    user_message: str
    status: RuntimeStatus = RuntimeStatus.READY
    turn: int = 0
    history: tuple[ToolObservation, ...] = ()
    conversation: tuple[Mapping[str, str], ...] = ()
    waiting: PendingWait | None = None
    answer: str | None = None
    error: str | None = None
    active_elapsed_s: float = 0.0
    stop_reason: str | None = None


def _reject_constant(value: str):
    raise DataError("模型动作不能含非有限数字", step="agent.parse")


def _unique_object(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise DataError("模型动作不能含重复字段", step="agent.parse")
        data[key] = value
    return data


def parse_decision(raw: str) -> dict:
    """Validate the wire action before any tool side effects."""
    if not isinstance(raw, str):
        raise DataError("模型动作必须是 JSON 文本", step="agent.parse")
    text = raw.strip()
    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        if lines[0] in ("```", "```json") and lines[-1] == "```":
            text = "\n".join(lines[1:-1])
    try:
        data = json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_unique_object)
        json.dumps(data, allow_nan=False)
    except json.JSONDecodeError as exc:
        raise DataError(f"模型动作不是合法 JSON：第{exc.lineno}行第{exc.colno}列，{exc.msg}", step="agent.parse") from exc
    except (ValueError, TypeError, RecursionError) as exc:
        raise DataError("模型动作不是合法 JSON", step="agent.parse") from exc
    if not isinstance(data, dict):
        raise DataError("每轮必须输出一个动作对象", step="agent.parse")
    if data.get("type") == "reply":
        if set(data) != {"type", "text"} or not isinstance(data["text"], str) or not data["text"].strip():
            raise DataError("回复动作必须只有 type 和非空 text", step="agent.parse")
    elif data.get("type") == "tool":
        if not {"type", "name", "arguments"} <= set(data) or set(data) - {"type", "name", "arguments", "material_ids"}:
            raise DataError("工具动作字段不符合协议", step="agent.parse")
        if not isinstance(data["name"], str) or not data["name"].strip() or not isinstance(data["arguments"], dict):
            raise DataError("工具动作必须有工具名与参数对象", step="agent.parse")
        ids = data.get("material_ids", [])
        if not isinstance(ids, list) or any(type(mid) is not int or mid <= 0 for mid in ids):
            raise DataError("material_ids 必须是正整数数组", step="agent.parse")
    else:
        raise DataError("动作 type 必须是 tool 或 reply", step="agent.parse")
    return data


def _syntax_feedback(error: DataError, api_key: str) -> dict:
    cause = error.__cause__
    if not isinstance(cause, json.JSONDecodeError):
        return {}
    hint = {
        "Expecting ',' delimiter": "检查标注位置是否缺少逗号，或对象/数组的结束符 }、]。",
        "Expecting property name enclosed in double quotes": "对象字段名须用双引号包住，并检查是否有多余的尾逗号。",
        "Expecting value": "该位置需要合法JSON值；不要输出解释文字，字符串使用双引号。",
        "Extra data": "完整动作对象之后存在多余内容；只输出一个动作JSON对象。",
    }.get(cause.msg, "检查该位置的引号、转义、逗号和括号，重新输出完整动作JSON。")
    if cause.pos == len(cause.doc):
        hint = "JSON在末尾尚未完成；检查并闭合对象、数组或字符串，再重新输出完整动作。"
        try:
            parse_decision(cause.doc + "}")
        except DataError:
            pass
        else:
            hint = "动作对象末尾缺少右花括号 }；请补齐结束符并重新输出完整的动作JSON。"
    elif cause.msg.startswith("Unterminated string"):
        hint = "字符串缺少结束双引号；补齐引号，并将正文换行和内部引号正确转义。"
    elif cause.msg.startswith("Invalid "):
        hint = "字符串中存在非法转义或控制字符；正文换行用\\n，内部双引号用\\\"。"
    return {"syntax_error": {"parser_message": cause.msg, "line": cause.lineno, "column": cause.colno,
        "near_error": _invalid_output_preview(cause.doc, api_key, position=cause.pos), "guidance": hint}}


class AgentRuntime:
    def __init__(self, task: TaskContext, registry: ToolRegistry, config: LlmConfig, *,
                 model=None, context_config: ContextConfig | None = None,
                 conversation: Sequence[Mapping[str, str]] = (), skills: Sequence[Mapping[str, str]] | None = None,
                 on_event: Callable[[dict], None] | None = None,
                 max_turns: int = 20, budget_s: float = 60.0):
        if type(max_turns) is not int or max_turns < 1:
            raise ParamError("max_turns 必须是正整数", step="agent.runtime")
        if type(budget_s) not in (int, float) or not math.isfinite(budget_s) or budget_s <= 0:
            raise ParamError("budget_s 必须是有限正数", step="agent.runtime")
        self.registry, self.config = registry.for_task(task.task_id), config
        self.max_turns, self.budget_s = max_turns, budget_s
        self._model, self.context_config, self.on_event = model, context_config, on_event
        self.skills = deepcopy(tuple(registry.skill_metadata if skills is None else skills))
        self._state = RuntimeState(deepcopy(task), task.goal, conversation=deepcopy(tuple(conversation)))
        self._lock = threading.Lock()
        self._prompt_metadata: dict = {}
        self._authorization_changed = False

    def snapshot(self) -> RuntimeState:
        return deepcopy(self._state)

    def update_task_context(self, task: TaskContext) -> RuntimeState:
        """Trusted runtime code may update fields; this is not approval enforcement."""
        self._claim()
        try:
            old = self._state
            if old.status in (RuntimeStatus.DONE, RuntimeStatus.FAILED):
                raise ParamError("已结束的任务不能通过更新字段重新启动", step="agent.runtime")
            if (task.task_id, task.goal) != (old.task.task_id, old.task.goal):
                raise ParamError("更新不能更换任务 ID 或原目标", step="agent.runtime")
            if old.waiting is not None and (task.material_ids, task.pending_question) != (old.task.material_ids, old.task.pending_question):
                raise ParamError("等待期间不能更换绑定材料或待答复问题", step="agent.runtime")
            self._state = replace(old, task=deepcopy(task))
            self._authorization_changed |= task.authorization_scope != old.task.authorization_scope
            return self.snapshot()
        finally:
            self._lock.release()

    def _claim(self):
        if not self._lock.acquire(blocking=False):
            raise ParamError("同一任务已有推进者，不能重复推进", step="agent.runtime")

    def step(self) -> RuntimeState:
        self._claim()
        try:
            self._step()
            return self.snapshot()
        finally:
            self._lock.release()

    def run(self, *, max_steps: int) -> RuntimeState:
        """Yield after N steps; the task's independent bounds do not reset."""
        if type(max_steps) is not int or max_steps < 1:
            raise ParamError("max_steps 必须是正整数", step="agent.runtime")
        self._claim()
        try:
            for _ in range(max_steps):
                if self._state.status is not RuntimeStatus.READY:
                    break
                self._step()
            return self.snapshot()
        finally:
            self._lock.release()

    def _step(self):
        old = self._state
        if old.status is not RuntimeStatus.READY:
            return
        if self._limit_reached():
            self._emit({"event": "stop", "task_id": old.task.task_id, "turn": old.turn,
                        "status": "done", "answer": self._state.answer,
                        "stop_reason": self._state.stop_reason, "latency_ms": 0.0, "model_calls": 0})
            return
        started = time.monotonic()
        with execution_budget(self.budget_s - old.active_elapsed_s):
            self._advance(started)

    def _limit_reached(self) -> bool:
        state = self._state
        reason = "时间预算触顶" if state.active_elapsed_s >= self.budget_s else "轮数护栏触顶" if state.turn >= self.max_turns else None
        if reason is None:
            return False
        self._close_at_limit(reason)
        return True

    def _close_at_limit(self, reason: str):
        state = self._state
        completed = [f"第{row.turn}轮 {row.tool_name}"
                     for row in state.history if row.result.is_ok or row.result.outcome.value == "degraded"]
        last = state.history[-1] if state.history else None
        progress = "已完成步骤：" + "、".join(completed[-8:]) if completed else "尚未取得可用工具结果。"
        if last is not None:
            progress += f" 最后一步：{last.tool_name}，" + (last.result.reason or "已返回结果")[:300]
        answer = f"{reason}，本次问答停止继续调用。{progress} 尚不足以完成原问题的部分不作推断。"
        self._state = replace(state, status=RuntimeStatus.DONE, answer=answer, stop_reason=reason, error=None)

    def _advance(self, started: float):
        old = self._state
        turn = old.turn + 1
        action, result, error = None, None, None
        next_state = replace(old, turn=turn)
        calls, result_reused, reused_from_turn = 0, False, None
        correcting = old.history[-1] if old.history and old.history[-1].tool_name == "model_output" else None
        self._prompt_metadata = {}
        try:
            agent_input = build_agent_input(old.user_message, self.registry, conversation=old.conversation,
                                           skills=self.skills, history=old.history, task=old.task, config=self.context_config)
            self._prompt_metadata = {**agent_input.metadata(), "action_protocol_version": ACTION_PROTOCOL_VERSION}
            agent_input.messages[0]["content"] += "\n\n" + ACTION_PROTOCOL
            if self._model is None:
                self._model = LLMClient(self.config, timeout=30.0)

            def invoke():
                nonlocal calls
                calls += 1
                return self._model.invoke(agent_input.messages, model=self.config.text_model)

            raw = call_with_retry(invoke, attempts=2, base_delay=0.5, step="agent.model", service="模型服务")
            remaining_seconds()
            try:
                action = parse_decision(raw)
            except DataError as exc:
                error = f"[数据类] 步骤=agent.parse 错误={exc}；本次动作未执行。"
                instruction = ("连续两次格式错误，已停止，不再调用模型。" if correcting else
                               "请根据校验错误重新输出一个合法动作；这是下一轮格式纠正，不是网络重试，仅剩一次纠正机会。")
                result = ToolResult.incomplete(error, {
                    "validation_error": str(exc), "tool_executed": False,
                    "output_preview": _invalid_output_preview(raw, self.config.api_key),
                    "expected": '工具动作：{"type":"tool","name":"工具名","arguments":{}}；回复动作：{"type":"reply","text":"正文"}。material_ids 只可附在工具动作上，须为正整数数组；工具名及参数以当前清单为准。',
                    "instruction": instruction,
                    **_syntax_feedback(exc, self.config.api_key),
                })
                next_state = replace(next_state, history=(*old.history, ToolObservation(turn, "model_output", result)))
                if correcting:
                    next_state = replace(next_state, status=RuntimeStatus.FAILED, error=error,
                                         stop_reason="动作格式连续校验失败",
                                         answer="模型动作连续两次格式校验失败，本次任务停止；已完成的工具结果保留，错误动作均未执行。")
            else:
                if action["type"] == "reply":
                    result = self.registry.reply_validator(action["text"], old.history) if self.registry.reply_validator else None
                    if result is None:
                        next_state = replace(next_state, status=RuntimeStatus.DONE, answer=action["text"])
                    else:
                        error = result.reason
                        next_state = replace(next_state, history=(*old.history, ToolObservation(turn, "reply_validation", result)))
                else:
                    args, name = action["arguments"], action["name"]
                    selected = tuple(dict.fromkeys(action.get("material_ids", [])))
                    mid = args.get("material_id")
                    unknown = set(args) - {param.name for param in self.registry.spec(name).params} if name in self.registry else set()
                    if selected and type(mid) is int and mid not in selected:
                        result = ToolResult.incomplete("材料选择与工具参数不一致")
                    elif unknown:
                        result = ToolResult.incomplete("工具参数不在声明中", {"unknown_params": sorted(unknown)})
                    else:
                        previous = old.history[-1] if old.history else None
                        if (previous is not None and previous.tool_name == name
                                and _comparable_arguments(name, previous.arguments) == _comparable_arguments(name, args)
                                and not self._authorization_changed
                                and not (name in _STAGE_TOOLS and previous.result.data.get("job_id"))
                                and not previous.result.is_waiting
                                and (previous.result.outcome.value == "incomplete" or previous.result.data.get("found") is False)):
                            result = previous.result
                            result_reused = True
                            reused_from_turn = previous.reused_from_turn or previous.turn
                        else:
                            remaining_seconds()
                            result = self.registry.invoke(name, args, task=old.task)
                    self._authorization_changed = False
                    result = deepcopy(ToolResult.from_dict(result.to_dict()))
                    if not selected and name != "list_materials" and type(mid) is int and mid > 0:
                        selected = (mid,)
                    task = replace(old.task, material_ids=tuple(dict.fromkeys((*old.task.material_ids, *selected))))
                    if result.is_waiting:
                        wait_id = f"{task.task_id}:{turn}"
                        if result.data.get("task_id", task.task_id) != task.task_id:
                            raise DataError("等待结果不属于当前任务", step="agent.wait")
                        targets = selected or task.material_ids
                        if result.data.get("material_id") is not None and result.data["material_id"] not in targets:
                            raise DataError("等待结果不属于本次材料", step="agent.wait")
                        result = ToolResult.incomplete(result.reason, dict(result.data, task_id=task.task_id, wait_id=wait_id))
                        question = args.get("question", result.reason) if result.data["wait_for"] == "user" else None
                        task = replace(task, pending_question=question)
                        waiting = PendingWait(task.task_id, wait_id, turn, name, result.data["wait_for"], targets)
                        next_state = replace(next_state, status=RuntimeStatus.WAITING, waiting=waiting)
                    next_state = replace(next_state, task=task,
                        history=(*old.history, ToolObservation(turn, name, result, deepcopy(args), reused_from_turn)))
                    error = result.reason if not result.is_ok and not result.is_waiting else None
        except BudgetExceeded as exc:
            error = str(exc)
            result = ToolResult.incomplete(error)
            next_state = replace(next_state, stop_reason="时间预算触顶")
        except StudyPilotError as exc:
            error = error_summary(exc, step=exc.step or "agent.runtime", service=exc.service)
            result = ToolResult.incomplete(error)
            next_state = replace(next_state, status=RuntimeStatus.FAILED, error=error,
                                 answer="这轮没跑通：" + error + "；已完成的工具结果保留，不自动重跑。")
        except Exception as exc:
            error = error_summary(classify_exception(exc), step="agent.runtime")
            result = ToolResult.incomplete(error)
            next_state = replace(next_state, status=RuntimeStatus.FAILED, error=error,
                                 answer="这轮没跑通：" + error + "；已完成的工具结果保留，不自动重跑。")
        self._state = replace(next_state, active_elapsed_s=old.active_elapsed_s + time.monotonic() - started)
        # Never discard a launched job/user wait just because its last turn hit a bound.
        if self._state.status is not RuntimeStatus.WAITING:
            if self._state.stop_reason == "时间预算触顶":
                self._close_at_limit("时间预算触顶")
            elif self._state.status is RuntimeStatus.READY or self._state.active_elapsed_s >= self.budget_s:
                self._limit_reached()
        self._emit({"event": "turn", "task_id": old.task.task_id, "turn": turn,
                    "status": self._state.status.value,
                    "waiting": asdict(self._state.waiting) if self._state.waiting else None,
                    "tool_name": action["name"] if action and action["type"] == "tool" else None,
                    "arguments": action.get("arguments", {}) if action else {},
                    "result": result.to_dict() if result else None, "answer": self._state.answer,
                    "error": error, "stop_reason": self._state.stop_reason, "result_reused": result_reused,
                    "reused_from_turn": reused_from_turn,
                    "corrects_turn": correcting.turn if correcting else None,
                    "latency_ms": (self._state.active_elapsed_s - old.active_elapsed_s) * 1000,
                    "model_calls": calls, **self._prompt_metadata})

    def resume(self, task_id: str, wait_id: str, *, user_reply: str | None = None, result: ToolResult | None = None) -> RuntimeState:
        """Consume one matched terminal event; do not infer authorization or call models."""
        self._claim()
        try:
            old, waiting = self._state, self._state.waiting
            if old.status is not RuntimeStatus.WAITING or waiting is None or (task_id, wait_id) != (waiting.task_id, waiting.wait_id):
                raise ParamError("事件不匹配当前等待或已被消费", step="agent.resume")
            conversation, message = old.conversation, old.user_message
            if waiting.wait_for == "user":
                if result is not None or not isinstance(user_reply, str) or not user_reply.strip():
                    raise ParamError("等待用户时必须提供非空答复", step="agent.resume")
                result = ToolResult.ok({"reply": user_reply, "task_id": task_id, "wait_id": wait_id})
                conversation = (*conversation, {"role": "assistant", "content": old.task.pending_question},
                                {"role": "user", "content": user_reply})
                message = user_reply
            else:
                if user_reply is not None or not isinstance(result, ToolResult):
                    raise ParamError("等待处理时必须提供完成或失败结果", step="agent.resume")
                result = deepcopy(ToolResult.from_dict(result.to_dict()))
                if result.is_waiting:
                    raise ParamError("进度不是完成事件，不能恢复推理", step="agent.resume")
                if result.data.get("task_id", task_id) != task_id or result.data.get("wait_id", wait_id) != wait_id:
                    raise ParamError("完成结果绑定不一致", step="agent.resume")
                if result.data.get("material_id") is not None and result.data["material_id"] not in waiting.material_ids:
                    raise ParamError("完成结果不属于等待材料", step="agent.resume")
            previous = old.history[-1]
            updated = ToolObservation(previous.turn, previous.tool_name, result, previous.arguments)
            task = replace(old.task, pending_question=None)
            self._state = replace(old, status=RuntimeStatus.READY, waiting=None, task=task,
                                  history=(*old.history[:-1], updated), conversation=conversation, user_message=message)
            self._emit({"event": "resume", "task_id": task_id, "wait_id": wait_id, "turn": waiting.turn,
                        "status": "ready", "resumed_wait": asdict(waiting),
                        "tool_name": waiting.tool_name, "arguments": deepcopy(previous.arguments), "result": result.to_dict(),
                        "answer": None, "error": result.reason, "latency_ms": 0.0, "model_calls": 0, **self._prompt_metadata})
            return self.snapshot()
        finally:
            self._lock.release()

    def _emit(self, event: dict):
        if self.on_event is not None:
            try:
                self.on_event(deepcopy(event))
            except Exception as exc:
                self._state = replace(self._state, status=RuntimeStatus.FAILED,
                                      error="轨迹回调失败；已完成的工具不重跑：" + error_summary(exc, step="agent.trace"))
        if self._state.status in (RuntimeStatus.DONE, RuntimeStatus.FAILED):
            self.registry.close()
