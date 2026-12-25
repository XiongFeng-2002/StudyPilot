"""Tests: local scripted models and tools only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import threading

import pytest

from studypilot.agent import runtime as module
from studypilot.agent.context import TaskContext
from studypilot.agent.registry import ToolRegistry, default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus, parse_decision
from studypilot.config import ContextConfig, LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.tools.contract import TOOL_SPECS, ToolResult


def tool(name, **arguments):
    return json.dumps({"type": "tool", "name": name, "arguments": arguments})


def reply(text="done"):
    return json.dumps({"type": "reply", "text": text})


class Model:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def invoke(self, messages, *, model):
        self.calls.append({"messages": messages, "model": model})
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        if callable(response):
            return response(messages)
        return response


def unit_registry():
    """Static stub catalog for runtime mechanics, not production loading policy."""
    registry = ToolRegistry(TOOL_SPECS)
    registry.bind("ask_user", default_registry().handler("ask_user"))
    return registry


def make(*responses, task=None, on_event=None, config=None):
    model, registry = Model(*responses), unit_registry()
    task = task or TaskContext("task-1", "解释材料7中的结论", (7,))
    runtime = AgentRuntime(task, registry, LlmConfig("https://unused.invalid", "unused", "text-stub", "vlm-stub"),
                           model=model, on_event=on_event, context_config=config or ContextConfig())
    return runtime, model, runtime.registry


def context(messages):
    return json.loads(messages[1]["content"].split("[用户上下文]\n", 1)[1].split("\n\n[工具清单]\n", 1)[0])


def test_tool_results_drive_multiple_turns_before_reply():
    events, tools = [], []

    def next_action(messages):
        assert "usable note" in messages[1]["content"]
        return tool("search_notes", question="why", material_id=7)

    runtime, model, registry = make(tool("get_note", material_id=7), next_action, reply("有引用的结论"), on_event=events.append)
    registry.bind("get_note", lambda **kwargs: tools.append("get_note") or ToolResult.ok({"notes": [{"text": "usable note"}]}))
    registry.bind("search_notes", lambda **kwargs: tools.append("search_notes") or ToolResult.ok({"answer": "conclusion", "citations": [{"material_id": 7, "page": 2}]}))
    state = runtime.run(max_steps=5)
    assert state.status is RuntimeStatus.DONE and state.turn == 3 and state.answer == "有引用的结论"
    assert tools == ["get_note", "search_notes"] and len(model.calls) == len(events) == 3
    assert state.task.goal == "解释材料7中的结论"
    assert all(event["prompt_version"] == "agent-system-v17" and event["action_protocol_version"] == "agent-action-v2" for event in events)
    assert all("[动作协议：agent-action-v2]" in call["messages"][0]["content"] for call in model.calls)
    json.dumps(events)
    runtime.step()
    assert len(model.calls) == 3


def test_processing_wait_resume_then_answer_without_reprocessing():
    events, calls = [], []
    runtime, model, registry = make(tool("describe_video", material_id=7), tool("search_notes", question="original", material_id=7), reply(), on_event=events.append)
    registry.bind("describe_video", lambda **kwargs: calls.append("process") or ToolResult.waiting("working", wait_for="processing", data={"material_id": 7}))
    registry.bind("search_notes", lambda **kwargs: calls.append("search_notes") or ToolResult.ok({"answer": "ready"}))
    waiting = runtime.run(max_steps=5)
    assert waiting.status is RuntimeStatus.WAITING and waiting.waiting.material_ids == (7,)
    elapsed = waiting.active_elapsed_s
    for _ in range(3):
        assert runtime.run(max_steps=5) == waiting
        assert runtime.step() == waiting
    assert len(model.calls) == 1 and calls == ["process"]
    ready = runtime.resume("task-1", waiting.waiting.wait_id, result=ToolResult.ok({"material_id": 7, "notes_complete": True}))
    assert ready.status is RuntimeStatus.READY and ready.active_elapsed_s == elapsed
    assert len(model.calls) == 1 and len(ready.history) == 1
    assert ready.history[0].result.is_ok and ready.task.goal == waiting.task.goal
    with pytest.raises(ParamError):
        runtime.resume("task-1", waiting.waiting.wait_id, result=ToolResult.ok())
    done = runtime.run(max_steps=5)
    assert done.status is RuntimeStatus.DONE and calls == ["process", "search_notes"] and len(model.calls) == 3
    assert [(event["event"], event["turn"]) for event in events] == [("turn", 1), ("resume", 1), ("turn", 2), ("turn", 3)]
    assert context(model.calls[1]["messages"])["task"]["goal"] == waiting.task.goal


def test_user_reply_preserves_original_goal_question_and_authorization():
    task = TaskContext("task-1", "比较两种方法", (7,), authorization_scope=({"material_id": 7, "operations": ["read_source"]},))
    runtime, model, registry = make(tool("ask_user", question="只看材料7吗？"), reply("继续原问题"), task=task)
    registry.bind("ask_user", lambda **kwargs: ToolResult.waiting("需要答复", wait_for="user"))
    waiting = runtime.run(max_steps=2)
    assert waiting.task.pending_question == "只看材料7吗？"
    ready = runtime.resume(task.task_id, waiting.waiting.wait_id, user_reply="是")
    assert ready.task.goal == task.goal and ready.task.authorization_scope == task.authorization_scope
    assert ready.task.pending_question is None and ready.user_message == "是"
    assert len(model.calls) == 1
    runtime.step()
    rendered = context(model.calls[-1]["messages"])
    assert rendered["task"]["goal"] == task.goal and rendered["message"] == "是"
    assert rendered["conversation"][-2]["text"] == "只看材料7吗？"


def test_selected_material_metadata_binds_confirmation_without_authorizing():
    action = json.dumps({"type": "tool", "name": "ask_user", "arguments": {"question": "处理材料9？"}, "material_ids": [9]})
    runtime, _, registry = make(action)
    registry.bind("ask_user", lambda **kwargs: ToolResult.waiting("confirm", wait_for="user"))
    waiting = runtime.step()
    assert waiting.waiting.material_ids == (9,) and waiting.task.material_ids == (7, 9)
    assert waiting.task.authorization_scope == ()
    ready = runtime.resume("task-1", waiting.waiting.wait_id, user_reply="同意")
    assert ready.task.authorization_scope == ()


@pytest.mark.parametrize("variant", ["task", "token", "material", "user_reply", "still_waiting", "result_task", "result_token"])
def test_wrong_completion_event_does_not_change_wait_or_invoke_model(variant):
    runtime, model, registry = make(tool("describe_video", material_id=7))
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    kwargs = {"task_id": "task-1", "wait_id": old.waiting.wait_id, "result": ToolResult.ok()}
    if variant == "task": kwargs["task_id"] = "another-task"
    if variant == "token": kwargs["wait_id"] = "old-token"
    if variant == "material": kwargs["result"] = ToolResult.ok({"material_id": 99})
    if variant == "user_reply": kwargs.update(user_reply="yes", result=None)
    if variant == "still_waiting": kwargs["result"] = ToolResult.waiting("progress", wait_for="processing")
    if variant == "result_task": kwargs["result"] = ToolResult.ok({"task_id": "other"})
    if variant == "result_token": kwargs["result"] = ToolResult.ok({"wait_id": "other"})
    with pytest.raises(ParamError):
        runtime.resume(**kwargs)
    assert runtime.snapshot() == old and len(model.calls) == 1


def test_old_event_cannot_complete_a_new_wait():
    runtime, model, registry = make(tool("describe_video", material_id=7), tool("describe_video", material_id=7))
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    first = runtime.step()
    runtime.resume("task-1", first.waiting.wait_id, result=ToolResult.ok())
    second = runtime.step()
    assert second.waiting.wait_id != first.waiting.wait_id
    with pytest.raises(ParamError):
        runtime.resume("task-1", first.waiting.wait_id, result=ToolResult.ok())
    assert runtime.snapshot() == second and len(model.calls) == 2


def test_failed_completion_is_fed_back_instead_of_relaunching_tool():
    def final(messages):
        assert "background failed" in messages[1]["content"]
        return reply("失败说明")

    runtime, model, registry = make(tool("describe_video", material_id=7), final)
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    runtime.resume("task-1", old.waiting.wait_id, result=ToolResult.incomplete("background failed"))
    assert runtime.step().answer == "失败说明" and len(model.calls) == 2


@pytest.mark.parametrize("action", [tool("unknown"), tool("get_note"), tool("search_notes", question="why")])
def test_tool_failures_are_history_not_waiting(action):
    runtime, _, _ = make(action, reply("说明失败"))
    first = runtime.step()
    assert first.status is RuntimeStatus.READY and not first.history[-1].result.is_waiting
    assert first.history[-1].result.reason
    assert runtime.step().status is RuntimeStatus.DONE


def test_unknown_authorization_arguments_do_not_reach_handler():
    runtime, _, registry = make(tool("describe_video", material_id=7, approved=True), reply())
    calls = []
    registry.bind("describe_video", lambda **kwargs: calls.append(kwargs) or ToolResult.ok())
    first = runtime.step()
    assert not calls and first.history[-1].result.data["unknown_params"] == ["approved"]


def test_inconsistent_material_selection_is_blocked_before_tool_execution():
    raw = json.dumps({"type": "tool", "name": "describe_video", "arguments": {"material_id": 7}, "material_ids": [9]})
    runtime, _, registry = make(raw)
    calls = []
    registry.bind("describe_video", lambda **kwargs: calls.append(kwargs) or ToolResult.ok())
    assert runtime.step().history[-1].result.reason == "材料选择与工具参数不一致"
    assert not calls


def test_invalid_model_json_is_feedback_then_can_be_corrected():
    def correct(messages):
        assert "model_output" in messages[1]["content"] and "合法 JSON" in messages[1]["content"]
        return reply()

    runtime, _, _ = make("not-json", correct)
    assert runtime.step().status is RuntimeStatus.READY
    assert runtime.step().status is RuntimeStatus.DONE


def test_max_steps_only_yields_control_and_does_not_reset_turns():
    runtime, model, _ = make(tool("unknown"), tool("unknown"), reply())
    assert runtime.run(max_steps=1).turn == 1
    state = runtime.run(max_steps=1)
    assert state.turn == 2 and state.status is RuntimeStatus.READY
    assert runtime.run(max_steps=1).status is RuntimeStatus.DONE and len(model.calls) == 3


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_step_limit_rejected(value):
    runtime, model, _ = make(reply())
    with pytest.raises(ParamError): runtime.run(max_steps=value)
    assert not model.calls


def test_network_retry_is_within_one_turn_and_tool_runs_once(monkeypatch):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: None)
    events, calls = [], []
    runtime, model, registry = make(NetworkError("timeout"), tool("get_note", material_id=7), on_event=events.append)
    registry.bind("get_note", lambda **kwargs: calls.append(1) or ToolResult.ok())
    state = runtime.step()
    assert state.turn == 1 and len(model.calls) == 2 and calls == [1]
    assert len(events) == 1 and events[0]["model_calls"] == 2


@pytest.mark.parametrize("error", [QuotaError("quota"), ParamError("bad key"), NetworkError("offline")])
def test_model_failure_stops_and_does_not_reexecute(monkeypatch, error):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: None)
    runtime, model, _ = make(error, error)
    failed = runtime.step()
    assert failed.status is RuntimeStatus.FAILED and failed.error
    before = len(model.calls)
    assert runtime.step() == failed and len(model.calls) == before
    assert before == (2 if isinstance(error, NetworkError) else 1)


def test_real_client_is_lazy_and_uses_configured_model_and_timeout(monkeypatch):
    captured = []
    model = Model(reply())
    monkeypatch.setattr(module, "LLMClient", lambda config, **kwargs: captured.append((config, kwargs)) or model)
    cfg = LlmConfig("https://unused.invalid", "unused", "chosen-model", "vlm")
    runtime = AgentRuntime(TaskContext("t", "question"), default_registry(), cfg)
    assert not captured
    assert runtime.step().status is RuntimeStatus.DONE
    assert captured == [(cfg, {"timeout": 30.0})] and model.calls[0]["model"] == "chosen-model"


def test_trace_callback_failure_after_tool_commit_does_not_replay():
    def fail(event): raise RuntimeError("disk full")
    runtime, model, registry = make(tool("get_note", material_id=7), on_event=fail)
    calls = []
    registry.bind("get_note", lambda **kwargs: calls.append(1) or ToolResult.ok())
    state = runtime.step()
    assert state.status is RuntimeStatus.FAILED and "轨迹回调失败" in state.error
    assert len(state.history) == 1
    assert runtime.step() == state and calls == [1] and len(model.calls) == 1


def test_concurrent_duplicate_step_cannot_execute_twice():
    entered, release = threading.Event(), threading.Event()
    def blocking(messages):
        entered.set()
        assert release.wait(3)
        return reply()
    runtime, model, _ = make(blocking)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(runtime.step)
        assert entered.wait(3)
        try:
            with pytest.raises(ParamError, match="已有推进者"):
                runtime.step()
        finally:
            release.set()
        assert pending.result().status is RuntimeStatus.DONE
    assert len(model.calls) == 1


def test_snapshot_and_event_mutation_do_not_change_internal_history():
    def sink(event):
        if event["result"]: event["result"]["data"]["text"] = "mutated"
    runtime, _, registry = make(tool("get_note", material_id=7), on_event=sink)
    registry.bind("get_note", lambda **kwargs: ToolResult.ok({"text": "original"}))
    state = runtime.step()
    state.history[-1].result.data["text"] = "outside"
    assert runtime.snapshot().history[-1].result.data["text"] == "original"


@pytest.mark.parametrize("raw", ["[]", "{}", '"text"', '{"type":"reply","text":""}',
    '{"type":"reply","text":"done","name":"paid_tool"}', '{"type":"tool","name":"x","arguments":[]}',
    '{"type":"tool","name":null,"arguments":{}}', '{"type":"tool","name":"x","arguments":{},"material_ids":[true]}',
    '{"type":"tool","name":"x","arguments":{"n":NaN}}', '{"type":"tool","name":"x","arguments":{"n":1e400}}',
    '{"type":"reply","type":"tool","text":"x"}', '{"type":"tool","name":"x","arguments":{"q":1,"q":2}}',
    '{"type":"tool","name":"x","arguments":{},"authorized":true}', None])
def test_invalid_actions_cannot_reach_tool_execution(raw):
    with pytest.raises(DataError): parse_decision(raw)


def test_json_fence_and_reply_are_supported_without_format_guessing():
    assert parse_decision('```json\n{"type":"reply","text":"done"}\n```') == {"type": "reply", "text": "done"}


@pytest.mark.parametrize("user_reply", [None, "", " "])
def test_user_wait_rejects_empty_answer_without_consuming_event(user_reply):
    runtime, model, registry = make(tool("ask_user", question="确认吗"))
    registry.bind("ask_user", lambda **kwargs: ToolResult.waiting("confirm", wait_for="user"))
    old = runtime.step()
    with pytest.raises(ParamError):
        runtime.resume("task-1", old.waiting.wait_id, user_reply=user_reply)
    assert runtime.snapshot() == old and len(model.calls) == 1


def test_concurrent_duplicate_resume_consumes_exactly_once():
    runtime, model, registry = make(tool("describe_video", material_id=7))
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    def consume(_):
        try:
            runtime.resume("task-1", old.waiting.wait_id, result=ToolResult.ok())
            return "accepted"
        except ParamError:
            return "rejected"
    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(consume, [1, 2])) == ["accepted", "rejected"]
    assert runtime.snapshot().status is RuntimeStatus.READY and len(model.calls) == 1


@pytest.mark.parametrize("data", [{"task_id": "wrong"}, {"material_id": 9}])
def test_mismatched_tool_wait_fails_closed_without_retrying_tool(data):
    events, calls = [], []
    runtime, model, registry = make(tool("describe_video", material_id=7), on_event=events.append)
    registry.bind("describe_video", lambda **kwargs: calls.append(1) or ToolResult.waiting("working", wait_for="processing", data=data))
    state = runtime.step()
    assert state.status is RuntimeStatus.FAILED and state.waiting is None
    assert events[0]["status"] == "failed" and events[0]["result"]["data"] == {}
    runtime.step()
    assert calls == [1] and len(model.calls) == 1


def test_active_time_accumulates_across_resume_but_excludes_wait(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    def first(messages):
        clock[0] += 3
        return tool("describe_video", material_id=7)
    def second(messages):
        clock[0] += 2
        return reply()
    runtime, _, registry = make(first, second)
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    assert old.active_elapsed_s == 3.0
    clock[0] += 1000
    assert runtime.step().active_elapsed_s == 3.0
    runtime.resume("task-1", old.waiting.wait_id, result=ToolResult.ok())
    assert runtime.step().active_elapsed_s == 5.0


def test_processing_before_answer_is_decided_from_wait_completion():
    calls = []
    def after_notes(messages):
        assert "NOTES_NOT_READY" in messages[1]["content"]
        return tool("describe_video", material_id=7)
    def after_processing(messages):
        assert "NOTES_COMPLETED" in messages[1]["content"]
        return tool("search_notes", question="original", material_id=7)
    runtime, model, registry = make(tool("get_note", material_id=7), after_notes, after_processing, reply())
    registry.bind("get_note", lambda **kwargs: calls.append("get_note") or ToolResult.incomplete("NOTES_NOT_READY"))
    registry.bind("describe_video", lambda **kwargs: calls.append("process") or ToolResult.waiting("working", wait_for="processing"))
    registry.bind("search_notes", lambda **kwargs: calls.append("search_notes") or ToolResult.ok({"answer": "ready"}))
    waiting = runtime.run(max_steps=5)
    assert calls == ["get_note", "process"] and len(model.calls) == 2
    runtime.resume("task-1", waiting.waiting.wait_id, result=ToolResult.ok({"status": "NOTES_COMPLETED"}))
    assert runtime.run(max_steps=5).status is RuntimeStatus.DONE
    assert calls == ["get_note", "process", "search_notes"] and len(model.calls) == 4


def test_unexpected_processing_error_after_tool_commit_cannot_replay():
    class BadCopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("cannot copy tool payload")
    calls, events = [], []
    runtime, model, registry = make(tool("get_note", material_id=7), on_event=events.append)
    registry.bind("get_note", lambda **kwargs: calls.append(1) or ToolResult.ok({"payload": BadCopy()}))
    assert runtime.step().status is RuntimeStatus.FAILED
    assert events[0]["error"] and events[0]["result"]["data"] == {}
    runtime.step()
    assert calls == [1] and len(model.calls) == 1


def test_unsafe_context_stops_before_next_model_and_preserves_committed_turn():
    events, calls = [], []
    runtime, model, registry = make(tool("get_note", material_id=7), reply(), on_event=events.append)
    registry.bind("get_note", lambda **kwargs: calls.append(1) or ToolResult.ok({"unexpected": b"private media"}))
    assert runtime.step().status is RuntimeStatus.READY
    state = runtime.step()
    assert state.status is RuntimeStatus.FAILED and state.turn == 2
    assert events[-1]["model_calls"] == 0 and calls == [1] and len(model.calls) == 1


def test_wait_event_exposes_binding_and_resume_updates_same_turn():
    events = []
    runtime, _, registry = make(tool("describe_video", material_id=7), on_event=events.append)
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    assert events[0]["waiting"]["material_ids"] == (7,)
    assert events[0]["waiting"]["wait_id"] == old.waiting.wait_id
    runtime.resume("task-1", old.waiting.wait_id, result=ToolResult.ok())
    assert events[1]["resumed_wait"] == events[0]["waiting"]
    assert events[1]["turn"] == events[0]["turn"] and events[1]["model_calls"] == 0


def test_code_owned_task_updates_are_visible_without_model_granted_approval():
    runtime, model, registry = make(tool("ask_user", question="处理材料7？"), reply())
    registry.bind("ask_user", lambda **kwargs: ToolResult.waiting("confirm", wait_for="user"))
    old = runtime.step()
    ready = runtime.resume("task-1", old.waiting.wait_id, user_reply="是")
    assert ready.task.authorization_scope == ()
    updated = replace(ready.task, authorization_scope=({"material_id": 7, "operations": ["describe_video"]},))
    state = runtime.update_task_context(updated)
    assert state.turn == 1 and len(model.calls) == 1
    runtime.step()
    assert context(model.calls[-1]["messages"])["task"]["authorization_scope"] == [{"material_id": 7, "operations": ["describe_video"]}]


@pytest.mark.parametrize("change", ["task_id", "goal", "material_ids", "pending_question"])
def test_waiting_context_updates_cannot_change_original_binding(change):
    runtime, _, registry = make(tool("ask_user", question="处理材料7？"))
    registry.bind("ask_user", lambda **kwargs: ToolResult.waiting("confirm", wait_for="user"))
    old = runtime.step()
    value = (9,) if change == "material_ids" else "changed"
    with pytest.raises(ParamError):
        runtime.update_task_context(replace(old.task, **{change: value}))
    assert runtime.snapshot() == old


def test_done_task_cannot_be_reopened_by_updating_context():
    runtime, model, _ = make(reply())
    old = runtime.step()
    with pytest.raises(ParamError):
        runtime.update_task_context(old.task)
    assert runtime.step() == old and len(model.calls) == 1
