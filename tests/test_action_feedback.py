"""Action examples and bounded correction checks; no external model calls."""

import json

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import ACTION_PROTOCOL, AgentRuntime, RuntimeStatus, parse_decision
from studypilot.agent.trace import TraceRecorder, format_replay, read_traces
from studypilot.config import ContextConfig, LlmConfig
from studypilot.errors import NetworkError
from studypilot.net.budget import remaining_seconds
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from test_runtime import Model, reply, tool, unit_registry


# Captured third response from the 2026-10-17 material-only diagnostic.
REAL_INVALID_CONFIRMATION = '''```json
{
  "type": "ask_user",
  "arguments": {
    "question": "请确认是否需要为 short 材料 6 补做最终笔记与索引？\\n\\n当前状态：\\n- 转写、分段、画面描述已完成\\n- 摘要段数完整（2/2）\\n- 最终笔记与索引均未就绪\\n\\n预计处理时间：约 1-2 分钟\\n确认后我将调用 generate_video_notes 完成笔记整理。"
  },
  "material_ids": [6]
}
```'''


def make(*responses, registry=None, config=None, **options):
    model = Model(*responses)
    runtime = AgentRuntime(TaskContext("correction-task", "整理材料6", (6,)),
                           registry or unit_registry(),
                           LlmConfig("https://unused.invalid", "PRIVATE_KEY_SENTINEL", "text", "vlm"),
                           model=model, context_config=config or ContextConfig(), **options)
    return runtime, model


def feedback(messages):
    return json.loads(messages[1]["content"].split("[动作校验反馈]\n", 1)[1])


def test_few_shot_examples_are_concrete_independent_valid_actions_sent_each_turn():
    examples = [json.loads(line.removeprefix("输出：")) for line in ACTION_PROTOCOL.splitlines() if line.startswith("输出：")]
    assert len(examples) == 3
    assert [value["type"] for value in examples] == ["tool", "tool", "reply"]
    assert [value["name"] for value in examples[:2]] == ["list_materials", "ask_user"]
    assert all(parse_decision(json.dumps(value)) == value for value in examples)
    assert all(value["name"] in default_registry() for value in examples[:2])
    assert "不是必须依次执行的流程" in ACTION_PROTOCOL
    assert "所有工具都使用相同的" in ACTION_PROTOCOL
    runtime, model = make("bad-json", reply())
    assert runtime.run(max_steps=3).status is RuntimeStatus.DONE
    assert all(ACTION_PROTOCOL in call["messages"][0]["content"] for call in model.calls)


@pytest.mark.parametrize("name,arguments", [("list_materials", {}), ("get_note", {"material_id": 6})])
def test_same_correction_protocol_applies_to_other_tools(name, arguments):
    executed = []
    raw = json.dumps({"type": name, "arguments": arguments})

    def correct(messages):
        value = feedback(messages)
        assert value["tool_executed"] is False and name in value["output_preview"]["text"]
        return json.dumps({"type": "tool", "name": name, "arguments": arguments})

    runtime, model = make(raw, correct)
    runtime.registry.bind(name, lambda **kw: executed.append(kw) or ToolResult.ok())
    assert runtime.run(max_steps=2).status is RuntimeStatus.READY
    assert executed == [arguments] and len(model.calls) == 2


@pytest.mark.parametrize("context_config", [ContextConfig(), ContextConfig(0, 0), ContextConfig(1, 8)])
def test_actual_invalid_confirmation_is_feedback_then_corrected_without_granting_authority(context_config):
    events = []

    def correct(messages):
        value = feedback(messages)
        assert value["turn"] == 1 and value["tool_executed"] is False
        assert "type 必须是 tool 或 reply" in value["validation_error"]
        assert value["output_preview"]["text"] == REAL_INVALID_CONFIRMATION[:400]
        assert value["output_preview"]["truncated"] == (len(REAL_INVALID_CONFIRMATION) > 400)
        assert '"type":"tool","name":"工具名"' in value["expected"]
        assert "不是网络重试" in value["instruction"] and "一次纠正机会" in value["instruction"]
        return json.dumps({"type": "tool", "name": "ask_user", "arguments": {"question": "补齐材料6笔记？"}, "material_ids": [6]})

    runtime, model = make(REAL_INVALID_CONFIRMATION, correct, reply("已收到答复。"),
                          config=context_config, on_event=events.append)
    rejected = runtime.step()
    assert rejected.status is RuntimeStatus.READY and rejected.waiting is None
    assert "不重试" not in rejected.history[-1].result.reason
    waiting = runtime.step()
    assert waiting.status is RuntimeStatus.WAITING and waiting.turn == 2
    assert waiting.waiting.material_ids == (6,) and not waiting.task.authorization_scope
    assert events[1]["corrects_turn"] == 1 and events[1]["model_calls"] == 1
    runtime.resume("correction-task", waiting.waiting.wait_id, user_reply="同意")
    assert not runtime.snapshot().task.authorization_scope
    assert runtime.step().status is RuntimeStatus.DONE and len(model.calls) == 3
    assert "[动作校验反馈]" not in model.calls[-1]["messages"][1]["content"]


@pytest.mark.parametrize("second", [REAL_INVALID_CONFIRMATION, "not-json", '[]'])
def test_second_consecutive_format_error_stops_without_third_request_or_tool(second):
    executed, events = [], []
    runtime, model = make(REAL_INVALID_CONFIRMATION, second, tool("get_note", material_id=6), on_event=events.append)
    runtime.registry.bind("get_note", lambda **kw: executed.append(kw) or ToolResult.ok())
    state = runtime.run(max_steps=10)
    assert state.status is RuntimeStatus.FAILED and state.stop_reason == "动作格式连续校验失败"
    assert state.turn == 2 and len(model.calls) == len(events) == 2 and not executed
    assert events[-1]["corrects_turn"] == 1
    assert "已停止" in state.history[-1].result.data["instruction"]
    assert runtime.step() == state and len(model.calls) == 2


def test_format_correction_is_not_automatic_content_acceptance_or_an_extra_review_loop():
    unverified_text = "笔记章节2个，可检索完整字幕和全部画面描述。"

    def format_only(messages):
        value = feedback(messages)
        assert value["validation_error"].startswith("模型动作不是合法 JSON：")
        assert "右花括号 }" in value["syntax_error"]["guidance"]
        assert value["tool_executed"] is False
        assert "对照工具结果核对数量、完成范围和可用能力" in messages[0]["content"]
        return reply(unverified_text)

    runtime, model = make('{"type":"reply","text":"unfinished"', format_only)
    state = runtime.run(max_steps=3)
    assert state.status is RuntimeStatus.DONE and state.answer == unverified_text
    assert len(model.calls) == state.turn == 2
    assert [row.tool_name for row in state.history] == ["model_output"]


def test_valid_action_resets_consecutive_error_limit_without_replaying_completed_tool():
    executed = []
    runtime, model = make(tool("get_note", material_id=6), "not-json", tool("list_materials"),
                          REAL_INVALID_CONFIRMATION, reply("明确说明当前限制。"))
    runtime.registry.bind("get_note", lambda **kw: executed.append("get_note") or ToolResult.ok())
    runtime.registry.bind("list_materials", lambda **kw: executed.append("list_materials") or ToolResult.ok({"materials": []}))
    state = runtime.run(max_steps=10)
    assert state.status is RuntimeStatus.DONE and state.turn == len(model.calls) == 5
    assert executed == ["get_note", "list_materials"]
    assert [row.tool_name for row in state.history] == ["get_note", "model_output", "list_materials", "model_output"]


def test_correction_cannot_exceed_original_turn_limit():
    runtime, model = make(REAL_INVALID_CONFIRMATION, reply(), max_turns=1)
    state = runtime.run(max_steps=5)
    assert state.status is RuntimeStatus.DONE and state.stop_reason == "轮数护栏触顶"
    assert len(model.calls) == state.turn == 1


def test_correction_and_network_retry_share_original_time_and_turn_budgets(monkeypatch):
    clock, balances, executed, events = [100.0], [], [], []
    monkeypatch.setattr("studypilot.agent.runtime.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: None)

    def invalid(messages):
        balances.append(remaining_seconds())
        clock[0] += 2
        return REAL_INVALID_CONFIRMATION

    def corrected_too_late(messages):
        balances.append(remaining_seconds())
        clock[0] += 3
        return tool("get_note", material_id=6)

    runtime, model = make(invalid, NetworkError("timeout"), corrected_too_late, budget_s=5, on_event=events.append)
    runtime.registry.bind("get_note", lambda **kw: executed.append(kw) or ToolResult.ok())
    state = runtime.run(max_steps=5)
    assert state.stop_reason == "时间预算触顶" and state.active_elapsed_s == 5
    assert balances == [5, 3] and state.turn == 2 and len(model.calls) == 3
    assert [event["model_calls"] for event in events] == [1, 2] and not executed


def test_format_correction_does_not_activate_unloaded_tools():
    registry = default_registry()
    executed = []
    registry.bind("generate_video_notes", lambda **kw: executed.append(kw) or ToolResult.ok())
    runtime, _ = make(REAL_INVALID_CONFIRMATION, tool("generate_video_notes", material_id=6), registry=registry)
    state = runtime.run(max_steps=2)
    assert state.status is RuntimeStatus.READY and not executed
    assert "尚未加载" in state.history[-1].result.reason
    assert not state.task.authorization_scope and "generate_video_notes" not in runtime.registry


def test_corrected_forged_authorization_still_rejected_before_handler():
    executed = []
    runtime, _ = make(REAL_INVALID_CONFIRMATION, tool("describe_video", material_id=6, approved=True))
    runtime.registry.bind("describe_video", lambda **kw: executed.append(kw) or ToolResult.ok())
    state = runtime.run(max_steps=2)
    assert state.history[-1].result.data["unknown_params"] == ["approved"]
    assert not executed and not state.task.authorization_scope


def test_bad_output_preview_is_bounded_redacted_and_not_promoted_to_system():
    raw = json.dumps({"type": "wrong", "api_key": "PRIVATE_KEY_SENTINEL", "access_token": "OTHER_SECRET",
                      "authorization": "Bearer AUTH_SECRET", "text": "PAYLOAD_SENTINEL" + "x" * 1000})
    runtime, model = make(raw, reply(), config=ContextConfig(0, 0))
    first = runtime.step()
    preview = first.history[-1].result.data["output_preview"]
    assert len(preview["text"]) == 400 and preview["truncated"]
    assert all(secret not in preview["text"] for secret in ("PRIVATE_KEY_SENTINEL", "OTHER_SECRET", "AUTH_SECRET"))
    runtime.step()
    assert "PAYLOAD_SENTINEL" in model.calls[-1]["messages"][1]["content"]
    assert "PAYLOAD_SENTINEL" not in model.calls[-1]["messages"][0]["content"]


@pytest.mark.parametrize("last,expected_status", [(reply("说明限制并结束。"), "done"), ("not-json", "failed")])
def test_correction_failure_and_success_survive_existing_sqlite_trace_without_new_table(last, expected_status):
    conn = connect(":memory:")
    try:
        init_schema(conn)
        tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
        runtime, _ = make(REAL_INVALID_CONFIRMATION, last, on_event=TraceRecorder(conn, "correction-task"))
        assert runtime.run(max_steps=5).status.value == expected_status
        rows = read_traces(conn, "correction-task")
        assert len(rows) == 2 and rows[0]["error"] and rows[1]["corrects_turn"] == 1
        assert rows[0]["result"]["outcome"] == "incomplete" and rows[1]["status"] == expected_status
        assert all(row["action_protocol_version"] == "agent-action-v2" for row in rows)
        assert "output_preview" in rows[0]["result"]["data"]["text"]
        assert "纠正轮次=1" in format_replay(rows)
        assert conn.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall() == tables
    finally:
        conn.close()
