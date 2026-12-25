"""Tests using a local runtime, model and SQLite."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile

import pytest

from studypilot import cli
from studypilot.agent.context import TaskContext
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, format_replay, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import DataError, ParamError, QuotaError
from studypilot.storage.db import connect, init_schema
from studypilot.storage.repository import add_trace, list_traces
from studypilot.tools.contract import ToolResult
from test_runtime import Model, reply, tool, unit_registry


@pytest.fixture
def conn():
    connection = connect(":memory:")
    init_schema(connection)
    yield connection
    connection.close()


@pytest.fixture
def db_dir():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


def start(conn, *responses, task_id="trace-task", **limits):
    registry, model = unit_registry(), Model(*responses)
    runtime = AgentRuntime(TaskContext(task_id, "解释材料7", (7,)), registry,
                           LlmConfig("https://unused.invalid", "unused", "text", "vlm"),
                           model=model, on_event=TraceRecorder(conn, task_id), **limits)
    return runtime, model, runtime.registry


def test_multiple_turns_are_structured_and_ordered(conn):
    runtime, model, registry = start(conn, tool("get_note", material_id=7), reply("已有笔记。"))
    registry.bind("get_note", lambda **kw: ToolResult.ok({"notes": [{"text": "note", "page": 2}]}))
    assert runtime.run(max_steps=5).status is RuntimeStatus.DONE
    rows = read_traces(conn, "trace-task")
    assert len(rows) == len(model.calls) == 2 and [r["turn"] for r in rows] == [1, 2]
    assert rows[0]["arguments"] == {"material_id": 7}
    assert rows[0]["result"]["outcome"] == "ok" and rows[1]["answer"]["text"] == "已有笔记。"
    assert all(r["prompt_version"] == "agent-system-v17" and r["model_calls"] == 1 for r in rows)
    replay = format_replay(rows)
    assert all(text in replay for text in ("第1轮 get_note", "第2轮 reply", "参数=", "耗时=", "note", "已有笔记。"))


@pytest.mark.parametrize("wait_for", ["user", "processing"])
def test_resume_updates_original_row_and_excludes_wait(conn, monkeypatch, wait_for):
    clock = [10.0]
    monkeypatch.setattr("studypilot.agent.runtime.time.monotonic", lambda: clock[0])

    def decide(messages):
        clock[0] += 2
        return tool("ask_user", question="确认？") if wait_for == "user" else tool("describe_video", material_id=7)

    runtime, model, registry = start(conn, decide, reply())
    registry.bind("describe_video", lambda **kw: ToolResult.waiting("working", wait_for="processing"))
    waiting = runtime.step()
    before = read_traces(conn, "trace-task")[0]
    assert before["status"] == "waiting" and before["waiting"]["wait_id"] == waiting.waiting.wait_id
    clock[0] += 1000
    for _ in range(5):
        assert runtime.step() == waiting
    runtime.resume("trace-task", waiting.waiting.wait_id,
                   **({"user_reply": "是"} if wait_for == "user" else {"result": ToolResult.ok({"material_id": 7})}))
    after = read_traces(conn, "trace-task")[0]
    assert after["id"] == before["id"] and after["created_at"] == before["created_at"]
    assert after["latency_ms"] == 2000 and after["model_calls"] == 1
    assert after["status"] == "ready" and after["waiting"] is None
    assert after["resumed_wait"] == before["waiting"] and after["event"] == "resume"
    assert after["result"]["outcome"] == "ok" and len(model.calls) == 1
    assert runtime.step().status is RuntimeStatus.DONE and len(read_traces(conn, "trace-task")) == 2


def test_stop_after_resume_updates_same_row(conn):
    runtime, model, registry = start(conn, tool("describe_video", material_id=7), max_turns=1)
    registry.bind("describe_video", lambda **kw: ToolResult.waiting("working", wait_for="processing"))
    waiting = runtime.step()
    runtime.resume("trace-task", waiting.waiting.wait_id, result=ToolResult.ok())
    done = runtime.step()
    rows = read_traces(conn, "trace-task")
    assert done.status is RuntimeStatus.DONE and len(rows) == len(model.calls) == 1
    assert rows[0]["event"] == "stop" and rows[0]["stop_reason"] == "轮数护栏触顶"
    assert rows[0]["result"]["outcome"] == "ok" and rows[0]["model_calls"] == 1
    assert "describe_video" in rows[0]["answer"]["text"]


def test_reused_not_found_result_is_marked_even_if_preview_is_truncated(conn):
    query = tool("search_notes", question="why", material_id=7)
    runtime, _, registry = start(conn, query, query, reply("当前笔记中未找到。"))
    registry.bind("search_notes", lambda **kw: ToolResult.ok({"answer": "x" * 3000, "found": False}))
    runtime.run(max_steps=5)
    rows = read_traces(conn, "trace-task")
    assert rows[0]["result"]["data"]["truncated"] is True
    assert rows[1]["result_reused"] is True and rows[1]["result"]["found"] is False
    assert rows[1]['reused_from_turn'] == 1
    assert "复用结果=True" in format_replay(rows)
    assert "摘要已截断" in format_replay(rows)


def test_invalid_model_response_and_failure_are_readable(conn):
    runtime, _, _ = start(conn, "bad-json", reply("说明问题。"))
    runtime.run(max_steps=5)
    rows = read_traces(conn, "trace-task")
    assert rows[0]["error"] and rows[0]["result"]["outcome"] == "incomplete"
    assert "第1轮 model" in format_replay(rows)


def test_failed_model_turn_identifies_error_and_stage(conn):
    runtime, model, _ = start(conn, QuotaError("额度不足"))
    assert runtime.step().status is RuntimeStatus.FAILED
    rows = read_traces(conn, "trace-task")
    assert len(rows) == len(model.calls) == 1 and rows[0]["status"] == "failed"
    assert "额度不足" in rows[0]["error"] and "第1轮 model" in format_replay(rows)


def test_degraded_tool_keeps_reason(conn):
    runtime, _, registry = start(conn, tool("search_notes", question="why"), reply("降级回答。"))
    registry.bind("search_notes", lambda **kw: ToolResult.degraded("本次用 BM25 兜底", {"answer": "已有结果"}))
    assert runtime.run(max_steps=5).status is RuntimeStatus.DONE
    row = read_traces(conn, "trace-task")[0]
    assert row["result"]["outcome"] == "degraded" and "BM25" in row["result"]["reason"]["text"]
    assert "BM25" in format_replay([row])


def test_public_previews_exclude_internal_fields(conn):
    runtime, _, registry = start(conn, tool("get_note", material_id=7))
    registry.bind("get_note", lambda **kw: ToolResult.ok({"api_key": "secret", "raw_response": "raw",
                 "notes": [{"text": "x" * 3000, "image_path": "private-path"}]}))
    runtime.step()
    saved = list_traces(conn, "trace-task")[0]["result_digest"]
    assert not any(text in saved for text in ("secret", "private-path", "raw_response"))
    preview = read_traces(conn, "trace-task")[0]["result"]["data"]
    assert preview["truncated"] is True and len(preview["text"]) == 2000


def test_duplicate_callback_is_idempotent(conn):
    events = []
    runtime, _, _ = start(conn, reply())
    recorder = runtime.on_event
    runtime.on_event = lambda event: (events.append(event), recorder(event))
    runtime.step()
    before = list_traces(conn, "trace-task")
    recorder(events[0])
    assert list_traces(conn, "trace-task") == before
    conflicting = dict(events[0], answer="different")
    with pytest.raises(DataError):
        recorder(conflicting)
    assert list_traces(conn, "trace-task") == before


@pytest.mark.parametrize("change", ["task", "kind", "turn", "status", "latency"])
def test_invalid_event_does_not_write(conn, change):
    event = {"event": "turn", "task_id": "trace-task", "turn": 1, "status": "done", "answer": "done"}
    field, value = {"task": ("task_id", "other"), "kind": ("event", "unknown"),
                    "turn": ("turn", True), "status": ("status", "unknown"),
                    "latency": ("latency_ms", float("nan"))}[change]
    event[field] = value
    with pytest.raises(ParamError):
        TraceRecorder(conn, "trace-task")(event)
    assert read_traces(conn, "trace-task") == []


def test_resume_rejects_wrong_binding_and_rolls_back(conn):
    runtime, _, _ = start(conn, tool("ask_user", question="确认？"))
    events, recorder = [], runtime.on_event
    runtime.on_event = lambda event: (events.append(event), recorder(event))
    old = runtime.step()
    before = list_traces(conn, "trace-task")
    event = {"event": "resume", "task_id": "trace-task", "turn": 1, "status": "ready",
             "tool_name": "ask_user", "arguments": {"question": "确认？"}, "result": ToolResult.ok().to_dict(),
             "resumed_wait": dict(events[0]["waiting"], wait_id="other")}
    with pytest.raises(DataError):
        recorder(event)
    assert list_traces(conn, "trace-task") == before and runtime.snapshot() == old


def test_trace_write_failure_stops_without_reexecuting_tool(conn):
    runtime, model, registry = start(conn, tool("get_note", material_id=7))
    calls = []
    registry.bind("get_note", lambda **kw: calls.append(1) or ToolResult.ok())
    conn.execute("CREATE TRIGGER fail_trace BEFORE INSERT ON agent_trace BEGIN SELECT RAISE(ABORT, 'disk failure'); END")
    conn.commit()
    failed = runtime.step()
    assert failed.status is RuntimeStatus.FAILED and "轨迹回调失败" in failed.error
    assert runtime.step() == failed and calls == [1] and len(model.calls) == 1
    assert read_traces(conn, "trace-task") == []


def test_resume_write_failure_preserves_waiting_row_without_replay(conn):
    runtime, model, _ = start(conn, tool("ask_user", question="确认？"))
    old = runtime.step()
    before = list_traces(conn, "trace-task")
    conn.execute("CREATE TRIGGER fail_update BEFORE UPDATE OF result_digest ON agent_trace BEGIN SELECT RAISE(ABORT, 'disk failure'); END")
    conn.commit()
    failed = runtime.resume("trace-task", old.waiting.wait_id, user_reply="是")
    assert failed.status is RuntimeStatus.FAILED and "轨迹回调失败" in failed.error
    assert runtime.step() == failed and len(model.calls) == 1
    assert list_traces(conn, "trace-task") == before


def test_legacy_duplicate_turns_are_not_silently_rewritten(conn):
    add_trace(conn, session_id="old", turn=1, result_digest="first")
    add_trace(conn, session_id="old", turn=1, result_digest="second")
    before = list_traces(conn, "old")
    with pytest.raises(DataError):
        TraceRecorder(conn, "old")({"event": "turn", "task_id": "old", "turn": 1, "status": "done"})
    assert list_traces(conn, "old") == before


def test_legacy_text_and_empty_trace_remain_readable(conn):
    assert read_traces(conn, "missing") == [] and format_replay([]) == "暂无轨迹。"
    add_trace(conn, session_id="old", turn=1, arguments_json='{"material_id":7}', result_digest="old result")
    rows = read_traces(conn, "old")
    assert rows[0]["version"] == "legacy" and "old result" in format_replay(rows)


@pytest.mark.parametrize("digest", ["historical answer result", json.dumps({"version": "agent-trace-v1", "status": "ready", "result": {"data": {"text": "historical evidence"}}})])
def test_previous_answer_tool_name_replays_without_rewriting_records(conn, digest):
    add_trace(conn, session_id="old-answer", turn=1, tool_name="answer", result_digest=digest)
    before = list_traces(conn, "old-answer")
    rows = read_traces(conn, "old-answer")
    replay = format_replay(rows)
    assert rows[0]["tool_name"] == "answer" and "第1轮 answer |" in replay
    assert "search_notes" not in replay
    assert list_traces(conn, "old-answer") == before


def test_trace_survives_reopen_and_cli_is_read_only(db_dir, monkeypatch, capsys):
    path = db_dir / "trace.sqlite"
    conn = connect(path)
    init_schema(conn)
    runtime, _, _ = start(conn, reply("持久回复。"))
    runtime.step()
    conn.close()
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(cli, "_load_main_config", lambda: pytest.fail("trace must not load model configuration"))
    assert cli.main(["trace", "trace-task", "--db", str(path)]) == 0
    assert "持久回复。" in capsys.readouterr().out
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    with connect(path) as reopened:
        assert read_traces(reopened, "trace-task")[0]["status"] == "done"
    reopened.close()


def test_cli_missing_database_is_not_created(db_dir, capsys):
    path = db_dir / "missing.sqlite"
    assert cli.main(["trace", "task", "--db", str(path)]) == 1
    assert "agent.trace" in capsys.readouterr().out and not path.exists()
    assert cli.main(["trace"]) == 2


def test_two_connections_cannot_create_duplicate_turns(db_dir):
    path = db_dir / "concurrent.sqlite"
    conn = connect(path)
    init_schema(conn)
    conn.close()
    event = {"event": "turn", "task_id": "same", "turn": 1, "status": "done", "answer": "done"}

    def record():
        local = connect(path)
        try:
            TraceRecorder(local, "same")(deepcopy(event))
        finally:
            local.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(record) for _ in range(2)]
        for future in futures:
            future.result()
    conn = connect(path)
    assert len(read_traces(conn, "same")) == 1
    conn.close()
