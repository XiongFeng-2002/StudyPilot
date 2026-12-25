"""Knowledge MCP integration checks with synthetic inputs and no real-model calls."""
import asyncio
from concurrent.futures import Future
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
import pytest

from studypilot.agent.context import TaskContext, ToolObservation
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.errors import DataError, ParamError
from studypilot.kb.search import citation_label
from studypilot.mcp.client import MCPClient, VideoMCPClient
from studypilot.mcp.knowledge import create_server
from studypilot.mcp.requests import run_short
from studypilot.net.budget import BudgetExceeded, execution_budget, remaining_seconds
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.knowledge import KnowledgeTools
from studypilot.tools.video import NAMES, VideoTools
from test_search import seed, CONFIG
from test_runtime import Model, tool, reply

ROOT = Path(__file__).resolve().parents[1]


def parameters(db, domain):
    return StdioServerParameters(command=sys.executable,
        args=["-B", str(ROOT / "tests/mcp_knowledge_server.py"), "--db", str(db), "--domain", domain],
        cwd=str(ROOT), env=dict(os.environ, PYTHONPATH=str(ROOT)))


def events(db):
    path = db.parent / "rpc-events.jsonl"
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def evidence_reply(result):
    row = result.data["evidence"][0]
    return row["text"] + " " + row["label"]


def payload(result):
    return result.structured_content if result.structured_content is not None else json.loads(result.content[0].text)


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "knowledge.sqlite"
    conn = connect(db)
    init_schema(conn)
    first = seed(conn, "local final fact one", indexed=False)
    second = seed(conn, "local final fact two", indexed=False)
    repo.add_transcript_segment(conn, material_id=first[0], start_ms=0, end_ms=2000, text="original source fact")
    client = MCPClient(db, domains=(), servers={name: parameters(db, name) for name in ("knowledge", "materials")})
    tools = KnowledgeTools(conn, client=client)
    yield SimpleNamespace(db=db, conn=conn, tools=tools, client=client, first=first, second=second)
    tools.close()
    conn.close()


def test_knowledge_group_load_is_local_and_only_activates_declared_tools(env):
    registry = default_registry(env.conn, knowledge_tools=env.tools)
    assert "search_notes" in registry and "read_source" not in registry
    assert env.client._thread is None
    assert registry.invoke("load_tools", {"group": "knowledge"}).is_ok
    assert "search_notes" in registry and "read_source" in registry and "ensure_indexes" not in registry
    assert "transcribe_video" not in registry.describe_all() and env.client._thread is None


def test_resident_answer_uses_real_mcp_without_skill_or_group_loading(env):
    mid, nid = env.first
    selector = Model(tool("search_notes", question="local final", material_id=mid),
                     lambda messages: reply(evidence_reply(runtime.snapshot().history[-1].result)))
    runtime = AgentRuntime(TaskContext("resident-mcp", "Explain local final", (mid,)),
        default_registry(env.conn, knowledge_tools=env.tools), CONFIG, model=selector)
    assert env.client._thread is None and "search_notes" in runtime.registry and "read_source" not in runtime.registry
    state = runtime.step()
    assert state.status is RuntimeStatus.READY and state.history[-1].result.data["found"]
    assert state.history[-1].result.data["evidence"][0]["note_id"] == nid
    assert env.client._thread is not None
    state = runtime.step()
    assert state.status is RuntimeStatus.DONE and "[材料" in state.answer
    assert [row.tool_name for row in state.history] == ["search_notes"] and not state.task.authorization_scope
    assert "[已加载 Skill]" not in selector.calls[0]["messages"][1]["content"]


def test_resident_answer_reports_unprocessed_without_starting_material_work(env):
    mid = repo.create_material(env.conn, kind="video", status="ready", duration_ms=1000)
    result = default_registry(env.conn, knowledge_tools=env.tools).invoke("search_notes", {"question": "local final", "material_id": mid})
    assert result.data["state"] == "unprocessed" and "found" not in result.data
    assert repo.list_transcript_segments(env.conn, mid) == [] and repo.list_topic_segments(env.conn, mid) == []
    assert repo.list_notes(env.conn, mid) == [] and not any(row["kind"] == "generation" for row in events(env.db))


@pytest.mark.parametrize("kwargs", [{"search_retriever": object()}, {"pdf_body_reader": lambda m: "body"}])
def test_mcp_binding_rejects_ambiguous_local_bindings(env, kwargs):
    with pytest.raises(ParamError):
        default_registry(env.conn, knowledge_tools=env.tools, **kwargs)


def test_mcp_binding_requires_same_file_database(env, tmp_path):
    other = connect(tmp_path / "other.sqlite")
    memory = connect(":memory:")
    try:
        with pytest.raises(ParamError):
            default_registry(other, knowledge_tools=env.tools)
        with pytest.raises(ParamError):
            default_registry(knowledge_tools=env.tools)
        with pytest.raises(ParamError):
            KnowledgeTools(memory)
    finally:
        memory.close()
        other.close()


def test_public_answer_schema_matches_contract_without_loading_model_config(monkeypatch):
    monkeypatch.setattr("studypilot.config.load_llm_config", lambda: pytest.fail("schema must not read model settings"))
    tools = asyncio.run(create_server().list_tools())
    assert {t.name for t in tools} == {"ping", "search_notes"}
    schema = next(t for t in tools if t.name == "search_notes").input_schema
    assert set(schema["properties"]) == {"question", "material_id"} and schema["required"] == ["question"]


@pytest.mark.parametrize("seconds", [True, "60", -1, 0, 61, float("inf"), None])
def test_short_server_rejects_bad_budget_before_business_work(seconds):
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta={"studypilot": {"budget_s": seconds}}, params={"arguments": {}}))
    result = asyncio.run(run_short(ctx, (), lambda: pytest.fail("must reject before work")))
    assert result["outcome"] == "incomplete" and "found" not in result["data"]


def test_short_server_rejects_model_budget_or_path_arguments():
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta={}, params={"arguments": {"path": "x", "budget_s": 500}}))
    result = asyncio.run(run_short(ctx, (), lambda: pytest.fail("model cannot supply these")))
    assert result["outcome"] == "incomplete"


def test_short_server_runs_in_worker_with_remaining_budget():
    main_thread = threading.get_ident()
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta={"studypilot": {"budget_s": 0.2}}, params={"arguments": {}}))

    def operation():
        # Deadline subtraction may round a few picoseconds above the original budget.
        assert threading.get_ident() != main_thread and 0 < remaining_seconds() <= 0.2 + 1e-9
        return ToolResult.ok({"done": True})

    assert asyncio.run(run_short(ctx, (), operation))["data"]["done"]


def test_short_server_budget_exhaustion_is_not_not_found():
    ctx = SimpleNamespace(request_context=SimpleNamespace(meta={"studypilot": {"budget_s": 0.01}}, params={"arguments": {}}))

    def operation():
        time.sleep(0.03)
        return ToolResult.ok({"found": False})

    result = asyncio.run(run_short(ctx, (), operation))
    assert result["data"] == {"state": "budget_exceeded"} and result["outcome"] == "incomplete"


def test_real_stdio_hit_filter_empty_unprocessed_and_read_source(env):
    mid, nid = env.first
    with execution_budget(30):
        hit = env.tools.search_notes("local final", mid)
    assert hit.outcome.value == "degraded" and hit.data["retrieval_path"] == "bm25" and hit.data["found"]
    assert all(e["material_id"] == mid for e in hit.data["evidence"])
    assert hit.data["evidence"][0]["note_id"] == nid
    history = (ToolObservation(1, "search_notes", hit),)
    assert env.tools.validate_reply(evidence_reply(hit), history) is None
    assert env.tools.validate_reply("missing citation", history) is not None
    generation_count = sum(e["kind"] == "generation" for e in events(env.db))
    missing = env.tools.search_notes("zyxwvu_absent_token", mid)
    assert missing.data["found"] is False and missing.data["evidence"] == []
    assert sum(e["kind"] == "generation" for e in events(env.db)) == generation_count
    unprocessed = repo.create_material(env.conn, kind="video", status="ready", duration_ms=1000)
    result = env.tools.search_notes("local final", unprocessed)
    assert result.outcome.value == "incomplete" and "found" not in result.data
    result = env.tools.search_notes("invalid local final", mid)
    assert result.data["found"] is True and "answer" not in result.data
    source = env.tools.read_source(mid, 0, 1000)
    assert source.is_ok and source.data["text"] == "original source fact" and source.data["end_ms"] == 2000
    label = citation_label(source.data)
    assert env.tools.validate_reply("original " + label, (ToolObservation(1, "read_source", source),)) is None
    with env.conn:
        env.conn.execute("UPDATE notes SET text='changed' WHERE id=?", (nid,))
    assert env.tools.validate_reply(evidence_reply(hit), history) is not None
    rows = events(env.db)
    assert all(0 < e["remaining_s"] <= 60 for e in rows)
    assert not any(e["kind"] == "generation" for e in rows)
    assert {e["pid"] for e in rows if e["kind"] == "index_repair"}.isdisjoint(
        {e["pid"] for e in rows if e["kind"] == "search_request"})
    assert all(e["material_id"] == mid for e in rows if e["kind"] == "index_repair")


def test_client_budget_bounds_real_rpc_and_does_not_replay(env):
    env.client._start()
    before = len([e for e in events(env.db) if e["kind"] == "search_request"])
    started = time.monotonic()
    with execution_budget(0.08), pytest.raises(BudgetExceeded):
        env.tools.search_notes("slow local final", env.first[0])
    assert time.monotonic() - started < 1
    env.tools.close()
    assert len([e for e in events(env.db) if e["kind"] == "search_request"]) == before + 1


def test_real_stdio_source_keeps_visual_groups_and_subtitle_citations_separate(env):
    mid = env.first[0]
    first = repo.add_frame_group(env.conn, material_id=mid, start_ms=0, end_ms=1600, description="完整画面A", model="cached-vlm")
    second = repo.add_frame_group(env.conn, material_id=mid, start_ms=2000, end_ms=3600, description="完整画面B", model="cached-vlm")
    source = env.tools.read_source(mid, 1500, 2500)
    assert source.is_ok and source.data["text"] == "original source fact"
    assert (source.data["start_ms"], source.data["end_ms"]) == (0, 2000)
    assert [g["group_id"] for g in source.data["visual_groups"]] == [first, second]
    assert [(g["start_ms"], g["end_ms"]) for g in source.data["visual_groups"]] == [(0, 1600), (2000, 3600)]
    assert env.tools.validate_reply("原句 " + citation_label(source.data), (ToolObservation(1, "read_source", source),)) is None
    gap = env.tools.read_source(mid, 1700, 1900)
    assert gap.is_ok and gap.data["visual_groups"] == []
    only_visual = env.tools.read_source(mid, 2500, 2600)
    assert only_visual.outcome.value == "degraded" and not only_visual.data["transcript_available"]
    assert "text" not in only_visual.data and only_visual.data["visual_groups"][0]["group_id"] == second
    assert events(env.db) == []


def test_runtime_delivers_visual_only_mcp_results_without_fabricated_source_locations(env):
    mid = env.first[0]
    group = repo.add_frame_group(env.conn, material_id=mid, start_ms=2000, end_ms=3600, description="已保存的模型画面描述")

    def finish(messages):
        context = messages[1]["content"]
        user = json.loads(context.split("[用户上下文]\n", 1)[1].split("\n\n[", 1)[0])
        assert user["evidence"] == []
        history = json.loads(context.split("[工具历史]\n", 1)[1].split("\n\n[", 1)[0])
        data = json.loads(history[-1]["data"]["text"])
        assert not data["transcript_available"] and data["visual_groups"][0]["group_id"] == group
        return reply("该范围只有已存VLM帧组描述可参考，字幕不可用，不能据此逐秒确认画面。")

    model = Model(tool("load_tools", group="knowledge"), tool("read_source", material_id=mid, start_ms=2200, end_ms=2500), finish)
    task = TaskContext("visual-source-task", "核对采样画面", (mid,))
    runtime = AgentRuntime(task, default_registry(env.conn, knowledge_tools=env.tools), CONFIG,
        model=model, on_event=TraceRecorder(env.conn, task.task_id))
    assert runtime.run(max_steps=3).status is RuntimeStatus.DONE
    assert len(model.calls) == len(read_traces(env.conn, task.task_id)) == 3
    assert events(env.db) == []


def test_unfiltered_real_mcp_answer_repairs_each_eligible_material_once(env):
    result = env.tools.search_notes("local final")
    assert result.data["found"] and {e["material_id"] for e in result.data["evidence"]} == {env.first[0], env.second[0]}
    repairs = [e["material_id"] for e in events(env.db) if e["kind"] == "index_repair"]
    assert sorted(repairs) == [env.first[0], env.second[0]]
    assert len(result.data["index_rebuilds"]) == 2


def test_connection_initialization_is_part_of_short_budget(tmp_path):
    client = MCPClient(tmp_path / "unopened.sqlite", domains=("knowledge",))
    client._thread = object()  # No process or thread is started in this boundary check.
    timeouts = []

    def wait(timeout):
        timeouts.append(timeout)
        time.sleep(0.03)
        return False

    client._ready = SimpleNamespace(wait=wait)
    with execution_budget(0.01), pytest.raises(BudgetExceeded):
        client.request("knowledge", "search_notes", {"question": "local"})
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 0.01 + 1e-9


def test_service_disconnect_is_incomplete_not_not_found_and_not_replayed(env):
    class Broken:
        db_path = env.db

        def request(self, *args, **kwargs):
            self.calls += 1
            raise ConnectionError("injected disconnect")

        def close(self):
            pass

    client = Broken()
    client.calls = 0
    tools = KnowledgeTools(env.conn, client=client)
    registry = default_registry(env.conn, knowledge_tools=tools)
    registry.invoke("load_tools", {"group": "knowledge"})
    result = registry.invoke("search_notes", {"question": "local"})
    assert result.outcome.value == "incomplete" and not result.is_waiting and "found" not in result.data
    assert client.calls == 1 and events(env.db) == []


@pytest.mark.parametrize("name", ["search_notes", "read_source"])
def test_open_main_transaction_is_rejected_before_rpc(env, name):
    env.conn.execute("BEGIN")
    try:
        with pytest.raises(ParamError):
            if name == "search_notes":
                env.tools.search_notes("local", env.first[0])
            else:
                env.tools.read_source(env.first[0], 0, 1000)
        assert env.client._thread is None
    finally:
        env.conn.rollback()


@pytest.mark.parametrize("kind", ["sdk_error", "budget_exceeded", "invalid_wait", "success"])
def test_transport_validates_short_results_without_replay(tmp_path, monkeypatch, kind):
    calls = []
    result = ToolResult.waiting("invalid", wait_for="processing") if kind == "invalid_wait" else (
        ToolResult.incomplete("budget", {"state": "budget_exceeded"}) if kind == "budget_exceeded" else ToolResult.ok())

    class Session:
        async def call_tool(self, name, arguments, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(is_error=kind == "sdk_error", structured_content=result.to_dict())

    def submit(coroutine, loop):
        future = Future()
        try:
            future.set_result(asyncio.run(coroutine))
        except Exception as exc:
            future.set_exception(exc)
        return future

    client = MCPClient(tmp_path / "unused.sqlite", domains=("knowledge",))
    client._sessions["knowledge"] = Session()
    monkeypatch.setattr(client, "_start", lambda: None)
    monkeypatch.setattr("studypilot.mcp.client.asyncio.run_coroutine_threadsafe", submit)
    with execution_budget(1):
        if kind == "success":
            assert client.request("knowledge", "search_notes", {"question": "local"}).is_ok
        else:
            with pytest.raises(BudgetExceeded if kind == "budget_exceeded" else DataError):
                client.request("knowledge", "search_notes", {"question": "local"})
    assert len(calls) == 1 and 0 < calls[0]["meta"]["studypilot"]["budget_s"] <= 1


def test_real_wire_rejects_extra_or_ill_typed_arguments_before_factory(env):
    async def go():
        async with stdio_client(parameters(env.db, "knowledge")) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                assert (await session.call_tool("answer", {"question": "local"})).is_error
                assert (await session.call_tool("answer_from_notes", {"question": "local"})).is_error
                for args in ({"question": "local", "path": "untrusted"}, {"question": "local", "budget_s": 999}):
                    assert payload(await session.call_tool("search_notes", args))["outcome"] == "incomplete"
                for args in ({"question": 1}, {"question": "local", "material_id": True}, {"question": "local", "material_id": "1"}):
                    assert (await session.call_tool("search_notes", args)).is_error
        async with stdio_client(parameters(env.db, "notes")) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                denied = payload(await session.call_tool("ensure_indexes", {"material_id": env.first[0]}))
                assert denied["outcome"] == "incomplete"
    asyncio.run(go())
    assert events(env.db) == []


def test_runtime_stages_then_real_mcp_answer_and_source_keep_one_task(tmp_path):
    db = tmp_path / "flow.sqlite"
    conn = connect(db)
    init_schema(conn)
    video = tmp_path / "local.mp4"
    video.write_bytes(b"local fixture, not a real video")
    mid = repo.create_material(conn, kind="video", status="ready", duration_ms=2400000, local_path=str(video))
    stages = VideoTools(db, client=VideoMCPClient(db, servers={name: parameters(db, name) for name in ("materials", "notes")}))
    knowledge = KnowledgeTools(conn, client=MCPClient(db, domains=(), servers={name: parameters(db, name) for name in ("knowledge", "materials")}))
    model = Model(tool("load_tools", group="video-notes"), tool("list_materials"),
        tool("ask_user", question="Confirm four stages?"), *(tool(name, material_id=mid) for name in NAMES),
        tool("load_tools", group="knowledge"), tool("search_notes", question="local final", material_id=mid),
        tool("read_source", material_id=mid, start_ms=0, end_ms=1000),
        lambda messages: reply(evidence_reply(runtime.snapshot().history[-2].result)))
    task = TaskContext("stage-qa", "Explain local final facts and verify the source", (mid,))
    runtime = AgentRuntime(task, default_registry(conn, video_tools=stages, knowledge_tools=knowledge), CONFIG,
        model=model, on_event=TraceRecorder(conn, task.task_id))
    try:
        state = runtime.run(max_steps=3)
        assert state.waiting.wait_for == "user"
        runtime.resume(task.task_id, state.waiting.wait_id, user_reply="Confirm all four stages")
        runtime.update_task_context(replace(runtime.snapshot().task, authorization_scope=({"material_id": mid, "operations": NAMES},)))
        for stage in NAMES:
            assert runtime.step().status is RuntimeStatus.WAITING
            for _ in range(10):
                assert runtime.step().status is RuntimeStatus.WAITING
            assert stages.wait(task.task_id, stage, mid, 45) and stages.resume(runtime) and not stages.resume(runtime)
        state = runtime.run(max_steps=4)
        assert state.status is RuntimeStatus.DONE and "[材料" in state.answer and state.task.goal == task.goal
        assert len(read_traces(conn, task.task_id)) == len(model.calls) == 11
        assert [o.tool_name for o in state.history][-3:] == ["load_tools", "search_notes", "read_source"]
        assert "parse_document" not in runtime.registry.names()
    finally:
        stages.close()
        knowledge.close()
        conn.close()
