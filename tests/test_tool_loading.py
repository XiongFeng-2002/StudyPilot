"""Loading policy: real registry/runtime, local stub handlers, no service calls."""

import pytest

from studypilot.agent.context import TaskContext, render_context
from studypilot.agent.registry import ToolRegistry, current_task, default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.config import ContextConfig, LlmConfig
from studypilot.errors import ParamError
from studypilot.tools.contract import LOAD_TOOLS_SPEC, TOOL_GROUPS, TOOL_SPECS, VIDEO_TOOL_SPECS, ToolResult, ToolSpec
from test_runtime import Model, reply, tool


BASE = ("list_materials", "get_note", "ask_user", "search_notes", "load_tools", "load_skill")
CONFIG = LlmConfig("https://unused.invalid", "unused", "text", "vlm")


def bound_registry(calls=None):
    registry = default_registry()
    for spec in TOOL_SPECS:
        if spec.name in ("list_materials", "get_note", "ask_user"):
            continue

        def handler(_name=spec.name, **kwargs):
            if calls is not None:
                calls.append((_name, kwargs, current_task()))
            return ToolResult.ok({"tool": _name})

        registry.bind(spec.name, handler)
    return registry


def test_initial_context_exposes_basics_and_skill_metadata_but_not_group_catalog():
    registry = default_registry()
    text = render_context("整理视频", registry)
    assert registry.names() == BASE and len(registry) == 6
    assert all(registry.spec(name).render() in text for name in BASE)
    tools = text.split("[工具清单]\n", 1)[1].split("\n\n[", 1)[0]
    assert all(name not in tools and purpose not in tools for name, (purpose, _) in TOOL_GROUPS.items())
    assert all(purpose not in text for purpose, _ in TOOL_GROUPS.values())
    assert "knowledge" not in text and "[Skill 元数据]" in text
    assert all(spec.render() not in text for spec in TOOL_SPECS if spec.name not in BASE)


@pytest.mark.parametrize("name", [s.name for s in TOOL_SPECS if s.name not in BASE])
def test_unloaded_guessed_name_never_executes_or_leaks_other_schemas(name):
    calls = []
    registry = bound_registry(calls)
    result = registry.invoke(name, {"material_id": 1, "question": "why"})
    assert not result.is_ok and "尚未加载" in result.reason and not calls
    assert result.data["known_tools"] == list(BASE)


@pytest.mark.parametrize("group", list(TOOL_GROUPS))
def test_load_is_atomic_descriptive_and_does_not_execute_or_authorize(group):
    calls = []
    registry = bound_registry(calls)
    task = TaskContext("one", "处理材料", (1,))
    view = registry.for_task(task.task_id)
    result = view.invoke("load_tools", {"group": group}, task=task)
    members = TOOL_GROUPS[group][1]
    assert result.is_ok and not result.data["already_loaded"]
    assert set(view.names()) == set(BASE) | set(members)
    assert [item["name"] for item in result.data["tools"]] == list(members)
    assert all(item["description"] == view.spec(item["name"]).render() for item in result.data["tools"])
    assert task.authorization_scope == () and not calls
    assert registry.names() == BASE
    loaded_text = view.describe_all()
    repeated = view.invoke("load_tools", {"group": group}, task=task)
    assert repeated.is_ok and repeated.data["already_loaded"]
    assert loaded_text == view.describe_all()
    result.data["tools"][0]["description"] = "tampered"
    assert view.describe_all() == loaded_text


@pytest.mark.parametrize("missing", [s.name for s in VIDEO_TOOL_SPECS] + ["read_source"])
def test_missing_binding_never_half_activates_video_group(missing):
    registry = default_registry()
    for name in TOOL_GROUPS["video-notes"][1]:
        if name != missing:
            registry.bind(name, lambda **kw: ToolResult.ok())
    result = registry.invoke("load_tools", {"group": "video-notes"})
    assert not result.is_ok and not result.is_waiting
    assert result.data["unavailable"] == [missing]
    assert registry.names() == BASE


@pytest.mark.parametrize("group", [[], {}, 7, "", "unknown", "https://example.invalid/mcp", "../../server.py"])
def test_load_only_accepts_registered_group_names(group):
    registry = bound_registry()
    assert not registry.invoke("load_tools", {"group": group}).is_ok
    assert registry.names() == BASE


@pytest.mark.parametrize("arguments", [{}, {"group": None}])
def test_catalog_is_requested_explicitly_and_never_activates_tools(arguments):
    calls = []
    registry = bound_registry(calls)
    task = TaskContext("catalog", "Find a capability")
    view = registry.for_task(task.task_id)
    result = view.invoke("load_tools", arguments, task=task)
    expected = [{"name": name, "purpose": purpose} for name, (purpose, _) in TOOL_GROUPS.items()]
    assert result.is_ok and result.data == {"groups": expected}
    assert view.names() == registry.names() == BASE and not calls and not task.authorization_scope
    assert "tools" not in result.data and "knowledge" not in view.describe_all()
    result.data["groups"][0]["purpose"] = "changed"
    assert view.invoke("load_tools", {}, task=task).data == {"groups": expected}
    view.close()
    assert not view.load_tools().is_ok


def test_empty_catalog_is_a_valid_read_only_discovery_result():
    registry = ToolRegistry()
    assert registry.load_tools().data == {"groups": []}
    assert registry.names() == ()


def test_resident_answer_executes_without_a_skill_or_group_load():
    calls = []
    registry = bound_registry(calls)
    runtime = AgentRuntime(TaskContext("resident-answer", "Explain the existing notes"), registry, CONFIG,
                           model=Model(tool("search_notes", question="why"), reply()))
    state = runtime.step()
    assert state.status is RuntimeStatus.READY and [row.tool_name for row in state.history] == ["search_notes"]
    assert [call[0] for call in calls] == ["search_notes"]
    assert "read_source" not in runtime.registry and all(spec.name not in runtime.registry for spec in VIDEO_TOOL_SPECS)
    assert not state.task.authorization_scope
    assert runtime.step().status is RuntimeStatus.DONE


def test_unbound_resident_answer_fails_explicitly_without_loading_other_tools():
    registry = default_registry()
    result = registry.invoke("search_notes", {"question": "why"})
    assert "search_notes" in registry and "尚未绑定实现" in result.reason
    assert not result.is_ok and not result.is_waiting and registry.names() == BASE


def test_failed_optional_knowledge_group_does_not_disable_resident_answer():
    registry = default_registry()
    calls = []
    registry.bind("search_notes", lambda question: calls.append(question) or ToolResult.ok())
    failed = registry.invoke("load_tools", {"group": "knowledge"})
    assert not failed.is_ok and failed.data["unavailable"] == ["read_source"]
    assert registry.names() == BASE and registry.invoke("search_notes", {"question": "why"}).is_ok
    assert calls == ["why"]


def test_runtime_can_discover_then_load_knowledge_without_a_skill():
    calls = []
    registry = bound_registry(calls)
    model = Model(tool("load_tools"), tool("load_tools", group="knowledge"),
                  tool("search_notes", question="why"), reply())
    runtime = AgentRuntime(TaskContext("discover-knowledge", "Answer from existing notes"), registry, CONFIG, model=model)
    assert runtime.step().status is RuntimeStatus.READY and runtime.registry.names() == BASE
    initial_tools = model.calls[0]["messages"][1]["content"].split("[工具清单]\n", 1)[1].split("\n\n[", 1)[0]
    assert "knowledge" not in initial_tools and not calls
    assert runtime.step().status is RuntimeStatus.READY and "search_notes" in runtime.registry and not calls
    assert TOOL_GROUPS["knowledge"][0] in model.calls[1]["messages"][1]["content"]
    final = runtime.run(max_steps=2)
    assert final.status is RuntimeStatus.DONE and [call[0] for call in calls] == ["search_notes"]
    assert [row.tool_name for row in final.history] == ["load_tools", "load_tools", "search_notes"]
    assert not final.task.authorization_scope


def test_default_video_group_is_explicitly_unavailable_until_t25():
    registry = default_registry()
    result = registry.invoke("load_tools", {"group": "video-notes"})
    assert "尚未接入" in result.reason and registry.names() == BASE
    for spec in VIDEO_TOOL_SPECS:
        assert [p.name for p in spec.params] == ["material_id"]
        assert "前置输入不足明确拒绝" in spec.boundary
        assert "运行时记录和检查" in spec.boundary


def test_shared_read_source_is_not_duplicated_when_loading_all_groups():
    registry = bound_registry()
    for group in TOOL_GROUPS:
        assert registry.invoke("load_tools", {"group": group}).is_ok
    expected = set(BASE) | {name for _, names in TOOL_GROUPS.values() for name in names}
    assert set(registry.names()) == expected and len(registry) == len(expected)
    assert registry.describe_all().count("工具：search_notes\n") == 1
    assert registry.describe_all().count("工具：read_source\n") == 1


def test_task_views_and_new_task_never_inherit_activation():
    registry = bound_registry()
    first, second = TaskContext("first", "one"), TaskContext("second", "two")
    a, b = registry.for_task(first.task_id), registry.for_task(second.task_id)
    assert a.invoke("load_tools", {"group": "knowledge"}, task=first).is_ok
    assert "search_notes" in a and "search_notes" in b and registry.names() == BASE
    assert "read_source" in a and "read_source" not in b
    assert not a.invoke("search_notes", {"question": "why"}, task=second).is_ok
    assert not a.invoke("search_notes", {"question": "why"}).is_ok
    assert not registry.invoke("load_tools", {"group": "knowledge"}, task=first).is_ok
    assert a.invoke("search_notes", {"question": "why"}, task=first).is_ok
    assert registry.for_task("third").names() == BASE
    a.close()
    assert a.names() == () and a.describe_all() == ""
    assert not a.invoke("load_tools", {"group": "knowledge"}, task=first).is_ok
    assert registry.for_task(first.task_id).names() == BASE


def test_runtime_load_wait_resume_and_zero_history_keep_active_descriptions():
    calls = []
    registry = bound_registry(calls)
    registry.bind("describe_video", lambda material_id: calls.append(material_id) or ToolResult.waiting(
        "正在读图", wait_for="processing", data={"material_id": material_id}))
    model = Model(tool("load_tools", group="video-notes"), tool("describe_video", material_id=1),
                  tool("read_source", material_id=1), reply())
    runtime = AgentRuntime(TaskContext("load-wait", "整理材料", (1,)), registry, CONFIG, model=model,
                           context_config=ContextConfig(history_turns=0, result_max_chars=0))
    other = AgentRuntime(TaskContext("other", "other"), registry, CONFIG, model=Model(reply()))
    assert runtime.step().status is RuntimeStatus.READY and not calls
    assert all(s.render() not in model.calls[0]["messages"][1]["content"] for s in VIDEO_TOOL_SPECS)
    waiting = runtime.step()
    assert waiting.status is RuntimeStatus.WAITING and calls == [1]
    assert all(s.render() in model.calls[1]["messages"][1]["content"] for s in VIDEO_TOOL_SPECS)
    assert "describe_video" not in other.registry
    assert runtime.snapshot().task.authorization_scope == ()
    runtime.resume(waiting.task.task_id, waiting.waiting.wait_id, result=ToolResult.ok({"material_id": 1}))
    assert runtime.step().status is RuntimeStatus.READY
    assert all(s.render() in model.calls[2]["messages"][1]["content"] for s in VIDEO_TOOL_SPECS)
    assert calls[-1][0] == "read_source" and calls[-1][2].task_id == "load-wait"
    assert runtime.step().status is RuntimeStatus.DONE
    assert runtime.registry.names() == () and other.registry.names() == BASE
    assert current_task() is None


@pytest.mark.parametrize("finish", ["reply", "limit", "trace_failure"])
def test_runtime_releases_loaded_state_on_all_terminal_paths(finish):
    def on_event(event):
        if finish == "trace_failure":
            raise OSError("trace unavailable")

    runtime = AgentRuntime(TaskContext("close", "goal"), bound_registry(), CONFIG,
                           model=Model(tool("load_tools", group="knowledge"), reply()),
                           max_turns=1 if finish == "limit" else 20, on_event=on_event)
    state = runtime.run(max_steps=2)
    assert state.status in (RuntimeStatus.DONE, RuntimeStatus.FAILED)
    assert runtime.registry.names() == () and runtime.registry.describe_all() == ""


def test_actual_default_reader_binding_becomes_callable_only_after_loading():
    from studypilot.storage.db import connect, init_schema
    from studypilot.storage import repository as repo

    conn = connect(":memory:")
    try:
        init_schema(conn)
        mid = repo.create_material(conn, kind="video", title="local", duration_ms=10000)
        repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="原句")
        registry = default_registry(conn)
        args = {"material_id": mid, "start_ms": 0, "end_ms": 1000}
        assert not registry.invoke("read_source", args).is_ok
        registry.bind("search_notes", lambda **kw: ToolResult.ok())
        assert registry.invoke("load_tools", {"group": "knowledge"}).is_ok
        result = registry.invoke("read_source", args)
        assert result.is_ok and "原句" in str(result.data)
        assert all(s.name not in registry for s in VIDEO_TOOL_SPECS)
    finally:
        conn.close()


def test_runtime_cannot_guess_unloaded_tool_names():
    calls = []
    runtime = AgentRuntime(TaskContext("deny", "goal"), bound_registry(calls), CONFIG,
                           model=Model(tool("unloaded_tool", material_id=1),
                                       tool("transcribe_video", material_id=1), reply()))
    state = runtime.run(max_steps=3)
    assert state.status is RuntimeStatus.DONE and not calls
    assert all(not row.result.is_ok and not row.result.is_waiting for row in state.history)


def test_invalid_group_declaration_is_atomic():
    registry = ToolRegistry([LOAD_TOOLS_SPEC])
    before = registry.describe_all()
    conflict = ToolSpec("load_tools", "conflicting", (), "boundary", "when")
    with pytest.raises(ParamError, match="共享工具声明冲突"):
        registry.register_group("invalid", "bad", [VIDEO_TOOL_SPECS[0], conflict])
    assert registry.describe_all() == before
    with pytest.raises(ParamError):
        registry.bind("transcribe_video", lambda **kw: ToolResult.ok())
