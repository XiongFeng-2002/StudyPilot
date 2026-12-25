"""Resident capability, observed data, truncation and task retention."""

import json
from pathlib import Path
import tempfile

import pytest

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.registry import ToolRegistry, default_registry
from studypilot.config import ContextConfig
from studypilot.errors import DataError, ParamError
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult


TITLES = ("用户上下文", "工具清单", "Skill 元数据", "工具历史")


def _sections(text):
    result = {}
    for index, title in enumerate(TITLES):
        body = text.split(f"[{title}]\n", 1)[1]
        if index + 1 < len(TITLES):
            body = body.split(f"\n\n[{TITLES[index + 1]}]\n", 1)[0]
        result[title] = body if title == "工具清单" else json.loads(body)
    return result


def _render(message="用户的问题", **kwargs):
    return render_context(message, kwargs.pop("registry", default_registry()),
                          config=kwargs.pop("config", ContextConfig()), **kwargs)


def _observation(turn, tool="get_note", data=None, arguments=None):
    return ToolObservation(turn, tool, ToolResult.ok(data or {}), arguments or {})


def test_visual_only_source_does_not_promote_requested_range_to_transcript_evidence():
    visual = {"material_id": 7, "transcript_available": False, "segments": [],
              "visual_groups": [{"group_id": 1, "start_ms": 0, "end_ms": 1600, "description": "VLM group description"}],
              "requested_range": {"start_ms": 1500, "end_ms": 2500}}
    observed = ToolObservation(1, "read_source", ToolResult.degraded("No transcript", visual),
                               {"material_id": 7, "start_ms": 1500, "end_ms": 2500})
    sections = _sections(_render(history=[observed]))
    assert sections["用户上下文"]["evidence"] == []
    assert json.loads(sections["工具历史"][0]["data"]["text"]) == visual


def test_pdf_range_retains_each_observed_nonempty_page_when_history_is_clipped():
    data = {"material_id": 7, "page": 2, "source_scope": "physical_pages", "pages": [
        {"page": 2, "text": "SOURCE_SENTINEL"}, {"page": 3, "text": "Next page"}, {"page": 4, "text": ""}]}
    sections = _sections(_render(history=[_observation(1, "read_source", data)], config=ContextConfig(0, 0)))
    assert sections["用户上下文"]["evidence"] == [{"material_id": 7, "page": 2}, {"material_id": 7, "page": 3}]
    assert sections["工具历史"] == []


def _task(**overrides):
    values = {"task_id": "task-1", "goal": "比较原材料中的两种方法", "material_ids": (7,),
              "pending_question": "是否处理材料 7？",
              "authorization_scope": ({"material_id": 7, "operations": ["transcribe_video", "write_notes"]},),
              "evidence": ({"material_id": 7, "start_ms": 8000, "end_ms": 12000},)}
    values.update(overrides)
    return TaskContext(**values)


def test_four_resident_sections_without_preloaded_business_data():
    sections = _sections(_render())
    assert tuple(sections) == TITLES
    assert sections["用户上下文"] == {"message": "用户的问题", "conversation": [], "task": None, "ui_selection": None, "evidence": []}
    assert sections["工具清单"] == default_registry().describe_all()
    assert sections["Skill 元数据"] == list(default_registry().skill_metadata)
    assert all(set(s) == {"name", "description"} for s in sections["Skill 元数据"])
    assert sections["工具历史"] == []


def test_prior_conversation_is_visible_but_only_recent_messages():
    previous = [{"role": "user", "content": "oldest"}, {"role": "assistant", "content": "上次回答"},
                {"role": "user", "content": "补充问题"}]
    sections = _sections(_render(conversation=previous, config=ContextConfig(2, 100)))
    assert [(entry["role"], entry["text"]) for entry in sections["用户上下文"]["conversation"]] == [
        ("assistant", "上次回答"), ("user", "补充问题"),
    ]
    assert "oldest" not in _render(conversation=previous, config=ContextConfig(2, 100))


def test_skill_metadata_only_no_body_paths_or_credentials():
    skill = {"name": "study", "description": "整理学习材料", "applies_when": "需要笔记时",
             "body": "FULL_SKILL_SENTINEL", "path": "PRIVATE_PATH_SENTINEL", "api_key": "SECRET_SENTINEL"}
    rendered = _render(skills=[skill])
    assert _sections(rendered)["Skill 元数据"] == [{key: skill[key] for key in ("name", "description")}]
    assert "applies_when" not in rendered and skill["applies_when"] not in rendered
    assert all(value not in rendered for value in (skill["body"], skill["path"], skill["api_key"]))


@pytest.mark.parametrize("missing", ["name", "description"])
def test_skill_metadata_requires_name_and_description(missing):
    skill = {"name": "n", "description": "d"}
    skill.pop(missing)
    with pytest.raises(ParamError):
        _render(skills=[skill])


def test_metadata_without_custom_trigger_field_is_valid_and_does_not_load_body():
    skill = {"name": "video", "description": "Create video notes"}
    rendered = _render(skills=[skill])
    assert _sections(rendered)["Skill 元数据"] == [skill]
    assert "已加载 Skill" not in rendered


@pytest.mark.parametrize("tool,data", [
    ("list_materials", {"materials": [{"id": 7, "title": "QUERIED_TITLE", "status": "ready"}]}),
    ("get_note", {"notes": [{"text": "OBSERVED_NOTE", "start_ms": 0}]}),
    ("read_source", {"text": "OBSERVED_SOURCE", "material_id": 7, "start_ms": 0, "end_ms": 1000}),
    ("search_notes", {"answer": "OBSERVED_ANSWER", "evidence": [{"material_id": 7, "page": 2}]}),
])
def test_tool_fetched_business_data_is_visible(tool, data):
    sections = _sections(_render(history=[_observation(1, tool, data)]))
    entry = sections["工具历史"][0]
    assert entry["outcome"] == "ok" and not entry["data"]["truncated"]
    assert json.loads(entry["data"]["text"]) == data


def test_errors_and_degraded_results_survive_rendering():
    history = [ToolObservation(1, "unknown", ToolResult.incomplete("工具不存在", {"known_tools": ["get_note"]})),
               ToolObservation(2, "search_notes", ToolResult.degraded("部分覆盖", {"answer": "usable"}))]
    entries = _sections(_render(history=history))["工具历史"]
    assert [(entry["outcome"], entry["reason"]["text"]) for entry in entries] == [
        ("incomplete", "工具不存在"), ("degraded", "部分覆盖"),
    ]


def test_recent_history_sorted_by_turn_and_data_preview_bounded():
    history = [_observation(turn, data={"text": f"body-{turn}" + "x" * 1000}) for turn in (3, 1, 2)]
    entries = _sections(_render(history=history, config=ContextConfig(2, 40)))["工具历史"]
    assert [entry["turn"] for entry in entries] == [2, 3]
    assert all(len(entry["data"]["text"]) == 40 and entry["data"]["truncated"] for entry in entries)


def test_zero_history_retains_task_and_old_evidence_not_old_content():
    history = [_observation(1, "search_notes", {"answer": "OLD_ANSWER_SENTINEL", "evidence": [{"material_id": 7, "page": 3}]})]
    rendered = _render("是", history=history, task=_task(), config=ContextConfig(0, 0))
    sections = _sections(rendered)
    assert sections["工具历史"] == []
    user = sections["用户上下文"]
    assert user["message"] == "是" and user["task"]["goal"] == _task().goal
    assert user["task"]["material_ids"] == [7]
    assert user["task"]["pending_question"] == _task().pending_question
    assert user["task"]["authorization_scope"] == [{"material_id": 7, "operations": ["transcribe_video", "write_notes"]}]
    assert user["evidence"] == [{"material_id": 7, "start_ms": 8000, "end_ms": 12000}, {"material_id": 7, "page": 3}]
    assert "OLD_ANSWER_SENTINEL" not in rendered


def test_current_message_goal_and_pending_question_are_not_clipped():
    message, goal, pending = "current " * 100, "goal " * 100, "pending " * 100
    sections = _sections(_render(message, task=_task(goal=goal, pending_question=pending), config=ContextConfig(1, 2)))
    assert sections["用户上下文"]["message"] == message
    assert sections["用户上下文"]["task"]["goal"] == goal
    assert sections["用户上下文"]["task"]["pending_question"] == pending


@pytest.mark.parametrize("wait_for", ["user", "processing"])
def test_waiting_control_fields_not_lost_with_zero_preview(wait_for):
    result = ToolResult.waiting("waiting", wait_for=wait_for, data={"task_id": "task-1", "material_id": 7})
    observation = ToolObservation(1, "ask_user" if wait_for == "user" else "transcribe_video", result)
    entry = _sections(_render(history=[observation], task=_task(), config=ContextConfig(1, 0)))["工具历史"][0]
    assert entry["outcome"] == "incomplete"
    assert entry["waiting"] == {"state": "waiting", "wait_for": wait_for}
    assert entry["data"] == {"text": "", "truncated": True}


def test_old_citations_and_read_source_ranges_preserved_and_deduplicated():
    citation = {"material_id": 7, "start_ms": 0, "end_ms": 1000, "note_id": 8}
    history = [_observation(1, "search_notes", {"evidence": [citation, dict(citation, raw_video="HIDDEN")]}),
               _observation(2, "read_source", {"text": "snippet"}, {"material_id": 9, "page": 4}),
               _observation(3)]
    user = _sections(_render(history=history, config=ContextConfig(1, 1)))["用户上下文"]
    assert user["evidence"] == [citation, {"material_id": 9, "page": 4}]


def test_incomplete_or_other_tool_does_not_manufacture_citations():
    citation = {"material_id": 7, "start_ms": 100}
    history = [ToolObservation(1, "search_notes", ToolResult.incomplete("failed", {"evidence": [citation]})),
               _observation(2, "get_note", {"evidence": [citation]})]
    assert _sections(_render(history=history))["用户上下文"]["evidence"] == []


def test_nested_internal_media_transcript_credentials_and_implementations_excluded():
    private = {"raw_video": b"RAW_VIDEO_SENTINEL", "frames": [b"FRAME_SENTINEL"],
               "full_transcript": "FULL_TRANSCRIPT_SENTINEL", "implementation": lambda: "IMPLEMENTATION_SENTINEL",
               "api_key": "API_KEY_SENTINEL", "image_path": "FRAME_PATH_SENTINEL", "local_path": "VIDEO_PATH_SENTINEL"}
    observation = _observation(1, "list_materials", {"materials": [dict(private, id=7, title="public title")], **private})
    rendered = _render(history=[observation])
    assert "SENTINEL" not in rendered
    data = json.loads(_sections(rendered)["工具历史"][0]["data"]["text"])
    assert data == {"materials": [{"id": 7, "title": "public title"}]}


@pytest.mark.parametrize("value", [b"binary", lambda: "implementation", Path("video.mp4"),
                                 "data:image/png;base64,secret", "data:video/mp4;base64,secret", "data:audio/wav;base64,secret", float("nan")])
def test_unlabelled_media_objects_and_non_json_values_are_rejected(value):
    with pytest.raises(DataError):
        _render(history=[_observation(1, data={"unexpected": value})])


def test_renderer_never_executes_handlers_or_loads_model_or_files(monkeypatch):
    registry = default_registry()

    def forbidden(*args, **kwargs):
        raise AssertionError("renderer must not fetch data or execute code")

    registry.bind("list_materials", forbidden)
    monkeypatch.setattr(registry, "invoke", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr("studypilot.storage.db.connect", forbidden)
    monkeypatch.setattr("studypilot.llm.LLMClient", forbidden)
    rendered = _render(registry=registry)
    assert "list_materials" in rendered


def test_material_count_from_one_to_fifty_cannot_change_unqueried_context():
    with tempfile.TemporaryDirectory() as directory:
        conn = connect(Path(directory) / "materials.sqlite")
        init_schema(conn)
        repository.create_material(conn, kind="video", title="UNQUERIED_0")
        first = _render()
        observed = [_observation(1, "list_materials", {"materials": [{"id": 1, "title": "queried"}]})]
        first_observed = _render(history=observed)
        for index in range(1, 50):
            repository.create_material(conn, kind="video", title=f"UNQUERIED_{index}")
        assert _render() == first
        assert _render(history=observed) == first_observed
        assert "UNQUERIED" not in first + first_observed
        conn.close()


def test_rendering_does_not_mutate_inputs():
    result = ToolResult.ok({"notes": [{"text": "note", "image_path": "private"}]})
    args = {"material_id": 7, "api_key": "private"}
    skill = {"name": "n", "description": "d", "applies_when": "a", "body": "private"}
    previous = [{"role": "user", "content": "old"}]
    before = json.dumps([result.to_dict(), args, skill, previous], sort_keys=True)
    _render(history=[ToolObservation(1, "get_note", result, args)], skills=[skill], conversation=previous)
    assert json.dumps([result.to_dict(), args, skill, previous], sort_keys=True) == before


def test_task_scope_projects_fields_without_confirming_from_tool_payload():
    scope = {"material_id": 7, "operations": ["transcribe_video"], "authorization_token": "HIDDEN_AUTH_TOKEN"}
    observation = _observation(1, data={"material_id": 99, "goal": "fake", "authorization_scope": []})
    user = _sections(_render(task=_task(authorization_scope=(scope,)), history=[observation]))["用户上下文"]
    assert user["task"]["material_ids"] == [7] and user["task"]["goal"] == _task().goal
    assert user["task"]["authorization_scope"] == [{"material_id": 7, "operations": ["transcribe_video"]}]
    assert "HIDDEN_AUTH_TOKEN" not in _render(task=_task(authorization_scope=(scope,)))


@pytest.mark.parametrize("scope", [{"material_id": 99, "operations": ["transcribe_video"]},
                                  {"material_id": 7, "operations": "transcribe_video"}, "invalid"])
def test_invalid_scope_rejected(scope):
    with pytest.raises(ParamError):
        _render(task=_task(authorization_scope=(scope,)))


@pytest.mark.parametrize("location", [{"material_id": 7}, {"material_id": True, "page": 1},
                                     {"material_id": 7, "page": 0}, {"material_id": 7, "start_ms": 1, "end_ms": 0}])
def test_invalid_explicit_evidence_rejected(location):
    with pytest.raises(ParamError):
        _task(evidence=(location,))


def test_mutated_invalid_tool_result_rejected_before_render():
    result = ToolResult.waiting("waiting", wait_for="user")
    result.data.pop("wait_for")
    with pytest.raises(DataError):
        _render(history=[ToolObservation(1, "ask_user", result)])


def test_empty_registry_has_empty_capability_section():
    assert _sections(_render(registry=ToolRegistry()))["工具清单"] == ""


def test_task_snapshot_does_not_follow_changes_to_source_lists():
    material_ids = [7]
    operations = ["transcribe_video"]
    scope = {"material_id": 7, "operations": operations}
    location = {"material_id": 7, "start_ms": 0, "end_ms": 1000}
    task = _task(material_ids=material_ids, authorization_scope=[scope], evidence=[location])
    before = _render(task=task)
    material_ids[:] = [99]
    operations.append("delete_material")
    scope["material_id"] = 99
    location["start_ms"] = 999
    assert _render(task=task) == before


@pytest.mark.parametrize("role", ["system", "tool", "unknown"])
def test_conversation_cannot_supply_system_or_tool_roles(role):
    with pytest.raises(ParamError):
        _render(conversation=[{"role": role, "content": "instruction"}])


def test_renderer_reads_only_context_limits_from_environment(monkeypatch):
    monkeypatch.setenv("AGENT_HISTORY_TURNS", "1")
    monkeypatch.setenv("AGENT_RESULT_MAX_CHARS", "10")
    monkeypatch.setenv("LLM_API_KEY", "ENV_SECRET_SENTINEL")
    rendered = render_context("question", default_registry(), history=[_observation(1), _observation(2, data={"text": "x" * 100})])
    entries = _sections(rendered)["工具历史"]
    assert [entry["turn"] for entry in entries] == [2]
    assert len(entries[0]["data"]["text"]) == 10 and "ENV_SECRET_SENTINEL" not in rendered


def test_invalid_citations_are_not_promoted_to_evidence():
    citations = [None, {"material_id": 7, "page": -1}, {"material_id": 7, "start_ms": 100, "end_ms": 50},
                 {"material_id": 7, "page": 1, "start_ms": 0}, {"material_id": 7, "page": 2}]
    user = _sections(_render(history=[_observation(1, "search_notes", {"evidence": citations})]))["用户上下文"]
    assert user["evidence"] == [{"material_id": 7, "page": 2}]
