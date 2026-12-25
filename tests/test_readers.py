"""Tests: persisted products and local model only."""

import json
from pathlib import Path
import tempfile

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import ToolRegistry, default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import ParamError
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import TOOL_SPECS
from studypilot.tools.readers import ReadTools
from test_runtime import Model, reply, tool


@pytest.fixture
def conn():
    connection = connect(":memory:")
    init_schema(connection)
    yield connection
    connection.close()


def seed(conn, *, kind="video", status="ready", activity=10, merged=False, indexed=False,
         text="最终笔记内容", with_note=True):
    mid = repo.create_material(conn, kind=kind, title=f"material-{kind}", status=status,
                               duration_ms=10000 if kind == "video" else None)
    if with_note:
        repo.add_note(conn, material_id=mid, section="章节A", text=text, start_ms=1000 if kind == "video" else None,
                      page=2 if kind == "pdf" else None)
    conn.execute("UPDATE materials SET last_active_at=?,notes_merged_at=?,indexed_at=? WHERE id=?",
                 (activity, 1 if merged else None, 2 if indexed else None, mid))
    conn.commit()
    return mid


def read_registry(conn, **kwargs):
    """Bind read tools directly; loading policy is covered by registry/loading tests."""
    registry = ToolRegistry(s for s in TOOL_SPECS if s.name in ("list_materials", "get_note", "read_source"))
    reads = ReadTools(conn, **kwargs)
    for name in registry.names():
        registry.bind(name, getattr(reads, name))
    return registry


def invoke(conn, name, **args):
    return read_registry(conn).invoke(name, args)


def test_list_recent_limit_uses_pre_access_order_and_only_touches_returned_rows(conn, monkeypatch):
    old = seed(conn, activity=100)
    newest = seed(conn, activity=300)
    middle = seed(conn, activity=200)
    deleted = seed(conn, activity=400, status="deleted")
    monkeypatch.setattr("studypilot.tools.readers.time.time", lambda: 1000)
    result = invoke(conn, "list_materials", limit=2)
    assert result.is_ok and [m["id"] for m in result.data["materials"]] == [newest, middle]
    assert [m["last_active_at"] for m in result.data["materials"]] == [300, 200]
    assert repo.get_material(conn, newest)["last_active_at"] == repo.get_material(conn, middle)["last_active_at"] == 1000
    assert repo.get_material(conn, old)["last_active_at"] == 100 and repo.get_material(conn, deleted)["last_active_at"] == 400


def test_list_status_and_inclusive_time_bounds_apply_before_limit(conn):
    wanted = seed(conn, activity=200, status="ready")
    seed(conn, activity=300, status="done")
    seed(conn, activity=100, status="ready")
    result = invoke(conn, "list_materials", status="ready", active_after=200, active_before=200, limit=1)
    assert [m["id"] for m in result.data["materials"]] == [wanted]


def test_equal_activity_has_stable_id_order_and_empty_list_is_ok(conn):
    assert invoke(conn, "list_materials").data["materials"] == []
    first, second = seed(conn), seed(conn)
    assert [m["id"] for m in invoke(conn, "list_materials").data["materials"]] == [second, first]


@pytest.mark.parametrize("args", [{"limit": 0}, {"limit": True}, {"limit": 201}, {"limit": "2"},
    {"status": "deleted"}, {"status": "unknown"}, {"status": []}, {"active_after": -1},
    {"active_after": True}, {"active_before": float("nan")}, {"active_before": float("inf")},
    {"active_after": 3, "active_before": 2}])
def test_bad_list_filters_do_not_touch_material(conn, args):
    mid = seed(conn)
    result = invoke(conn, "list_materials", **args)
    assert not result.is_ok and result.reason and not result.is_waiting
    assert repo.get_material(conn, mid)["last_active_at"] == 10


def test_capabilities_are_independent_of_done_and_do_not_advertise_future_retrieval(conn):
    legacy = seed(conn, status="done", merged=False, indexed=True)
    local = seed(conn, status="ready", merged=True)
    vector = seed(conn, status="done", merged=True, indexed=True)
    empty = seed(conn, merged=True, indexed=True, text="[本节未完成]")
    rows = {m["id"]: m for m in invoke(conn, "list_materials").data["materials"]}
    assert rows[legacy]["final_note_ready"] is False and rows[legacy]["retrieval_paths"] == []
    assert rows[legacy]["vector_index_complete"] is False
    assert rows[local]["final_note_ready"] is True and rows[local]["retrieval_paths"] == ["sqlite"]
    assert rows[local]["vector_index_complete"] is False
    assert rows[vector]["vector_index_complete"] is True and rows[vector]["retrieval_paths"] == ["sqlite"]
    assert rows[empty]["final_note_ready"] is False
    assert all("local_path" not in m and "source" not in m for m in rows.values())


def test_unmerged_stage_notes_are_not_exposed_or_marked_complete(conn):
    mid = seed(conn, text="不能泄露的中间条目")
    result = invoke(conn, "get_note", material_id=mid)
    assert not result.is_ok and "未合并" in result.reason and result.data["notes"] == []
    assert "不能泄露" not in json.dumps(result.to_dict(), ensure_ascii=False)
    assert repo.get_material(conn, mid)["notes_merged_at"] is None


def test_final_notes_exact_section_and_real_locations(conn):
    mid = seed(conn, merged=True)
    repo.add_note(conn, material_id=mid, section="章节B", text="B", start_ms=3000)
    result = invoke(conn, "get_note", material_id=mid, section="章节A")
    assert result.is_ok and len(result.data["notes"]) == 1
    note = result.data["notes"][0]
    assert note["material_id"] == mid and note["start_ms"] == 1000 and note["note_id"] > 0
    assert result.data["coverage_complete"] is None
    assert invoke(conn, "get_note", material_id=mid, section="不存在章节").data["notes"] == []


@pytest.mark.parametrize("summary", [None, "invalid json"])
def test_partial_final_note_is_degraded_with_explicit_coverage(conn, summary):
    mid = seed(conn, merged=True)
    repo.add_topic_segments(conn, mid, [(0, 0, 5000, "A"), (1, 5000, 10000, "B")])
    valid = json.dumps({"topic": "A", "summary": "完成", "points": ["事实"]}, ensure_ascii=False)
    conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=? AND segment_index=0", (valid, mid))
    conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=? AND segment_index=1", (summary, mid))
    conn.commit()
    result = invoke(conn, "get_note", material_id=mid)
    assert result.outcome.value == "degraded" and result.data["coverage_complete"] is False
    assert result.data["final_note_ready"] is True and result.data["retrieval_paths"] == ["sqlite"]
    assert result.data["missing_segments"] == [{"segment_index": 1, "start_ms": 5000, "end_ms": 10000, "complete": False}]
    assert result.data["notes"] and "未完成段" in result.reason


def test_complete_plan_is_reported_complete(conn):
    mid = seed(conn, merged=True)
    repo.add_topic_segments(conn, mid, [(0, 0, 10000, "A")])
    valid = json.dumps({"topic": "A", "summary": "完成", "points": ["事实"]}, ensure_ascii=False)
    conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=?", (valid, mid))
    conn.commit()
    assert invoke(conn, "get_note", material_id=mid).data["coverage_complete"] is True


def test_empty_committed_notes_do_not_appear_usable(conn):
    mid = seed(conn, merged=True, with_note=False)
    result = invoke(conn, "get_note", material_id=mid)
    assert not result.is_ok and result.data["notes"] == [] and result.data["final_note_ready"] is False


@pytest.mark.parametrize("mid", [999, 0, -1, True, "1"])
def test_missing_or_bad_material_id_is_ordinary_failure(conn, mid):
    for name in ("get_note", "read_source"):
        result = invoke(conn, name, material_id=mid)
        assert not result.is_ok and result.reason and not result.is_waiting


def test_deleted_material_is_not_read_or_touched(conn):
    mid = seed(conn, status="deleted", merged=True)
    for name in ("get_note", "read_source"):
        assert not invoke(conn, name, material_id=mid).is_ok
    assert repo.get_material(conn, mid)["last_active_at"] == 10


def test_video_reads_raw_transcript_with_actual_sentence_bounds(conn):
    mid = seed(conn, status="processing", text="这是笔记，不是原文")
    for start, end, text in [(0, 1000, "前句"), (1000, 2000, "原句"), (2000, 3000, "后句")]:
        repo.add_transcript_segment(conn, material_id=mid, start_ms=start, end_ms=end, text=text, speaker="讲者")
    result = invoke(conn, "read_source", material_id=mid, start_ms=1100, end_ms=1900)
    assert result.is_ok and result.data["text"] == "原句"
    assert result.data["start_ms"] == 1000 and result.data["end_ms"] == 2000
    assert result.data["requested_range"] == {"start_ms": 1100, "end_ms": 1900}
    assert result.data["segments"][0]["speaker"] == "讲者"
    assert invoke(conn, "read_source", material_id=mid, start_ms=1000, end_ms=2000).data["text"] == "原句"


def test_video_without_transcript_is_unavailable_not_empty_or_waiting(conn):
    mid = seed(conn)
    result = invoke(conn, "read_source", material_id=mid, start_ms=0, end_ms=1000)
    assert not result.is_ok and not result.is_waiting and "原文不可用" in result.reason
    assert "没有内容" in result.reason and "text" not in result.data


def test_video_returns_whole_overlapping_visual_groups_separately_from_transcript(conn):
    mid = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=1500, end_ms=2500, text="字幕原句")
    first = repo.add_frame_group(conn, material_id=mid, start_ms=0, end_ms=1600, description="整组A描述，包括查询区间外的画面", model="saved-vlm")
    second = repo.add_frame_group(conn, material_id=mid, start_ms=2000, end_ms=3600, description="整组B描述", model="saved-vlm")
    other = seed(conn)
    repo.add_frame_group(conn, material_id=other, start_ms=1500, end_ms=2500, description="其他材料，不可混入")
    result = invoke(conn, "read_source", material_id=mid, start_ms=1500, end_ms=2500)
    assert result.is_ok and result.data["transcript_available"] is True
    assert result.data["text"] == "字幕原句" and result.data["segments"][0]["text"] == "字幕原句"
    assert (result.data["start_ms"], result.data["end_ms"]) == (1500, 2500)
    groups = result.data["visual_groups"]
    assert [g["group_id"] for g in groups] == [first, second]
    assert [(g["start_ms"], g["end_ms"]) for g in groups] == [(0, 1600), (2000, 3600)]
    assert groups[0]["description"] == "整组A描述，包括查询区间外的画面"
    assert groups[0]["model"] == "saved-vlm" and "逐秒" in result.data["visual_note"]
    assert "其他材料" not in json.dumps(result.to_dict(), ensure_ascii=False)
    assert all(set(g) == {"group_id", "segment_index", "start_ms", "end_ms", "description", "model"} for g in groups)


@pytest.mark.parametrize("start,end,expected", [
    (0, 1, [0]), (1600, 2000, [0]), (1700, 1900, []), (2000, 2001, [1]),
    (3600, 4000, [1]), (3900, 4000, []), (4000, 4001, [2]),
])
def test_visual_sample_bounds_include_last_frame_and_query_excludes_right_endpoint(conn, start, end, expected):
    mid = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=10000, text="字幕")
    ids = [repo.add_frame_group(conn, material_id=mid, start_ms=left, end_ms=right, description="同一描述不跨组去重")
           for left, right in [(0, 1600), (2000, 3600), (4000, 4000)]]
    result = invoke(conn, "read_source", material_id=mid, start_ms=start, end_ms=end)
    assert result.is_ok and [g["group_id"] for g in result.data["visual_groups"]] == [ids[i] for i in expected]
    assert result.data["requested_range"] == {"start_ms": start, "end_ms": end}


@pytest.mark.parametrize("description,left,right", [
    (None, 0, 1000), ("", 0, 1000), ("  ", 0, 1000), ("[缺画面]", 0, 1000),
    ("  [缺画面]  ", 0, 1000), ("unknown bounds", None, None),
    ("invalid bounds", 2000, 1000), ("negative bounds", -1, 1000),
])
def test_unavailable_or_untimed_visuals_do_not_block_transcript_or_trigger_generation(conn, monkeypatch, description, left, right):
    mid = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="只有字幕可用")
    repo.add_frame_group(conn, material_id=mid, start_ms=left, end_ms=right, description=description)
    monkeypatch.setattr("studypilot.llm.LLMClient.invoke", lambda *a, **kw: pytest.fail("Read must not generate"))
    result = invoke(conn, "read_source", material_id=mid, start_ms=0, end_ms=1000)
    assert result.is_ok and result.data["text"] == "只有字幕可用" and result.data["visual_groups"] == []
    assert "不代表没有画面" in result.data["visual_note"]


def test_only_visual_descriptions_are_explicitly_degraded_not_transcript_source(conn):
    mid = seed(conn)
    group_id = repo.add_frame_group(conn, material_id=mid, start_ms=0, end_ms=1000, description="模型生成的画面内容")
    result = invoke(conn, "read_source", material_id=mid, start_ms=100, end_ms=200)
    assert result.outcome.value == "degraded" and result.data["transcript_available"] is False
    assert result.data["segments"] == [] and "字幕原文不可用" in result.reason
    assert result.data["visual_groups"][0]["group_id"] == group_id
    assert all(key not in result.data for key in ("text", "start_ms", "end_ms"))


def test_query_inside_visual_gap_does_not_substitute_neighboring_groups(conn):
    mid = seed(conn)
    repo.add_frame_group(conn, material_id=mid, start_ms=0, end_ms=1600, description="前一组")
    repo.add_frame_group(conn, material_id=mid, start_ms=2000, end_ms=3600, description="后一组")
    result = invoke(conn, "read_source", material_id=mid, start_ms=1700, end_ms=1900)
    assert result.outcome.value == "incomplete" and result.data["visual_groups"] == []
    assert "邻近组" in result.data["visual_note"] and "text" not in result.data


@pytest.mark.parametrize("args", [{}, {"start_ms": 0}, {"start_ms": 0, "end_ms": 0},
    {"start_ms": -1, "end_ms": 1000}, {"start_ms": True, "end_ms": 1000},
    {"start_ms": 0.0, "end_ms": 1000}, {"start_ms": 1000, "end_ms": 500},
    {"start_ms": 0, "end_ms": 10001}, {"start_ms": 0, "end_ms": 1000, "page": 2}])
def test_bad_video_interval_is_failure_without_activity_change(conn, args):
    mid = seed(conn)
    result = invoke(conn, "read_source", material_id=mid, **args)
    assert not result.is_ok and result.reason and repo.get_material(conn, mid)["last_active_at"] == 10
    assert conn.in_transaction is False


def test_pdf_uses_cached_body_not_note_or_parser(conn):
    mid = seed(conn, kind="pdf", merged=True, text="笔记不是原文")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "body.txt"
        body = "已解析的正文" * 2000
        path.write_text(body, encoding="utf-8")
        calls = []

        def reader(material):
            calls.append(material["id"])
            return path.read_text(encoding="utf-8")

        registry = read_registry(conn, pdf_body_reader=reader)
        result = registry.invoke("read_source", {"material_id": mid})
        assert result.outcome.value == "degraded" and result.data["text"] == body[:8000]
        assert result.data["truncated"] is True and result.data["page"] is None
        assert "笔记不是原文" not in result.data["text"] and calls == [mid]
        assert path.read_text(encoding="utf-8") == body
        unavailable_page = registry.invoke("read_source", {"material_id": mid, "page": 2})
        assert not unavailable_page.is_ok and "逐页正文缓存" in unavailable_page.reason and calls == [mid]


@pytest.mark.parametrize("body", [None, "", " ", b"bytes"])
def test_pdf_missing_or_invalid_body_cannot_fall_back_to_notes(conn, body):
    mid = seed(conn, kind="pdf", merged=True)
    registry = read_registry(conn, pdf_body_reader=(lambda m: body) if body is not None else None)
    result = registry.invoke("read_source", {"material_id": mid})
    assert not result.is_ok and result.reason and not result.is_waiting and "text" not in result.data


@pytest.mark.parametrize("args", [{"page": 0}, {"page": True}, {"page": "2"}, {"start_ms": 0, "end_ms": 1000}])
def test_bad_pdf_location_is_rejected(conn, args):
    mid = seed(conn, kind="pdf")
    assert not invoke(conn, "read_source", material_id=mid, **args).is_ok


def test_only_activity_metadata_changes(conn):
    mid = seed(conn, merged=True)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="原文")
    repo.add_frame_group(conn, material_id=mid, start_ms=0, end_ms=1000, description="只读画面描述")
    before = [tuple(r) for r in conn.execute("SELECT id,kind,status,notes_merged_at,indexed_at FROM materials")]
    tables = ("notes", "transcript_segments", "topic_segments", "frames", "frame_groups", "agent_trace")
    products = {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t}")] for t in tables}
    assert invoke(conn, "list_materials").is_ok
    assert invoke(conn, "get_note", material_id=mid).is_ok
    assert invoke(conn, "read_source", material_id=mid, start_ms=0, end_ms=1000).is_ok
    assert before == [tuple(r) for r in conn.execute("SELECT id,kind,status,notes_merged_at,indexed_at FROM materials")]
    assert products == {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t}")] for t in tables}


def test_activity_write_failure_rolls_back_and_uncommitted_caller_work_is_not_consumed(conn):
    mid = seed(conn, merged=True)
    conn.execute("CREATE TRIGGER fail_activity BEFORE UPDATE OF last_active_at ON materials BEGIN SELECT RAISE(ABORT, 'write failure'); END")
    conn.commit()
    assert not invoke(conn, "get_note", material_id=mid).is_ok
    assert repo.get_material(conn, mid)["last_active_at"] == 10 and conn.in_transaction is False
    conn.execute("UPDATE materials SET title='pending' WHERE id=?", (mid,))
    result = invoke(conn, "list_materials")
    assert not result.is_ok and "未提交事务" in result.reason and conn.in_transaction is True
    assert repo.get_material(conn, mid)["title"] == "pending"
    conn.rollback()


def test_reader_binding_requires_connection_and_callable_provider(conn):
    with pytest.raises(ParamError):
        default_registry(pdf_body_reader=lambda m: "body")
    with pytest.raises(ParamError):
        default_registry(conn, pdf_body_reader="not callable")
    assert default_registry().invoke("get_note", {"material_id": 1}).is_ok is False


def test_runtime_calls_real_read_tools_and_writes_trace(conn):
    mid = seed(conn, merged=True)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=1000, end_ms=2000, text="独立原文证据")
    model = Model(tool("list_materials", limit=1), tool("get_note", material_id=mid),
                  tool("read_source", material_id=mid, start_ms=1000, end_ms=2000), reply("基于证据回复。"))
    runtime = AgentRuntime(TaskContext("read-task", "核对结论"), read_registry(conn),
        LlmConfig("https://unused.invalid", "unused", "text", "vlm"), model=model, on_event=TraceRecorder(conn, "read-task"))
    state = runtime.run(max_steps=10)
    assert state.status is RuntimeStatus.DONE and len(model.calls) == 4
    assert len(read_traces(conn, "read-task")) == 4
    assert "最终笔记内容" in model.calls[2]["messages"][1]["content"]
    assert "独立原文证据" in model.calls[3]["messages"][1]["content"]
