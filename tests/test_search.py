"""Evidence-only search and final citation boundaries; remote retrieval is a separate integration suite."""
from pathlib import Path
import json
import tempfile

import pytest

from studypilot.agent.context import TaskContext, ToolObservation
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import DataError, ParamError
from studypilot.kb.search import SearchTool, citation_label
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_runtime import Model, tool, reply
from retrieval_reference import LegacyRetriever

CONFIG = LlmConfig("https://unused.invalid", "stub", "text", "vlm")

@pytest.fixture
def conn():
    db = connect(":memory:")
    init_schema(db)
    yield db
    db.close()


def seed(conn, text="注意力机制通过权重聚合信息。", *, merged=True, indexed=True, plan=True, kind="video", status="done", start=1000, end=None, page=None):
    mid = repo.create_material(conn, kind=kind, title="学习材料", duration_ms=10000 if kind == "video" else None, status=status)
    nid = repo.add_note(conn, material_id=mid, section="概念", text=text, start_ms=start if kind == "video" else None, end_ms=end, page=page)
    if plan:
        repo.add_topic_segments(conn, mid, [(0, 0, 10000, "概念")])
        conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=?", (json.dumps({"topic": "概念", "summary": "完整摘要", "points": [text]}), mid))
    conn.execute("UPDATE materials SET notes_merged_at=?,indexed_at=?,last_active_at=10 WHERE id=?", (1 if merged else None, 2 if indexed else None, mid))
    conn.commit()
    return mid, nid


def search_registry(conn, retriever=None):
    return default_registry(conn, search_retriever=retriever or LegacyRetriever(conn))


def invoke(conn, question="什么是注意力机制？", **kwargs):
    return search_registry(conn).invoke("search_notes", {"question": question, **kwargs})


def test_search_returns_original_text_locations_without_answer_or_text_model(conn, monkeypatch):
    mid, nid = seed(conn)
    monkeypatch.setattr("studypilot.llm.LLMClient.invoke", lambda *a, **kw: pytest.fail("Search must not generate text"))
    monkeypatch.setattr("studypilot.config.load_llm_config", lambda: pytest.fail("Search needs no text model configuration"))
    before = repo.list_notes(conn, mid), repo.list_topic_segments(conn, mid)
    result = invoke(conn, material_id=mid)
    assert result.is_ok and result.data["found"]
    assert result.data["evidence"] == [{"material_id": mid, "note_id": nid, "start_ms": 1000, "end_ms": None,
        "page": None, "title": "学习材料", "section": "概念", "text": before[0][0]["text"],
        "truncated": False, "label": f"[材料{mid}/条目{nid}/00:00:01.000]"}]
    assert not {"answer", "claims", "insufficient_reason", "generation_prompt_version", "citations"}.intersection(result.data)
    assert before == (repo.list_notes(conn, mid), repo.list_topic_segments(conn, mid))
    assert repo.get_material(conn, mid)["last_active_at"] > 10


def test_no_match_is_scoped_evidence_absence_not_material_absence(conn):
    mid, _ = seed(conn, indexed=False)
    result = invoke(conn, "zzq_absent_topic", material_id=mid)
    assert result.is_ok and result.data["found"] is False and result.data["evidence"] == []
    assert result.data["searched_material_ids"] == [mid] and "answer" not in result.data


@pytest.mark.parametrize("case", ["unmerged", "empty", "annotation-only", "deleted", "missing"])
def test_unavailable_is_distinct_from_a_successful_empty_search(conn, case):
    mid, nid = seed(conn, merged=case != "unmerged", status="deleted" if case == "deleted" else "done")
    if case in ("empty", "annotation-only"):
        conn.execute("DELETE FROM notes WHERE id=?", (nid,))
        if case == "annotation-only":
            repo.add_note(conn, material_id=mid, section="x", text="[本节未完成]", start_ms=1000)
        conn.commit()
    result = invoke(conn, material_id=99 if case == "missing" else mid)
    assert result.outcome.value == "incomplete" and "found" not in result.data and "evidence" not in result.data


def test_scope_and_global_exclusions_are_preserved(conn):
    wanted, nid = seed(conn)
    other, _ = seed(conn, text="注意力机制的另一份说明")
    seed(conn, merged=False)
    seed(conn, status="deleted")
    seed(conn, text="[画面缺失]")
    result = invoke(conn, material_id=wanted)
    assert [e["note_id"] for e in result.data["evidence"]] == [nid]
    assert repo.get_material(conn, other)["last_active_at"] == 10
    global_result = invoke(conn)
    assert {e["material_id"] for e in global_result.data["evidence"]} == {wanted, other}
    assert len(global_result.data["unavailable_material_ids"]) == 2


@pytest.mark.parametrize("args", [{"question": ""}, {"question": " "}, {"question": True}, {"question": "a" * 2001},
    {"question": "注意力", "material_id": True}, {"question": "注意力", "material_id": 0}, {"question": "注意力", "material_id": "1"}])
def test_invalid_input_does_not_touch_database(conn, args):
    mid, _ = seed(conn)
    assert search_registry(conn).invoke("search_notes", args).outcome.value == "incomplete"
    assert repo.get_material(conn, mid)["last_active_at"] == 10


def test_punctuation_is_not_silently_a_false_miss(conn):
    seed(conn)
    result = invoke(conn, "？！")
    assert result.outcome.value == "incomplete" and result.data["state"] == "invalid_query" and "found" not in result.data


@pytest.mark.parametrize("case", ["index", "coverage", "unknown"])
def test_coverage_and_index_limitations_remain_distinct(conn, case):
    mid, _ = seed(conn, indexed=case != "index", plan=case != "unknown")
    if case == "coverage":
        conn.execute("UPDATE topic_segments SET summary_json=NULL WHERE material_id=?", (mid,))
        conn.commit()
    result = invoke(conn, material_id=mid)
    assert result.outcome.value == "degraded" and result.data["evidence"]
    assert bool(result.data["index_pending_material_ids"]) == (case == "index")
    assert bool(result.data["missing_segments"]) == (case == "coverage")
    assert bool(result.data["coverage_unknown_material_ids"]) == (case == "unknown")


@pytest.mark.parametrize("location", [{"start": -1}, {"start": 10000}, {"start": 1.5}, {"end": 500}, {"end": 10001},
                                     {"page": 1}, {"kind": "pdf", "page": 0}])
def test_bad_persisted_location_does_not_become_evidence(conn, location):
    mid, _ = seed(conn, **location)
    result = invoke(conn, material_id=mid)
    assert result.outcome.value == "incomplete" and result.data["state"] == "invalid_location" and "evidence" not in result.data


def test_pdf_actual_non_contiguous_pages_and_bounded_previews(conn):
    mid, nid = seed(conn, kind="pdf", page=2, text="注意力机制" + "原文" * 1000)
    conn.execute("UPDATE notes SET pages_json='[2,4]' WHERE id=?", (nid,))
    conn.commit()
    result = invoke(conn, material_id=mid)
    evidence = result.data["evidence"][0]
    assert evidence['pages'] == [2, 4] and evidence['label'] == f"[材料{mid}/条目{nid}/第2、4页]"
    assert evidence['truncated'] and len(evidence['text']) == 1600 and evidence['start_ms'] is None


@pytest.mark.parametrize("change", ["deleted", "note", "marker", "time"])
def test_concurrent_source_change_after_retrieval_invalidates_evidence(tmp_path, change):
    conn = connect(tmp_path / 'db.sqlite')
    init_schema(conn)
    mid, nid = seed(conn)

    class Changed(LegacyRetriever):
        def query(self, question, *, material_id=None):
            result = super().query(question, material_id=material_id)
            other = connect(tmp_path / 'db.sqlite')
            sql, params = {"deleted": ("UPDATE materials SET status='deleted' WHERE id=?", (mid,)),
                "note": ("UPDATE notes SET text='changed' WHERE id=?", (nid,)),
                "marker": ("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (mid,)),
                "time": ("UPDATE notes SET start_ms=3000 WHERE id=?", (nid,))}[change]
            with other:
                other.execute(sql, params)
            other.close()
            return result

    try:
        result = search_registry(conn, Changed(conn)).invoke('search_notes', {'question': '注意力机制', 'material_id': mid})
        assert result.data['state'] == 'source_changed' and 'evidence' not in result.data
    finally:
        conn.close()


def test_pending_transaction_and_budget_do_not_start_search(conn):
    mid, _ = seed(conn)
    conn.execute("UPDATE materials SET title='pending' WHERE id=?", (mid,))
    result = invoke(conn, material_id=mid)
    assert result.outcome.value == 'incomplete' and conn.in_transaction
    conn.rollback()
    with execution_budget(-1), pytest.raises(BudgetExceeded):
        SearchTool(conn, retriever=LegacyRetriever(conn)).search('注意力机制', mid)


def test_registry_is_lazy_and_has_no_old_answer_tool(conn, monkeypatch):
    monkeypatch.setattr('studypilot.kb.search.HybridRetriever', lambda *a, **kw: pytest.fail('Registry must be lazy'))
    registry = default_registry(conn)
    assert 'search_notes' in registry and 'answer_from_notes' not in registry
    assert not default_registry().invoke('search_notes', {'question': '注意力'}).is_ok
    with pytest.raises(ParamError):
        default_registry(search_retriever=object())


def test_only_main_agent_generates_answer_and_can_explain_missing_detail(conn):
    mid, nid = seed(conn)
    registry = search_registry(conn)
    label = f'[材料{mid}/条目{nid}/00:00:01.000]'
    final = '注意力机制聚合信息。' + label + '；本次证据未提供实验准确率。'

    def decide(messages):
        context = messages[1]['content']
        history = json.loads(context.split('[工具历史]\n', 1)[1])
        evidence = json.loads(history[-1]['data']['text'])
        assert 'answer' not in evidence and evidence['evidence'][0]['label'] == label
        assert 'latest_retrieval_status' in context and 'insufficient_reason' not in evidence
        return reply(final)

    model = Model(tool('search_notes', question='注意力机制的原理和准确率？', material_id=mid), decide)
    runtime = AgentRuntime(TaskContext('evidence-only-local', '说明原理和准确率'), registry, CONFIG,
                           model=model, on_event=TraceRecorder(conn, 'evidence-only-local'))
    assert runtime.run(max_steps=2).answer == final and len(model.calls) == 2
    assert read_traces(conn, 'evidence-only-local')[0]['result']['outcome'] == 'ok'


def test_final_reply_rejects_missing_forged_or_changed_note_citations(conn):
    mid, nid = seed(conn)
    result = invoke(conn, material_id=mid)
    history = (ToolObservation(1, 'search_notes', result),)
    service = SearchTool(conn)
    evidence = result.data['evidence'][0]
    assert service.validate_reply(evidence['text'] + evidence['label'], history) is None
    assert service.validate_reply('无引用的实质回答', history) is not None
    assert service.validate_reply('伪造 [材料999/条目1/00:00:01.000]', history) is not None
    assert service.validate_reply('损坏 [材料1/条目1/00:00:01.000', history) is not None
    with conn:
        conn.execute('DELETE FROM notes WHERE id=?', (nid,))
    assert service.validate_reply(evidence['text'] + evidence['label'], history) is not None


def test_source_reply_validation_uses_original_query_not_expanded_actual_span(conn):
    mid, _ = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=5000, text="第一句")
    repo.add_transcript_segment(conn, material_id=mid, start_ms=3000, end_ms=4000, text="重叠但未命中")
    result = ReadTools(conn).read_source(mid, 1000, 2000)
    history = (ToolObservation(1, "read_source", result, {"material_id": mid, "start_ms": 1000, "end_ms": 2000}),)
    service = SearchTool(conn)
    text = "原文 " + citation_label(result.data)
    assert service.validate_reply(text, history) is None
    assert service.validate_reply("漏掉定位的原文结论", history).outcome.value == "incomplete"
    conn.execute("UPDATE transcript_segments SET end_ms=6000 WHERE text='第一句'")
    conn.commit()
    assert service.validate_reply(text, history).outcome.value == "incomplete"


def test_visual_groups_do_not_change_transcript_citation_body_or_range(conn):
    mid, _ = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=1000, end_ms=2000, text="真实字幕")
    repo.add_frame_group(conn, material_id=mid, start_ms=0, end_ms=3000, description="模型画面描述")
    source = ReadTools(conn).read_source(mid, 1100, 1200)
    history = (ToolObservation(1, "read_source", source),)
    service = SearchTool(conn)
    assert source.data["text"] == "真实字幕" and source.data["visual_groups"]
    assert service.validate_reply("字幕 " + citation_label(source.data), history) is None
    tampered = ToolResult.ok({**source.data, "text": "真实字幕\n模型画面描述"})
    assert service.validate_reply("字幕 " + citation_label(source.data),
        (ToolObservation(1, "read_source", tampered),)).outcome.value == "incomplete"


@pytest.mark.parametrize("with_previous_transcript", [False, True])
def test_visual_only_read_does_not_require_or_allow_fabricated_subtitle_citation(conn, with_previous_transcript):
    mid, _ = seed(conn)
    repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=1000, text="之前的字幕")
    repo.add_frame_group(conn, material_id=mid, start_ms=2000, end_ms=3000, description="仅画面可用")
    reads = ReadTools(conn)
    history = [ToolObservation(1, "read_source", reads.read_source(mid, 0, 500))] if with_previous_transcript else []
    source = reads.read_source(mid, 2200, 2300)
    history.append(ToolObservation(2, "read_source", source, {"material_id": mid, "start_ms": 2200, "end_ms": 2300}))
    service = SearchTool(conn)
    assert source.outcome.value == "degraded" and not source.data["transcript_available"]
    assert service.validate_reply("仅提供整组VLM描述，字幕不可用。", history) is None
    forged = f"画面 [材料{mid}/00:00:02.000-00:00:03.000]"
    assert service.validate_reply(forged, history).outcome.value == "incomplete"
