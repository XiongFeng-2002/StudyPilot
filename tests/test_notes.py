"""最简笔记——转写 → 文本模型 → 带时间戳条目落库。

桩文本模型验证流程贯通与落库；转写为空给明确错误。测试不发起真实模型请求。
"""

import json
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from studypilot.config import LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot import llm as llm_module
from studypilot.pipeline import notes as notes_module
from studypilot.pipeline.video import orchestrate as orchestrate_module
from studypilot.pipeline.video.segment import TopicSegment
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture
def conn():
    c = connect(":memory:")
    init_schema(c)
    yield c
    c.close()


def _cfg():
    return LlmConfig(
        base_url="http://test.local/v1",
        api_key="k",
        text_model="text-m",
        vlm_model="vlm-m",
    )


class _FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke(self, messages, *, model=None, temperature=None, extra_body=None):
        call = {"messages": messages, "model": model}
        if extra_body is not None:
            call["extra_body"] = extra_body
        self.calls.append(call)
        return self.response


def _install_fake(monkeypatch, response):
    fake = _FakeLLM(response)
    monkeypatch.setattr(notes_module, "LLMClient", lambda config, **kw: fake)
    return fake


def test_summarize_segment_ok(monkeypatch):
    fake = _install_fake(
        monkeypatch,
        '{"topic": "光合作用", "summary": "讲解者介绍光合作用的基本过程", "points": ["吸收光能", "合成有机物"]}',
    )

    result = notes_module.summarize_segment("植物叶片吸收光能并合成有机物", ["画面：绿色叶片"], _cfg())

    assert result == notes_module.SegmentSummary(
        topic="光合作用", summary="讲解者介绍光合作用的基本过程", points=["吸收光能", "合成有机物"],
        prompt_version="video-segment-v1",
    )
    assert len(fake.calls) == 1


@pytest.mark.parametrize("thinking", [None, False, True])
def test_summary_thinking_reaches_sdk_without_leaking_to_merge(monkeypatch, conn, thinking):
    calls, clients = [], []
    summary = '{"topic":"t","summary":"s","points":["p"]}'

    def create(**kwargs):
        calls.append(kwargs)
        content = _MERGED if kwargs["messages"][0]["content"].startswith("你是视频笔记合并助手") else summary
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    def sdk(**kwargs):
        clients.append(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(llm_module.openai, "OpenAI", sdk)
    config = replace(_cfg(), summary_enable_thinking=thinking)
    assert notes_module.summarize_segment("字幕", ["描述"], config) == notes_module.SegmentSummary(
        "t", "s", ["p"], prompt_version="video-segment-v1")
    assert calls[0]["extra_body"] == {
        "enable_thinking": thinking if thinking is not None else config.enable_thinking}
    assert calls[0]["model"] == config.text_model
    assert calls[0]["messages"][0]["content"] == notes_module.video_generation("segment")["prompt"].format(
        transcript="字幕", descriptions="- 描述")
    mid, segments = _setup_merge(conn)
    assert notes_module.merge_notes(conn, mid, segments, config) == notes_module.MergeResult(1, 1)
    assert calls[1]["extra_body"] == {"enable_thinking": config.enable_thinking}
    assert [c["timeout"] for c in clients] == [60.0, 180.0]
    assert all(c["max_retries"] == 0 for c in clients)


@pytest.mark.parametrize("failure", ["network", "schema"])
def test_summary_thinking_preserved_on_existing_retry(monkeypatch, failure):
    calls = []
    config = replace(_cfg(), summary_enable_thinking=False)
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda seconds: None)

    def invoke(messages, **kwargs):
        calls.append(kwargs)
        if failure == "network":
            raise NetworkError("test timeout")
        return "bad schema"

    monkeypatch.setattr(notes_module, "LLMClient", lambda *a, **kw: SimpleNamespace(invoke=invoke))
    assert notes_module.summarize_segment("字幕", [], config) is None
    assert calls == [{"model": config.text_model, "extra_body": {"enable_thinking": False}}] * 2


def test_summarize_segment_no_descriptions_marks_subtitle_only(monkeypatch):
    fake = _install_fake(monkeypatch, '{"topic": "t", "summary": "s", "points": ["p"]}')

    notes_module.summarize_segment("字幕内容", [], _cfg())

    content = fake.calls[0]["messages"][0]["content"]
    assert "无画面描述" in content
    assert "以字幕为主" in content


def test_summarize_segment_missing_marker_forbids_fabrication(monkeypatch):
    fake = _install_fake(monkeypatch, '{"topic": "t", "summary": "s", "points": ["p"]}')

    notes_module.summarize_segment("字幕内容", ["[缺画面]"], _cfg())

    content = fake.calls[0]["messages"][0]["content"]
    assert "[缺画面]" in content
    assert "不要编造" in content


def test_summarize_segment_none_description_treated_as_missing(monkeypatch):
    fake = _install_fake(monkeypatch, '{"topic": "t", "summary": "s", "points": ["p"]}')

    notes_module.summarize_segment("字幕内容", [None], _cfg())

    content = fake.calls[0]["messages"][0]["content"]
    assert "None" not in content
    assert "[缺画面]" in content


def test_summarize_segment_bad_schema_returns_none(monkeypatch):
    fake = _install_fake(monkeypatch, "这不是 JSON")

    result = notes_module.summarize_segment("字幕内容", ["描述"], _cfg())

    assert result is None
    assert len(fake.calls) == 2  # 格式非法重试一次


def test_summarize_segment_missing_fields_returns_none(monkeypatch):
    _install_fake(monkeypatch, '{"topic": "t"}')

    result = notes_module.summarize_segment("字幕内容", ["描述"], _cfg())

    assert result is None


def test_summarize_segment_empty_transcript_raises():
    with pytest.raises(DataError):
        notes_module.summarize_segment("   ", ["描述"], _cfg())


@pytest.fixture(params=[
    (("上午样地", "上午样地气温较低，植物蒸腾作用较弱。"),
     ("下午样地", "下午样地气温较高，植物蒸腾作用较强。")),
    (("低温条件", "低温条件下，样品的测量电阻上升。"),
     ("高温条件", "高温条件下，样品的测量电阻下降。")),
], ids=["two-sites", "two-experiment-conditions"])
def contextual_events(request):
    return request.param


def test_summary_prompt_and_schema_preserve_independent_context(monkeypatch, contextual_events):
    points = [point for _, point in contextual_events]
    expected = {"topic": "对比分析", "summary": " ".join(points), "points": points}
    fake = _install_fake(monkeypatch, json.dumps(expected, ensure_ascii=False))

    result = notes_module.summarize_segment("\n".join(points), ["[缺画面]"], _cfg())

    assert result == notes_module.SegmentSummary(**expected, prompt_version="video-segment-v1")
    assert len(fake.calls) == 1 and fake.calls[0]["model"] == "text-m"
    prompt = fake.calls[0]["messages"][0]["content"]
    for rule in ("summary 须分别说明", "不能混合各自的原因和结果", "每条要点须能独立理解",
                 "保留必要的对象、事件和条件", "不依赖 topic 或相邻要点", "归属不明确时不要猜测或补全"):
        assert rule in prompt
    assert all(point in prompt for point in points)
    assert "不要编造画面内容" in prompt and "[缺画面]" in prompt


def test_one_processing_segment_keeps_multiple_sections_and_reuses_saved_products(
    monkeypatch, tmp_path, contextual_events,
):
    path = tmp_path / "context.sqlite"
    config = replace(_cfg(), summary_enable_thinking=False)
    conn = connect(path)
    try:
        init_schema(conn)
        mid = repository.create_material(conn, kind="video", duration_ms=100000)
        other = repository.create_material(conn, kind="video")
        repository.add_note(conn, material_id=other, section="untouched", text="other material", start_ms=0)
        other_before = repository.list_notes(conn, other), repository.get_material(conn, other)
        segment = TopicSegment(20000, 100000, "合并处理段")
        repository.add_topic_segments(conn, mid, [(0, segment.start_ms, segment.end_ms, segment.topic)])
        points = [point for _, point in contextual_events]
        fake_summary = _install_fake(monkeypatch, json.dumps(
            {"topic": "对比分析", "summary": " ".join(points), "points": points}, ensure_ascii=False))
        summary = notes_module.summarize_segment("\n".join(points), [], config)
        assert orchestrate_module._store_segment_summary(conn, mid, 0, summary)
        assert [n["text"] for n in repository.list_notes(conn, mid)] == points
        plan_before = repository.list_topic_segments(conn, mid)
        merged = [{"section": section, "items": [{"text": point, "seg_index": 0}]}
                  for section, point in contextual_events]
        fake_merge = _install_fake(monkeypatch, json.dumps(merged, ensure_ascii=False))

        result = notes_module.merge_notes(conn, mid, [segment], config)

        assert result == notes_module.MergeResult(2, 2)
        assert len(fake_summary.calls) == len(fake_merge.calls) == 1
        assert fake_summary.calls[0]["extra_body"] == {"enable_thinking": False}
        assert "extra_body" not in fake_merge.calls[0]
        prompt = fake_merge.calls[0]["messages"][0]["content"]
        assert all(point in prompt for point in points)
        for rule in ("同一输入段可生成多个章节", "连贯单话题不要硬拆", "即使章节标题已说明",
                     "不能省略必要限定", "不能抹掉不同事件或条件的区别", "不能补猜归属或关联"):
            assert rule in prompt
        entries = repository.list_notes(conn, mid)
        assert [(n["section"], n["text"], n["material_id"], n["start_ms"], n["end_ms"], n["page"])
                for n in entries] == [(section, point, mid, 20000, None, None)
                                      for section, point in contextual_events]
        assert len({n["id"] for n in entries}) == 2
        assert repository.list_topic_segments(conn, mid) == plan_before
        material = repository.get_material(conn, mid)
        assert material["notes_merged_at"] is not None and material["indexed_at"] is None
        before = entries, material
    finally:
        conn.close()

    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    for name in ("extract_frames_for_segment", "describe_frame_groups", "summarize_segment"):
        monkeypatch.setattr(orchestrate_module, name, _forbid)
    assert orchestrate_module.orchestrate_segments("unused.mp4", path, mid, [segment], config) == (
        orchestrate_module.OrchestrateResult(done=0, skipped=1, failed=0))
    conn = connect(path)
    try:
        assert notes_module.merge_notes(conn, mid, [segment], config) == result
        assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before
        assert repository.list_topic_segments(conn, mid) == plan_before
        assert (repository.list_notes(conn, other), repository.get_material(conn, other)) == other_before
    finally:
        conn.close()


def _setup_merge(conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="话题A", text="要点1", start_ms=0)
    repository.add_note(conn, material_id=mid, section="话题A", text="要点2", start_ms=0)
    repository.add_note(conn, material_id=mid, section="话题B", text="要点3", start_ms=10000)
    segments = [TopicSegment(0, 10000, "话题A"), TopicSegment(10000, 20000, "话题B")]
    _save_plan(conn, mid, segments)
    return mid, segments


def _save_plan(conn, mid, segments, completed=None):
    repository.add_topic_segments(conn, mid, [(i, s.start_ms, s.end_ms, s.topic) for i, s in enumerate(segments)])
    completed = range(len(segments)) if completed is None else completed
    with conn:
        for i in completed:
            conn.execute(
                "UPDATE topic_segments SET summary_json=? WHERE material_id=? AND segment_index=?",
                (json.dumps({"topic": segments[i].topic, "summary": f"full summary {i}", "points": [f"point {i}"]}), mid, i),
            )


def test_merge_notes_ok(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    _install_fake(
        monkeypatch,
        '[{"section":"话题A","items":[{"text":"合并1","seg_index":0},{"text":"合并2","seg_index":0}]},'
        '{"section":"话题B","items":[{"text":"合并3","seg_index":1}]}]',
    )

    result = notes_module.merge_notes(conn, mid, segments, _cfg())

    assert result == notes_module.MergeResult(3, 2)
    notes = repository.list_notes(conn, mid)
    assert [(n["section"], n["text"], n["start_ms"]) for n in notes] == [
        ("话题A", "合并1", 0), ("话题A", "合并2", 0), ("话题B", "合并3", 10000),
    ]


def test_merge_notes_single_segment_no_extra_section(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="话题A", text="要点1", start_ms=0)
    _save_plan(conn, mid, [TopicSegment(0, 10000, "话题A")])
    _install_fake(monkeypatch, '[{"section":"话题A","items":[{"text":"合并1","seg_index":0}]}]')

    result = notes_module.merge_notes(conn, mid, [TopicSegment(0, 10000, "话题A")], _cfg())

    assert result == notes_module.MergeResult(1, 1)


def test_merge_notes_bad_schema_raises(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    _install_fake(monkeypatch, "这不是 JSON")

    with pytest.raises(DataError):
        notes_module.merge_notes(conn, mid, segments, _cfg())


def test_merge_notes_no_notes(conn):
    mid = repository.create_material(conn, kind="video")
    assert notes_module.merge_notes(conn, mid, [], _cfg()) == notes_module.MergeResult(0, 0)


def test_merge_notes_marks_abnormal(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="话题A", text="要点1", start_ms=0)
    segments = [TopicSegment(0, 10000, "话题A"), TopicSegment(10000, 20000, "话题B")]
    _save_plan(conn, mid, segments, completed=[0])
    _install_fake(monkeypatch, '[{"section":"话题A","items":[{"text":"合并1","seg_index":0}]}]')

    notes_module.merge_notes(conn, mid, segments, _cfg())

    notes = repository.list_notes(conn, mid)
    assert any(
        n["section"] == "话题B" and n["text"] == "[本节未完成]" and n["start_ms"] == 10000
        for n in notes
    )


def test_merge_notes_marks_missing_visual(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="话题A", text="要点1", start_ms=0)
    _save_plan(conn, mid, [TopicSegment(0, 10000, "话题A")])
    repository.add_frame_group(
        conn, material_id=mid, segment_index=0, group_index=0, start_ms=0, end_ms=1000, description="[缺画面]"
    )
    _install_fake(monkeypatch, '[{"section":"话题A","items":[{"text":"合并1","seg_index":0}]}]')

    notes_module.merge_notes(conn, mid, [TopicSegment(0, 10000, "话题A")], _cfg())

    notes = repository.list_notes(conn, mid)
    assert any(n["text"] == "[画面缺失]" for n in notes)


_MERGED = '[{"section":"final","items":[{"text":"merged","seg_index":0}]}]'


def _forbid(*args, **kwargs):
    raise AssertionError("must reuse persisted result")


def test_merge_uses_full_summaries_not_stage_notes(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    before = repository.list_topic_segments(conn, mid)
    fake = _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    prompt = fake.calls[0]["messages"][0]["content"]
    assert "full summary 0" in prompt and "full summary 1" in prompt
    assert "point 0" in prompt and "point 1" in prompt
    assert "要点1" not in prompt and "要点2" not in prompt
    assert repository.list_topic_segments(conn, mid) == before
    assert repository.get_material(conn, mid)["notes_merged_at"] is not None


def test_merge_repeat_preserves_ids_and_marker_without_client(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    _install_fake(monkeypatch, _MERGED)
    first = notes_module.merge_notes(conn, mid, segments, _cfg())
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    assert notes_module.merge_notes(conn, mid, segments, _cfg()) == first
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before


def test_merge_reopen_reuses_final(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.sqlite"
        conn = connect(path)
        init_schema(conn)
        mid, segments = _setup_merge(conn)
        _install_fake(monkeypatch, _MERGED)
        result = notes_module.merge_notes(conn, mid, segments, _cfg())
        before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
        conn.close()
        monkeypatch.setattr(notes_module, "LLMClient", _forbid)
        conn = connect(path)
        try:
            assert notes_module.merge_notes(conn, mid, segments, _cfg()) == result
            assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before
        finally:
            conn.close()


@pytest.mark.parametrize("trigger", [
    "BEFORE INSERT ON notes WHEN NEW.text='second'",
    "BEFORE UPDATE OF notes_merged_at ON materials WHEN NEW.notes_merged_at IS NOT NULL",
])
def test_merge_database_failure_rolls_back_everything(monkeypatch, conn, trigger):
    mid, segments = _setup_merge(conn)
    with conn:
        conn.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (mid,))
        conn.execute(f"CREATE TRIGGER fail {trigger} BEGIN SELECT RAISE(ABORT, 'fault'); END")
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid), repository.list_topic_segments(conn, mid)
    _install_fake(monkeypatch, '[{"section":"final","items":[{"text":"first","seg_index":0},{"text":"second","seg_index":1}]}]')
    with pytest.raises(sqlite3.IntegrityError):
        notes_module.merge_notes(conn, mid, segments, _cfg())
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid), repository.list_topic_segments(conn, mid)) == before


def test_bad_schema_preserves_stage_bodies_and_summaries_but_appends_failure_markers(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    before = repository.list_notes(conn, mid), repository.list_topic_segments(conn, mid)
    fake = _install_fake(monkeypatch, "bad")
    with pytest.raises(DataError):
        notes_module.merge_notes(conn, mid, segments, _cfg())
    assert len(fake.calls) == 2
    assert repository.get_material(conn, mid)["notes_merged_at"] is None
    notes = repository.list_notes(conn, mid)
    assert notes[:len(before[0])] == before[0]
    assert [(n["text"], n["skill_name"], n["skill_version"], n["prompt_version"]) for n in notes[len(before[0]):]] == [
        ("[本节未完成]", None, None, "video-merge-v1"), ("[本节未完成]", None, None, "video-merge-v1")]
    assert repository.list_topic_segments(conn, mid) == before[1]


def test_overlap_missing_visual_uses_owner_not_timestamp(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    segments = [TopicSegment(0, 12000, "A"), TopicSegment(8000, 20000, "B")]
    _save_plan(conn, mid, segments)
    repository.add_frame_group(conn, material_id=mid, segment_index=1, start_ms=9000, description="[缺画面]")
    repository.add_frame_group(conn, material_id=mid, start_ms=1000, description="[缺画面]")
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    missing = [n for n in repository.list_notes(conn, mid) if n["text"] == "[画面缺失]"]
    assert [(n["section"], n["start_ms"]) for n in missing] == [("B", 8000)]


def test_incomplete_segment_dense_input_index_even_with_partial_note(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    segments = [TopicSegment(0, 10000, "A"), TopicSegment(10000, 20000, "B")]
    _save_plan(conn, mid, segments, completed=[1])
    repository.add_note(conn, material_id=mid, section="partial", text="not complete", start_ms=0)
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    assert [(n["text"], n["start_ms"]) for n in repository.list_notes(conn, mid)] == [
        ("[本节未完成]", 0), ("merged", 10000),
    ]


def test_all_failed_segments_marked_without_model(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    segments = [TopicSegment(0, 10000, "A"), TopicSegment(10000, 20000, "B")]
    _save_plan(conn, mid, segments, completed=[])
    with conn:
        conn.execute("UPDATE topic_segments SET summary_json='invalid' WHERE material_id=? AND segment_index=0", (mid,))
    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    assert notes_module.merge_notes(conn, mid, segments, _cfg()) == notes_module.MergeResult(2, 2)
    assert all(n["text"] == "[本节未完成]" for n in repository.list_notes(conn, mid))
    assert repository.get_material(conn, mid)["notes_merged_at"] is not None


def test_merge_without_plan_does_not_guess_from_old_notes(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_note(conn, material_id=mid, section="old", text="old", start_ms=0)
    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    with pytest.raises(DataError, match="主动重做"):
        notes_module.merge_notes(conn, mid, [TopicSegment(0, 1, "old")], _cfg())


def test_merge_rejects_partial_or_changed_plan_before_model(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    with pytest.raises(ParamError):
        notes_module.merge_notes(conn, mid, segments[:1], _cfg())
    with pytest.raises(ParamError):
        notes_module.merge_notes(conn, mid, [TopicSegment(0, 9999, "A"), segments[1]], _cfg())
    with pytest.raises(ParamError):
        notes_module.merge_notes(conn, 999, segments, _cfg())


def test_summary_changed_during_merge_rejects_stale_commit(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    before = repository.list_notes(conn, mid)
    fake = _install_fake(monkeypatch, _MERGED)

    def invoke(*args, **kwargs):
        with conn:
            conn.execute("UPDATE topic_segments SET summary_json=NULL WHERE material_id=? AND segment_index=1", (mid,))
        return _MERGED

    fake.invoke = invoke
    with pytest.raises(DataError, match="合并期间变化"):
        notes_module.merge_notes(conn, mid, segments, _cfg())
    assert repository.list_notes(conn, mid) == before
    assert repository.get_material(conn, mid)["notes_merged_at"] is None


def test_repeat_final_commit_does_not_overwrite(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    plan = repository.list_topic_segments(conn, mid)
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
    repository.replace_notes(conn, mid, [("bad", "bad", 0)], mark_merged=True, expected_segments=plan)
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before


def test_concurrent_final_commits_only_keep_one_result():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test.sqlite"
        conn = connect(path)
        init_schema(conn)
        mid, _ = _setup_merge(conn)
        plan = repository.list_topic_segments(conn, mid)
        conn.close()

        def commit(text):
            conn = connect(path)
            try:
                repository.replace_notes(conn, mid, [("final", text, 0)], mark_merged=True, expected_segments=plan)
            finally:
                conn.close()

        with ThreadPoolExecutor(max_workers=2) as executor:
            list(executor.map(commit, ["one", "two"]))
        conn = connect(path)
        try:
            saved = repository.list_notes(conn, mid)
            assert len(saved) == 1 and saved[0]["text"] in ("one", "two")
            assert repository.get_material(conn, mid)["notes_merged_at"] is not None
        finally:
            conn.close()


def test_merge_inputs_sorted_by_time_not_plan_index(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    segments = [TopicSegment(10000, 20000, "B"), TopicSegment(0, 10000, "A")]
    _save_plan(conn, mid, segments)
    fake = _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    prompt = fake.calls[0]["messages"][0]["content"]
    assert prompt.index("full summary 1") < prompt.index("full summary 0")
    assert repository.list_notes(conn, mid)[0]["start_ms"] == 0


def test_resume_restores_stage_points_and_invalidates_both_markers(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    with conn:
        conn.execute("UPDATE topic_segments SET summary_json=NULL WHERE material_id=? AND segment_index=0", (mid,))
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    with conn:
        conn.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (mid,))
    summaries = repository.list_topic_segments(conn, mid)
    assert notes_module.prepare_notes_for_resume(conn, mid)
    assert [(n["text"], n["start_ms"]) for n in repository.list_notes(conn, mid)] == [("point 1", 10000)]
    assert repository.list_topic_segments(conn, mid) == summaries
    material = repository.get_material(conn, mid)
    assert material["notes_merged_at"] is None and material["indexed_at"] is None
    before = repository.list_notes(conn, mid)
    assert not notes_module.prepare_notes_for_resume(conn, mid)
    assert repository.list_notes(conn, mid) == before


def test_index_only_repair_does_not_invalidate_complete_final(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
    assert not notes_module.prepare_notes_for_resume(conn, mid)
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before


def test_resume_restore_failure_rolls_back_notes_and_markers(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    with conn:
        conn.execute("UPDATE topic_segments SET summary_json=NULL WHERE material_id=? AND segment_index=0", (mid,))
    _install_fake(monkeypatch, _MERGED)
    notes_module.merge_notes(conn, mid, segments, _cfg())
    with conn:
        conn.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (mid,))
        conn.execute("CREATE TRIGGER fail BEFORE INSERT ON notes BEGIN SELECT RAISE(ABORT, 'fault'); END")
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
    with pytest.raises(sqlite3.IntegrityError):
        notes_module.prepare_notes_for_resume(conn, mid)
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before


@pytest.mark.parametrize("bad", [True, 0.5, "0", -1, 1])
def test_merged_schema_rejects_non_integer_or_invalid_reference(bad):
    raw = json.dumps([{"section": "s", "items": [{"text": "t", "seg_index": bad}]}])
    result = notes_module.checked_video_output(notes_module.video_generation("merge"), "merge",
        lambda errors: notes_module.parse_output(raw), lambda result: None, starts=(0,))
    assert not result.passed and result.attempts == 2


@pytest.mark.parametrize("raw", ['[]', '[{"section":"","items":[{"text":"t","seg_index":0}]}]',
                                 '[{"section":"s","items":[]}]', '[{"section":"s","items":[{"text":" ","seg_index":0}]}]'])
def test_merged_schema_rejects_empty_final_output(raw):
    result = notes_module.checked_video_output(notes_module.video_generation("merge"), "merge",
        lambda errors: notes_module.parse_output(raw), lambda result: None, starts=(0,))
    assert not result.passed and result.attempts == 2


def test_merge_quota_propagates_without_completion(monkeypatch, conn):
    mid, segments = _setup_merge(conn)
    fake = _install_fake(monkeypatch, _MERGED)

    def invoke(*args, **kwargs):
        raise QuotaError("quota")

    fake.invoke = invoke
    with pytest.raises(QuotaError):
        notes_module.merge_notes(conn, mid, segments, _cfg())
    assert repository.get_material(conn, mid)["notes_merged_at"] is None
