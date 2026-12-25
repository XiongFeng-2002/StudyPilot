"""段处理编排——并发、幂等跳过、单段失败重跑、段摘要落 notes。"""

from __future__ import annotations

import tempfile
import json
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from studypilot.config import LlmConfig
from PIL import Image

from studypilot.errors import DataError, ParamError, QuotaError
from studypilot.pipeline.notes import SegmentSummary
from studypilot.pipeline import notes as notes_module
from studypilot.pipeline.video import orchestrate as orch
from studypilot.pipeline.video.segment import TopicSegment
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d) / "test.sqlite"


def _cfg():
    return LlmConfig(
        base_url="http://test.local/v1",
        api_key="k",
        text_model="text-m",
        vlm_model="vlm-m",
    )


def _setup(db_path):
    conn = connect(db_path)
    init_schema(conn)
    mid = repository.create_material(conn, kind="video", title="v")
    repository.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=10000, text="第一段内容")
    repository.add_transcript_segment(conn, material_id=mid, start_ms=10000, end_ms=20000, text="第二段内容")
    repository.add_topic_segments(conn, mid, [(0, 0, 10000, "话题A"), (1, 10000, 20000, "话题B")])
    conn.close()
    segments = [
        TopicSegment(0, 10000, "话题A"),
        TopicSegment(10000, 20000, "话题B"),
    ]
    return mid, segments


def _mock_pipeline(monkeypatch, summarize=None):
    """mock 抽帧/描述/摘要：抽帧落一个组，描述写描述，摘要返回给定结果。"""

    def fake_extract(video, conn, material_id, start_ms, end_ms, out_dir, **kw):
        group = []
        for index in range(3):
            path = Path(out_dir) / f"s{kw['segment_index']}_f{index}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (30, 60, 90)).save(path)
            group.append((start_ms + index * 4000, str(path), "x"))
        repository.store_segment_frames(conn, material_id, kw["segment_index"], [group])

    def fake_describe(conn, material_id, config, **kw):
        for g in repository.list_frame_groups(conn, material_id, segment_index=kw["segment_index"]):
            if g["description"] is None:
                repository.update_frame_group(conn, g["id"], description="画面描述", model="vlm-m")

    def fake_summarize(transcript, descriptions, config, **kwargs):
        return summarize

    monkeypatch.setattr(orch, "extract_frames_for_segment", fake_extract)
    monkeypatch.setattr(orch, "describe_frame_groups", fake_describe)
    monkeypatch.setattr(orch, "summarize_segment", fake_summarize)


def test_orchestrate_done_writes_notes(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("话题A", "概括", ["要点1", "要点2"]))

    result = orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())

    assert result == orch.OrchestrateResult(done=2, skipped=0, failed=0)
    conn = connect(db_path)
    notes = repository.list_notes(conn, mid)
    conn.close()
    # 每段 2 条 point → 共 4 条 note，section=topic、start_ms=段起点
    assert sorted((n["section"], n["start_ms"]) for n in notes) == [
        ("话题A", 0), ("话题A", 0), ("话题A", 10000), ("话题A", 10000),
    ]


def test_orchestrate_skips_done_segments(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("话题A", "概括", ["要点1"]))
    orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())

    result = orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())

    assert result == orch.OrchestrateResult(done=0, skipped=2, failed=0)


def test_orchestrate_failed_segment_reruns_only_that_segment(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    # 第一次：全部失败（摘要返回 None）
    _mock_pipeline(monkeypatch, summarize=None)
    first = orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())
    assert first.failed == 2

    # 第二次：只让第一段成功，第二段仍失败
    calls = {"n": 0}

    def summarize_second(transcript, descriptions, config, **kwargs):
        calls["n"] += 1
        return SegmentSummary("话题A", "概括", ["要点1"]) if calls["n"] <= 1 else None

    monkeypatch.setattr(orch, "summarize_segment", summarize_second)
    second = orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())

    assert second == orch.OrchestrateResult(done=1, skipped=0, failed=1)
    assert calls["n"] == 2  # 两个段都重新摘要（段级失败不跳段）


def test_orchestrate_concurrency_respects_limit(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("话题A", "概括", ["要点1"]))
    captured = {}

    def fake_executor(max_workers, **kw):
        captured["max_workers"] = max_workers
        return ThreadPoolExecutor(max_workers, **kw)

    monkeypatch.setattr(orch, "ThreadPoolExecutor", fake_executor)
    orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg(), max_concurrency=3)
    assert captured["max_workers"] == 3


def test_orchestrate_segment_error_isolated(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("话题A", "概括", ["要点1"]))

    def failing_extract(video, conn, material_id, start_ms, end_ms, out_dir, **kw):
        if start_ms == 0:
            raise DataError("抽帧失败")
        repository.add_frame_group(
            conn, material_id=material_id, group_index=0, start_ms=start_ms, end_ms=end_ms,
            segment_index=kw["segment_index"],
        )

    monkeypatch.setattr(orch, "extract_frames_for_segment", failing_extract)
    result = orch.orchestrate_segments("v.mp4", db_path, mid, segments, _cfg())

    assert result == orch.OrchestrateResult(done=1, skipped=0, failed=1)


def _forbid(*args, **kwargs):
    raise AssertionError("completed segment must not repeat pipeline work")


def _merge_stub(monkeypatch, conn, mid, segments):
    class Client:
        def invoke(self, *args, **kwargs):
            return '[{"section":"final","items":[{"text":"old final","seg_index":0}]}]'

    monkeypatch.setattr(notes_module, "LLMClient", lambda *args, **kwargs: Client())
    return notes_module.merge_notes(conn, mid, segments, _cfg())


def test_complete_merged_resume_keeps_final_without_pipeline(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full", ["p1", "p2"]))
    orch.orchestrate_segments("v", db_path, mid, segments, _cfg())
    conn = connect(db_path)
    _merge_stub(monkeypatch, conn, mid, segments)
    before = repository.list_notes(conn, mid), repository.get_material(conn, mid)
    conn.close()
    for name in ("extract_frames_for_segment", "describe_frame_groups", "summarize_segment"):
        monkeypatch.setattr(orch, name, _forbid)
    monkeypatch.setattr(notes_module, "LLMClient", _forbid)
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(0, 2, 0)
    conn = connect(db_path)
    assert notes_module.merge_notes(conn, mid, segments, _cfg()) == notes_module.MergeResult(1, 1)
    assert (repository.list_notes(conn, mid), repository.get_material(conn, mid)) == before
    conn.close()


def test_partial_merged_resume_invalidates_before_work_and_remerges_full_summaries(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full original", ["p1", "p2"]))
    orch.orchestrate_segments("v", db_path, mid, segments, _cfg())
    conn = connect(db_path)
    with conn:
        conn.execute("UPDATE topic_segments SET summary_json=NULL WHERE material_id=? AND segment_index=1", (mid,))
    _merge_stub(monkeypatch, conn, mid, segments)
    with conn:
        conn.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (mid,))
    original = repository.list_topic_segments(conn, mid)[0]
    conn.close()
    extract = orch.extract_frames_for_segment
    calls = []

    def checked_extract(video, conn, material_id, *args, **kwargs):
        calls.append(kwargs["segment_index"])
        material = repository.get_material(conn, material_id)
        assert material["notes_merged_at"] is None and material["indexed_at"] is None
        assert all(n["text"] != "old final" for n in repository.list_notes(conn, material_id))
        return extract(video, conn, material_id, *args, **kwargs)

    monkeypatch.setattr(orch, "extract_frames_for_segment", checked_extract)
    monkeypatch.setattr(orch, "summarize_segment", lambda *args, **kwargs: SegmentSummary("repaired", "full repaired", ["new p"]))
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(1, 1, 0)
    assert calls == [1]
    conn = connect(db_path)
    assert repository.list_topic_segments(conn, mid)[0] == original

    class Client:
        def invoke(self, messages, **kwargs):
            prompt = messages[0]["content"]
            assert "full original" in prompt and "full repaired" in prompt and "old final" not in prompt
            return '[{"section":"new final","items":[{"text":"new merged","seg_index":1}]}]'

    monkeypatch.setattr(notes_module, "LLMClient", lambda *args, **kwargs: Client())
    notes_module.merge_notes(conn, mid, segments, _cfg())
    assert [(n["text"], n["start_ms"]) for n in repository.list_notes(conn, mid)] == [("new merged", 10000)]
    assert repository.get_material(conn, mid)["indexed_at"] is None
    conn.close()


def test_new_summary_invalidates_merge_committed_during_worker(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)

    def summarize(*args, **kwargs):
        conn = connect(db_path)
        _merge_stub(monkeypatch, conn, mid, segments)
        assert repository.get_material(conn, mid)["notes_merged_at"] is not None
        conn.close()
        return SegmentSummary("topic", "new complete", ["new point"])

    monkeypatch.setattr(orch, "summarize_segment", summarize)
    assert orch.orchestrate_segments("v", db_path, mid, segments[:1], _cfg()) == orch.OrchestrateResult(1, 0, 0)
    conn = connect(db_path)
    assert repository.get_material(conn, mid)["notes_merged_at"] is None
    assert [(n["text"], n["start_ms"]) for n in repository.list_notes(conn, mid)] == [("new point", 0)]
    conn.close()


def test_notes_or_abnormal_marker_do_not_mean_complete(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    conn = connect(db_path)
    repository.add_note(conn, material_id=mid, section="old", text="partial", start_ms=0)
    repository.add_note(conn, material_id=mid, section="old", text="[本节未完成]", start_ms=10000)
    conn.close()
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("new", "full summary", ["p1", "p2"]))
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(2, 0, 0)
    conn = connect(db_path)
    assert len(repository.list_notes(conn, mid)) == 4
    assert all(n["text"] in ("p1", "p2") for n in repository.list_notes(conn, mid))
    assert all(json.loads(s["summary_json"])["summary"] == "full summary" for s in repository.list_topic_segments(conn, mid))
    conn.close()


def test_complete_summary_skips_without_notes_or_frame_checks(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full", ["p1", "p2"]))
    orch.orchestrate_segments("v", db_path, mid, segments, _cfg())
    conn = connect(db_path)
    conn.execute("DELETE FROM notes WHERE material_id=?", (mid,))
    conn.commit()
    before = repository.list_topic_segments(conn, mid)
    conn.close()
    for name in ("extract_frames_for_segment", "describe_frame_groups", "summarize_segment"):
        monkeypatch.setattr(orch, name, _forbid)
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(0, 2, 0)
    conn = connect(db_path)
    assert repository.list_topic_segments(conn, mid) == before
    conn.close()


def test_summary_points_and_json_rollback_together_then_retry(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full", ["p1", "p2"]))
    conn = connect(db_path)
    repository.add_note(conn, material_id=mid, section="old", text="partial", start_ms=0)
    conn.execute("CREATE TRIGGER fault BEFORE INSERT ON notes WHEN NEW.start_ms=0 AND NEW.text='p2' "
                 "BEGIN SELECT RAISE(ABORT, 'fault'); END")
    conn.commit()
    conn.close()
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(1, 0, 1)
    conn = connect(db_path)
    plan = repository.list_topic_segments(conn, mid)
    assert plan[0]["summary_json"] is None and plan[1]["summary_json"] is not None
    assert [n["text"] for n in repository.list_notes(conn, mid) if n["start_ms"] == 0] == ["partial"]
    complete = plan[1]
    conn.execute("DROP TRIGGER fault")
    conn.commit()
    conn.close()
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg()) == orch.OrchestrateResult(1, 1, 0)
    conn = connect(db_path)
    assert repository.list_topic_segments(conn, mid)[1] == complete
    assert len(repository.list_notes(conn, mid)) == 4
    conn.close()


def test_summary_commit_itself_failing_does_not_write_points(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full", ["p1"]))
    conn = connect(db_path)
    conn.execute("CREATE TRIGGER fault BEFORE UPDATE OF summary_json ON topic_segments "
                 "WHEN NEW.segment_index=0 AND NEW.summary_json IS NOT NULL "
                 "BEGIN SELECT RAISE(ABORT, 'fault'); END")
    conn.commit()
    conn.close()
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg()).failed == 1
    conn = connect(db_path)
    assert repository.list_topic_segments(conn, mid)[0]["summary_json"] is None
    assert repository.list_notes(conn, mid) == []
    conn.close()


def test_retry_only_failed_segment_preserves_descriptions_and_cache(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)
    calls = []

    def summarize(transcript, descriptions, config, **kwargs):
        calls.append(transcript)
        return None if "第一段" in transcript and len(calls) <= 2 else SegmentSummary("ok", "full", ["p"])

    monkeypatch.setattr(orch, "summarize_segment", summarize)
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg(), max_concurrency=1) == orch.OrchestrateResult(1, 0, 1)
    conn = connect(db_path)
    saved_groups = repository.list_frame_groups(conn, mid)
    assert all(Path(f["image_path"]).exists() for f in repository.list_frames(conn, mid))
    conn.close()
    assert orch.orchestrate_segments("v", db_path, mid, segments, _cfg(), max_concurrency=1) == orch.OrchestrateResult(1, 1, 0)
    assert len(calls) == 3 and "第一段" in calls[-1]
    conn = connect(db_path)
    assert repository.list_frame_groups(conn, mid) == saved_groups
    conn.close()


def test_subset_uses_original_segment_index_and_owned_descriptions(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)
    conn = connect(db_path)
    repository.add_frame_group(conn, material_id=mid, segment_index=0, group_index=0,
                               start_ms=10000, end_ms=12000, description="other segment")
    conn.close()

    def summarize(transcript, descriptions, config, **kwargs):
        assert "第二段" in transcript and descriptions == ["画面描述"]
        return SegmentSummary("second", "full", ["p"])

    monkeypatch.setattr(orch, "summarize_segment", summarize)
    assert orch.orchestrate_segments("v", db_path, mid, [segments[1]], _cfg()).done == 1
    conn = connect(db_path)
    plan = repository.list_topic_segments(conn, mid)
    assert plan[0]["summary_json"] is None and plan[1]["summary_json"] is not None
    assert repository.list_frame_groups(conn, mid, segment_index=0)[0]["description"] == "other segment"
    conn.close()


def test_invalid_persisted_summary_is_recomputed(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    conn = connect(db_path)
    conn.execute("UPDATE topic_segments SET summary_json='{}' WHERE material_id=? AND segment_index=0", (mid,))
    conn.commit()
    conn.close()
    _mock_pipeline(monkeypatch, summarize=SegmentSummary("topic", "full", ["p"]))
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg()).done == 1


@pytest.mark.parametrize("options", [{"max_frames_per_segment": 2}, {"max_model_calls": 5}])
def test_guard_stops_segment_before_model_work(monkeypatch, db_path, options):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)
    monkeypatch.setattr(orch, "describe_frame_groups", _forbid)
    monkeypatch.setattr(orch, "summarize_segment", _forbid)
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg(), **options).failed == 1
    conn = connect(db_path)
    assert repository.list_topic_segments(conn, mid)[0]["summary_json"] is None
    assert repository.list_notes(conn, mid) == []
    conn.close()


def test_missing_visual_result_is_valid_completed_summary(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)

    def missing(conn, material_id, config, **kwargs):
        for g in repository.list_frame_groups(conn, material_id, segment_index=kwargs["segment_index"]):
            repository.update_frame_group(conn, g["id"], description="[缺画面]")

    def summary(transcript, descriptions, config, **kwargs):
        assert descriptions == ["[缺画面]"]
        return SegmentSummary("topic", "transcript only", ["p"])

    monkeypatch.setattr(orch, "describe_frame_groups", missing)
    monkeypatch.setattr(orch, "summarize_segment", summary)
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg()).done == 1
    monkeypatch.setattr(orch, "extract_frames_for_segment", _forbid)
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg()).skipped == 1


def test_summary_duplicate_commit_does_not_overwrite_or_duplicate(db_path):
    mid, _ = _setup(db_path)
    conn = connect(db_path)
    summary = SegmentSummary("topic", "full", ["p1", "p2"])
    assert orch._store_segment_summary(conn, mid, 0, summary)
    before = repository.list_notes(conn, mid)
    assert not orch._store_segment_summary(conn, mid, 0, SegmentSummary("changed", "changed", ["different"]))
    assert repository.list_notes(conn, mid) == before
    assert json.loads(repository.list_topic_segments(conn, mid)[0]["summary_json"])["summary"] == "full"
    conn.close()


def test_concurrent_summary_commits_only_keep_one_complete_result(db_path):
    mid, _ = _setup(db_path)

    def submit(index):
        conn = connect(db_path)
        try:
            return orch._store_segment_summary(
                conn, mid, 0, SegmentSummary(str(index), "full", [f"{index}-a", f"{index}-b"]),
            )
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(submit, range(2))) == [False, True]
    conn = connect(db_path)
    try:
        saved = json.loads(repository.list_topic_segments(conn, mid)[0]["summary_json"])
        assert [n["text"] for n in repository.list_notes(conn, mid)] == saved["points"]
        assert len(saved["points"]) == 2
    finally:
        conn.close()


def test_same_start_segments_preserve_both_sets_of_points(db_path):
    mid, _ = _setup(db_path)
    conn = connect(db_path)
    repository.add_topic_segments(conn, mid, [(2, 0, 9000, "same start")])
    orch._store_segment_summary(conn, mid, 0, SegmentSummary("first", "full", ["a"]))
    orch._store_segment_summary(conn, mid, 2, SegmentSummary("second", "full", ["b"]))
    assert [(n["section"], n["text"]) for n in repository.list_notes(conn, mid)] == [("first", "a"), ("second", "b")]
    conn.close()


def test_progress_includes_skipped_and_failed_segments(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    conn = connect(db_path)
    orch._store_segment_summary(conn, mid, 0, SegmentSummary("topic", "full", ["p"]))
    conn.close()
    _mock_pipeline(monkeypatch, summarize=None)
    progress = []
    result = orch.orchestrate_segments("v", db_path, mid, segments, _cfg(), on_progress=lambda n, total: progress.append((n,total)))
    assert result == orch.OrchestrateResult(0, 1, 1)
    assert progress == [(1,2),(2,2)]


def test_invalid_plan_input_rejected_before_pipeline(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    monkeypatch.setattr(orch, "extract_frames_for_segment", _forbid)
    with pytest.raises(ParamError):
        orch.orchestrate_segments("v", db_path, mid, [TopicSegment(0,10000,"changed")], _cfg())
    with pytest.raises(ParamError):
        orch.orchestrate_segments("v", db_path, mid, [segments[0],segments[0]], _cfg())


def test_quota_error_is_not_swallowed(monkeypatch, db_path):
    mid, segments = _setup(db_path)
    _mock_pipeline(monkeypatch)

    def quota(*args, **kwargs):
        raise QuotaError("quota")

    monkeypatch.setattr(orch, "summarize_segment", quota)
    with pytest.raises(QuotaError):
        orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg())


def test_real_t13_reconciliation_repairs_partial_frames_and_keeps_images(monkeypatch, db_path):
    from studypilot.pipeline.video import frames as frames_module
    mid, segments = _setup(db_path)
    root = db_path.parent / "candidates"
    root.mkdir()
    paths = []
    for index in range(3):
        path = root / f"f{index}.png"
        rng = random.Random(index)
        Image.frombytes("L", (64,64), bytes(rng.randrange(256) for _ in range(4096))).save(path)
        paths.append(path)
    monkeypatch.setattr(frames_module, "extract_frames", lambda *a, **kw: paths)
    conn = connect(db_path)
    repository.store_segment_frames(conn, mid, 0, [[(0,str(paths[0]),"bad")]])
    conn.close()

    def describe(conn, material_id, config, **kwargs):
        fs = repository.list_frames(conn, material_id, segment_index=kwargs["segment_index"])
        assert len(fs) == 3 and all(Path(f["image_path"]).exists() for f in fs)
        for g in repository.list_frame_groups(conn, material_id, segment_index=kwargs["segment_index"]):
            repository.update_frame_group(conn, g["id"], description="fixed")

    monkeypatch.setattr(orch, "describe_frame_groups", describe)
    monkeypatch.setattr(orch, "summarize_segment", lambda *a, **kw: SegmentSummary("topic","full",["p"]))
    assert orch.orchestrate_segments("v", db_path, mid, [segments[0]], _cfg()).done == 1
    assert all(p.exists() for p in paths)
