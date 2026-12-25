"""Independent stage execution with real SQLite and reusable stage units; only paid/media operations are replaced."""

from collections import Counter
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from studypilot.config import AsrConfig, LlmConfig
from studypilot.pipeline import stages
from studypilot.pipeline import notes
from studypilot.pipeline.video import asr, segment
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "stages.sqlite"
    video = tmp_path / "video.mp4"
    video.write_bytes(b"local media stub")
    conn = connect(db)
    init_schema(conn)
    mid = repo.create_material(conn, kind="video", status="ready", local_path=str(video), duration_ms=2400000)
    counts = Counter()

    def audio(source, target):
        counts["audio"] += 1
        target.write_bytes(b"cached audio")

    def transcribe(path, **kwargs):
        counts["asr"] += 1
        return asr.AsrResult("text", [asr.AsrSegment(0, 1200000, "transcript")], 1200000, 0)

    def split(rows, config):
        counts["segment"] += 1
        return [(0, 0, "first"), (1, 1, "second")]

    def frames(video, child, material_id, start, end, out_dir, *, segment_index):
        counts["frames"] += 1
        image = tmp_path / f"frame-{segment_index}.png"
        image.write_bytes(b"local image stub")
        repo.store_segment_frames(child, material_id, segment_index, [[(start, str(image), "00")]])

    def describe(child, material_id, config, *, segment_index):
        for group in repo.list_frame_groups(child, material_id, segment_index=segment_index):
            if group["description"] is None:
                counts["vlm"] += 1
                repo.update_frame_group(child, group["id"], description="saved visual", model="stub")

    def summarize(*args, **kwargs):
        counts["summary"] += 1
        return notes.SegmentSummary("topic", "saved summary", ["saved fact"])

    class Client:
        def invoke(self, *args, **kwargs):
            counts["merge"] += 1
            return json.dumps([{"section": "final", "items": [{"text": "final fact", "seg_index": 0}]}])

    def index(db_path, material_id):
        counts["index"] += 1
        from studypilot.kb.bm25 import Bm25Index
        child = connect(db_path)
        try:
            Bm25Index(child).rebuild(material_id)
            with child:
                child.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (material_id,))
        finally:
            child.close()
        return ToolResult.ok()

    monkeypatch.setattr(stages, "extract_audio", audio)
    monkeypatch.setattr(asr, "detect_silence", lambda path: [])
    monkeypatch.setattr(asr, "extract_audio_clip", lambda *args: None)
    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(segment, "_segment_with_retry", split)
    monkeypatch.setattr(stages, "extract_frames_for_segment", frames)
    monkeypatch.setattr(stages, "describe_frame_groups", describe)
    monkeypatch.setattr(stages, "summarize_segment", summarize)
    monkeypatch.setattr(notes, "LLMClient", lambda *args, **kw: Client())
    service = stages.VideoStages(db, llm_config=LlmConfig("http://stub", "stub", "text", "vlm"),
                                  asr_config=AsrConfig("http://stub", "stub", "asr", "verbose_json"), indexer=index)
    yield SimpleNamespace(db=db, conn=conn, mid=mid, video=video, counts=counts, service=service, index=index)
    conn.close()


def run(env, name):
    return env.service.execute(name, env.mid)


def through(env, last):
    for stage in stages.STAGE_NAMES:
        assert run(env, stage).data["stage_complete"]
        if stage == last:
            break


def test_each_stage_stops_at_its_own_boundary_and_reuses_completed_products(env):
    assert run(env, "transcribe_video").is_ok
    assert env.counts == {"audio": 1, "asr": 2}
    assert repo.get_material(env.conn, env.mid)["transcribed_at"] is not None
    assert repo.list_topic_segments(env.conn, env.mid) == []
    assert run(env, "segment_video").is_ok
    assert env.counts["segment"] == 1 and not env.counts["vlm"]
    assert run(env, "describe_video").is_ok
    assert env.counts["frames"] == env.counts["vlm"] == 2 and not env.counts["summary"]
    assert all(s["described_at"] is not None for s in repo.list_topic_segments(env.conn, env.mid))
    assert repo.list_notes(env.conn, env.mid) == []
    assert run(env, "generate_video_notes").is_ok
    assert env.counts["summary"] == 2 and env.counts["merge"] == env.counts["index"] == 1
    before = env.counts.copy(), repo.list_notes(env.conn, env.mid)
    env.video.unlink()
    for stage in stages.STAGE_NAMES:
        assert run(env, stage).is_ok
    assert before == (env.counts, repo.list_notes(env.conn, env.mid))
    assert repo.get_material(env.conn, env.mid)["status"] == "done"


@pytest.mark.parametrize("stage", stages.STAGE_NAMES[1:])
def test_wrong_order_does_not_run_or_change_material(env, stage):
    before = repo.get_material(env.conn, env.mid)
    result = run(env, stage)
    assert not result.is_ok and not result.is_waiting and not env.counts
    assert repo.get_material(env.conn, env.mid) == before


def test_partial_transcript_is_not_full_completion_and_resume_only_fills_failed_slice(env, monkeypatch):
    original = asr.transcribe

    def partial(path, **kwargs):
        if path.stem == "clip_1200000":
            raise RuntimeError("one failed slice")
        return original(path, **kwargs)

    monkeypatch.setattr(asr, "transcribe", partial)
    assert not run(env, "transcribe_video").is_ok
    assert repo.get_material(env.conn, env.mid)["transcribed_at"] is None
    assert len(repo.list_transcript_segments(env.conn, env.mid)) == 1
    assert not run(env, "segment_video").is_ok and not env.counts["segment"]
    monkeypatch.setattr(asr, "transcribe", original)
    env.video.unlink()
    assert run(env, "transcribe_video").is_ok
    assert env.counts["audio"] == 1 and env.counts["asr"] == 2


def test_transcript_marker_write_failure_keeps_rows_and_reuses_successful_slices(env):
    env.conn.execute("CREATE TRIGGER fail_stamp BEFORE UPDATE OF transcribed_at ON materials BEGIN SELECT RAISE(ABORT,'stamp'); END")
    env.conn.commit()
    assert not run(env, "transcribe_video").is_ok
    assert len(repo.list_transcript_segments(env.conn, env.mid)) == 2
    assert repo.get_material(env.conn, env.mid)["transcribed_at"] is None
    env.conn.execute("DROP TRIGGER fail_stamp")
    env.conn.commit()
    assert run(env, "transcribe_video").is_ok
    assert env.counts["asr"] == 2 and env.counts["audio"] == 1


def test_zero_frame_segments_have_persisted_visual_completion(env, monkeypatch):
    through(env, "segment_video")
    monkeypatch.setattr(stages, "extract_frames_for_segment", lambda *args, **kwargs: None)
    assert run(env, "describe_video").is_ok and not env.counts["vlm"]
    assert all(s["described_at"] is not None for s in repo.list_topic_segments(env.conn, env.mid))
    env.video.unlink()
    assert run(env, "describe_video").is_ok
    assert run(env, "generate_video_notes").is_ok


def test_explicit_missing_visual_is_complete_degraded_and_not_automatically_rerun(env, monkeypatch):
    through(env, "segment_video")

    def missing(child, mid, config, *, segment_index):
        for group in repo.list_frame_groups(child, mid, segment_index=segment_index):
            repo.update_frame_group(child, group["id"], description="[缺画面]")

    monkeypatch.setattr(stages, "describe_frame_groups", missing)
    result = run(env, "describe_video")
    assert result.outcome.value == "degraded" and result.data["stage_complete"]
    before = env.counts.copy()
    assert run(env, "describe_video").outcome.value == "degraded" and env.counts == before
    assert run(env, "generate_video_notes").outcome.value == "degraded"


def test_summary_failure_merges_partial_then_resume_only_missing_summary(env, monkeypatch):
    through(env, "describe_video")
    original = stages.summarize_segment
    monkeypatch.setattr(stages, "summarize_segment", lambda transcript, *args, **kw: None if transcript.count("transcript") > 1 else original(transcript, *args, **kw))
    # Overlap puts both transcript starts into the first segment only.
    first = run(env, "generate_video_notes")
    assert first.outcome.value == "degraded" and not first.data["stage_complete"]
    assert first.data["final_note_ready"]
    before = env.counts.copy()
    monkeypatch.setattr(stages, "summarize_segment", original)
    assert run(env, "generate_video_notes").is_ok
    assert env.counts["summary"] == before["summary"] + 1
    assert env.counts["asr"] == before["asr"] and env.counts["vlm"] == before["vlm"]


def test_merge_failure_resume_reuses_summaries_and_never_runs_media(env):
    through(env, "describe_video")
    env.conn.execute("CREATE TRIGGER fail_merge BEFORE UPDATE OF notes_merged_at ON materials WHEN NEW.notes_merged_at IS NOT NULL BEGIN SELECT RAISE(ABORT,'merge'); END")
    env.conn.commit()
    assert not run(env, "generate_video_notes").is_ok
    assert repo.get_material(env.conn, env.mid)["notes_merged_at"] is None
    assert all(s["summary_json"] is not None for s in repo.list_topic_segments(env.conn, env.mid))
    before = env.counts.copy()
    env.conn.execute("DROP TRIGGER fail_merge")
    env.conn.commit()
    env.video.unlink()
    with env.conn:
        env.conn.execute("DELETE FROM transcript_segments WHERE material_id=?", (env.mid,))
    assert run(env, "generate_video_notes").is_ok
    assert env.counts["summary"] == before["summary"] and env.counts["vlm"] == before["vlm"]


def test_index_failure_preserves_final_notes_and_next_attempt_only_repairs_index(env):
    through(env, "describe_video")
    env.service.indexer = lambda *args: ToolResult.degraded("index unavailable")
    assert run(env, "generate_video_notes").outcome.value == "degraded"
    before = env.counts.copy(), repo.list_notes(env.conn, env.mid)
    env.video.unlink()
    env.service.indexer = env.index
    assert run(env, "generate_video_notes").is_ok
    assert env.counts["summary"] == before[0]["summary"] and env.counts["merge"] == before[0]["merge"]
    assert repo.list_notes(env.conn, env.mid) == before[1]


def test_legacy_plan_reuses_transcription_without_backfilling_marker(env):
    through(env, "segment_video")
    with env.conn:
        env.conn.execute("UPDATE materials SET transcribed_at=NULL WHERE id=?", (env.mid,))
    env.video.unlink()
    before = env.counts.copy()
    assert run(env, "transcribe_video").is_ok and env.counts == before
    assert repo.get_material(env.conn, env.mid)["transcribed_at"] is None


def test_list_materials_exposes_stage_readiness(env):
    assert ReadTools(env.conn).list_materials().data["materials"][0]["video_stages"]["transcript_complete"] is False
    through(env, "describe_video")
    state = ReadTools(env.conn).list_materials().data["materials"][0]["video_stages"]
    assert state["transcript_complete"] and state["plan_ready"] and state["visual_complete"]
    assert state["summaries_complete"] == 0


def test_vlm_interruption_reuses_frame_cache_without_source_video(env, monkeypatch):
    through(env, "segment_video")
    original = stages.describe_frame_groups
    monkeypatch.setattr(stages, "describe_frame_groups", lambda *args, **kw: (_ for _ in ()).throw(stages.DataError("interrupted VLM")))
    assert not run(env, "describe_video").is_ok
    assert all(s["described_at"] is None for s in repo.list_topic_segments(env.conn, env.mid))
    before = env.counts.copy()
    env.video.unlink()
    monkeypatch.setattr(stages, "describe_frame_groups", original)
    assert run(env, "describe_video").is_ok
    assert env.counts["frames"] == before["frames"] and env.counts["vlm"] == 2


def test_committed_notes_survive_final_status_failure_and_are_not_regenerated(env, monkeypatch):
    through(env, "describe_video")
    original = repo.update_material_status

    def fail_done(conn, mid, status):
        if status == "done":
            raise sqlite3.OperationalError("final status unavailable")
        return original(conn, mid, status)

    monkeypatch.setattr(repo, "update_material_status", fail_done)
    assert not run(env, "generate_video_notes").is_ok
    assert repo.get_material(env.conn, env.mid)["notes_merged_at"] is not None
    before = env.counts.copy(), repo.list_notes(env.conn, env.mid)
    monkeypatch.setattr(repo, "update_material_status", original)
    assert run(env, "generate_video_notes").is_ok
    assert (env.counts, repo.list_notes(env.conn, env.mid)) == before


def test_new_service_can_resume_stale_processing_without_media_or_frame_files(env):
    through(env, "describe_video")
    with env.conn:
        env.conn.execute("UPDATE materials SET status='processing' WHERE id=?", (env.mid,))
    env.video.unlink()
    for frame in repo.list_frames(env.conn, env.mid):
        Path(frame["image_path"]).unlink()
    service = stages.VideoStages(env.db, llm_config=env.service.llm_config, indexer=env.index)
    before = env.counts.copy()
    assert service.execute("generate_video_notes", env.mid).is_ok
    assert env.counts["asr"] == before["asr"] and env.counts["vlm"] == before["vlm"]


def test_old_database_migration_adds_null_markers_without_changing_existing_products(tmp_path):
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript("CREATE TABLE materials(id INTEGER PRIMARY KEY,kind TEXT,status TEXT,last_active_at REAL,notes_merged_at REAL,indexed_at REAL);"
                      "CREATE TABLE topic_segments(material_id INTEGER,segment_index INTEGER,start_ms INTEGER,end_ms INTEGER,topic TEXT,summary_json TEXT,PRIMARY KEY(material_id,segment_index));"
                      "INSERT INTO materials VALUES(1,'video','processing',1,NULL,NULL);"
                      "INSERT INTO topic_segments VALUES(1,0,0,1000,'saved',NULL);")
    old.close()
    conn = connect(path)
    try:
        init_schema(conn)
        init_schema(conn)
        assert repo.get_material(conn, 1)["transcribed_at"] is None
        assert repo.list_topic_segments(conn, 1)[0]["described_at"] is None
        assert repo.list_topic_segments(conn, 1)[0]["topic"] == "saved"
    finally:
        conn.close()
