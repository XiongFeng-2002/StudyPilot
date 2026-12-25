"""Four independent video stages. Internal loops reuse pipeline units rather than a single whole-flow entry."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import time

from ..config import load_asr_config, load_llm_config
from ..errors import DataError, ParamError, QuotaError, StudyPilotError, error_summary
from ..net.budget import BudgetExceeded
from ..storage import repository as repo
from ..storage.db import connect, init_schema
from ..storage.ownership import material_ownership
from ..tools.contract import VIDEO_TOOL_SPECS, ToolResult
from ..tools.readers import ReadTools
from .notes import _restore_stage_notes, _saved_summary, merge_notes, prepare_notes_for_resume, summarize_segment
from .video.asr import transcribe_material
from .video.describe import describe_frame_groups
from .video.frames import extract_frames_for_segment
from .video.media import extract_audio
from .video.orchestrate import _segment_descriptions, _segment_transcript, _store_segment_summary
from .video.segment import TopicSegment, segment_material
from .video.state import transcript_done, visual_done


STAGE_NAMES = tuple(spec.name for spec in VIDEO_TOOL_SPECS)


class VideoStages:
    def __init__(self, db_path, *, llm_config=None, asr_config=None, indexer=None):
        if str(db_path) == ":memory:":
            raise ParamError("视频阶段需要文件数据库")
        self.db_path = Path(db_path).resolve()
        self.llm_config, self.asr_config, self.indexer = llm_config, asr_config, indexer
        self.cache = self.db_path.parent / "processing" / self.db_path.name

    def execute(self, stage, material_id, on_progress=lambda *args: None):
        if stage not in STAGE_NAMES or type(material_id) is not int or material_id <= 0:
            return ToolResult.incomplete("阶段名称或材料 ID 非法")
        try:
            with material_ownership(self.db_path, material_id):
                return self._execute_owned(stage, material_id, on_progress)
        except Exception as exc:
            return ToolResult.incomplete(error_summary(exc, step="video." + stage),
                                         {"material_id": material_id, "stage": stage, "stage_complete": False})

    def _execute_owned(self, stage, material_id, on_progress):
        started = False
        conn = None
        try:
            conn = connect(self.db_path)
            init_schema(conn)
            material = repo.get_material(conn, material_id)
            if material is None or material["status"] not in ("ready", "processing", "failed", "done") or material["kind"] != "video":
                raise ParamError("材料不存在、不是视频或尚未完成接收探测")
            plan = repo.list_topic_segments(conn, material_id)
            self._check(conn, material, plan, stage)
            repo.update_material_status(conn, material_id, "processing")
            started = True
            on_progress(stage, 0, 1)
            result = getattr(self, "_" + stage)(conn, material, plan, on_progress)
            status = "done" if result.data.get("final_note_ready") and result.data.get("coverage_complete") is True else (
                "processing" if result.data.get("stage_complete") else "failed")
            repo.update_material_status(conn, material_id, status)
            on_progress(stage, 1, 1)
            return result
        except Exception as exc:
            if started and conn is not None:
                try:
                    conn.rollback()
                    repo.update_material_status(conn, material_id, "failed")
                except Exception:
                    pass  # The durable products, not this best-effort status, drive resume.
            return ToolResult.incomplete(error_summary(exc, step="video." + stage),
                                         {"material_id": material_id, "stage": stage, "stage_complete": False})
        finally:
            if conn is not None:
                conn.close()

    def _check(self, conn, material, plan, stage):
        mid = material["id"]
        if stage == "transcribe_video":
            if transcript_done(material, plan, repo.list_transcript_segments(conn, mid)):
                return
            if type(material["duration_ms"]) is not int or material["duration_ms"] <= 0:
                raise DataError("转写缺少有效视频时长")
            if not (self._audio(mid).is_file() and self._audio(mid).stat().st_size) and not self._media_available(material):
                raise DataError("没有可用音频缓存或原视频，无法补转写")
        elif stage == "segment_video":
            if not plan:
                transcripts = repo.list_transcript_segments(conn, mid)
                if not transcript_done(material, plan, transcripts):
                    raise DataError("完整转写尚未完成，请先执行转写阶段")
                if not transcripts:
                    raise DataError("转写已结束但没有可用字幕，无法分段；不会自动重复转写")
        elif stage == "describe_video":
            if not plan:
                raise DataError("没有分段计划，请先执行分段阶段")
            for row in plan:
                groups = repo.list_frame_groups(conn, mid, segment_index=row["segment_index"])
                if not visual_done(row, groups) and not self._frames_available(conn, mid, row, groups) and not self._media_available(material):
                    raise DataError("待处理段缺少可用帧缓存和原视频，无法补画面描述")
        else:
            pending = [row for row in plan if _saved_summary(row) is None]
            ready = ReadTools(conn)._capabilities(material)["final_note_ready"]
            if ready and not pending:
                return
            if not plan:
                raise DataError("没有分段计划，请先执行分段阶段")
            if pending and not transcript_done(material, plan, repo.list_transcript_segments(conn, mid)):
                raise DataError("完整转写尚未完成，不能生成段摘要")
            for row in pending:
                if not visual_done(row, repo.list_frame_groups(conn, mid, segment_index=row["segment_index"])):
                    raise DataError("画面阶段尚未结束，请先完成画面描述；明确缺画面的降级结果可继续")

    def _llm(self):
        return self.llm_config if self.llm_config is not None else load_llm_config()

    def _audio(self, mid):
        return self.cache / "audio" / f"{mid}.mp3"

    @staticmethod
    def _media_available(material):
        return bool(material["local_path"] and Path(material["local_path"]).is_file())

    @staticmethod
    def _frames_available(conn, mid, row, groups):
        frames = repo.list_frames(conn, mid, segment_index=row["segment_index"])
        return bool(groups and frames) and all(f["image_path"] and Path(f["image_path"]).is_file() for f in frames)

    def _result(self, conn, mid, stage, *, complete=True, reused=False, reasons=()):
        note = ReadTools(conn).get_note(mid)
        data = {k: v for k, v in note.data.items() if k != "notes"}
        data.update(stage=stage, stage_complete=complete, reused=reused, note_count=len(note.data["notes"]))
        return ToolResult.degraded("；".join(reasons), data) if reasons else ToolResult.ok(data)

    def _transcribe_video(self, conn, material, plan, progress):
        mid = material["id"]
        reused = transcript_done(material, plan, repo.list_transcript_segments(conn, mid))
        if not reused:
            audio = self._audio(mid)
            audio.parent.mkdir(parents=True, exist_ok=True)
            if not audio.is_file() or audio.stat().st_size == 0:
                with tempfile.TemporaryDirectory(dir=audio.parent, prefix=f"{mid}-") as temp:
                    staged = Path(temp) / "audio.mp3"
                    extract_audio(material["local_path"], staged)
                    os.replace(staged, audio)
            stats = transcribe_material(audio, config=self.asr_config or load_asr_config(), conn=conn, material_id=mid,
                                        duration_ms=material["duration_ms"], finalize_material=False,
                                        on_progress=lambda done, total: progress("asr", done, total))
            if stats.failed:
                raise DataError("转写未全部完成，成功音频片已保留；不会自动开始分段；" + "；".join(stats.errors))
            with conn:
                conn.execute("UPDATE materials SET transcribed_at=? WHERE id=?", (time.time(), mid))
        return self._result(conn, mid, "transcribe_video", reused=reused)

    def _segment_video(self, conn, material, plan, progress):
        result = segment_material(conn, material["id"], self._llm() if not plan else None)
        return self._result(conn, material["id"], "segment_video", reused=bool(plan),
                            reasons=("分段模型不可用，已保存等分降级计划",) if result.degraded else ())

    def _describe_video(self, conn, material, plan, progress):
        mid = material["id"]
        pending = [row for row in plan if not visual_done(row, repo.list_frame_groups(conn, mid, segment_index=row["segment_index"]))]

        def describe(row):
            child = connect(self.db_path)
            try:
                groups = repo.list_frame_groups(child, mid, segment_index=row["segment_index"])
                if not self._frames_available(child, mid, row, groups):
                    extract_frames_for_segment(material["local_path"], child, mid, row["start_ms"], row["end_ms"],
                                               self.cache / "frames", segment_index=row["segment_index"])
                groups = repo.list_frame_groups(child, mid, segment_index=row["segment_index"])
                if len(repo.list_frames(child, mid, segment_index=row["segment_index"])) > 300 or 2 * sum(g["description"] is None for g in groups) > 124:
                    raise DataError("本段超过帧数或模型调用护栏")
                if any(g["description"] is None for g in groups):
                    describe_frame_groups(child, mid, self._llm(), segment_index=row["segment_index"])
                if any(g["description"] is None for g in repo.list_frame_groups(child, mid, segment_index=row["segment_index"])):
                    raise DataError("画面描述尚未完整提交")
                with child:
                    child.execute("UPDATE topic_segments SET described_at=? WHERE material_id=? AND segment_index=?",
                                  (time.time(), mid, row["segment_index"]))
            finally:
                child.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            for done, _ in enumerate(pool.map(describe, pending), 1):
                progress("describe", done, len(pending))
        missing = any(g["description"] == "[缺画面]" for g in repo.list_frame_groups(conn, mid))
        return self._result(conn, mid, "describe_video", reused=not pending,
                            reasons=("部分画面缺失，已有描述与缺画面标记均保留，不自动重跑",) if missing else ())

    def _generate_video_notes(self, conn, material, plan, progress):
        mid = material["id"]
        pending = [row for row in plan if _saved_summary(row) is None]
        ready = ReadTools(conn)._capabilities(material)["final_note_ready"]
        if pending:
            prepare_notes_for_resume(conn, mid)

            def summarize(row):
                child = connect(self.db_path)
                segment = TopicSegment(row["start_ms"], row["end_ms"], row["topic"])
                try:
                    def mark_failed(result):
                        repo.record_note_failure(child, mid, [(segment.topic, segment.start_ms)],
                                                 skill_name=result.skill_name, skill_version=result.skill_version,
                                                 prompt_version=result.prompt_version, expected_segments=[row])
                    summary = summarize_segment(_segment_transcript(child, mid, segment),
                                                _segment_descriptions(child, mid, row["segment_index"]),
                                                self._llm(), mark_failed=mark_failed)
                    if summary is not None:
                        _store_segment_summary(child, mid, row["segment_index"], summary)
                except (ParamError, QuotaError, BudgetExceeded):
                    raise
                except StudyPilotError:
                    pass  # Missing summaries are explicitly annotated by the existing atomic merge.
                finally:
                    child.close()

            with ThreadPoolExecutor(max_workers=2) as pool:
                for done, _ in enumerate(pool.map(summarize, pending), 1):
                    progress("summarize", done, len(pending))
        if not ready or pending:
            with conn:
                material = repo.get_material(conn, mid)
                if material["notes_merged_at"] is not None and not ReadTools(conn)._capabilities(material)["final_note_ready"]:
                    _restore_stage_notes(conn, mid, repo.list_topic_segments(conn, mid))
            segments = [TopicSegment(s["start_ms"], s["end_ms"], s["topic"]) for s in plan]
            merge_notes(conn, mid, segments, self._llm())
        note = ReadTools(conn).get_note(mid)
        reasons = [note.reason] if not note.is_ok else []
        if note.data["final_note_ready"] and not (note.data["vector_index_complete"] and note.data["bm25_index_complete"]):
            progress("index", 0, 1)
            try:
                indexed = self.indexer(self.db_path, mid) if self.indexer is not None else ToolResult.degraded("索引入口尚未接入")
                if not indexed.is_ok:
                    reasons.append(indexed.reason)
            except Exception as exc:
                reasons.append(error_summary(exc, step="index.material"))
        current = ReadTools(conn).get_note(mid)
        complete = current.data["final_note_ready"] and current.data.get("coverage_complete") is True
        if not complete and not reasons:
            reasons.append("最终笔记覆盖尚不完整或无法核实")
        if any(g["description"] == "[缺画面]" for g in repo.list_frame_groups(conn, mid)):
            reasons.append("部分画面缺失，笔记以已有转写和描述为准")
        return self._result(conn, mid, "generate_video_notes", complete=complete, reused=ready and not pending,
                            reasons=tuple(filter(None, reasons)))
