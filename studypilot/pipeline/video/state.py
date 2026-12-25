"""Persisted stage readiness, not task state; existing downstream products stay reusable."""

from ...storage import repository
from ..notes import _saved_summary


def transcript_done(material, plan, transcripts):
    return material.get("transcribed_at") is not None or bool(plan and transcripts)


def visual_done(segment, groups):
    if _saved_summary(segment) is not None:
        return True
    return (segment.get("described_at") is not None or bool(groups)) and all(
        group["description"] is not None for group in groups)


def video_state(conn, material):
    mid = material["id"]
    plan = repository.list_topic_segments(conn, mid)
    groups = repository.list_frame_groups(conn, mid)
    complete = sum(visual_done(row, [g for g in groups if g["segment_index"] == row["segment_index"]]) for row in plan)
    return {"transcript_complete": transcript_done(material, plan, repository.list_transcript_segments(conn, mid)),
            "plan_ready": bool(plan), "visual_segments_complete": complete, "segments_total": len(plan),
            "visual_complete": bool(plan) and complete == len(plan),
            "summaries_complete": sum(_saved_summary(row) is not None for row in plan)}
