"""Tests: independent generation specs and durable prompt provenance."""
from copy import deepcopy
from dataclasses import asdict
import json
import sqlite3
from types import SimpleNamespace

import pytest

from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.kb.entries import final_entries
from studypilot.net.budget import BudgetExceeded
from studypilot.pipeline import notes
from studypilot.pipeline.video.orchestrate import _store_segment_summary
from studypilot.skills.loader import SkillLoader
from studypilot.skills.validation import generate_checked
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.readers import ReadTools

SCHEMA = {"type": "object", "required": ["entries"], "properties": {"entries": {"type": "array", "minItems": 1,
    "items": {"type": "object", "required": ["text", "start_ms"], "properties": {
        "text": {"type": "string", "minLength": 1}, "start_ms": {"type": "integer", "minimum": 0}}}}}}
GOOD = {"entries": [{"text": "independent fact", "start_ms": 0}]}


def spec(**overrides):
    return {"prompt_version": "fixture-generation-v1", "output_contract": deepcopy(SCHEMA), "verify": ["nonblank"], **overrides}


def nonblank(value):
    return None if all(e["text"].strip() for e in value["entries"]) else "blank fact"


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected callback")


def checked(outputs, declaration=None, mark_failed=None):
    calls, failed, iterator = [], [], iter(outputs)

    def generate(errors):
        calls.append(errors)
        value = next(iterator)
        if isinstance(value, Exception):
            raise value
        return value

    result = generate_checked(spec() if declaration is None else declaration, generate, checks={"nonblank": nonblank},
                              mark_failed=failed.append if mark_failed is None else mark_failed)
    return result, calls, failed


def test_independent_spec_has_no_skill_metadata_and_returns_actual_prompt_version(monkeypatch):
    monkeypatch.setattr(SkillLoader, "__init__", forbidden)
    result, calls, failed = checked([GOOD])
    assert result.passed and result.attempts == 1 and calls == [()] and not failed
    assert result.prompt_version == "fixture-generation-v1" and result.skill_name is result.skill_version is None
    assert asdict(result)["prompt_version"] == "fixture-generation-v1"


@pytest.mark.parametrize("version", [None, True, 1, "", " ", []])
def test_invalid_prompt_version_rejected_before_generation(version):
    with pytest.raises(ParamError, match="提示词版本"):
        generate_checked(spec(prompt_version=version), forbidden, checks={"nonblank": nonblank}, mark_failed=forbidden)


@pytest.mark.parametrize("first", [{}, {"entries": []}, {"entries": [{"text": " ", "start_ms": 0}]}, DataError("bad JSON")])
def test_independent_decode_structure_and_machine_checks_share_one_retry(first):
    result, calls, failed = checked([first, GOOD])
    assert result.passed and result.attempts == 2 and len(calls) == 2 and calls[1] and not failed
    assert result.prompt_version == "fixture-generation-v1"


def test_two_mixed_failures_mark_once_with_version_without_bad_body():
    result, calls, failed = checked([{}, {"entries": [{"text": " ", "start_ms": 0}]}, GOOD])
    assert not result.passed and result.value is None and result.attempts == 2
    assert len(calls) == 2 and failed == [result] and result.prompt_version == "fixture-generation-v1"


def test_spec_version_snapshot_cannot_be_changed_during_generation():
    declaration = spec(name="workflow-label", version="workflow-v9")

    def generate(errors):
        declaration["prompt_version"] = "replaced"
        declaration["verify"][:] = ["unknown"]
        return {**GOOD, "prompt_version": "model-forged"}

    result = generate_checked(declaration, generate, checks={"nonblank": nonblank}, mark_failed=forbidden)
    assert result.passed and result.prompt_version == "fixture-generation-v1"
    assert result.skill_name is result.skill_version is None


def test_historical_generation_labels_are_not_converted_to_prompt_versions():
    declaration = {"name": "video-notes", "version": "historical-v1", "output_contract": SCHEMA, "verify": []}
    result, _, _ = checked([GOOD], declaration=declaration)
    assert result.passed and (result.skill_name, result.skill_version) == ("video-notes", "historical-v1")
    assert result.prompt_version is None


@pytest.mark.parametrize("exception", [NetworkError("network"), QuotaError("quota"), ParamError("parameter"), BudgetExceeded("budget")])
def test_independent_spec_does_not_add_service_or_budget_retries(exception):
    calls = []

    def generate(errors):
        calls.append(errors)
        raise exception

    with pytest.raises(type(exception)):
        generate_checked(spec(), generate, checks={"nonblank": nonblank}, mark_failed=forbidden)
    assert calls == [()]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "generation.sqlite"
    conn = connect(path)
    init_schema(conn)
    mid = repo.create_material(conn, kind="video", duration_ms=1000)
    repo.add_topic_segments(conn, mid, [(0, 0, 1000, "topic")])
    yield SimpleNamespace(path=path, conn=conn, mid=mid)
    conn.close()


def test_prompt_version_published_only_after_valid_retry_and_survives_reopen(db):
    result, calls, failed = checked([{}, {**GOOD, "prompt_version": "forged"}])
    assert result.passed and len(calls) == 2 and not failed and not repo.list_notes(db.conn, db.mid)
    repo.replace_notes(db.conn, db.mid, [("topic", e["text"], e["start_ms"]) for e in result.value["entries"]],
                       mark_merged=True, prompt_version=result.prompt_version)
    other = connect(db.path)
    try:
        row = ReadTools(other).get_note(db.mid).data["notes"][0]
        assert row["prompt_version"] == "fixture-generation-v1" and row["skill_name"] is row["skill_version"] is None
        assert final_entries(other, db.mid)[1][0]["text"] == GOOD["entries"][0]["text"]
    finally:
        other.close()


def test_repeated_prompt_failure_is_one_visible_marker_without_merge_or_index(db):
    expected = repo.list_topic_segments(db.conn, db.mid)

    def mark_failed(result):
        repo.record_note_failure(db.conn, db.mid, [("topic", 0)], expected_segments=expected, prompt_version=result.prompt_version)

    for _ in range(2):
        result, calls, _ = checked([{}, {}], mark_failed=mark_failed)
        assert not result.passed and len(calls) == 2
    material = repo.get_material(db.conn, db.mid)
    assert material["notes_merged_at"] is material["indexed_at"] is None
    row = ReadTools(db.conn).get_note(db.mid).data["notes"][0]
    assert row["text"] == "[本节未完成]" and row["prompt_version"] == "fixture-generation-v1"
    assert row["skill_name"] is row["skill_version"] is None
    assert len(repo.list_notes(db.conn, db.mid)) == 1 and final_entries(db.conn, db.mid)[1] == []


def test_failure_versions_do_not_overwrite_historical_skill_labels(db):
    expected = repo.list_topic_segments(db.conn, db.mid)
    for _ in range(2):
        repo.record_note_failure(db.conn, db.mid, [("topic", 0)], expected_segments=expected, skill_name="video-notes", skill_version="v1")
        repo.record_note_failure(db.conn, db.mid, [("topic", 0)], expected_segments=expected, prompt_version="fixture-v1")
    rows = repo.list_notes(db.conn, db.mid)
    assert [(r["skill_name"], r["skill_version"], r["prompt_version"]) for r in rows] == [
        ("video-notes", "v1", None), (None, None, "fixture-v1")]


def test_failed_marker_write_rolls_back_without_third_generation(db):
    repo.add_note(db.conn, material_id=db.mid, section="old", text="private stage text", start_ms=0)
    before = repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid)
    expected = repo.list_topic_segments(db.conn, db.mid)
    db.conn.execute("CREATE TRIGGER fail_marker BEFORE INSERT ON notes WHEN NEW.prompt_version IS NOT NULL "
                    "BEGIN SELECT RAISE(ABORT,'marker'); END")
    db.conn.commit()
    calls = []

    def generate(errors):
        calls.append(errors)
        return {}

    def mark_failed(result):
        repo.record_note_failure(db.conn, db.mid, [("topic", 0)], expected_segments=expected, prompt_version=result.prompt_version)

    with pytest.raises(sqlite3.IntegrityError):
        generate_checked(spec(), generate, checks={"nonblank": nonblank}, mark_failed=mark_failed)
    assert len(calls) == 2 and before == (repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid))


def test_failed_final_commit_keeps_previous_body_version_and_completion_state(db):
    repo.replace_notes(db.conn, db.mid, [("old", "old private body", 0)], prompt_version="old-prompt-v1")
    before = repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid)
    db.conn.execute("CREATE TRIGGER fail_note BEFORE INSERT ON notes WHEN NEW.prompt_version='new-prompt-v1' "
                    "BEGIN SELECT RAISE(ABORT,'body'); END")
    db.conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        repo.replace_notes(db.conn, db.mid, [("new", "new validated body", 0)], mark_merged=True, prompt_version="new-prompt-v1")
    assert before == (repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid))


def test_summary_json_temporary_notes_and_resume_preserve_prompt_version(db):
    summary = notes.SegmentSummary("topic", "summary", ["fact"], prompt_version="fixture-segment-v1")
    assert _store_segment_summary(db.conn, db.mid, 0, summary)
    saved = repo.list_topic_segments(db.conn, db.mid)[0]
    assert json.loads(saved["summary_json"])["prompt_version"] == "fixture-segment-v1"
    assert notes._saved_summary(saved) == summary
    assert repo.list_notes(db.conn, db.mid)[0]["prompt_version"] == "fixture-segment-v1"
    with db.conn:
        db.conn.execute("UPDATE materials SET notes_merged_at=1,indexed_at=2 WHERE id=?", (db.mid,))
    with db.conn:
        assert notes._restore_stage_notes(db.conn, db.mid, [saved])
    assert repo.list_notes(db.conn, db.mid)[0]["prompt_version"] == "fixture-segment-v1"
    assert not _store_segment_summary(db.conn, db.mid, 0, notes.SegmentSummary("new", "new", ["new"], prompt_version="new-v2"))
    assert notes._saved_summary(repo.list_topic_segments(db.conn, db.mid)[0]) == summary


@pytest.mark.parametrize("value", [False, 1, "", " ", []])
def test_invalid_saved_summary_prompt_version_does_not_claim_completion(value):
    assert notes._parse_summary(json.dumps({"topic": "topic", "summary": "full", "points": ["fact"], "prompt_version": value})) is None


def test_schema_migration_keeps_old_labels_and_summary_unknown_without_backfill(db):
    db.conn.execute("ALTER TABLE notes DROP COLUMN prompt_version")
    db.conn.execute("INSERT INTO notes(material_id,section,text,start_ms,skill_name,skill_version,created_at) VALUES(?,?,?,?,?,?,?)",
                    (db.mid, "old", "historical fact", 0, "video-notes", "old-v1", 1))
    raw = json.dumps({"topic": "old", "summary": "old full summary", "points": ["old fact"], "skill_name": "video-notes", "skill_version": "old-v1"})
    db.conn.execute("UPDATE topic_segments SET summary_json=? WHERE material_id=?", (raw, db.mid))
    db.conn.execute("UPDATE materials SET notes_merged_at=1,indexed_at=2 WHERE id=?", (db.mid,))
    db.conn.commit()
    before = repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid)
    init_schema(db.conn)
    init_schema(db.conn)
    row = repo.list_notes(db.conn, db.mid)[0]
    assert row.pop("prompt_version") is None and row == before[0][0]
    assert repo.get_material(db.conn, db.mid) == before[1]
    saved = repo.list_topic_segments(db.conn, db.mid)[0]
    assert saved["summary_json"] == raw and notes._saved_summary(saved).prompt_version is None
    assert ReadTools(db.conn).get_note(db.mid).data["notes"][0]["prompt_version"] is None
