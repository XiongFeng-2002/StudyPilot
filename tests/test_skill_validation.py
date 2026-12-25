"""Tests: generators and checks are stubs; SQLite is real."""

from copy import deepcopy
from dataclasses import asdict
import json
import sqlite3

import pytest

from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.kb.entries import final_entries
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.skills.loader import parse_skill
from studypilot.skills.validation import OutputValidator, generate_checked
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.readers import ReadTools


SCHEMA = {"type": "object", "required": ["entries"], "properties": {
    "entries": {"type": "array", "minItems": 1, "items": {"type": "object", "required": ["text"],
        "properties": {"text": {"type": "string", "minLength": 1}}}}}}
GOOD = {"entries": [{"text": "synthetic note", "start_ms": 0}]}


def skill(**overrides):
    return {"name": "test-notes", "version": "v1", "output_contract": deepcopy(SCHEMA),
            "verify": ["locations"], **overrides}


def locations(value):
    for entry in value["entries"]:
        start, page = entry.get("start_ms"), entry.get("page")
        if not ((type(start) is int and start >= 0 and page is None)
                or (type(page) is int and page > 0 and start is None)):
            return "each entry requires a nonnegative timestamp or positive page, not both"
    return None


CHECKS = {"locations": locations}


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected callback")


def run_outputs(outputs):
    iterator, feedback, failed = iter(outputs), [], []

    def generate(errors):
        feedback.append(errors)
        result = next(iterator)
        if isinstance(result, Exception):
            raise result
        return result

    result = generate_checked(skill(), generate, checks=CHECKS, mark_failed=failed.append)
    return result, feedback, failed


def test_first_valid_generation_returns_detached_output_and_version():
    result, feedback, failed = run_outputs([GOOD])
    assert result.passed and result.attempts == 1 and result.value == GOOD and result.value is not GOOD
    assert feedback == [()] and not failed and result.annotation is None
    assert (result.skill_name, result.skill_version) == ("test-notes", "v1")
    assert json.loads(json.dumps(asdict(result)))["value"] == GOOD


@pytest.mark.parametrize("first", [{}, {"entries": []}, {"entries": [{"text": 1}]},
                                 {"entries": [{"text": "ok"}]}, DataError("invalid JSON")])
def test_schema_check_and_decode_failure_share_one_retry(first):
    result, feedback, failed = run_outputs([first, GOOD])
    assert result.passed and result.attempts == 2 and result.value == GOOD
    assert feedback[0] == () and feedback[1] and not failed


@pytest.mark.parametrize("first,second", [({}, {}), ({}, {"entries": [{"text": "missing location"}]}),
    ({"entries": [{"text": "missing location"}]}, DataError("bad JSON")),
    (DataError("bad JSON"), {"entries": []})])
def test_mixed_failures_stop_after_two_and_mark_once_without_bad_value(first, second):
    result, feedback, failed = run_outputs([first, second, GOOD])
    assert not result.passed and result.value is None and result.attempts == 2 and result.errors
    assert len(feedback) == 2 and failed == [result]
    assert result.annotation == "[本节未完成]"


@pytest.mark.parametrize("entry", [{"text": "p", "page": 2}, {"text": "v", "start_ms": 0}])
def test_trusted_location_checker_can_handle_video_and_paper(entry):
    assert not OutputValidator(skill(), CHECKS).errors({"entries": [entry]})


@pytest.mark.parametrize("fields", [{"start_ms": True}, {"start_ms": -1}, {"page": 0}, {"page": False},
                                   {"page": 1, "start_ms": 0}, {"start_ms": 0.5}])
def test_location_check_rejects_invalid_values_without_hardcoding_in_validator(fields):
    assert OutputValidator(skill(), CHECKS).errors({"entries": [{"text": "note", **fields}]})


@pytest.mark.parametrize("contract", [None, "not a schema", {"type": "invalid"}, {"required": "entries"},
                                     {"minimum": float("inf")}, {"properties": {1: {}}}])
def test_invalid_schema_is_rejected_before_generation(contract):
    with pytest.raises(ParamError):
        generate_checked(skill(output_contract=contract), forbidden, checks=CHECKS, mark_failed=forbidden)


@pytest.mark.parametrize("verify", ["locations", ["unknown"], ["locations", "locations"], [1], [" "]])
def test_invalid_check_names_never_execute_generation_or_scripts(verify):
    with pytest.raises(ParamError):
        generate_checked(skill(verify=verify), forbidden, checks=CHECKS, mark_failed=forbidden)


def test_schema_failure_does_not_call_checkers_that_expect_fields():
    errors = OutputValidator(skill(), {"locations": forbidden}).errors({})
    assert errors and "entries" in errors[0]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), (1, 2), {1: "bad key"}, object()])
def test_non_json_outputs_are_validation_failures(value):
    assert OutputValidator(skill(output_contract=True, verify=[]), {}).errors(value)


def test_cyclic_output_is_rejected_without_recursing_forever():
    value = []
    value.append(value)
    assert OutputValidator(skill(output_contract=True, verify=[]), {}).errors(value)


def test_local_schema_references_work():
    contract = {"$defs": {"body": SCHEMA}, "$ref": "#/$defs/body"}
    assert not OutputValidator(skill(output_contract=contract), CHECKS).errors(GOOD)


@pytest.mark.parametrize("reference", ["https://example.invalid/schema.json", "file:///private/schema.json", "#/missing"])
def test_unresolved_references_fail_without_fetching_or_regenerating(monkeypatch, reference):
    monkeypatch.setattr("socket.socket.connect", forbidden)
    monkeypatch.setattr("builtins.open", forbidden)
    calls = []

    def generate(errors):
        calls.append(errors)
        return GOOD

    with pytest.raises(ParamError, match="引用"):
        generate_checked(skill(output_contract={"$ref": reference}), generate, checks=CHECKS, mark_failed=forbidden)
    assert calls == [()]


@pytest.mark.parametrize("exception", [NetworkError("timeout"), QuotaError("quota"), ParamError("bad request"),
                                      BudgetExceeded("budget"), RuntimeError("programming bug")])
def test_service_budget_and_programming_errors_do_not_trigger_validation_retries(exception):
    calls = []

    def generate(errors):
        calls.append(errors)
        raise exception

    with pytest.raises(type(exception)):
        generate_checked(skill(), generate, checks=CHECKS, mark_failed=forbidden)
    assert calls == [()]


@pytest.mark.parametrize("result", [False, True, [], " "])
def test_bad_checker_protocol_stops_without_regeneration(result):
    calls = []

    def generate(errors):
        calls.append(errors)
        return GOOD

    with pytest.raises(ParamError, match="机器检查"):
        generate_checked(skill(), generate, checks={"locations": lambda value: result}, mark_failed=forbidden)
    assert calls == [()]


def test_checker_cannot_mutate_output_or_another_checkers_input():
    def mutate(value):
        value["entries"][0]["start_ms"] = -1
        return None

    result = generate_checked(skill(verify=["mutate", "locations"]), lambda errors: GOOD,
                              checks={**CHECKS, "mutate": mutate}, mark_failed=forbidden)
    assert result.passed and result.value == GOOD


def test_schema_and_check_list_are_snapshots_before_generation():
    original, checks = skill(), dict(CHECKS)

    def generate(errors):
        original["version"] = "v2"
        original["output_contract"]["required"] = ["not_present"]
        original["verify"][:] = ["unknown"]
        checks["locations"] = forbidden
        return GOOD

    result = generate_checked(original, generate, checks=checks, mark_failed=forbidden)
    assert result.passed and result.skill_version == "v1"


def test_exhausted_budget_cannot_trigger_second_generation_or_failure_write(monkeypatch):
    now, calls = [0.0], []
    monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: now[0])

    def generate(errors):
        calls.append(errors)
        now[0] = 2.0
        return {}

    with execution_budget(1.0), pytest.raises(BudgetExceeded):
        generate_checked(skill(), generate, checks=CHECKS, mark_failed=forbidden)
    assert len(calls) == 1


def test_t31_parsed_skill_can_be_used_directly():
    parsed = parse_skill('---\nname: example\ndescription: fixture\napplies_when: test\nversion: v1\n'
                         'output_contract:\n  required: [entries]\nverify: []\n---\nmethod')
    result = generate_checked(parsed, lambda errors: GOOD, checks={}, mark_failed=forbidden)
    assert result.passed and result.attempts == 1


def test_only_successful_retry_is_published_through_existing_note_owner(tmp_path):
    path = tmp_path / "success.sqlite"
    c = connect(path)
    init_schema(c)
    mid = repo.create_material(c, kind="video")
    feedback = []

    def generate(errors):
        feedback.append(errors)
        assert repo.list_notes(c, mid) == []
        return {"entries": [{"text": "BAD_FIRST_RESULT"}]} if len(feedback) == 1 else GOOD

    try:
        result = generate_checked(skill(), generate, checks=CHECKS, mark_failed=forbidden)
        assert result.passed and result.attempts == 2 and len(feedback) == 2
        assert feedback[0] == () and feedback[1] and repo.list_notes(c, mid) == []
        repo.replace_notes(c, mid, [("validated", n["text"], n["start_ms"]) for n in result.value["entries"]],
                           mark_merged=True)
    finally:
        c.close()
    c = connect(path)
    try:
        notes = ReadTools(c).get_note(mid).data["notes"]
        assert [n["text"] for n in notes] == [GOOD["entries"][0]["text"]]
        assert "BAD_FIRST_RESULT" not in json.dumps(notes)
    finally:
        c.close()


def test_exhausted_output_saved_as_existing_marker_readable_after_reopen(tmp_path):
    path = tmp_path / "failure.sqlite"
    c = connect(path)
    init_schema(c)
    mid = repo.create_material(c, kind="video")
    other = repo.create_material(c, kind="video")
    repo.add_note(c, material_id=other, section="unchanged", text="other note", start_ms=0)
    other_before = repo.list_notes(c, other)
    writes, calls = [], []

    def mark_failed(result):
        writes.append(result)
        repo.replace_notes(c, mid, [("test-notes@v1", result.annotation, 0)], mark_merged=True)

    def generate(errors):
        calls.append(errors)
        return {"entries": [{"text": "UNQUALIFIED_BODY"}]}

    try:
        result = generate_checked(skill(), generate, checks=CHECKS, mark_failed=mark_failed)
        assert not result.passed and len(calls) == 2 and writes == [result]
        assert [n["text"] for n in repo.list_notes(c, mid)] == ["[本节未完成]"]
        assert repo.list_notes(c, other) == other_before
    finally:
        c.close()
    c = connect(path)
    try:
        visible = ReadTools(c).get_note(mid).data["notes"]
        assert len(visible) == 1 and visible[0]["text"] == "[本节未完成]"
        assert final_entries(c, mid)[1] == []
        assert "UNQUALIFIED_BODY" not in json.dumps(repo.list_notes(c, mid))
        assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not c.execute("PRAGMA foreign_key_check").fetchall()
    finally:
        c.close()


def test_failure_callback_write_error_rolls_back_and_does_not_regenerate(tmp_path):
    c = connect(tmp_path / "fault.sqlite")
    init_schema(c)
    mid = repo.create_material(c, kind="video")
    repo.add_note(c, material_id=mid, section="old", text="old note", start_ms=0)
    with c:
        c.execute("CREATE TRIGGER fault BEFORE INSERT ON notes WHEN NEW.text='[本节未完成]' "
                  "BEGIN SELECT RAISE(ABORT, 'fault'); END")
    before = repo.list_notes(c, mid), repo.get_material(c, mid)
    calls = []

    def generate(errors):
        calls.append(errors)
        return {}

    def mark_failed(result):
        repo.replace_notes(c, mid, [("failure", result.annotation, 0)], mark_merged=True)

    try:
        with pytest.raises(sqlite3.IntegrityError):
            generate_checked(skill(), generate, checks=CHECKS, mark_failed=mark_failed)
        assert len(calls) == 2 and (repo.list_notes(c, mid), repo.get_material(c, mid)) == before
    finally:
        c.close()
