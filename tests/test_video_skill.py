"""Tests: real Skill/SQLite/Chroma, synthetic model and embedding responses."""

from copy import deepcopy
import hashlib
import json
import sqlite3
import socket
from types import SimpleNamespace

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.config import IndexConfig, KbConfig, LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.entries import final_entries
from studypilot.kb.vector import VectorIndex
from studypilot.net.budget import BudgetExceeded
from studypilot.pipeline import notes
from studypilot.pipeline.video import orchestrate as orch
from studypilot.pipeline.video.segment import TopicSegment
from studypilot.skills.loader import SkillLoader
from studypilot.skills.video import checked_video_output, video_generation, video_skill
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.readers import ReadTools


CONFIG = LlmConfig('http://unused.local/v1', 'test-only', 'text', 'vision')
SUMMARY = {'topic': 'intro', 'summary': 'The speaker introduces photosynthesis.',
           'points': ['Photosynthesis converts light energy into chemical energy.']}
MERGED = [{'section': 'intro', 'items': [{'text': SUMMARY['points'][0], 'seg_index': 0}]}]


def forbidden(*args, **kwargs):
    raise AssertionError('Unexpected callback or external request')


def model(monkeypatch, outputs):
    responses, calls = iter(outputs), []

    def invoke(messages, **kwargs):
        calls.append({'messages': deepcopy(messages), **kwargs})
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, str) else json.dumps(value)

    monkeypatch.setattr(notes, 'LLMClient', lambda *a, **kw: SimpleNamespace(invoke=invoke))
    monkeypatch.setattr('socket.socket.connect', forbidden)
    monkeypatch.setattr('studypilot.net.retry.time.sleep', lambda seconds: None)
    return calls


@pytest.fixture
def db(tmp_path):
    path = tmp_path / 'video.sqlite'
    c = connect(path)
    init_schema(c)
    mid = repo.create_material(c, kind='video', duration_ms=10000)
    segment = TopicSegment(0, 10000, 'intro')
    repo.add_topic_segments(c, mid, [(0, 0, 10000, 'intro')])
    repo.add_transcript_segment(c, material_id=mid, start_ms=0, end_ms=10000, text='intro transcript')
    try:
        yield SimpleNamespace(path=path, conn=c, mid=mid, segment=segment)
    finally:
        c.close()


def save_summary(db, summary=None):
    summary = summary or notes.SegmentSummary(**SUMMARY)
    assert orch._store_segment_summary(db.conn, db.mid, 0, summary)


def test_operation_skill_is_discoverable_but_generation_uses_independent_prompts(monkeypatch, db):
    loader = SkillLoader()
    registry = default_registry(skill_loader=loader)
    assert any(s['name'] == 'video-notes' for s in registry.skill_metadata)
    loaded = registry.invoke('load_skill', {'name': 'video-notes'})
    assert loaded.is_ok and loaded.data['version'] == 'v9'
    assert 'output_contract' not in loader.get('video-notes')
    assert 'verify' not in loader.get('video-notes')
    generation = video_generation('segment')
    generation['prompt_version'] = 'fixture-summary-v2'
    generation['prompt'] += '\nVIDEO_GENERATION_SENTINEL'
    calls = model(monkeypatch, [SUMMARY, MERGED])
    result = notes.summarize_segment('intro transcript', ['blue jersey'], CONFIG, generation=generation)
    save_summary(db, result)
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 2
    for call in calls:
        assert loaded.data['content'] not in call['messages'][0]['content']
        assert '字幕与画面描述冲突时以字幕为准' in call['messages'][0]['content']
    assert 'VIDEO_GENERATION_SENTINEL' in calls[0]['messages'][0]['content']
    assert 'VIDEO_GENERATION_SENTINEL' not in calls[1]['messages'][0]['content']
    assert result.skill_version is None and result.prompt_version == 'fixture-summary-v2'
    assert json.loads(repo.list_topic_segments(db.conn, db.mid)[0]['summary_json'])['prompt_version'] == 'fixture-summary-v2'
    assert {(n['skill_name'], n['skill_version'], n['prompt_version']) for n in repo.list_notes(db.conn, db.mid)} == {(None, None, 'video-merge-v1')}


@pytest.mark.parametrize('bad', [{}, {'topic': 't', 'summary': 's', 'points': []},
    {'topic': ' ', 'summary': 's', 'points': ['p']}, {'topic': 't', 'summary': ' ', 'points': ['p']},
    {'topic': 't', 'summary': 's', 'points': [' ']},
    {'topic': 't', 'summary': 's', 'points': ['[本节未完成]']}, MERGED])
def test_summary_structure_and_checks_share_one_retry(monkeypatch, bad):
    calls = model(monkeypatch, [bad, SUMMARY])
    result = notes.summarize_segment('transcript', [], CONFIG)
    assert result is not None and result.prompt_version == 'video-segment-v1' and result.skill_name is None and len(calls) == 2
    assert '上次产出未通过校验' not in calls[0]['messages'][0]['content']
    assert '上次产出未通过校验' in calls[1]['messages'][0]['content']


@pytest.mark.parametrize('bad', [True, 0.5, 0.0, '0', -1, 1])
def test_merge_rejects_invalid_source_even_if_json_schema_accepts_integral_float(monkeypatch, db, bad):
    save_summary(db)
    invalid = deepcopy(MERGED)
    invalid[0]['items'][0]['seg_index'] = bad
    calls = model(monkeypatch, [invalid, MERGED])
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 2
    assert repo.list_notes(db.conn, db.mid)[0]['start_ms'] == 0


@pytest.mark.parametrize('bad', [SUMMARY, [], [{'section': ' ', 'items': MERGED[0]['items']}],
    [{'section': 's', 'items': []}], [{'section': 's', 'items': [{'text': ' ', 'seg_index': 0}]}],
    [{'section': 's', 'items': [{'text': '[画面缺失]', 'seg_index': 0}]}],
    [{'section': 's', 'items': [{'text': 'missing source'}]}]])
def test_merge_shape_and_required_content_are_checked(monkeypatch, db, bad):
    save_summary(db)
    calls = model(monkeypatch, [bad, MERGED])
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 2 and repo.get_material(db.conn, db.mid)['notes_merged_at'] is not None


def test_mixed_parse_check_failures_share_two_attempts_and_failure_callback_once(monkeypatch):
    calls = model(monkeypatch, ['not JSON', {'topic': 't', 'summary': ' ', 'points': ['p']}, SUMMARY])
    failed = []
    assert notes.summarize_segment('transcript', [], CONFIG, mark_failed=failed.append) is None
    assert len(calls) == 2 and len(failed) == 1
    assert failed[0].value is None and failed[0].annotation == '[本节未完成]'


def test_model_cannot_assign_its_own_provenance(monkeypatch):
    model(monkeypatch, [{**SUMMARY, 'skill_name': 'forged', 'skill_version': 'forged'}])
    result = notes.summarize_segment('transcript', [], CONFIG)
    assert (result.skill_name, result.skill_version, result.prompt_version) == (None, None, 'video-segment-v1')


def test_network_retry_budget_is_not_multiplied_by_content_loop(monkeypatch):
    calls = model(monkeypatch, [NetworkError('timeout'), {}, NetworkError('timeout'), SUMMARY])
    assert notes.summarize_segment('transcript', [], CONFIG) is not None
    assert len(calls) == 4
    calls = model(monkeypatch, [NetworkError('timeout'), NetworkError('timeout'), SUMMARY])
    assert notes.summarize_segment('transcript', [], CONFIG) is None
    assert len(calls) == 2


@pytest.mark.parametrize('stage', ['segment', 'merge'])
def test_budget_error_does_not_regenerate_or_save_content_failure(monkeypatch, db, stage):
    calls = model(monkeypatch, [BudgetExceeded('stop')])
    if stage == 'merge':
        save_summary(db)
        before = repo.list_notes(db.conn, db.mid)
        with pytest.raises(BudgetExceeded):
            notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
        assert repo.list_notes(db.conn, db.mid) == before
    else:
        with pytest.raises(BudgetExceeded):
            notes.summarize_segment('transcript', [], CONFIG, mark_failed=forbidden)
    assert len(calls) == 1


def test_failed_merge_is_visible_without_publishing_stage_body_and_can_resume(monkeypatch, db):
    save_summary(db)
    before = repo.list_topic_segments(db.conn, db.mid)
    calls = model(monkeypatch, ['invalid', {}, 'invalid', {}])
    for _ in range(2):
        with pytest.raises(DataError):
            notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 4
    assert repo.list_topic_segments(db.conn, db.mid) == before
    assert repo.get_material(db.conn, db.mid)['notes_merged_at'] is None
    reopened = connect(db.path)
    try:
        result = ReadTools(reopened).get_note(db.mid)
        assert not result.is_ok and not result.data['final_note_ready']
        assert [n['text'] for n in result.data['notes']] == ['[本节未完成]']
        assert result.data['notes'][0]['prompt_version'] == 'video-merge-v1'
        assert result.data['notes'][0]['skill_version'] is None
        assert final_entries(reopened, db.mid) == (None, [])
    finally:
        reopened.close()
    model(monkeypatch, [MERGED])
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert [n['text'] for n in ReadTools(db.conn).get_note(db.mid).data['notes']] == [MERGED[0]['items'][0]['text']]
    assert repo.list_topic_segments(db.conn, db.mid) == before


def test_failure_marker_write_rolls_back_and_does_not_generate_again(monkeypatch, db):
    save_summary(db)
    before = repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid)
    with db.conn:
        db.conn.execute("CREATE TRIGGER fault BEFORE INSERT ON notes WHEN NEW.text='[本节未完成]' "
                        "BEGIN SELECT RAISE(ABORT, 'fault'); END")
    calls = model(monkeypatch, ['invalid', {}])
    with pytest.raises(sqlite3.IntegrityError):
        notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 2
    assert (repo.list_notes(db.conn, db.mid), repo.get_material(db.conn, db.mid)) == before


def test_failed_segment_uses_owner_marker_and_reuses_descriptions_on_resume(monkeypatch, db):
    repo.add_frame_group(db.conn, material_id=db.mid, segment_index=0, group_index=0,
                         start_ms=0, end_ms=4000, description='cached description')
    groups = repo.list_frame_groups(db.conn, db.mid)
    monkeypatch.setattr(orch, 'extract_frames_for_segment', lambda *a, **kw: None)
    monkeypatch.setattr(orch, 'describe_frame_groups', lambda *a, **kw: None)
    calls = model(monkeypatch, ['invalid', {}, SUMMARY])
    assert orch.orchestrate_segments('unused', db.path, db.mid, [db.segment], CONFIG).failed == 1
    assert repo.list_topic_segments(db.conn, db.mid)[0]['summary_json'] is None
    assert [n['text'] for n in ReadTools(db.conn).get_note(db.mid).data['notes']] == ['[本节未完成]']
    assert orch.orchestrate_segments('unused', db.path, db.mid, [db.segment], CONFIG).done == 1
    assert len(calls) == 3 and repo.list_frame_groups(db.conn, db.mid) == groups
    assert all(n['text'] != '[本节未完成]' and n['prompt_version'] == 'video-segment-v1' and n['skill_version'] is None
               for n in repo.list_notes(db.conn, db.mid))


def test_other_segment_completion_does_not_prevent_owned_failure_marker(db):
    repo.add_topic_segments(db.conn, db.mid, [(1, 10000, 20000, 'Serbia')])
    own = repo.list_topic_segments(db.conn, db.mid)[0]
    orch._store_segment_summary(db.conn, db.mid, 1, notes.SegmentSummary('Serbia', 'summary', ['point']))
    repo.record_note_failure(db.conn, db.mid, [('intro', 0)], skill_name='video-notes',
                             skill_version='v1', expected_segments=[own])
    assert any(n['text'] == '[本节未完成]' for n in repo.list_notes(db.conn, db.mid))


def test_legacy_summary_and_notes_are_not_relabelled_or_automatically_rebuilt(monkeypatch, db):
    save_summary(db)
    repo.replace_notes(db.conn, db.mid, [('legacy', 'legacy final', 0)], mark_merged=True)
    old = repo.list_notes(db.conn, db.mid), repo.list_topic_segments(db.conn, db.mid)
    monkeypatch.setattr(notes, 'LLMClient', forbidden)
    init_schema(db.conn)
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert old == (repo.list_notes(db.conn, db.mid), repo.list_topic_segments(db.conn, db.mid))
    assert ReadTools(db.conn).get_note(db.mid).data['notes'][0]['skill_version'] is None


def test_validated_output_reaches_real_sqlite_chroma_and_bm25(monkeypatch, db, tmp_path, chroma_server):
    connect_socket = socket.socket.connect
    calls = model(monkeypatch, [SUMMARY, MERGED])

    def local_chroma_only(sock, address):
        if address != (chroma_server.host, chroma_server.port):
            forbidden()
        return connect_socket(sock, address)

    monkeypatch.setattr('socket.socket.connect', local_chroma_only)
    summary = notes.summarize_segment('intro transcript', [], CONFIG)
    save_summary(db, summary)
    assert final_entries(db.conn, db.mid) == (None, [])
    notes.merge_notes(db.conn, db.mid, [db.segment], CONFIG)
    assert len(calls) == 2
    db.conn.close()
    db.conn = connect(db.path)
    embeddings = []

    def vector(text):
        return [float(b + 1) for b in hashlib.sha256(text.encode()).digest()[:8]]

    def embed(texts, **kwargs):
        embeddings.extend(texts)
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vector(t)) for i, t in enumerate(texts)])

    index = VectorIndex(db.conn, config=KbConfig('http://unused.local', 'test', 'fixture', 'fixture'),
                        settings=chroma_server, client=SimpleNamespace(_embeddings=embed))
    assert index.rebuild(db.mid)['vector_index_complete']
    text = MERGED[0]['items'][0]['text']
    assert embeddings == [text]
    hits = index.query(vector(text), material_id=db.mid, limit=1)
    visible = ReadTools(db.conn).get_note(db.mid).data['notes']
    assert hits[0]['id'] == visible[0]['note_id'] and hits[0]['start_ms'] == 0
    assert (visible[0]['skill_name'], visible[0]['skill_version'], visible[0]['prompt_version']) == (None, None, 'video-merge-v1')
    assert Bm25Index(db.conn).rebuild(db.mid)['bm25_index_complete']
    assert Bm25Index(db.conn).query('intro', material_id=db.mid)[0]['id'] == hits[0]['id']


@pytest.mark.parametrize('stage', ['segment', 'merge'])
def test_invalid_skill_rule_is_rejected_without_generation(stage):
    generation = video_generation(stage)
    generation['verify'] = ['unregistered']
    with pytest.raises(ParamError):
        checked_video_output(generation, stage, forbidden, forbidden, starts=(0,))
