"""Exercise real fallback owners and persist their results with a local Agent model."""
import json

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import ToolRegistry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, format_replay, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import NetworkError
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.retrieval import rrf
from studypilot.mcp import notes as notes_service
from studypilot.pipeline import notes
from studypilot.pipeline.video import asr, describe, segment
from studypilot.pipeline.pdf.parser import PdfParser
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.tools.contract import ToolParam, ToolResult, ToolSpec
from studypilot.tools.readers import ReadTools
from test_pdf_fallback import fail_primary, pdf_bytes
from test_pdf_mineru import env
from test_paper_notes import ready as paper_ready, stage as paper_stage, Model as PaperModel, local_index, output
from test_retrieval import env as retrieval_env
from test_runtime import Model, tool
from test_ui_materials import app
from test_vector import env as vector_env, seed as vector_seed
from test_video_stages import env as video_env, through


CONFIG = LlmConfig('https://unused.invalid', 'test-only', 'text', 'vlm')


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr('studypilot.net.retry._backoff', lambda *args: 0)


def traced(conn, name, arguments, invoke):
    spec = ToolSpec(name, 'Local fallback check', tuple(ToolParam(k, k) for k in arguments),
                    'Synthetic model decisions, real local owners', 'fallback test')
    registry = ToolRegistry([spec])
    registry.bind(name, lambda **kwargs: invoke())
    task = 'fallback-' + name
    runtime = AgentRuntime(TaskContext(task, 'Check fallback'), registry, CONFIG,
        model=Model(tool(name, **arguments)), on_event=TraceRecorder(conn, task))
    state = runtime.step()
    result = state.history[-1].result
    row = read_traces(conn, task)[-1]
    assert row['result']['outcome'] == result.outcome.value
    assert row['result']['reason']['text'] == result.reason
    assert result.reason in format_replay([row])
    return result


def test_asr_partial_failure_is_traceable_and_resume_keeps_successful_slices(video_env, monkeypatch):
    e = video_env
    original = asr.transcribe

    def partial(path, **kwargs):
        if path.stem == 'clip_1200000':
            raise NetworkError('ASR offline', step='asr.transcribe', service='ASR')
        return original(path, **kwargs)

    monkeypatch.setattr(asr, 'transcribe', partial)
    result = traced(e.conn, 'transcribe_video', {'material_id': e.mid},
                    lambda: e.service.execute('transcribe_video', e.mid))
    assert result.outcome.value == 'incomplete'
    assert '1200000-2400000ms' in result.reason and 'ASR offline' in result.reason
    assert repo.get_material(e.conn, e.mid)['transcribed_at'] is None
    assert repo.list_topic_segments(e.conn, e.mid) == []
    with connect(e.db) as other:
        assert 'ASR offline' in format_replay(read_traces(other, 'fallback-transcribe_video'))
    monkeypatch.setattr(asr, 'transcribe', original)
    assert e.service.execute('transcribe_video', e.mid).is_ok
    assert e.counts['audio'] == 1 and e.counts['asr'] == 2


@pytest.mark.parametrize('write_failure', [False, True])
def test_asr_stops_new_batches_but_saves_already_completed_siblings(video_env, monkeypatch, write_failure):
    e = video_env
    original = asr.transcribe
    calls = []

    def partial(path, **kwargs):
        calls.append(path.stem)
        if not write_failure and path.stem in ('clip_0', 'clip_1200000'):
            raise NetworkError('offline')
        return original(path, **kwargs)

    if write_failure:
        e.conn.execute("CREATE TRIGGER fail_first_slices BEFORE INSERT ON transcript_segments WHEN NEW.start_ms<2400000 "
                       "BEGIN SELECT RAISE(ABORT,'slice storage failed'); END")
        e.conn.commit()
    monkeypatch.setattr(asr, 'transcribe', partial)
    stats = asr.transcribe_material(e.video, config=e.service.asr_config, conn=e.conn,
        material_id=e.mid, duration_ms=4800000, max_concurrency=3, finalize_material=False)
    assert stats.failed == 2 and stats.completed == 1 and len(stats.errors) == 2
    assert len(calls) == 3 and 'clip_3600000' not in calls
    assert repo.list_transcript_segments(e.conn, e.mid)[0]['start_ms'] == 2400000
    assert all('音频片 ' in error for error in stats.errors)


def test_vlm_failure_is_saved_once_then_summary_uses_subtitles(video_env, monkeypatch):
    e = video_env
    through(e, 'segment_video')
    from studypilot.pipeline import stages
    monkeypatch.setattr(stages, 'describe_frame_groups', describe.describe_frame_groups)

    class Offline:
        calls = []

        def invoke(self, *args, **kwargs):
            self.calls.append(kwargs)
            raise NetworkError('VLM offline')

    monkeypatch.setattr(describe, 'LLMClient', lambda *args, **kwargs: Offline())
    result = traced(e.conn, 'describe_video', {'material_id': e.mid},
                    lambda: e.service.execute('describe_video', e.mid))
    assert result.outcome.value == 'degraded' and result.data['stage_complete']
    assert len(Offline.calls) == 4
    assert all(g['description'] == '[缺画面]' for g in repo.list_frame_groups(e.conn, e.mid))
    assert e.service.execute('describe_video', e.mid).outcome.value == 'degraded'
    assert len(Offline.calls) == 4
    assert e.service.execute('generate_video_notes', e.mid).outcome.value == 'degraded'
    saved = ReadTools(e.conn).get_note(e.mid)
    assert '缺画面' in saved.reason and any(n['text'] == '[画面缺失]' for n in saved.data['notes'])


def test_even_segmentation_remains_visible_after_final_notes_and_reopen(video_env, monkeypatch):
    e = video_env
    through(e, 'transcribe_video')
    calls = []

    class Invalid:
        def invoke(self, *args, **kwargs):
            calls.append(args)
            return 'invalid segmentation'

    monkeypatch.setattr(segment, '_segment_with_retry', original_segment_with_retry)
    monkeypatch.setattr(segment, 'LLMClient', lambda *args, **kwargs: Invalid())
    result = traced(e.conn, 'segment_video', {'material_id': e.mid},
                    lambda: e.service.execute('segment_video', e.mid))
    assert result.outcome.value == 'degraded' and len(calls) == 2
    assert e.service.execute('segment_video', e.mid).outcome.value == 'degraded' and len(calls) == 2
    assert e.service.execute('describe_video', e.mid).data['stage_complete']
    assert e.service.execute('generate_video_notes', e.mid).outcome.value == 'degraded'
    with connect(e.db) as other:
        note = ReadTools(other, track_access=False).get_note(e.mid)
        assert note.data['final_note_ready'] and note.data['segmentation_degraded']
        assert '等分降级' in note.reason
    at = app(e.db)
    assert not at.exception and any('等分降级' in w.value for w in at.warning)


original_segment_with_retry = segment._segment_with_retry


@pytest.mark.parametrize('phase', ['summary', 'merge'])
def test_video_generation_network_failure_marks_missing_without_losing_completed_summaries(video_env, monkeypatch, phase):
    e = video_env
    through(e, 'describe_video')
    from studypilot.pipeline import stages

    class Offline:
        calls = []

        def invoke(self, *args, **kwargs):
            self.calls.append(kwargs)
            raise NetworkError('generation offline')

    monkeypatch.setattr(notes, 'LLMClient', lambda *args, **kwargs: Offline())
    if phase == 'summary':
        monkeypatch.setattr(stages, 'summarize_segment', notes.summarize_segment)
    result = traced(e.conn, 'generate_video_notes', {'material_id': e.mid},
                    lambda: e.service.execute('generate_video_notes', e.mid))
    assert not result.data['stage_complete'] and not e.counts['index']
    note = ReadTools(e.conn).get_note(e.mid)
    assert any(n['text'] == '[本节未完成]' for n in note.data['notes'])
    if phase == 'merge':
        assert result.outcome.value == 'incomplete' and len(Offline.calls) == 2
        summaries = [s['summary_json'] for s in repo.list_topic_segments(e.conn, e.mid)]
        assert all(summaries) and repo.get_material(e.conn, e.mid)['notes_merged_at'] is None
        assert not any(n['text'] != '[本节未完成]' for n in note.data['notes'])
        assert e.service.execute('generate_video_notes', e.mid).outcome.value == 'incomplete'
        assert len([n for n in repo.list_notes(e.conn, e.mid) if n['text'] == '[本节未完成]']) == 2
        assert summaries == [s['summary_json'] for s in repo.list_topic_segments(e.conn, e.mid)]
    else:
        assert result.outcome.value == 'degraded' and len(Offline.calls) == 4
        assert len(note.data['missing_segments']) == 2


@pytest.mark.parametrize('phase', ['draft', 'merge'])
def test_paper_network_failure_keeps_drafts_and_idempotent_page_markers(paper_ready, monkeypatch, phase):
    e = paper_ready
    values = [NetworkError('paper offline')] * 2
    if phase == 'merge':
        values = [output(0), output(0)] + values
    model = PaperModel(*values)
    runner = paper_stage(e, model, local_index)
    result = traced(e.conn, 'generate_paper_notes', {'material_id': e.mid},
                    lambda: runner.execute('generate_paper_notes', e.mid))
    assert result.outcome.value == 'incomplete' and 'paper offline' in result.reason
    saved = ReadTools(e.conn).get_note(e.mid)
    assert saved.data['notes'] and all(n['text'] == '[本节未完成]' for n in saved.data['notes'])
    assert repo.get_material(e.conn, e.mid)['notes_merged_at'] is None
    if phase == 'merge':
        cache = (e.directory / 'notes.json').read_text('utf-8')
        assert all(b['entries'] for b in json.loads(cache)['batches'])
        runner.model = PaperModel(NetworkError('paper offline'), NetworkError('paper offline'))
        assert runner.execute('generate_paper_notes', e.mid).outcome.value == 'incomplete'
        assert (e.directory / 'notes.json').read_text('utf-8') == cache
        assert len(ReadTools(e.conn).get_note(e.mid).data['notes']) == len(saved.data['notes'])


def test_vector_index_failure_preserves_notes_bm25_and_repairs_once(vector_env, monkeypatch):
    e = vector_env
    mid = vector_seed(e.conn)
    before = repo.list_notes(e.conn, mid)
    e.client.fault = lambda _: (_ for _ in ()).throw(NetworkError('embedding offline'))
    monkeypatch.setattr(notes_service, 'VectorIndex', lambda conn: e.index)
    result = traced(e.conn, 'ensure_indexes', {'material_id': mid}, lambda: notes_service.index_material(e.db, mid))
    assert result.outcome.value == 'degraded' and result.data['bm25_index_complete']
    assert not result.data['vector_index_complete'] and repo.get_material(e.conn, mid)['indexed_at'] is None
    assert repo.list_notes(e.conn, mid) == before and Bm25Index(e.conn).query('完整条目', material_id=mid)
    e.client.fault = None
    assert notes_service.index_material(e.db, mid).is_ok
    count = len(e.client.calls)
    assert notes_service.index_material(e.db, mid).is_ok and len(e.client.calls) == count
    assert e.index.collection.count() == len(before)


@pytest.mark.parametrize('failure', ['embedding', 'rerank'])
def test_query_fallback_preserves_expected_order_and_durable_trace(retrieval_env, failure):
    e = retrieval_env
    if failure == 'embedding':
        e.client.embedding_errors = [NetworkError('query offline')] * 2
    else:
        e.client.rerank_errors = [NetworkError('rerank offline')] * 2
    result = traced(e.conn, 'search_notes', {'question': 'position'}, lambda: e.retriever.query('position'))
    expected = e.lexical.rows if failure == 'embedding' else rrf(e.semantic.rows, e.lexical.rows, limit=5)
    assert result.outcome.value == 'degraded' and result.data['found']
    assert [r['id'] for r in result.data['matches']] == [r['id'] for r in expected]
    assert result.data['ordering'] == ('bm25' if failure == 'embedding' else 'rrf')
    with connect(e.db) as other:
        assert result.reason in format_replay(read_traces(other, 'fallback-search_notes'))


def test_pdf_parser_fallback_warning_survives_reopen_and_source_reads(env):
    e = env
    e.source.write_bytes(pdf_bytes('Source page one', 'Source page two'))
    parser = PdfParser(fail_primary(NetworkError('MinerU offline', step='pdf.http')))
    result = traced(e.conn, 'parse_document', {'material_id': e.mid}, lambda: parser.parse(e.db, e.mid))
    assert result.outcome.value == 'degraded' and result.data['pdf_parse']['backend'] == 'pdfplumber'
    e.source.unlink()
    assert parser.parse(e.db, e.mid).to_dict() == result.to_dict()
    with connect(e.db) as other:
        raw = ReadTools(other).read_source(e.mid, page=1)
        assert raw.outcome.value == 'degraded' and raw.data['text'] == 'Source page one'


def test_agent_model_failure_is_visible_and_keeps_prior_result(video_env):
    e = video_env
    reads = ReadTools(e.conn)
    registry = ToolRegistry([ToolSpec('get_note', 'Read', (ToolParam('material_id', 'ID'),), 'Read only', 'Read')])
    registry.bind('get_note', reads.get_note)
    model = Model(tool('get_note', material_id=e.mid), NetworkError('Agent offline'), NetworkError('Agent offline'))
    runtime = AgentRuntime(TaskContext('failed-agent', 'Read notes'), registry, CONFIG,
                           model=model, on_event=TraceRecorder(e.conn, 'failed-agent'))
    first = runtime.step()
    failed = runtime.step()
    assert failed.status is RuntimeStatus.FAILED and failed.answer and 'Agent offline' in failed.error
    assert failed.history == first.history and len(model.calls) == 3
    rows = read_traces(e.conn, 'failed-agent')
    assert len(rows) == 2 and rows[-1]['status'] == 'failed' and 'Agent offline' in format_replay(rows)
