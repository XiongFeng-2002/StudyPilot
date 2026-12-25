"""Material identity, scoped discovery and compact model-facing catalogs; no services."""
from copy import deepcopy
import json

import pytest

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.config import ContextConfig, LlmConfig
from studypilot.storage import repository as repo
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_note_context import sections
from test_readers import conn, invoke, seed
from test_runtime import Model, reply, tool


def test_material_id_is_filtered_before_limit_and_only_target_is_touched(conn, monkeypatch):
    target = seed(conn, activity=10)
    other = seed(conn, activity=100)
    monkeypatch.setattr('studypilot.tools.readers.time.time', lambda: 1000)
    result = invoke(conn, 'list_materials', material_id=target, limit=1)
    assert result.is_ok and not result.data['has_more']
    assert [m['id'] for m in result.data['materials']] == [target]
    assert repo.get_material(conn, target)['last_active_at'] == 1000
    assert repo.get_material(conn, other)['last_active_at'] == 100


@pytest.mark.parametrize('value', [0, -1, True, '1', 1.5, []])
def test_invalid_scoped_material_id_does_not_touch_any_material(conn, value):
    mid = seed(conn)
    assert not invoke(conn, 'list_materials', material_id=value).is_ok
    assert repo.get_material(conn, mid)['last_active_at'] == 10


@pytest.mark.parametrize('filters', [{'status': 'done'}, {'active_after': 11}, {'active_before': 9}])
def test_scoped_material_query_intersects_other_filters(conn, filters):
    mid = seed(conn, activity=10)
    result = invoke(conn, 'list_materials', material_id=mid, **filters)
    assert result.is_ok and result.data == {'materials': [], 'has_more': False}
    assert repo.get_material(conn, mid)['last_active_at'] == 10


def test_missing_deleted_and_unscoped_queries_keep_their_original_meaning(conn):
    first, second = seed(conn), seed(conn)
    deleted = seed(conn, status='deleted')
    reads = ReadTools(conn)
    for mid in (deleted, 999):
        assert reads.list_materials(material_id=mid).data == {'materials': [], 'has_more': False}
    assert [m['id'] for m in reads.list_materials().data['materials']] == [second, first]
    assert repo.get_material(conn, deleted)['last_active_at'] == 10


def test_limit_reports_more_but_does_not_touch_the_lookahead_row(conn, monkeypatch):
    old, newest = seed(conn, activity=10), seed(conn, activity=20)
    monkeypatch.setattr('studypilot.tools.readers.time.time', lambda: 1000)
    result = ReadTools(conn).list_materials(limit=1)
    assert result.data['has_more'] and result.data['materials'][0]['id'] == newest
    assert repo.get_material(conn, old)['last_active_at'] == 10


@pytest.mark.parametrize('kind', ['pdf', 'video'])
@pytest.mark.parametrize('merged', [False, True])
def test_note_identity_comes_from_target_record_even_when_unmerged(conn, kind, merged):
    mid = seed(conn, kind=kind, merged=merged)
    other = seed(conn, kind=kind, merged=True)
    result = ReadTools(conn).get_note(mid)
    assert {k: result.data[k] for k in ('material_id', 'title', 'kind')} == {
        'material_id': mid, 'title': f'material-{kind}', 'kind': kind}
    assert result.data['final_note_ready'] is merged
    assert all(n['material_id'] != other for n in result.data['notes'])
    _, history = sections(render_context('读取指定材料', default_registry(), history=[
        ToolObservation(1, 'get_note', result, {'material_id': mid})]))
    view = json.loads(history[0]['data']['text'])
    assert view['title'] == f'material-{kind}' and view['kind'] == kind
    if not merged:
        assert view['sections'] == []


def test_unnamed_missing_and_deleted_materials_do_not_borrow_another_title(conn):
    mid = seed(conn, merged=True)
    seed(conn, merged=True)
    conn.execute('UPDATE materials SET title=NULL WHERE id=?', (mid,))
    conn.commit()
    assert ReadTools(conn).get_note(mid).data['title'] is None
    for target in (999, seed(conn, status='deleted', merged=True)):
        data = ReadTools(conn).get_note(target).data
        assert data['material_id'] == target and 'title' not in data


def catalog():
    return {'has_more': True, 'materials': [
        {'id': 8, 'title': '教学材料乙', 'kind': 'pdf', 'status': 'done', 'last_active_at': 20,
         'final_note_ready': True, 'bm25_index_complete': True, 'vector_index_complete': False,
         'pdf_parse': {'stage_complete': True, 'page_count': 800, 'figures_total': 4,
                       'degraded': True, 'warning': '部分图表缺失', 'missing_figures': list(range(4)),
                       'paper_notes': {'batches_total': 200, 'batches_complete': 199, 'coverage_complete': False,
                                       'coverage': [{'page': i, 'complete': True} for i in range(800)],
                                       'missing_pages': [800]}}},
        {'id': 7, 'title': '教学材料甲', 'kind': 'video', 'status': 'ready', 'duration_ms': 90000,
         'video_stages': {'transcript_complete': True, 'plan_ready': True, 'visual_complete': False,
                          'visual_segments_complete': 1, 'segments_total': 2, 'summaries_complete': 0},
         'notes_merged_at': None, 'indexed_at': None}]}


def render_catalog(history, config=ContextConfig()):
    return sections(render_context('检查材料', default_registry(), history=history, config=config))[1]


def test_current_catalog_keeps_all_identities_and_stage_summaries_not_manifests():
    data = catalog()
    original = deepcopy(data)
    observation = ToolObservation(1, 'list_materials', ToolResult.ok(data))
    preview = render_catalog([observation], ContextConfig(6, 40))[0]['data']
    assert not preview['truncated']
    view = json.loads(preview['text'])
    assert [(m['id'], m['title'], m['kind']) for m in view['materials']] == [
        (8, '教学材料乙', 'pdf'), (7, '教学材料甲', 'video')]
    assert view['has_more'] is True
    paper = view['materials'][0]['pdf_parse']
    assert paper['page_count'] == 800 and paper['degraded'] and paper['warning'] == '部分图表缺失'
    assert paper['paper_notes'] == {'batches_total': 200, 'batches_complete': 199, 'coverage_complete': False}
    assert 'coverage' not in preview['text'].replace('coverage_complete', '')
    assert 'missing_pages' not in preview['text'] and 'missing_figures' not in paper
    assert view['materials'][1]['video_stages'] == data['materials'][1]['video_stages']
    assert 'notes_merged_at' not in preview['text'] and 'indexed_at' not in preview['text']
    assert data == original and observation.result.data == original


def test_unparsed_pdf_keeps_unknown_state_instead_of_fabricating_completion():
    data = {'materials': [{'id': 7, 'title': None, 'kind': 'pdf', 'pdf_parse': None}]}
    view = json.loads(render_catalog([ToolObservation(1, 'list_materials', ToolResult.ok(data))])[0]['data']['text'])
    assert view == data


@pytest.mark.parametrize('feedback', ['reply_validation', 'model_output'])
def test_catalog_remains_usable_during_correction(feedback):
    preview = render_catalog([ToolObservation(1, 'list_materials', ToolResult.ok(catalog())),
        ToolObservation(2, feedback, ToolResult.incomplete('需要纠正'))], ContextConfig(6, 40))[0]['data']
    assert not preview['truncated'] and '教学材料甲' in preview['text']


def test_old_catalog_is_still_a_preview_after_another_tool():
    history = [ToolObservation(1, 'list_materials', ToolResult.ok(catalog())),
               ToolObservation(2, 'get_note', ToolResult.ok({'notes': []}))]
    preview = render_catalog(history, ContextConfig(6, 40))[0]['data']
    assert preview['truncated'] and len(preview['text']) == 40


@pytest.mark.parametrize('config', [ContextConfig(0, 2000), ContextConfig(6, 0)])
def test_catalog_preserves_explicit_zero_limits(config):
    history = render_catalog([ToolObservation(1, 'list_materials', ToolResult.ok(catalog()))], config)
    if not config.history_turns:
        assert history == []
    else:
        assert history[0]['data'] == {'text': '', 'truncated': True}


def test_runtime_scoped_lookup_and_note_delivery_keep_target_identity(conn):
    target, other = seed(conn, kind='pdf', merged=True), seed(conn, kind='pdf', merged=True, activity=100)
    conn.execute('UPDATE materials SET title=? WHERE id=?', ('明确目标论文', target))
    conn.execute('UPDATE materials SET title=? WHERE id=?', ('不相关论文', other))
    conn.commit()

    def deliver(messages):
        assert '不相关论文' not in messages[1]['content']
        _, history = sections(messages[1]['content'])
        listed, note = [json.loads(o['data']['text']) for o in history]
        assert [m['id'] for m in listed['materials']] == [target]
        assert note['material_id'] == target and note['title'] == '明确目标论文' and note['kind'] == 'pdf'
        item = note['sections'][0]['items'][0]
        return reply(note['title'] + '：' + item['text'] + ' ' + item['label'])

    model = Model(tool('list_materials', material_id=target), tool('get_note', material_id=target), deliver)
    runtime = AgentRuntime(TaskContext('identity', '读取指定论文笔记', (target,)), default_registry(conn),
        LlmConfig('https://unused.invalid', 'unused', 'text', 'vision'), model=model)
    state = runtime.run(max_steps=3)
    assert state.status is RuntimeStatus.DONE and state.answer.startswith('明确目标论文：')
    assert len(model.calls) == 3 and repo.get_material(conn, other)['last_active_at'] == 100
