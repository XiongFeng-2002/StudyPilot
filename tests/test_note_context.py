"""Model-facing note reads preserve content without exposing persistence rows."""

import copy
import json

import pytest

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.citations import citation_label
from studypilot.config import ContextConfig, LlmConfig
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_runtime import Model, reply, tool


def sections(context):
    user = json.loads(context.split('[用户上下文]\n')[1].split('\n\n')[0])
    history = json.loads(context.split('[工具历史]\n')[1].split('\n\n[', 1)[0])
    return user, history


def read(data, outcome='ok', arguments=None, turn=1):
    factory = getattr(ToolResult, outcome)
    result = factory(data) if outcome == 'ok' else factory('已有部分结果，保留限制。', data)
    return ToolObservation(turn, 'get_note', result, arguments or {'material_id': 7})


def sample(kind='pdf'):
    notes = []
    for i in range(9):
        location = {'page': 2, 'pages': [2, 5]} if kind == 'pdf' else {'start_ms': i * 1000, 'end_ms': (i + 1) * 1000}
        label = citation_label({'material_id': 7, 'note_id': i + 1, **location})
        notes.append({'note_id': i + 1, 'material_id': 7, 'section': '主题甲' if i < 3 else '主题乙',
            'text': f'知识点{i}：' + '保留对象、条件和结论。' * 50 + f'尾部{i}', 'label': label,
            'prompt_version': 'INTERNAL_VERSION', 'skill_name': None, 'skill_version': None,
            **({'start_ms': None, 'end_ms': None} if kind == 'pdf' else {'page': None}), **location})
    return {'material_id': 7, 'final_note_ready': True, 'notes': notes, 'coverage_complete': True,
            'coverage_scope': '处理覆盖，不等于全部事实。', 'coverage': [{'page': 2, 'complete': True}],
            'missing_pages': [], 'bm25_index_complete': True, 'vector_index_complete': False,
            'retrieval_paths': ['sqlite', 'bm25']}


def render(history, config=ContextConfig()):
    return render_context('交付已整理的笔记', default_registry(), history=history, config=config)


@pytest.mark.parametrize('kind', ['pdf', 'video'])
@pytest.mark.parametrize('outcome', ['ok', 'degraded'])
def test_current_read_keeps_all_bodies_labels_and_exact_evidence(kind, outcome):
    data = sample(kind)
    observed = read(data, outcome)
    before = copy.deepcopy(observed.result.to_dict())
    context = render([observed], ContextConfig(6, 40))
    user, history = sections(context)
    assert history[0]['data']['truncated'] is False
    view = json.loads(history[0]['data']['text'])
    assert view['returned_note_count'] == 9 and view['returned_section_count'] == 2
    items = [item for group in view['sections'] for item in group['items']]
    assert [(n['note_id'], n['text'], n['label']) for n in items] == [(n['note_id'], n['text'], n['label']) for n in data['notes']]
    assert 'INTERNAL_VERSION' not in context and 'skill_version' not in history[0]['data']['text']
    assert all(set(n) == {'note_id', 'text', 'label'} for n in items)
    assert len(user['evidence']) == 9
    if kind == 'pdf':
        assert all(e['pages'] == [2, 5] for e in user['evidence'])
    else:
        assert user['evidence'][-1]['start_ms'] == 8000 and user['evidence'][-1]['end_ms'] == 9000
    assert observed.result.to_dict() == before


def test_latest_read_replaces_older_body_of_the_same_scope():
    first, second = read(sample(), turn=1), read(sample(), turn=2)
    user, history = sections(render([second, first], ContextConfig(2, 40)))
    assert [h['turn'] for h in history] == [2]
    assert not history[0]['data']['truncated']
    assert len(user['evidence']) == 9


def test_note_body_survives_another_tool_only_within_the_history_window():
    later = ToolObservation(2, 'list_materials', ToolResult.ok({'materials': []}))
    user, history = sections(render([read(sample()), later], ContextConfig(2, 40)))
    assert not history[0]['data']['truncated']
    assert history[1]['data']['text'] == '{"materials": []}'
    assert len(user['evidence']) == 9
    _, evicted = sections(render([read(sample()), later], ContextConfig(1, 40)))
    assert [o['tool'] for o in evicted] == ['list_materials']


def test_different_material_bodies_and_labels_remain_visible_together():
    first, second = sample(), sample()
    second['material_id'] = 8
    for note in second['notes']:
        note['material_id'] = 8
        note['label'] = citation_label(note)
    _, history = sections(render([read(first), read(second, turn=2, arguments={'material_id': 8})], ContextConfig(2, 40)))
    assert len(history) == 2 and all(not row['data']['truncated'] for row in history)
    views = [json.loads(row['data']['text']) for row in history]
    assert [view['material_id'] for view in views] == [7, 8]
    for view in views:
        items = [item for group in view['sections'] for item in group['items']]
        assert items[-1]['text'].endswith('尾部8')
        assert all(f"[材料{view['material_id']}/" in item['label'] for item in items)


def test_different_sections_are_kept_but_rereading_one_section_replaces_only_it():
    data = sample()
    first, second = copy.deepcopy(data), copy.deepcopy(data)
    first['notes'], second['notes'] = data['notes'][:3], data['notes'][3:]
    history = [read(first, turn=1, arguments={'material_id': 7, 'section': '主题甲'}),
               read(second, turn=2, arguments={'material_id': 7, 'section': '主题乙'}),
               read(first, turn=3, arguments={'material_id': 7, 'section': '主题甲'})]
    _, visible = sections(render(history, ContextConfig(3, 40)))
    assert [row['turn'] for row in visible] == [2, 3]
    assert all(not row['data']['truncated'] for row in visible)
    assert [json.loads(row['data']['text'])['section_filter'] for row in visible] == ['主题乙', '主题甲']


def test_read_error_does_not_replace_valid_body_but_new_unavailable_state_does():
    first = read(sample())
    failed = ToolObservation(2, 'get_note', ToolResult.incomplete('读取失败'), {'material_id': 7})
    _, history = sections(render([first, failed]))
    assert [row['turn'] for row in history] == [1, 2]
    assert not history[0]['data']['truncated'] and history[1]['reason']['text'] == '读取失败'
    unavailable = ToolObservation(2, 'get_note', ToolResult.incomplete('最终笔记未提交',
        {'material_id': 7, 'final_note_ready': False, 'notes': []}), {'material_id': 7})
    _, history = sections(render([first, unavailable]))
    assert [row['turn'] for row in history] == [2]
    assert json.loads(history[0]['data']['text'])['final_note_ready'] is False


@pytest.mark.parametrize('kind', ['pdf', 'video'])
@pytest.mark.parametrize('feedback_name', ['reply_validation', 'model_output'])
def test_correction_retains_latest_note_bodies_without_rewriting_feedback(kind, feedback_name):
    observed = read(sample(kind))
    error = ToolResult.incomplete('修正本轮输出', {'validation_error': '测试校验反馈', 'tool_executed': False})
    feedback = ToolObservation(2, feedback_name, error)
    before = copy.deepcopy([o.result.to_dict() for o in (observed, feedback)])
    _, history = sections(render([observed, feedback]))
    assert not history[0]['data']['truncated']
    view = json.loads(history[0]['data']['text'])
    items = [item for group in view['sections'] for item in group['items']]
    assert [item['text'] for item in items] == [n['text'] for n in observed.result.data['notes']]
    assert history[1]['outcome'] == 'incomplete' and '测试校验反馈' in history[1]['data']['text']
    assert [o.result.to_dict() for o in (observed, feedback)] == before


def test_multiple_corrections_keep_latest_same_scope_read_and_feedback():
    first, second = read(sample(), turn=1), read(sample('video'), turn=2)
    feedback = [ToolObservation(i, name, ToolResult.incomplete('需要纠正')) for i, name in
                ((3, 'reply_validation'), (4, 'model_output'))]
    _, history = sections(render([*feedback, second, first]))
    assert [row['turn'] for row in history] == [2, 3, 4]
    assert not history[0]['data']['truncated'] and '尾部8' in history[0]['data']['text']
    assert all(row['outcome'] == 'incomplete' for row in history[1:])


def test_correction_after_another_tool_retains_windowed_note_body():
    later = ToolObservation(2, 'list_materials', ToolResult.ok({'materials': []}))
    feedback = ToolObservation(3, 'reply_validation', ToolResult.incomplete('需要纠正'))
    _, history = sections(render([read(sample()), later, feedback]))
    assert not history[0]['data']['truncated'] and '尾部8' in history[0]['data']['text']
    assert [row['tool'] for row in history] == ['get_note', 'list_materials', 'reply_validation']


@pytest.mark.parametrize('config', [ContextConfig(1, 2000), ContextConfig(0, 2000), ContextConfig(6, 0)])
def test_correction_preserves_explicit_history_and_preview_limits(config):
    feedback = ToolObservation(2, 'reply_validation', ToolResult.incomplete('需要纠正'))
    _, history = sections(render([read(sample()), feedback], config))
    if config.history_turns <= 1:
        assert all(h['tool'] != 'get_note' for h in history)
    else:
        assert history[0]['data'] == {'text': '', 'truncated': True}


@pytest.mark.parametrize('config', [ContextConfig(0, 2000), ContextConfig(6, 0), ContextConfig(0, 0)])
def test_explicit_zero_history_or_preview_still_disables_note_content(config):
    user, history = sections(render([read(sample())], config))
    assert len(user['evidence']) == 9
    if not config.history_turns:
        assert history == []
    else:
        assert history[0]['data'] == {'text': '', 'truncated': True}


@pytest.mark.parametrize('outcome', ['ok', 'degraded', 'incomplete'])
def test_actual_coverage_unknowns_and_capability_states_are_not_rewritten(outcome):
    data = sample()
    data.update(coverage_complete=None, missing_segments=[{'segment_index': 2}],
                vector_index_complete=False, coverage=[])
    _, history = sections(render([read(data, outcome)]))
    view = json.loads(history[0]['data']['text'])
    for key in ('coverage_complete', 'coverage_scope', 'coverage', 'missing_segments', 'vector_index_complete', 'retrieval_paths'):
        assert view[key] == data[key]
    assert history[0]['outcome'] == outcome
    assert (history[0]['reason'] is None) == (outcome == 'ok')


def test_unmerged_pdf_keeps_checkpoint_state_without_exposing_drafts():
    data = {'material_id': 7, 'final_note_ready': False, 'notes': [], 'pdf_parse': {
        'backend': 'mineru', 'page_count': 4, 'stage_complete': True, 'degraded': False, 'warning': None,
        'figures_total': 2, 'missing_figures': [], 'paper_notes': {
            'batches_total': 2, 'batches_complete': 1, 'coverage_complete': False,
            'coverage': [{'page': 1, 'complete': True}, {'page': 2, 'complete': False}],
            'missing_pages': [2], 'coverage_scope': '仅输入处理进度'}}}
    user, history = sections(render([read(data, 'incomplete')], ContextConfig(6, 1)))
    view = json.loads(history[0]['data']['text'])
    assert not view['final_note_ready'] and not view['coverage_complete']
    assert view['missing_pages'] == [2] and view['paper_notes'] == {'batches_total': 2, 'batches_complete': 1}
    assert 'coverage' not in view['paper_notes'] and view['pdf_parse']['stage_complete']
    assert view['sections'] == [] and view['returned_note_count'] == 0 and user['evidence'] == []


def test_filtered_counts_only_describe_returned_notes():
    data = sample()
    data['notes'] = data['notes'][3:]
    observed = read(data, arguments={'material_id': 7, 'section': '主题乙'})
    _, history = sections(render([observed]))
    view = json.loads(history[0]['data']['text'])
    assert view['section_filter'] == '主题乙'
    assert view['returned_note_count'] == 6 and view['returned_section_count'] == 1
    assert 'note_count' not in view and 'section_count' not in view


def test_failure_markers_and_invalid_location_keep_their_limits_without_new_labels():
    data = sample()
    data['notes'] = [{'note_id': 1, 'section': '缺失', 'text': '[本节未完成]'},
                     {'note_id': 2, 'section': '旧笔记', 'text': '位置未知正文', 'citation_error': '缺少定位'}]
    user, history = sections(render([read(data, 'degraded')]))
    view = json.loads(history[0]['data']['text'])
    items = [n for s in view['sections'] for n in s['items']]
    assert all('label' not in n for n in items)
    assert items[0]['text'] == '[本节未完成]' and items[1]['citation_error'] == '缺少定位'
    assert user['evidence'] == []


def test_private_fields_are_removed_before_full_note_presentation():
    data = sample()
    data.update(api_key='SECRET_SENTINEL', local_path='PATH_SENTINEL')
    data['notes'][0].update(api_key='NESTED_SECRET_SENTINEL', frames=[b'PRIVATE_IMAGE'])
    context = render([read(data)])
    assert 'SENTINEL' not in context and 'PRIVATE_IMAGE' not in context


def test_real_sqlite_read_reaches_runtime_model_in_full_and_raw_trace_stays_intact():
    conn = connect(':memory:')
    try:
        init_schema(conn)
        mid = repo.create_material(conn, kind='pdf', status='ready')
        repo.replace_notes(conn, mid, [('第一章' if i < 2 else '第二章', f'要点{i}：' + '完整正文。' * 100, [2, 5])
                                      for i in range(7)], location='page', mark_merged=True)
        original = ReadTools(conn).get_note(mid)
        events = []

        def deliver(messages):
            _, history = sections(messages[1]['content'])
            assert not history[-1]['data']['truncated']
            view = json.loads(history[-1]['data']['text'])
            items = [n for s in view['sections'] for n in s['items']]
            assert len(items) == 7 and items[-1]['text'] == original.data['notes'][-1]['text']
            assert view['coverage_complete'] is None
            return reply(items[-1]['text'] + ' ' + items[-1]['label'])

        model = Model(tool('get_note', material_id=mid), deliver)
        runtime = AgentRuntime(TaskContext('compact-note', '交付已有笔记', (mid,)), default_registry(conn),
            LlmConfig('https://unused.invalid', 'unused', 'text', 'vision'), model=model,
            context_config=ContextConfig(), on_event=events.append)
        state = runtime.run(max_steps=2)
        assert state.status is RuntimeStatus.DONE and state.turn == 2
        raw = state.history[0].result.data['notes'][-1]
        assert raw == original.data['notes'][-1] and 'prompt_version' in raw and 'pages' in raw
        assert events[0]['result']['data']['notes'][-1] == raw
    finally:
        conn.close()
