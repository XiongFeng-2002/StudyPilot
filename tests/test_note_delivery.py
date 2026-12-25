"""Local final-note delivery citations and condition-preserving merge instructions."""

import json
import subprocess
import sys

import pytest

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.citations import citation_label
from studypilot.config import ContextConfig, LlmConfig
from studypilot.kb.search import validate_reply
from studypilot.skills.loader import SkillLoader
from studypilot.skills.paper import checked_paper_output, paper_generation
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_runtime import Model, reply, tool


@pytest.fixture
def conn():
    connection = connect(':memory:')
    init_schema(connection)
    yield connection
    connection.close()


def seed(conn, kind='pdf', pages=None, text='该方案在指定测试条件下提高了效率。'):
    mid = repo.create_material(conn, kind=kind, status='ready', duration_ms=10000 if kind == 'video' else None)
    repo.replace_notes(conn, mid, [('测试方法', text, (pages or [2, 5]) if kind == 'pdf' else 1000)],
                       location='page' if kind == 'pdf' else 'start_ms', mark_merged=True)
    return mid


def observed(conn, mid, section=None):
    return ToolObservation(1, 'get_note', ReadTools(conn).get_note(mid, section=section), {'material_id': mid})


@pytest.mark.parametrize('kind,pages', [('video', None), ('pdf', [2]), ('pdf', [2, 5])])
def test_get_note_returns_canonical_labels_and_valid_reply_does_not_need_qa(conn, kind, pages, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Citation delivery must not invoke a model or retrieval')
    monkeypatch.setattr('studypilot.llm.LLMClient.invoke', forbidden)
    mid = seed(conn, kind, pages)
    observation = observed(conn, mid)
    note = observation.result.data['notes'][0]
    assert note['label'] == citation_label(note)
    assert validate_reply(conn, note['text'] + ' ' + note['label'], [observation]) is None
    assert validate_reply(conn, '笔记已保存，索引待补建。', [observation]) is None


def test_wrong_single_page_reply_gets_exact_multi_page_feedback_then_can_correct(conn):
    mid = seed(conn)
    observation = observed(conn, mid)
    note = observation.result.data['notes'][0]
    bad = f"结论 [材料{mid}/条目{note['note_id']}/第2页]"
    feedback = validate_reply(conn, bad, [observation])
    assert feedback.outcome.value == 'incomplete'
    assert feedback.data['allowed_citations'] == [note['label']]
    history = [observation, ToolObservation(2, 'reply_validation', feedback)]
    assert validate_reply(conn, '结论 ' + note['label'], history) is None


def test_filtered_notes_do_not_authorize_unreturned_or_forged_citations(conn):
    mid = seed(conn)
    second = repo.add_note(conn, material_id=mid, section='其他章节', text='其他研究结果', page=8)
    observation = observed(conn, mid, '测试方法')
    valid = observation.result.data['notes'][0]['label']
    for marker in (f'[材料{mid}/条目{second}/第8页]', '[材料999/条目1/第2页]', valid[:-1]):
        assert validate_reply(conn, '结论 ' + marker, [observation]).outcome.value == 'incomplete'


@pytest.mark.parametrize('change', ['text', 'section', 'page', 'pages', 'unmerged', 'delete_note', 'delete_material', 'kind'])
def test_final_note_citation_rechecks_persisted_source_after_read(conn, change):
    mid = seed(conn)
    observation = observed(conn, mid)
    note = observation.result.data['notes'][0]
    sql, params = {
        'text': ('UPDATE notes SET text=? WHERE material_id=?', ('修改后的正文', mid)),
        'section': ('UPDATE notes SET section=? WHERE material_id=?', ('修改后的章节', mid)),
        'page': ('UPDATE notes SET page=3,pages_json=NULL WHERE material_id=?', (mid,)),
        'pages': ("UPDATE notes SET pages_json='[2,6]' WHERE material_id=?", (mid,)),
        'unmerged': ('UPDATE materials SET notes_merged_at=NULL WHERE id=?', (mid,)),
        'delete_note': ('DELETE FROM notes WHERE material_id=?', (mid,)),
        'delete_material': ("UPDATE materials SET status='deleted' WHERE id=?", (mid,)),
        'kind': ("UPDATE materials SET kind='video' WHERE id=?", (mid,))
    }[change]
    conn.execute(sql, params)
    conn.commit()
    assert validate_reply(conn, '结论 ' + note['label'], [observation]).outcome.value == 'incomplete'


def test_get_note_citation_checks_full_body_not_only_qa_preview(conn):
    mid = seed(conn, text='A' * 1700 + '原尾部')
    observation = observed(conn, mid)
    label = observation.result.data['notes'][0]['label']
    conn.execute('UPDATE notes SET text=? WHERE material_id=?', ('A' * 1700 + '修改尾部', mid))
    conn.commit()
    assert validate_reply(conn, '结论 ' + label, [observation]).outcome.value == 'incomplete'


@pytest.mark.parametrize('annotation', ['[本节未完成]', '[画面缺失]', '   '])
def test_annotations_do_not_get_labels_or_become_context_evidence(conn, annotation):
    mid = seed(conn)
    nid = repo.add_note(conn, material_id=mid, section='缺失部分', text=annotation, page=9)
    observation = observed(conn, mid)
    notes = observation.result.data['notes']
    assert 'label' not in next(n for n in notes if n['note_id'] == nid)
    assert validate_reply(conn, f'结论 [材料{mid}/条目{nid}/第9页]', [observation]).outcome.value == 'incomplete'
    context = render_context('交付笔记', default_registry(), history=[observation], config=ContextConfig(0, 0))
    evidence = json.loads(context.split('[用户上下文]\n')[1].split('\n\n')[0])['evidence']
    assert all(e['note_id'] != nid for e in evidence)


def test_unmerged_and_incomplete_results_cannot_authorize_note_citations(conn):
    mid = seed(conn)
    note = ReadTools(conn).get_note(mid).data['notes'][0]
    conn.execute('UPDATE materials SET notes_merged_at=NULL WHERE id=?', (mid,))
    conn.commit()
    unmerged = observed(conn, mid)
    assert not unmerged.result.is_ok and not unmerged.result.data['notes']
    synthetic = ToolObservation(2, 'get_note', ToolResult.incomplete('未完成', {'final_note_ready': True, 'notes': [note]}))
    assert validate_reply(conn, '结论 ' + note['label'], [unmerged, synthetic]).outcome.value == 'incomplete'


def test_invalid_legacy_location_stays_readable_but_not_citable(conn):
    mid = seed(conn)
    nid = repo.add_note(conn, material_id=mid, section='旧数据', text='缺少定位的旧正文')
    note = next(n for n in ReadTools(conn).get_note(mid).data['notes'] if n['note_id'] == nid)
    assert note['text'] == '缺少定位的旧正文' and 'label' not in note and note['citation_error']


def test_degraded_final_notes_can_deliver_valid_bodies_without_citing_failure_markers(conn):
    mid = seed(conn, 'video')
    repo.add_topic_segments(conn, mid, [(0, 0, 5000, '已完成'), (1, 5000, 10000, '缺失')])
    conn.execute('UPDATE topic_segments SET summary_json=? WHERE material_id=? AND segment_index=0',
        (json.dumps({'topic': '已完成', 'summary': '有效摘要', 'points': ['有效要点']}), mid))
    conn.commit()
    observation = observed(conn, mid)
    assert observation.result.outcome.value == 'degraded'
    note = observation.result.data['notes'][0]
    assert validate_reply(conn, '仅交付已完成部分 ' + note['label'], [observation]) is None


def test_get_note_locations_survive_history_and_preview_clipping(conn):
    mid = seed(conn)
    observation = observed(conn, mid)
    context = render_context('交付笔记', default_registry(), history=[observation], config=ContextConfig(0, 0))
    data = json.loads(context.split('[用户上下文]\n')[1].split('\n\n')[0])
    assert data['evidence'] == [{'material_id': mid, 'note_id': observation.result.data['notes'][0]['note_id'], 'page': 2, 'pages': [2, 5]}]
    assert observation.result.data['notes'][0]['text'] not in context


def test_runtime_can_correct_note_citation_without_switching_to_qa(conn):
    mid = seed(conn)
    note = ReadTools(conn).get_note(mid).data['notes'][0]
    registry = default_registry(conn)
    registry.reply_validator = lambda text, history: validate_reply(conn, text, history)
    model = Model(tool('get_note', material_id=mid), reply(f"错误 [材料{mid}/条目{note['note_id']}/第2页]"),
                  reply('正确 ' + note['label']))
    config = LlmConfig('https://unused.invalid', 'unused', 'text', 'vision')
    runtime = AgentRuntime(TaskContext('note-correction', '交付笔记', (mid,)), registry, config, model=model)
    assert runtime.run(max_steps=2).status is RuntimeStatus.READY
    assert runtime.step().status is RuntimeStatus.DONE and note['label'] in runtime.snapshot().answer
    assert all(o.tool_name != 'search_notes' for o in runtime.snapshot().history)


@pytest.mark.parametrize('invalid', ['citation', 'format'])
def test_runtime_correction_sees_full_note_and_does_not_reread_or_reprocess(conn, invalid):
    from test_note_context import sections

    mid = seed(conn, text='通用实验的条件与结论。' * 400 + '必须保留的尾部')
    note = ReadTools(conn).get_note(mid).data['notes'][0]
    registry = default_registry(conn)
    registry.reply_validator = lambda text, history: validate_reply(conn, text, history)
    bad = reply(f"错误引用 [材料{mid}/条目{note['note_id']}/第2页]") if invalid == 'citation' else '{"type":"unknown"}'
    events = []

    def correct(messages):
        _, history = sections(messages[1]['content'])
        assert history[-1]['tool'] == ('reply_validation' if invalid == 'citation' else 'model_output')
        assert not history[0]['data']['truncated']
        view = json.loads(history[0]['data']['text'])
        item = view['sections'][0]['items'][0]
        assert item['text'] == note['text'] and item['text'].endswith('必须保留的尾部')
        return reply(item['text'] + ' ' + item['label'])

    model = Model(tool('get_note', material_id=mid), bad, correct)
    runtime = AgentRuntime(TaskContext('full-note-correction', '交付已有笔记', (mid,)), registry,
        LlmConfig('https://unused.invalid', 'unused', 'text', 'vision'), model=model, on_event=events.append)
    state = runtime.run(max_steps=3)
    assert state.status is RuntimeStatus.DONE and state.turn == 3
    assert state.answer == note['text'] + ' ' + note['label']
    assert [o.tool_name for o in state.history] == ['get_note', 'reply_validation' if invalid == 'citation' else 'model_output']
    assert len(model.calls) == sum(e['model_calls'] for e in events) == 3
    assert ReadTools(conn).get_note(mid).data['notes'][0]['text'] == note['text']


def test_get_note_label_roundtrips_a_new_read_process(tmp_path):
    db = tmp_path / 'delivery.sqlite'
    conn = connect(db)
    try:
        init_schema(conn)
        mid = seed(conn)
        command = ('import json,sys; from studypilot.storage.db import connect; '
                   'from studypilot.tools.readers import ReadTools; c=connect(sys.argv[1]); '
                   'print(json.dumps(ReadTools(c).get_note(int(sys.argv[2])).to_dict(),ensure_ascii=False)); c.close()')
        process = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', command, str(db), str(mid)],
                                 capture_output=True, text=True, encoding='utf-8', timeout=30)
        assert process.returncode == 0, process.stderr
        result = ToolResult.from_dict(json.loads(process.stdout))
        label = result.data['notes'][0]['label']
        assert label.endswith('/第2、5页]')
        assert validate_reply(conn, '笔记 ' + label, [ToolObservation(1, 'get_note', result)]) is None
    finally:
        conn.close()


def test_paper_prompt_versions_keep_generic_condition_contrast():
    draft, merge = paper_generation('draft'), paper_generation('merge')
    assert draft['prompt_version'] == 'paper-draft-v3' and merge['prompt_version'] == 'paper-merge-v4'
    assert '低温条件' not in draft['prompt']
    assert all(s in merge['prompt'] for s in ('默认保留草稿正文', '对象、条件与结论等价', '不以压缩条数为目标', '低温条件', '常温条件'))
    assert all(s not in merge['prompt'] for s in ('SourceAlpha', 'ModelSmall', 'ModelLarge', 'HiddenTopic', 'OtherCorpus'))
    assert draft['output_contract']['items'] == merge['output_contract']['items']


def test_merge_example_is_valid_contract_not_a_new_semantic_verifier():
    prompt = paper_generation('merge')['prompt']
    line = next(line for line in prompt.splitlines() if line.startswith('正确输出可为'))
    example = json.loads(line.removeprefix('正确输出可为').removesuffix('。'))
    result = checked_paper_output('merge', lambda errors: example, lambda result: pytest.fail('Example must validate'), 2)
    assert result.passed and result.value[0]['items'][0]['source_indices'] == [0, 1]


def test_paper_operation_skill_uses_returned_labels_but_not_progress_citation_requirement():
    skill = SkillLoader().get('paper-notes')
    assert skill['version'] == 'v3'
    assert '实际返回的label' in skill['content'] and '不强行加正文引用' in skill['content']
