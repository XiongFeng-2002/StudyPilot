"""Citation eligibility uses returned, still-valid evidence; no real retrieval/models."""
from copy import deepcopy

import pytest

from studypilot.agent.context import TaskContext, ToolObservation
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.kb.search import SearchTool, validate_reply
from studypilot.storage import repository as repo
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from retrieval_reference import LegacyRetriever
from test_search import CONFIG, conn, seed
from test_runtime import Model, reply, tool


def found_evidence(conn, *, kind='video'):
    mid, nid = seed(conn, kind=kind, page=2 if kind == 'pdf' else None)
    if kind == 'pdf':
        conn.execute('UPDATE notes SET pages_json=? WHERE id=?', ('[2,4]', nid))
        conn.commit()
    service = SearchTool(conn, retriever=LegacyRetriever(conn))
    result = service.search('注意力机制', mid)
    assert result.outcome.value in ('ok', 'degraded') and result.data['found']
    return mid, nid, result


@pytest.mark.parametrize('kind', ['video', 'pdf'])
def test_search_evidence_can_be_cited_without_an_inner_generated_answer(conn, kind):
    _, _, result = found_evidence(conn, kind=kind)
    before = deepcopy(result.to_dict())
    note = result.data['evidence'][0]
    history = (ToolObservation(1, 'search_notes', result),)
    assert validate_reply(conn, note['text'] + ' ' + note['label'], history) is None
    assert result.to_dict() == before and 'citations' not in result.data
    if kind == 'pdf':
        assert '第2、4页' in note['label']
    assert validate_reply(conn, '有据结论却未保留引用。', history) is not None


def test_main_agent_can_synthesize_multiple_search_results_with_real_citations(conn):
    first_mid, _, first = found_evidence(conn)
    second_mid, _ = seed(conn, text='注意力机制还需要练习反馈。', start=2000)
    second = SearchTool(conn, retriever=LegacyRetriever(conn)).search('注意力机制', second_mid)
    assert second.is_ok
    registry = default_registry(conn)
    registry.bind('search_notes', lambda question, material_id: first if material_id == first_mid else second)
    registry.reply_validator = lambda text, history: validate_reply(conn, text, history)
    first_label, second_label = first.data['evidence'][0]['label'], second.data['evidence'][0]['label']
    model = Model(tool('search_notes', question='第一份材料的概念？', material_id=first_mid),
        tool('search_notes', question='第二份材料的概念？', material_id=second_mid),
        reply(f'两份材料分别说明了概念与练习。{first_label} {second_label}'))
    runtime = AgentRuntime(TaskContext('partial-evidence-local', '比较两份材料的说明'), registry, CONFIG, model=model)
    state = runtime.run(max_steps=3)
    assert state.status is RuntimeStatus.DONE and state.error is None
    assert state.history[0].result.outcome.value == 'ok' and len(model.calls) == 3


def test_every_returned_search_item_can_support_a_main_agent_citation(conn):
    mid, _ = seed(conn)
    repo.add_note(conn, material_id=mid, section='补充', text='注意力机制的另一个有效要点。', start_ms=2000)
    result = SearchTool(conn, retriever=LegacyRetriever(conn)).search('注意力机制', mid)
    assert result.is_ok
    unused = result.data['evidence'][-1]
    assert validate_reply(conn, unused['text'] + ' ' + unused['label'],
        (ToolObservation(1, 'search_notes', result),)) is None


@pytest.mark.parametrize('state,found', [('retrieval_failed', True), ('source_changed', True),
    ('invalid_location', True), ('material_unavailable', True), ('budget_exceeded', False)])
def test_other_failures_do_not_gain_citation_eligibility(conn, state, found):
    _, _, result = found_evidence(conn)
    data = {**result.data, 'state': state, 'found': found}
    failed = ToolResult.incomplete('失败或没有有效命中', data)
    label = result.data['evidence'][0]['label']
    rejected = validate_reply(conn, '不能使用失败结果 ' + label,
        (ToolObservation(1, 'search_notes', failed),))
    assert rejected is not None and label not in rejected.data['allowed_citations']


@pytest.mark.parametrize('mutation', ['body', 'location', 'unmerged', 'deleted'])
def test_partial_evidence_is_revalidated_against_current_note_and_material(conn, mutation):
    mid, nid, result = found_evidence(conn)
    if mutation == 'body':
        conn.execute('UPDATE notes SET text=? WHERE id=?', ('内容已更新。', nid))
    elif mutation == 'location':
        conn.execute('UPDATE notes SET start_ms=3000 WHERE id=?', (nid,))
    elif mutation == 'unmerged':
        conn.execute('UPDATE materials SET notes_merged_at=NULL WHERE id=?', (mid,))
    else:
        conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
    conn.commit()
    assert validate_reply(conn, '旧内容 ' + result.data['evidence'][0]['label'],
        (ToolObservation(1, 'search_notes', result),)) is not None


def test_existing_but_unreturned_note_and_forged_location_remain_rejected(conn):
    mid, _, result = found_evidence(conn)
    extra = repo.add_note(conn, material_id=mid, section='未取证', text='另一个条目。', start_ms=4000)
    extra_note = next(row for row in ReadTools(conn, track_access=False).get_note(mid).data['notes'] if row['note_id'] == extra)
    history = (ToolObservation(1, 'search_notes', result),)
    assert validate_reply(conn, '未返回的条目 ' + extra_note['label'], history) is not None
    fake = result.data['evidence'][0]['label'].replace('00:00:01.000', '00:00:09.000')
    assert validate_reply(conn, '伪造位置 ' + fake, history) is not None
