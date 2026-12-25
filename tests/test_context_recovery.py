"""Critical QA state and source visibility survive ordinary history/corrections."""

import json
import re

from studypilot.agent.context import ToolObservation, retrieval_status, render_context
from studypilot.agent.registry import default_registry
from studypilot.config import ContextConfig
from studypilot.tools.contract import ToolResult


def sections(history, config=ContextConfig()):
    text = render_context('说明这篇论文的主要结论', default_registry(), history=history, config=config)
    return {title: json.loads(body) for title, body in re.findall(
        r'(?:^|\n\n)\[([^\]]+)\]\n(.*?)(?=\n\n\[|\Z)', text, re.S)
        if title in ('用户上下文', '工具历史')}


def degraded_search():
    return ToolObservation(1, 'search_notes', ToolResult.degraded('向量不可用，使用关键词检索', {
        'retrieval_path': 'bm25',
        'evidence': [{'text': 'OLD_BODY_SENTINEL'}],
        'fallbacks': [{'step': 'retrieval.vector', 'error': 'PRIVATE_ERROR_SENTINEL'}]}),
        {'material_id': 2, 'question': '说明这篇论文的主要结论'})


def source(turn=5, sizes=(2930, 1137)):
    return ToolObservation(turn, 'read_source', ToolResult.ok({
        'material_id': 2, 'source_scope': 'physical_pages', 'text': 'DUPLICATED_BODY',
        'pages': [{'page': page, 'text': ('A' if page == 15 else 'B') * size}
                  for page, size in zip((15, 17), sizes)]}), {'material_id': 2, 'pages': [15, 17]})


def test_qa_status_survives_history_eviction_without_reinjecting_candidate_bodies():
    history = [degraded_search(), *[ToolObservation(t, 'load_tools', ToolResult.ok({})) for t in range(2, 9)]]
    data = sections(history)
    user = data['用户上下文']
    status = user['latest_retrieval_status']
    assert status['degraded'] and status['vector_unavailable'] and 'insufficient_evidence' not in status
    assert status['scope']['material_id'] == 2 and status['turn'] == 1
    assert len(data['工具历史']) == 6
    assert 'OLD_BODY_SENTINEL' not in json.dumps(data)
    assert 'PRIVATE_ERROR_SENTINEL' not in json.dumps(data)


def test_retrieved_evidence_and_locations_reach_agent_without_inner_answer_judgement():
    evidence = {'material_id': 2, 'note_id': 7, 'page': 3, 'label': '[材料2/条目7/第3页]', 'text': '已知信息' * 100}
    found = ToolObservation(1, 'search_notes', ToolResult.ok({'found': True, 'evidence': [evidence]}), {'question': '原理和实验条件？'})
    data = sections([found], ContextConfig(history_turns=1, result_max_chars=10))
    observation = data['工具历史'][0]
    assert not observation['data']['truncated']
    assert json.loads(observation['data']['text'])['evidence'][0]['text'] == '已知信息' * 100
    assert data['用户上下文']['evidence'] == [{'material_id': 2, 'note_id': 7, 'page': 3}]
    status = data['用户上下文']['latest_retrieval_status']
    assert 'insufficient_reason' not in status and 'insufficient_evidence' not in status
    history = [found, *[ToolObservation(t, 'load_tools', ToolResult.ok({})) for t in range(2, 9)]]
    assert '已知信息' not in json.dumps(sections(history, ContextConfig(history_turns=1)), ensure_ascii=False)


def test_latest_short_pages_are_both_complete_during_citation_correction():
    feedback = ToolObservation(7, 'reply_validation', ToolResult.incomplete('引用错误', {
        'allowed_citations': ['[材料2/第15页]', '[材料2/第17页]']}))
    data = sections([degraded_search(), source(), feedback])
    user = data['用户上下文']
    assert user['latest_retrieval_status']['degraded']
    assert '不是证据' in user['correction_rule']
    entry = next(o for o in data['工具历史'] if o['tool'] == 'read_source')
    assert not entry['data']['truncated']
    pages = json.loads(entry['data']['text'])['pages']
    assert [(p['page'], p['total_chars'], p['truncated']) for p in pages] == [(15, 2930, False), (17, 1137, False)]
    assert pages[1]['text'] == 'B' * 1137 and 'DUPLICATED_BODY' not in entry['data']['text']


def test_source_body_is_bounded_and_pinned_beyond_ordinary_window():
    history = [source(1, (20000, 20000)), *[ToolObservation(t, 'load_tools', ToolResult.ok({})) for t in range(2, 9)]]
    entries = sections(history)['工具历史']
    assert [o['turn'] for o in entries] == [1, 3, 4, 5, 6, 7, 8]
    pages = json.loads(entries[0]['data']['text'])['pages']
    assert all(p['truncated'] and len(p['text']) == 4000 for p in pages)


def test_zero_preview_and_history_settings_still_hide_source_body():
    for config in (ContextConfig(0, 2000), ContextConfig(6, 0)):
        data = sections([degraded_search(), source()], config)
        assert 'AAAA' not in json.dumps(data) and 'BBBB' not in json.dumps(data)
        assert data['用户上下文']['latest_retrieval_status']['degraded']


def test_new_qa_result_replaces_old_status_without_treating_read_as_recovery():
    history = [degraded_search(), source()]
    assert retrieval_status(history)['degraded']
    history.append(ToolObservation(9, 'search_notes', ToolResult.ok({'retrieval_path': 'hybrid'}),
                                   {'material_id': 3, 'question': '另一个问题'}))
    status = retrieval_status(history)
    assert not status['degraded'] and 'insufficient_evidence' not in status
    assert status['scope']['material_id'] == 3
    assert retrieval_status([]) is None
