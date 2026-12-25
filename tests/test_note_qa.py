"""Offline note-based QA paths; scripted decisions do not prove model quality."""
import json

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.config import ContextConfig, LlmConfig
from studypilot.kb.search import validate_reply
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_note_context import sections
from test_runtime import Model, reply, tool


@pytest.mark.parametrize('kind', ['video', 'pdf'])
@pytest.mark.parametrize('after_insufficient', [False, True])
def test_visible_notes_can_support_qa_without_another_retrieval(monkeypatch, kind, after_insufficient):
    def forbidden(*args, **kwargs):
        pytest.fail('Reading sufficient notes must not start retrieval or a second generation call')

    monkeypatch.setattr('studypilot.kb.retrieval.HybridRetriever.prepare', forbidden)
    monkeypatch.setattr('studypilot.kb.retrieval.HybridRetriever.query', forbidden)
    monkeypatch.setattr('studypilot.llm.LLMClient.invoke', forbidden)
    conn = connect(':memory:')
    try:
        init_schema(conn)
        mid = repo.create_material(conn, kind=kind, title='学习方法', status='ready',
                                   duration_ms=10000 if kind == 'video' else None)
        bodies = [('概念学习', '先通过例子理解概念。'), ('练习应用', '用独立练习检验理解。'),
                  ('反馈改进', '根据反馈回查薄弱环节。')]
        repo.replace_notes(conn, mid, [(section, text, [index + 2] if kind == 'pdf' else (index + 1) * 1000)
            for index, (section, text) in enumerate(bodies)],
            location='page' if kind == 'pdf' else 'start_ms', mark_merged=True)
        config = LlmConfig('https://unused.invalid', 'unused', 'text', 'vision')
        registry = default_registry(conn)
        decisions, events = [], []
        if after_insufficient:
            # This is a labelled history fixture, not a claim of a live retrieval failure.
            registry.bind('search_notes', lambda **kwargs: ToolResult.ok({'found': False, 'evidence': [], 'retrieval_path': 'fixture'}))
            decisions.append(tool('search_notes', question='课程怎样组织？', material_id=mid))
        decisions.append(tool('get_note', material_id=mid))

        def answer(messages):
            context, history = sections(messages[1]['content'])
            assert history[-1]['tool'] == 'get_note' and not history[-1]['data']['truncated']
            view = json.loads(history[-1]['data']['text'])
            assert view['material_id'] == mid and view['title'] == '学习方法'
            assert [group['section'] for group in view['sections']] == [section for section, _ in bodies]
            if after_insufficient:
                assert context['latest_retrieval_status']['retrieval_path'] == 'fixture'
                assert '后续获取的新证据应重新判断' in messages[0]['content']
            return reply('\n'.join(item['text'] + ' ' + item['label']
                for group in view['sections'] for item in group['items']))

        model = Model(*decisions, answer)
        runtime = AgentRuntime(TaskContext('note-qa', '这份课程怎样安排学习过程？',
            ui_selection={'material_id': mid, 'title': '学习方法', 'kind': kind}),
            registry, config, model=model, on_event=events.append)
        state = runtime.run(max_steps=3)
        assert state.status is RuntimeStatus.DONE and state.error is None
        assert state.turn == (3 if after_insufficient else 2)
        assert all(text in state.answer for _, text in bodies)
        assert '[材料' in state.answer and events[-1]['prompt_version'] == 'agent-system-v17'
        assert [row.tool_name for row in state.history] == (
            ['search_notes', 'get_note'] if after_insufficient else ['get_note'])
    finally:
        conn.close()


@pytest.mark.parametrize('route', ['notes', 'qa', 'mixed'])
def test_two_material_evidence_survives_until_synthesis_with_real_sqlite_citations(route, monkeypatch):
    """Scripted choices/QA results test context and citation plumbing, not model quality."""
    monkeypatch.setattr('studypilot.llm.LLMClient.invoke', lambda *a, **kw: pytest.fail('No real model requests'))
    conn = connect(':memory:')
    try:
        init_schema(conn)
        registry = default_registry(conn)
        registry.reply_validator = lambda text, history: validate_reply(conn, text, history)
        snapshots, decisions = {}, []
        for index, title in enumerate(['基础课程', '进阶课程'], 1):
            mid = repo.create_material(conn, kind='pdf', title=title, status='ready')
            body = f'{title}讨论学习方法。' * 250 + f'END-{index}'
            repo.replace_notes(conn, mid, [('学习目标', body, index + 1)], location='page', mark_merged=True)
            snapshots[mid] = ReadTools(conn, track_access=False).get_note(mid).data['notes'][0]
            name = 'get_note' if route == 'notes' or route == 'mixed' and index == 1 else 'search_notes'
            decisions.append(tool(name, material_id=mid, **({'question': f'{title}的学习目标是什么？'} if name == 'search_notes' else {})))

        def qa_fixture(question, material_id):
            note = snapshots[material_id]
            location = {k: note[k] for k in ('material_id', 'note_id', 'page', 'pages', 'start_ms', 'end_ms', 'label') if k in note}
            return ToolResult.ok({'found': True, 'evidence': [{**note, 'text': note['text'][:1600], 'truncated': len(note['text']) > 1600}]})

        registry.bind('search_notes', qa_fixture)

        def synthesize(messages):
            _, history = sections(messages[1]['content'])
            assert len(history) == 2 and all(not row['data']['truncated'] for row in history)
            assert '基础课程' in history[0]['data']['text'] and '进阶课程' in history[1]['data']['text']
            return reply('；'.join(note['text'][:12] + ' ' + note['label'] for note in snapshots.values()))

        model = Model(*decisions, synthesize)
        config = LlmConfig('https://unused.invalid', 'unused', 'text', 'vision')
        runtime = AgentRuntime(TaskContext('two-material-local', '比较两份课程的学习目标'), registry,
            config, model=model, context_config=ContextConfig(6, 40))
        state = runtime.run(max_steps=4)
        assert state.status is RuntimeStatus.DONE and state.stop_reason is None
        assert set(state.task.material_ids) == set(snapshots) and len(model.calls) == 3
        assert all(note['label'] in state.answer for note in snapshots.values())
    finally:
        conn.close()
