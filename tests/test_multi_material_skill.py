"""Bundled analysis Skill integration; scripted decisions do not prove planning quality."""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from studypilot.agent.context import TaskContext
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import ContextConfig, LlmConfig
from studypilot.kb.search import validate_reply
from studypilot.skills.loader import SkillLoader
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from test_runtime import Model, reply, tool


NAME = 'multi-material-analysis'


def test_bundled_analysis_is_discoverable_but_method_loads_only_on_request():
    registry = default_registry()
    metadata = {item['name']: item for item in registry.skill_metadata}
    assert {'video-notes', 'paper-notes', NAME} <= set(metadata)
    entry = SkillLoader().get(NAME)
    content = build_agent_input('比较几份课程的教学安排', registry).messages[1]['content']
    assert metadata[NAME] == {'name': NAME, 'description': entry['description']}
    assert entry['content'] not in content and '[已加载 Skill]' not in content
    tools = registry.describe_all()
    result = registry.invoke('load_skill', {'name': NAME})
    assert result.is_ok and result.data == {key: entry[key] for key in ('name', 'version', 'content')}
    assert registry.describe_all() == tools


def test_loaded_analysis_supports_existing_mixed_evidence_and_citation_trace(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No real model requests')

    monkeypatch.setattr('studypilot.llm.LLMClient.invoke', forbidden)
    conn = connect(':memory:')
    try:
        init_schema(conn)
        registry = default_registry(conn)
        notes = []
        for index, (title, body) in enumerate([
                ('声音记录课程', '每次练习后比较录音并记录改进点。'),
                ('绘画课程', '每周完成写生，由同伴指出比例问题。')], 1):
            mid = repo.create_material(conn, kind='pdf', title=title, status='ready')
            repo.replace_notes(conn, mid, [('练习与反馈', body, index + 1)], location='page', mark_merged=True)
            notes.append(ReadTools(conn, track_access=False).get_note(mid).data['notes'][0])

        def qa_fixture(question, material_id):
            note = notes[1]
            assert material_id == note['material_id']
            location = {key: note[key] for key in ('material_id', 'note_id', 'page', 'pages', 'label') if key in note}
            return ToolResult.ok({'found': True, 'answer': note['text'] + ' ' + note['label'],
                'citations': [location], 'evidence': [note]})

        registry.bind('search_notes', qa_fixture)
        registry.reply_validator = lambda text, history: validate_reply(conn, text, history)
        expected = SkillLoader().get(NAME)

        def synthesize(messages):
            context = messages[1]['content']
            loaded = json.loads(context.split('[已加载 Skill]\n', 1)[1].split('\n\n[', 1)[0])
            assert loaded == [{key: expected[key] for key in ('name', 'version', 'content')}]
            assert all(note['text'] in context and note['label'] in context for note in notes)
            return reply('；'.join(note['text'] + ' ' + note['label'] for note in notes))

        load = json.dumps({'type': 'tool', 'name': 'load_skill', 'arguments': {'name': NAME}})
        model = Model(load, tool('get_note', material_id=notes[0]['material_id']),
            tool('search_notes', material_id=notes[1]['material_id'], question='绘画课程如何练习与获取反馈？'), synthesize)
        task = TaskContext('analysis-skill-local', '比较声音记录课程与绘画课程的练习与反馈')
        runtime = AgentRuntime(task, registry, LlmConfig('https://unused.invalid', 'unused', 'text', 'vision'),
            model=model, context_config=ContextConfig(6, 80), on_event=TraceRecorder(conn, task.task_id))
        state = runtime.run(max_steps=4)
        assert state.status is RuntimeStatus.DONE and state.stop_reason is None
        assert all(note['label'] in state.answer for note in notes)
        traces = read_traces(conn, task.task_id)
        assert traces[0]['result']['skill'] == {'name': NAME, 'version': 'v2'}
        assert all(row['prompt_version'] == 'agent-system-v17' for row in traces)
    finally:
        conn.close()


def test_analysis_method_is_available_from_packaged_resources(tmp_path):
    root = Path(__file__).resolve().parents[1]
    archive = tmp_path / 'bundled-skills.zip'
    with zipfile.ZipFile(archive, 'w') as out:
        for folder, patterns in [('studypilot', ['*.py']), ('studypilot/skills', ['*.md'])]:
            for pattern in patterns:
                for source in (root / folder).rglob(pattern):
                    out.write(source, source.relative_to(root).as_posix())
    code = "from studypilot.skills.loader import SkillLoader; s=SkillLoader().get('multi-material-analysis'); print(s['version'])"
    child = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', code], cwd=tmp_path,
        env={**os.environ, 'PYTHONPATH': str(archive)}, capture_output=True, text=True, timeout=30)
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == 'v2'
