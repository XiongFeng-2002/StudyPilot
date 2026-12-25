"""Driver ownership and wait/resume using real runtime/SQLite, local model clients."""
from copy import deepcopy
import json
import threading
import time
from types import SimpleNamespace

import pytest

from studypilot.agent.session import AgentSession
from studypilot.agent.runtime import RuntimeStatus
from studypilot.agent.trace import read_traces
from studypilot.config import LlmConfig
from studypilot.errors import ParamError
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.tools.contract import ToolResult
from studypilot.tools.knowledge import KnowledgeTools
from studypilot.tools.video import VideoTools
from studypilot.ui.materials import initialize


CONFIG = LlmConfig('https://unused.invalid', 'fixture', 'local-selector', 'unused')


def tool(tool_name, **arguments):
    return {'type': 'tool', 'name': tool_name, 'arguments': arguments}


def reply(text):
    return {'type': 'reply', 'text': text}


class Model:
    def __init__(self, *actions):
        self.actions, self.calls = iter(actions), []

    def invoke(self, messages, **kwargs):
        self.calls.append((threading.get_ident(), deepcopy(messages)))
        action = next(self.actions)
        return json.dumps(action(messages) if callable(action) else action, ensure_ascii=False)


class StageClient:
    def __init__(self):
        self.calls, self.closed = [], 0
        self.entered, self.release = threading.Event(), threading.Event()
        self.release.set()

    def call(self, stage, mid, task, progress):
        self.calls.append((stage, mid, task))
        progress('fixture', 1, 2)
        self.entered.set()
        assert self.release.wait(10), 'Fixture release was not signaled'
        return ToolResult.ok({'material_id': mid, 'stage': stage, 'stage_complete': True})

    def close(self):
        self.closed += 1


class ReadClient:
    def __init__(self):
        self.calls, self.closed = [], 0

    def request(self, domain, name, arguments, **kwargs):
        self.calls.append((domain, name, arguments))
        return ToolResult.ok({'answer': '本地桩回答', 'sources': []})

    def close(self):
        self.closed += 1


@pytest.fixture
def env(tmp_path):
    db = tmp_path / 'session.sqlite'
    initialize(db)
    with connect(db) as conn:
        video = repo.create_material(conn, kind='video', status='ready', title='测试视频')
        pdf = repo.create_material(conn, kind='pdf', status='ready', title='测试论文')
    stage, read, sessions = StageClient(), ReadClient(), []

    def make(*actions, **kwargs):
        model = Model(*actions)
        session = AgentSession(db, config_loader=kwargs.pop('config_loader', lambda: CONFIG), model=model,
            stages_factory=lambda path: VideoTools(path, client=stage),
            knowledge_factory=lambda conn: KnowledgeTools(conn, client=read), **kwargs)
        sessions.append(session)
        return session, model

    yield SimpleNamespace(db=db, video=video, pdf=pdf, stage=stage, read=read, make=make)
    stage.release.set()
    for session in sessions:
        session.close()
        assert session.wait(15), 'A session worker leaked'


def wait_for(session, predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = session.snapshot()
        if predicate(view):
            return view
        time.sleep(.01)
    pytest.fail(f'No expected session state: {session.snapshot()}')


def waiting(session):
    return wait_for(session, lambda v: v['pending'] is not None)


def test_idle_session_does_not_load_config_or_call_models(env):
    session, model = env.make(config_loader=lambda: pytest.fail('idle config load'))
    assert not session.snapshot()['busy'] and session.snapshot()['state'] is None
    assert not model.calls and not env.stage.calls and not env.read.calls


def test_complete_task_uses_driving_thread_and_persisted_trace(env):
    session, model = env.make(tool('list_materials'), reply('已列出材料'))
    task_id = session.start('列出材料', (env.video,))
    assert session.wait(8)
    view = session.snapshot()
    assert not view['error'] and view['state'].status is RuntimeStatus.DONE
    assert view['state'].task.goal == '列出材料' and view['task_id'] == task_id
    assert len(view['traces']) == len(model.calls) == 2
    assert all(tid != threading.get_ident() for tid, _ in model.calls)
    with connect(env.db) as conn:
        assert read_traces(conn, task_id) == view['traces']
    assert env.stage.closed == env.read.closed == 1


def test_running_model_does_not_block_snapshot_or_allow_duplicate_submit(env):
    entered, release = threading.Event(), threading.Event()
    def blocked(messages):
        entered.set()
        assert release.wait(5)
        return reply('完成')
    session, model = env.make(blocked)
    try:
        started = time.monotonic()
        session.start('慢模型')
        assert time.monotonic() - started < .5 and entered.wait(3)
        with pytest.raises(ParamError):
            session.start('另一个任务')
        for _ in range(10):
            assert session.snapshot()['busy']
        assert len(model.calls) == 1
    finally:
        release.set()
    assert session.wait(8)


def test_clarification_keeps_original_goal_and_consumes_one_reply(env):
    session, model = env.make(tool('ask_user', question='希望整理哪种内容？'), reply('收到答复'))
    task_id = session.start('原始目标')
    pending = waiting(session)['pending']
    for task, wait, text in ((task_id + 'x', pending['wait_id'], '答复'), (task_id, 'stale', '答复'), (task_id, pending['wait_id'], '')):
        with pytest.raises(ParamError):
            session.respond(task, wait, text)
    session.respond(task_id, pending['wait_id'], '整理定义')
    with pytest.raises(ParamError):
        session.respond(task_id, pending['wait_id'], '重复答复')
    assert session.wait(8)
    view = session.snapshot()
    assert view['state'].task.goal == '原始目标' and not view['state'].task.authorization_scope
    assert view['traces'][0]['event'] == 'resume' and len(view['traces']) == 2
    assert view['messages'][-2:] == [{'role': 'user', 'content': '整理定义'}, {'role': 'assistant', 'content': '收到答复'}]
    assert len(model.calls) == 2


@pytest.mark.parametrize('text,approve,expected', [('确认', True, 1), ('确认', False, 0), ('取消', False, 0)])
def test_only_explicit_ui_consent_authorizes_original_material(env, text, approve, expected):
    session, _ = env.make(tool('ask_user', question='是否整理材料？'), tool('load_tools', group='video-notes'),
        tool('transcribe_video', material_id=env.video), reply('已反馈处理结果'))
    task_id = session.start('整理视频', (env.video,))
    pending = waiting(session)['pending']
    assert pending['material_ids'] == [env.video]
    session.respond(task_id, pending['wait_id'], text, approve=approve)
    assert session.wait(8)
    view = session.snapshot()
    assert view['state'].status is RuntimeStatus.DONE and not view['error']
    assert len(env.stage.calls) == expected
    if expected:
        stage, mid, task = env.stage.calls[0]
        assert mid == env.video and task.task_id == task_id and task.material_ids == (env.video,)
        assert stage in task.authorization_scope[0]['operations']
    else:
        assert not view['state'].task.authorization_scope


def test_pdf_consent_contains_only_pdf_stages_and_unknown_materials_get_no_scope(env):
    session, _ = env.make(tool('ask_user', question='是否处理？'), reply('已确认'))
    task_id = session.start('整理论文', (env.pdf, 999))
    pending = waiting(session)['pending']
    assert pending['authorization_scope'] == [{'material_id': env.pdf, 'operations': ('parse_document', 'generate_paper_notes'), 'generation': 0}]
    with pytest.raises(ParamError):
        session.respond(task_id, pending['wait_id'], '取消', approve=True)
    session.respond(task_id, pending['wait_id'], '取消')
    assert session.wait(8)


def test_processing_refresh_does_not_call_models_and_completion_resumes_once(env):
    env.stage.release.clear()
    session, model = env.make(tool('ask_user', question='是否处理？'), tool('load_tools', group='video-notes'),
        tool('transcribe_video', material_id=env.video), reply('完成原目标'))
    task_id = session.start('原问题', (env.video,))
    pending = waiting(session)['pending']
    session.respond(task_id, pending['wait_id'], '确认', approve=True)
    assert env.stage.entered.wait(5)
    view = wait_for(session, lambda v: bool(v.get('progress')))
    calls, elapsed, turn = len(model.calls), view['state'].active_elapsed_s, view['state'].turn
    for _ in range(8):
        view = session.snapshot()
        assert view['state'].turn == turn and view['state'].active_elapsed_s == elapsed
        assert view['progress']['data']['phase'] == 'fixture'
    assert len(model.calls) == calls == 3 and len(env.stage.calls) == 1
    env.stage.release.set()
    assert session.wait(8)
    view = session.snapshot()
    assert view['state'].answer == '完成原目标' and view['state'].task.goal == '原问题'
    assert len(model.calls) == len(view['traces']) == 4
    assert view['traces'][2]['event'] == 'resume'


def test_close_waiting_session_releases_resources_without_resuming_or_reusing_consent(env):
    session, model = env.make(tool('ask_user', question='确认？'), reply('不应运行'))
    task_id = session.start('任务', (env.video,))
    pending = waiting(session)['pending']
    session.close()
    assert session.wait(8)
    with pytest.raises(ParamError):
        session.respond(task_id, pending['wait_id'], '确认', approve=True)
    with pytest.raises(ParamError):
        session.start('新任务')
    assert len(model.calls) == 1 and env.stage.closed == env.read.closed == 1
    other, _ = env.make(reply('新会话'))
    assert other.snapshot()['state'] is None and other.snapshot()['pending'] is None


def test_close_processing_finishes_existing_stage_without_more_agent_calls(env):
    env.stage.release.clear()
    session, model = env.make(tool('ask_user', question='确认？'), tool('load_tools', group='video-notes'),
        tool('transcribe_video', material_id=env.video), reply('不应继续'))
    task_id = session.start('任务', (env.video,))
    pending = waiting(session)['pending']
    session.respond(task_id, pending['wait_id'], '确认', approve=True)
    assert env.stage.entered.wait(5)
    session.close()
    assert not session.wait(.1)
    env.stage.release.set()
    assert session.wait(8) and len(model.calls) == 3 and env.stage.closed == 1


def test_config_error_is_visible_without_automatic_retry(env):
    def failed():
        raise ParamError('模型配置缺失')
    session, model = env.make(reply('不应调用'), config_loader=failed)
    session.start('任务')
    assert session.wait(8)
    assert '模型配置缺失' in session.snapshot()['error'] and not session.snapshot()['busy']
    assert not model.calls and env.stage.closed == env.read.closed == 1


def test_new_task_has_fresh_id_and_no_previous_approval(env):
    session, model = env.make(tool('ask_user', question='确认？'), reply('第一个完成'), reply('第二个完成'))
    first = session.start('第一问', (env.video,))
    pending = waiting(session)['pending']
    session.respond(first, pending['wait_id'], '确认', approve=True)
    assert session.wait(8)
    second = session.start('第二问', (env.video,))
    assert session.wait(8)
    assert first != second and not session.snapshot()['state'].task.authorization_scope
    assert '第一问' in model.calls[-1][1][1]['content']


def test_trace_write_failure_stops_without_replaying_decisions(env, monkeypatch):
    def failed(self, event):
        raise OSError('fixture trace write failure')
    monkeypatch.setattr('studypilot.agent.session.TraceRecorder.__call__', failed)
    session, model = env.make(tool('list_materials'), reply('不应继续'))
    session.start('任务')
    assert session.wait(8)
    view = session.snapshot()
    assert view['state'].status is RuntimeStatus.FAILED and '轨迹回调失败' in view['error']
    assert len(model.calls) == 1 and not view['traces']


def test_resource_cleanup_failure_is_visible_and_does_not_leave_session_busy(env, monkeypatch):
    def failed():
        raise OSError('fixture cleanup failed')
    monkeypatch.setattr(env.read, 'close', failed)
    session, _ = env.make(reply('完成'))
    session.start('任务')
    assert session.wait(8)
    assert 'fixture cleanup failed' in session.snapshot()['error']
    assert not session.snapshot()['busy'] and env.stage.closed == 1


def test_resident_knowledge_entry_uses_mcp_adapter_without_processing_permission(env):
    session, _ = env.make(tool('search_notes', question='本地问题', material_id=env.video), reply('本地桩回答'))
    session.start('本地问题', (env.video,))
    assert session.wait(8)
    view = session.snapshot()
    assert not view['error'] and view['state'].status is RuntimeStatus.DONE
    assert env.read.calls == [('knowledge', 'search_notes', {'question': '本地问题', 'material_id': env.video})]
    assert not env.stage.calls and not view['state'].task.authorization_scope
    assert [r['tool_name'] for r in view['traces']] == ['search_notes', None]


def test_real_stdio_stages_are_driven_by_one_session_and_cleanup(tmp_path):
    import os
    from pathlib import Path
    import sys
    from mcp.client.stdio import StdioServerParameters
    from studypilot.mcp.client import VideoMCPClient
    from studypilot.tools.video import NAMES

    db = tmp_path / 'wire.sqlite'
    media = tmp_path / 'fixture.mp4'
    media.write_bytes(b'local fixture; stage media/model functions are stubbed')
    initialize(db)
    with connect(db) as conn:
        mid = repo.create_material(conn, kind='video', status='ready', local_path=str(media), duration_ms=2400000)
    root = Path(__file__).resolve().parents[1]
    servers = {name: StdioServerParameters(command=sys.executable,
        args=['-B', str(root / 'tests/mcp_video_server.py'), '--db', str(db), '--domain', name],
        cwd=str(root), env=dict(os.environ, PYTHONPATH=str(root))) for name in ('materials', 'notes')}
    model = Model(tool('load_skill', name='video-notes'), tool('ask_user', question='补齐阶段？'),
        tool('load_tools', group='video-notes'), *(tool(name, material_id=mid) for name in NAMES),
        tool('get_note', material_id=mid), reply('已整理可用笔记'))
    session = AgentSession(db, model=model, config_loader=lambda: CONFIG,
        stages_factory=lambda path: VideoTools(path, client=VideoMCPClient(path, servers=servers)))
    try:
        task_id = session.start('整理本地夹具', (mid,))
        pending = waiting(session)['pending']
        session.respond(task_id, pending['wait_id'], '确认', approve=True)
        assert session.wait(45)
        view = session.snapshot()
        assert not view['error'] and view['state'].status is RuntimeStatus.DONE
        assert len(view['traces']) == len(model.calls) == 9
        assert sum(row['event'] == 'resume' for row in view['traces']) == 5
        with connect(db) as conn:
            assert repo.get_material(conn, mid)['status'] == 'done'
            assert repo.list_notes(conn, mid)
    finally:
        session.close()
        assert session.wait(45)
