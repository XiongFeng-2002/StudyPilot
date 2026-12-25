"""Local approval audit and live-scope checks, with real SQLite/stdio and no paid calls."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime
from studypilot.errors import ParamError
from studypilot.mcp.client import MCPClient, VideoMCPClient
from studypilot.storage import repository as repo
from studypilot.storage.approvals import list_approvals, record_approvals
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import PAPER_TOOL_SPECS
from studypilot.tools.video import NAMES
from test_agent_session import env as session_env, waiting, tool as action, reply as response
from test_mcp_knowledge import env as knowledge_env, events, parameters as knowledge_parameters
from test_mcp_video import parameters
from test_runtime import Model, tool
from test_video_tools import env as video_env, task as video_task, view, CONFIG


@pytest.fixture
def env(tmp_path):
    db = tmp_path / 'approvals.sqlite'
    conn = connect(db)
    init_schema(conn)
    video = repo.create_material(conn, kind='video', status='ready', title='Local video')
    pdf = repo.create_material(conn, kind='pdf', status='ready', title='Local paper')
    yield SimpleNamespace(db=db, conn=conn, video=video, pdf=pdf)
    conn.close()


def scope(mid, operations=NAMES):
    return {'material_id': mid, 'operations': operations}


def approve(conn, task, scopes, *, source='user_confirmation'):
    record_approvals(conn, task, scopes, actor='local_user', source=source)


def rows(db, task):
    conn = connect(db)
    try:
        return list_approvals(conn, task)
    finally:
        conn.close()


def test_confirmation_receipt_is_durable_canonical_readonly_and_not_backfilled(env):
    e = env
    assert list_approvals(e.conn, 'task') == []
    approve(e.conn, 'task', [scope(e.video, (*NAMES, NAMES[0]))])
    first = rows(e.db, 'task')
    assert len(first) == 1 and first[0]['actor'] == 'local_user'
    assert first[0]['source'] == 'user_confirmation' and first[0]['created_at'] > 0
    assert first[0]['material_id'] == e.video and first[0]['operations'] == sorted(NAMES)
    before = list(e.conn.iterdump())
    approve(e.conn, 'task', [scope(e.video, tuple(reversed(NAMES)))])
    init_schema(e.conn)
    assert list(e.conn.iterdump()) == before and rows(e.db, 'task') == first
    assert list_approvals(e.conn, 'new-task') == []


@pytest.mark.parametrize('invalid', [scope(999), scope(True), scope(1, []), scope(1, ['ensure_indexes']),
    scope(1, ['parse_document']), scope(1, ['generate_video_notes', 'unknown']), scope(1, 'transcribe_video')])
def test_invalid_or_cross_kind_scope_rolls_back_the_entire_confirmation(env, invalid):
    with pytest.raises(ParamError):
        approve(env.conn, 'task', [scope(env.pdf, ['parse_document']), invalid])
    assert list_approvals(env.conn, 'task') == []
    assert repo.get_material(env.conn, env.video)['status'] == 'ready'


@pytest.mark.parametrize('field,value', [('task_id', ''), ('actor', None), ('source', '')])
def test_receipt_requires_explicit_actor_task_and_source(env, field, value):
    kwargs = dict(task_id='task', actor='local_user', source='user_confirmation')
    kwargs[field] = value
    with pytest.raises(ParamError):
        record_approvals(env.conn, scopes=[scope(env.video)], **kwargs)
    assert list_approvals(env.conn, 'task') == []


def test_receipts_do_not_commit_a_callers_pending_write(env):
    env.conn.execute('UPDATE materials SET title=? WHERE id=?', ('pending', env.video))
    with pytest.raises(ParamError):
        approve(env.conn, 'task', [scope(env.video)])
    assert env.conn.in_transaction
    env.conn.rollback()
    assert repo.get_material(env.conn, env.video)['title'] == 'Local video'


def test_concurrent_duplicate_receipts_remain_one_row(env):
    def record(_):
        conn = connect(env.db)
        try:
            approve(conn, 'same-task', [scope(env.video)])
        finally:
            conn.close()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(record, range(12)))
    assert len(list_approvals(env.conn, 'same-task')) == 1


@pytest.mark.parametrize('text,consent', [('确认', True), ('同意', False), ('取消', False)])
def test_only_explicit_ui_consent_is_recorded_before_stage_execution(session_env, text, consent):
    e = session_env

    def inspect(messages):
        saved = rows(e.db, task)
        assert len(saved) == int(consent)
        if consent:
            assert saved[0]['actor'] == 'local_user' and saved[0]['source'] == 'user_confirmation'
        return action('transcribe_video', material_id=e.video)

    session, _ = e.make(action('ask_user', question='Confirm processing?'),
        action('load_tools', group='video-notes'), inspect, response('Finished'))
    task = session.start('Organize notes', (e.video,))
    pending = waiting(session)['pending']
    session.respond(task, pending['wait_id'], text, approve=consent)
    assert session.wait(10) and not session.snapshot()['error']
    assert len(e.stage.calls) == int(consent)
    assert len(rows(e.db, task)) == int(consent)


def test_ui_confirmation_records_multiple_materials_and_type_specific_operations(session_env):
    e = session_env
    session, _ = e.make(action('ask_user', question='Confirm?'), response('Recorded'))
    task = session.start('Organize both', (e.video, e.pdf))
    pending = waiting(session)['pending']
    session.respond(task, pending['wait_id'], '确认', approve=True)
    assert session.wait(10) and not session.snapshot()['error']
    saved = {r['material_id']: r for r in rows(e.db, task)}
    assert saved[e.video]['operations'] == sorted(NAMES)
    assert saved[e.pdf]['operations'] == sorted(s.name for s in PAPER_TOOL_SPECS)


def test_receipt_write_failure_prevents_live_authorization_and_stage_calls(session_env):
    e = session_env
    conn = connect(e.db)
    try:
        conn.execute("CREATE TRIGGER fail_approval BEFORE INSERT ON approval_receipts BEGIN SELECT RAISE(ABORT,'approval storage failed'); END")
        conn.commit()
    finally:
        conn.close()
    session, model = e.make(action('ask_user', question='Confirm?'),
        action('load_tools', group='video-notes'), action('transcribe_video', material_id=e.video))
    task = session.start('Organize video', (e.video,))
    pending = waiting(session)['pending']
    session.respond(task, pending['wait_id'], '确认', approve=True)
    assert session.wait(10)
    assert 'approval storage failed' in session.snapshot()['error']
    assert not session.snapshot()['state'].task.authorization_scope
    assert not e.stage.calls and len(model.calls) == 1 and rows(e.db, task) == []


def test_new_task_and_new_session_never_restore_authorization_from_receipts(session_env):
    e = session_env
    first, _ = e.make(action('ask_user', question='Confirm?'), response('First done'),
        action('load_tools', group='video-notes'), action('transcribe_video', material_id=e.video), response('Denied'))
    task = first.start('First task', (e.video,))
    pending = waiting(first)['pending']
    first.respond(task, pending['wait_id'], '确认', approve=True)
    assert first.wait(10) and rows(e.db, task)
    newer = first.start('New task', (e.video,))
    assert first.wait(10) and newer != task
    assert not first.snapshot()['state'].task.authorization_scope and not rows(e.db, newer)
    other, _ = e.make(action('load_tools', group='video-notes'),
        action('transcribe_video', material_id=e.video), response('Not confirmed'))
    other.start('After restart', (e.video,))
    assert other.wait(10) and not other.snapshot()['state'].task.authorization_scope
    assert not e.stage.calls


def test_old_receipt_and_loaded_skill_do_not_authorize_any_stage(video_env):
    e = video_env
    approve(e.conn, 'old-task', [scope(e.mid)])
    task = video_task('old-task', operations=())
    registry = view(e, task)
    assert registry.invoke('load_skill', {'name': 'video-notes'}, task=task).is_ok
    denied = registry.invoke(NAMES[0], {'material_id': e.mid}, task=task)
    assert denied.data['confirmation_required'] and not e.client.calls


def test_cross_material_and_scope_expansion_require_fresh_confirmation(video_env):
    e = video_env
    other = repo.create_material(e.conn, kind='video', status='ready')
    approve(e.conn, 'task', [scope(e.mid, [NAMES[0]])])
    task = TaskContext('task', 'One stage only', (e.mid, other),
        authorization_scope=(scope(e.mid, [NAMES[0]]),))
    registry = view(e, task)
    for stage, mid in ((NAMES[0], other), (NAMES[1], e.mid)):
        assert registry.invoke(stage, {'material_id': mid}, task=task).data['confirmation_required']
    assert not e.client.calls and len(list_approvals(e.conn, 'task')) == 1


def test_real_stdio_reuses_one_confirmation_across_servers_and_restart_does_not_restore_it(env):
    e = env
    video = e.db.parent / 'local.mp4'
    video.write_bytes(b'local media fixture, paid and media operations are stubbed')
    with e.conn:
        e.conn.execute('UPDATE materials SET local_path=?,duration_ms=2400000 WHERE id=?', (str(video), e.video))
    approve(e.conn, 'wire-task', [scope(e.video)])
    context = TaskContext('wire-task', 'Four stages', (e.video,), authorization_scope=(scope(e.video),))
    client = VideoMCPClient(e.db, servers={name: parameters(e.db, name) for name in ('materials', 'notes')})
    try:
        for stage in NAMES:
            assert client.call(stage, e.video, context, lambda *args: None).is_ok
        saved = list_approvals(e.conn, 'wire-task')
        assert len(saved) == 1 and saved[0]['actor'] == 'local_user'
        for stage in NAMES:
            assert client.call(stage, e.video, context, lambda *args: None).is_ok
        assert list_approvals(e.conn, 'wire-task') == saved
    finally:
        client.close()
    restarted = MCPClient(e.db, domains=(), servers={name: parameters(e.db, name) for name in ('materials', 'notes')})
    try:
        for domain, stage in (('materials', NAMES[0]), ('notes', NAMES[-1])):
            denied = restarted.request(domain, stage, {'material_id': e.video}, short=False)
            assert denied.data['confirmation_required']
        assert list_approvals(e.conn, 'wire-task') == saved
    finally:
        restarted.close()


def test_real_stdio_receipt_failure_stops_before_any_runner_call(env):
    e = env
    e.conn.execute("CREATE TRIGGER fail_approval BEFORE INSERT ON approval_receipts BEGIN SELECT RAISE(ABORT,'receipt blocked'); END")
    e.conn.commit()
    client = VideoMCPClient(e.db, servers={name: parameters(e.db, name) for name in ('materials', 'notes')})
    context = TaskContext('blocked', 'Do not run', (e.video,), authorization_scope=(scope(e.video),))
    try:
        result = client.call(NAMES[0], e.video, context, lambda *args: None)
        assert result.outcome.value == 'incomplete' and 'receipt blocked' in result.reason
        assert not (e.db.parent / 'fixture-events.jsonl').exists()
        assert not list_approvals(e.conn, 'blocked')
    finally:
        client.close()


def test_direct_trusted_stdio_confirmation_records_actual_scope_not_a_model_parameter(env):
    client = MCPClient(env.db, domains=(), servers={'notes': parameters(env.db, 'notes')})
    try:
        result = client.request('notes', 'generate_video_notes', {'material_id': env.video}, short=False,
            meta={'studypilot': {'task_id': 'external-client', 'material_id': env.video, 'operations': [NAMES[-1]]}})
        assert result.outcome.value == 'incomplete' and '分段' in result.reason
        saved = list_approvals(env.conn, 'external-client')
        assert len(saved) == 1 and saved[0]['actor'] == 'trusted_stdio_client'
        assert saved[0]['source'] == 'trusted_stdio' and saved[0]['operations'] == [NAMES[-1]]
    finally:
        client.close()


def test_query_index_repair_is_audited_under_query_task_without_processing_permission(knowledge_env):
    e = knowledge_env
    task = TaskContext('query-task', 'Read final notes', (e.first[0],))
    runtime = AgentRuntime(task, default_registry(e.conn, knowledge_tools=e.tools), CONFIG,
        model=Model(tool('search_notes', question='local final', material_id=e.first[0])))
    state = runtime.step()
    assert state.history[-1].result.data['found'] and not state.task.authorization_scope
    saved = list_approvals(e.conn, task.task_id)
    assert len(saved) == 1 and saved[0]['actor'] == 'system' and saved[0]['source'] == 'derived_index_repair'
    assert saved[0]['operations'] == ['ensure_indexes']
    assert {ev['kind'] for ev in events(e.db)} <= {'search_request', 'index_repair'}


@pytest.mark.parametrize('state', ['unmerged', 'empty', 'deleted'])
def test_derived_repair_cannot_authorize_unready_or_deleted_material(env, state):
    e = env
    if state != 'empty':
        repo.add_note(e.conn, material_id=e.video, section='fixture', text='saved note', start_ms=0)
    with e.conn:
        e.conn.execute('UPDATE materials SET notes_merged_at=?,status=? WHERE id=?',
            (None if state == 'unmerged' else 1, 'deleted' if state == 'deleted' else 'ready', e.video))
    client = MCPClient(e.db, domains=(), servers={'notes': knowledge_parameters(e.db, 'notes')})
    try:
        result = client.request('notes', 'ensure_indexes', {'material_id': e.video},
            meta={'studypilot': {'index_repair': True, 'task_id': 'query'}})
        assert result.outcome.value == 'incomplete'
        assert not events(e.db) and not list_approvals(e.conn, 'query')
    finally:
        client.close()


def test_derived_repair_receipt_is_not_processing_authorization(env):
    repo.add_note(env.conn, material_id=env.video, section='fixture', text='saved note', start_ms=0)
    with env.conn:
        env.conn.execute('UPDATE materials SET notes_merged_at=1 WHERE id=?', (env.video,))
    record_approvals(env.conn, 'query', [scope(env.video, ['ensure_indexes'])], actor='system', source='derived_index_repair')
    with pytest.raises(ParamError):
        approve(env.conn, 'query', [scope(env.video, [NAMES[-1]])], source='derived_index_repair')
    assert list_approvals(env.conn, 'query')[0]['operations'] == ['ensure_indexes']


def test_schema_upgrade_preserves_old_rows_and_adds_no_historical_consent(env):
    env.conn.execute('DROP TABLE approval_receipts')
    env.conn.commit()
    before = [dict(r) for r in env.conn.execute('SELECT * FROM materials ORDER BY id')]
    init_schema(env.conn)
    init_schema(env.conn)
    assert before == [dict(r) for r in env.conn.execute('SELECT * FROM materials ORDER BY id')]
    assert env.conn.execute('SELECT COUNT(*) FROM approval_receipts').fetchone()[0] == 0
