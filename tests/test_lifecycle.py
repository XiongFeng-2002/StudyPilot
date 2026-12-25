"""Real SQLite/FTS/Chroma and local stdio/UI, never paid models or user files."""
from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

from studypilot.agent.context import TaskContext, render_context
from studypilot.agent.registry import default_registry
from studypilot.errors import DataError, NetworkError, ParamError
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.entries import final_entries
from studypilot.kb.vector import VectorIndex
from studypilot.mcp.client import VideoMCPClient
from studypilot.pipeline.lifecycle import manage_material
from studypilot.pipeline import lifecycle
from studypilot.pipeline.stages import VideoStages
from studypilot.pipeline.pdf.notes import PaperNotesStage
from studypilot.pipeline.pdf.mineru import _save
from studypilot.storage import repository as repo
from studypilot.storage.approvals import list_approvals, record_approvals
from studypilot.storage.db import connect, init_schema
from studypilot.storage.ownership import cleanup_marker, material_ownership, stage_generation
from studypilot.tools.contract import PAPER_TOOL_SPECS, ToolResult
from studypilot.tools.readers import ReadTools
from studypilot.tools.video import NAMES, VideoTools, material_maintenance
from studypilot.ui.materials import material_snapshot, upload_material
from test_vector import Client, KB, vector
from test_mcp_video import parameters
from test_ui_materials import app, button
from test_context import _sections


@pytest.fixture
def env(tmp_path, chroma_server):
    db = tmp_path / 'lifecycle.sqlite'
    conn = connect(db)
    init_schema(conn)
    client = Client()
    factory = lambda c: VectorIndex(c, config=KB, settings=chroma_server, client=client)
    for kind, ext in [('video', '.mp4'), ('pdf', '.pdf')]:
        mid = repo.create_material(conn, kind=kind, source='upload', title='Local ' + kind,
                                   status='done', duration_ms=10000 if kind == 'video' else None)
        source = db.parent / 'materials' / db.name / f'{mid}{ext}'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'local source fixture')
        repo.update_material_path(conn, mid, str(source))
        repo.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=10000, text='old local transcript')
        repo.add_topic_segments(conn, mid, [(0, 0, 10000, 'old local topic')])
        gid = repo.add_frame_group(conn, material_id=mid, segment_index=0, group_index=0,
                                   start_ms=0, end_ms=0, description='old local image description')
        cache = db.parent / 'processing' / db.name
        for path in [cache / 'audio' / f'{mid}.mp3', cache / 'frames' / f'material_{mid}' / 'frame.png',
                     cache / 'pdf' / str(mid) / 'blocks.json']:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'old fixture cache')
        _save(cache / 'pdf' / str(mid) / 'blocks.json', {'version': 1, 'blocks': [
            {'text': 'old fixture body', 'type': 'text', 'page': 1, 'bbox': None}]})
        repo.add_frame(conn, material_id=mid, ts_ms=0, group_id=gid,
                       image_path=str(cache / 'frames' / f'material_{mid}' / 'frame.png'))
        repo.add_note(conn, material_id=mid, section='fixture', text=f'local unique body material {mid}',
                      start_ms=0 if kind == 'video' else None, page=1 if kind == 'pdf' else None)
        with conn:
            conn.execute('UPDATE materials SET notes_merged_at=1,transcribed_at=1 WHERE id=?', (mid,))
        Bm25Index(conn).rebuild(mid)
        factory(conn).rebuild(mid)
        operations = NAMES if kind == 'video' else [s.name for s in PAPER_TOOL_SPECS]
        record_approvals(conn, 'old-task', [{'material_id': mid, 'operations': operations}],
                         actor='local_user', source='user_confirmation')
    repo.add_trace(conn, session_id='cross-material-history', turn=1, tool_name='get_note',
                   arguments_json=json.dumps({'material_ids': [1, 2]}), result_digest='old audit text')
    yield SimpleNamespace(db=db, conn=conn, factory=factory, client=client, cache=cache)
    conn.close()


def run(e, operation='reset', mid=1, **kwargs):
    options = dict(confirmed=True, generation=repo.get_material(e.conn, mid)['generation'], vector_factory=e.factory)
    options.update(kwargs)
    return manage_material(e.db, mid, operation, **options)


def body_rows(e, mid):
    return {table: e.conn.execute(f'SELECT COUNT(*) FROM {table} WHERE material_id=?', (mid,)).fetchone()[0]
            for table in ('transcript_segments', 'frames', 'frame_groups', 'topic_segments', 'notes', 'notes_bm25')}


@pytest.mark.parametrize('operation', ['delete', 'reset'])
@pytest.mark.parametrize('mid', [1, 2])
def test_cleanup_removes_only_target_rows_files_and_both_indexes(env, operation, mid):
    e = env
    material = repo.get_material(e.conn, mid)
    assert 'failed' in repo.MATERIAL_TRANSITIONS[material['status']]
    source = Path(material['local_path'])
    before_other = body_rows(e, 3 - mid)
    trace = repo.list_traces(e.conn, 'cross-material-history')
    calls = len(e.client.calls)
    result = run(e, operation, mid)
    assert result.is_ok and result.data['processing_started'] is False
    assert all(value == 0 for value in body_rows(e, mid).values())
    assert body_rows(e, 3 - mid) == before_other
    collection = e.factory(e.conn)._open()
    assert collection.get(where={'material_id': mid}, include=[])['ids'] == []
    assert len(collection.get(where={'material_id': 3 - mid}, include=[])['ids']) == 1
    assert collection.count() == 1 and len(e.client.calls) == calls
    assert not (e.cache / 'audio' / f'{mid}.mp3').exists()
    assert not (e.cache / 'frames' / f'material_{mid}').exists()
    assert not (e.cache / 'pdf' / str(mid)).exists()
    assert not cleanup_marker(e.db, mid).exists()
    current = repo.get_material(e.conn, mid)
    assert current['generation'] == 1 and current['notes_merged_at'] is current['indexed_at'] is current['transcribed_at'] is None
    assert current['status'] == ('deleted' if operation == 'delete' else 'ready')
    assert source.exists() == (operation == 'reset')
    assert repo.list_traces(e.conn, 'cross-material-history') == trace
    assert Bm25Index(e.conn).query('local unique', material_id=mid) == []
    assert e.factory(e.conn).query(vector('local unique'), material_id=mid) == []
    if operation == 'delete':
        assert not ReadTools(e.conn).get_note(mid).is_ok
        assert not ReadTools(e.conn).read_source(mid).is_ok
        assert mid not in [r['id'] for r in ReadTools(e.conn).list_materials().data['materials']]
        assert not list_approvals(e.conn, 'old-task') or all(r['material_id'] != mid for r in list_approvals(e.conn, 'old-task'))
        with pytest.raises(ParamError, match='已删除'):
            run(e, 'delete', mid)
    else:
        assert list_approvals(e.conn, 'old-task')
        receipts = [dict(r) for r in e.conn.execute("SELECT * FROM approval_receipts WHERE source='user_lifecycle'")]
        assert len(receipts) == 1 and json.loads(receipts[0]['operations_json']) == ['reset_material']


@pytest.mark.parametrize('kwargs', [{'confirmed': False}, {'confirmed': 'yes'}, {'generation': None},
                                    {'generation': False}, {'generation': 99}])
def test_missing_or_stale_confirmation_never_clears_anything(env, kwargs):
    before = list(env.conn.iterdump())
    with pytest.raises(ParamError):
        run(env, **kwargs)
    assert list(env.conn.iterdump()) == before and not cleanup_marker(env.db, 1).exists()


@pytest.mark.parametrize('mid,operation', [(True, 'delete'), (0, 'reset'), (999, 'delete'), (1, 'unknown')])
def test_invalid_material_or_operation_is_explicit_and_has_no_effect(env, mid, operation):
    before = list(env.conn.iterdump())
    with pytest.raises(ParamError):
        manage_material(env.db, mid, operation, confirmed=True, generation=0, vector_factory=env.factory)
    assert list(env.conn.iterdump()) == before


@pytest.mark.parametrize('operation', ['delete', 'reset'])
def test_active_os_owner_refuses_cleanup_before_any_mutation(env, operation):
    before = list(env.conn.iterdump())
    with material_ownership(env.db, 1), pytest.raises(ParamError, match='已有阶段'):
        run(env, operation)
    assert list(env.conn.iterdump()) == before and not cleanup_marker(env.db, 1).exists()


def test_cleanup_is_exclusive_with_a_real_second_process(env):
    script = "from studypilot.storage.ownership import material_ownership; import sys; "
    script += "\nwith material_ownership(sys.argv[1],1):\n print('owned',flush=True)\n sys.stdin.readline()"
    process = subprocess.Popen([sys.executable, '-B', '-c', script, str(env.db)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert process.stdout.readline().strip() == 'owned'
        with pytest.raises(ParamError, match='已有阶段'):
            run(env)
    finally:
        process.communicate('\n', timeout=10)
    assert process.returncode == 0 and run(env).is_ok


def test_main_process_pending_work_and_cleanup_reservations_are_mutually_exclusive(env):
    entered, release = threading.Event(), threading.Event()
    class PendingClient:
        def call(self, *args):
            entered.set()
            assert release.wait(10)
            return ToolResult.ok({'material_id': 1})
        def close(self):
            pass
    tools = VideoTools(env.db, client=PendingClient())
    registry = default_registry(env.conn, video_tools=tools).for_task('live')
    task = TaskContext('live', 'local', (1,), authorization_scope=({'material_id': 1, 'operations': NAMES},))
    registry.invoke('load_tools', {'group': 'video-notes'}, task=task)
    try:
        assert registry.invoke(NAMES[0], {'material_id': 1}, task=task).is_waiting
        assert entered.wait(10)
        with pytest.raises(ParamError, match='已有阶段'):
            run(env)
        release.set()
        assert tools.wait('live', NAMES[0], 1, 10)
        with material_maintenance(env.db, 1):
            newer = TaskContext('other', 'local', (1,), authorization_scope=task.authorization_scope)
            other_view = default_registry(env.conn, video_tools=tools).for_task('other')
            other_view.invoke('load_tools', {'group': 'video-notes'}, task=newer)
            denied = other_view.invoke(NAMES[1], {'material_id': 1}, task=newer)
            assert not denied.is_ok and not denied.is_waiting
    finally:
        release.set()
        tools.close()


def test_vector_failure_hides_old_results_blocks_all_stages_and_retry_does_not_bump_again(env):
    class Down:
        def __init__(self, conn):
            pass
        def remove(self, mid):
            raise NetworkError('synthetic local Chroma offline')
    result = run(env, vector_factory=Down)
    assert result.outcome.value == 'incomplete' and 'Chroma offline' in result.reason
    assert cleanup_marker(env.db, 1).exists() and body_rows(env, 1)['notes'] == 1
    assert repo.get_material(env.conn, 1)['generation'] == 1
    assert final_entries(env.conn, 1) == (None, [])
    assert env.factory(env.conn).query(vector('local'), material_id=1) == []
    assert Bm25Index(env.conn).query('local', material_id=1) == []
    with pytest.raises(DataError, match='清理未完成'):
        ReadTools(env.conn).get_note(1)
    assert '清理未完成' in VideoStages(env.db).execute('transcribe_video', 1).reason
    assert '清理未完成' in PaperNotesStage(env.db).execute('generate_paper_notes', 1).reason
    assert material_snapshot(env.db)[-1]['cleanup_pending'] or any(r['cleanup_pending'] for r in material_snapshot(env.db))
    assert run(env).is_ok and repo.get_material(env.conn, 1)['generation'] == 1
    assert not cleanup_marker(env.db, 1).exists()


def test_published_marker_alone_hides_pre_invalidation_snapshot(env):
    _save(cleanup_marker(env.db, 1), {'operation': 'reset', 'generation': 1, 'task_id': 'interrupted'})
    assert repo.get_material(env.conn, 1)['notes_merged_at'] is not None
    assert final_entries(env.conn, 1) == (None, [])
    assert env.factory(env.conn).query(vector('local'), material_id=1) == []
    with pytest.raises(DataError):
        ReadTools(env.conn).read_source(1, start_ms=0, end_ms=1000)
    assert run(env).is_ok


@pytest.mark.parametrize('operation', ['delete', 'reset'])
def test_partial_file_failure_is_not_success_and_can_resume(env, monkeypatch, operation):
    original = lifecycle._remove
    def fail_frames(path, root):
        if Path(path).name == 'material_1':
            raise OSError('synthetic file busy')
        original(path, root)
    monkeypatch.setattr(lifecycle, '_remove', fail_frames)
    result = run(env, operation)
    assert not result.is_ok and 'file busy' in result.reason
    assert cleanup_marker(env.db, 1).exists() and not (env.cache / 'audio/1.mp3').exists()
    monkeypatch.setattr(lifecycle, '_remove', original)
    assert run(env, operation).is_ok
    assert repo.get_material(env.conn, 1)['generation'] == 1


@pytest.mark.parametrize('operation', ['delete', 'reset'])
def test_sql_failure_after_files_does_not_publish_old_products_and_retry_finishes(env, operation):
    env.conn.execute("CREATE TRIGGER block_cleanup BEFORE DELETE ON notes BEGIN SELECT RAISE(ABORT,'synthetic SQL failure'); END")
    env.conn.commit()
    assert 'SQL failure' in run(env, operation).reason
    assert final_entries(env.conn, 1) == (None, []) and body_rows(env, 1)['notes'] == 1
    env.conn.execute('DROP TRIGGER block_cleanup')
    env.conn.commit()
    assert run(env, operation).is_ok and repo.get_material(env.conn, 1)['generation'] == 1


@pytest.mark.parametrize('operation', ['delete', 'reset'])
def test_marker_unlink_failure_can_be_retried_even_after_tombstone(env, monkeypatch, operation):
    original = Path.unlink
    marker = cleanup_marker(env.db, 1)
    def fail(path, *args, **kwargs):
        if path == marker:
            raise OSError('synthetic marker busy')
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'unlink', fail)
    assert not run(env, operation).is_ok
    assert any(r['id'] == 1 and r['cleanup_pending'] for r in material_snapshot(env.db))
    monkeypatch.setattr(Path, 'unlink', original)
    assert run(env, operation).is_ok and not marker.exists()


def test_reset_requires_original_file_and_valid_video_duration(env):
    source = Path(repo.get_material(env.conn, 1)['local_path'])
    source.unlink()
    before = list(env.conn.iterdump())
    with pytest.raises(DataError, match='原文件'):
        run(env)
    assert list(env.conn.iterdump()) == before
    source.write_bytes(b'local fixture')
    with env.conn:
        env.conn.execute('UPDATE materials SET duration_ms=NULL WHERE id=1')
    with pytest.raises(DataError, match='有效时长'):
        run(env)
    assert not cleanup_marker(env.db, 1).exists() and run(env, 'delete').is_ok


def test_unmanaged_original_is_kept_and_reported(env):
    outside = env.db.parent / 'user-original.mp4'
    outside.write_bytes(b'owned by the user, never by upload')
    repo.update_material_path(env.conn, 1, str(outside))
    result = run(env, 'delete')
    assert result.is_ok and result.data['external_source_retained']
    assert outside.read_bytes() == b'owned by the user, never by upload'


def test_a_shared_source_is_refused_before_invalidation(env):
    source = repo.get_material(env.conn, 1)['local_path']
    repo.update_material_path(env.conn, 2, source)
    with pytest.raises(DataError, match='共用'):
        run(env, 'delete')
    assert Path(source).is_file() and not cleanup_marker(env.db, 1).exists()


def test_junction_or_symlink_outside_owned_cache_is_never_followed(env):
    outside = env.db.parent / 'outside'
    outside.mkdir()
    protected = outside / 'protected.txt'
    protected.write_text('preserve', 'utf-8')
    target = env.cache / 'pdf' / '1'
    lifecycle._remove(target, env.db.parent)
    if os.name == 'nt':
        result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(target), str(outside)], capture_output=True)
        assert result.returncode == 0, result.stderr
    else:
        target.symlink_to(outside, target_is_directory=True)
    with pytest.raises(DataError, match='链接|联接'):
        run(env, 'delete')
    assert protected.read_text('utf-8') == 'preserve' and not cleanup_marker(env.db, 1).exists()


def test_cannot_switch_operation_while_cleanup_is_pending(env):
    _save(cleanup_marker(env.db, 1), {'operation': 'reset', 'generation': 1, 'task_id': 'pending'})
    with pytest.raises(DataError, match='原删除/重做'):
        run(env, 'delete')
    assert run(env).is_ok


def test_stale_processing_without_owner_can_reset_or_resume_without_automatic_clearing(env):
    with env.conn:
        env.conn.execute("UPDATE materials SET status='processing' WHERE id=1")
    before = body_rows(env, 1)
    stage = VideoStages(env.db).execute('transcribe_video', 1)
    assert stage.is_ok and stage.data['reused'] and body_rows(env, 1) == before
    assert run(env).is_ok and body_rows(env, 1)['topic_segments'] == 0


def test_reset_does_not_restore_old_authorization_and_checks_again_inside_lock(env):
    with stage_generation(env.db, 1, 0):
        assert run(env).is_ok
        with pytest.raises(ParamError, match='旧任务授权失效'):
            with material_ownership(env.db, 1):
                pytest.fail('stale request must not enter its runner')
    with pytest.raises(ParamError, match='原确认过期'):
        record_approvals(env.conn, 'old-task', [{'material_id': 1, 'operations': NAMES}], actor='local_user', source='user_confirmation')
    assert list_approvals(env.conn, 'old-task')


def test_real_stdio_rejects_old_generation_and_accepts_fresh_confirmation(env):
    assert run(env).is_ok
    client = VideoMCPClient(env.db, servers={name: parameters(env.db, name) for name in ('materials', 'notes')})
    def task(name, generation):
        return TaskContext(name, 'local', (1,), authorization_scope=({'material_id': 1, 'operations': NAMES, 'generation': generation},))
    try:
        for stage in (NAMES[0], NAMES[-1]):
            denied = client.call(stage, 1, task('old-task', 0), lambda *args: None)
            assert not denied.is_ok and '旧任务授权失效' in denied.reason
        assert not (env.db.parent / 'fixture-events.jsonl').exists()
        denied = client.call(NAMES[0], 1, task('old-task', 1), lambda *args: None)
        assert not denied.is_ok and '旧任务不能续权' in denied.reason
        assert client.call(NAMES[0], 1, task('fresh-task', 1), lambda *args: None).is_ok
        assert len(list_approvals(env.conn, 'fresh-task')) == 1
    finally:
        client.close()


def test_generation_is_trusted_metadata_not_model_context(env):
    task = TaskContext('task', 'local', (1,), authorization_scope=({'material_id': 1, 'operations': NAMES, 'generation': 7},))
    assert task.authorization_scope[0]['generation'] == 7
    rendered = render_context('local', default_registry(env.conn), task=task)
    assert 'generation' not in _sections(rendered)['用户上下文']['task']['authorization_scope'][0]


def test_old_database_migration_defaults_generation_without_changing_products(env):
    env.conn.execute('ALTER TABLE materials DROP COLUMN generation')
    env.conn.commit()
    before = body_rows(env, 1)
    init_schema(env.conn)
    init_schema(env.conn)
    assert repo.get_material(env.conn, 1)['generation'] == 0 and body_rows(env, 1) == before


def test_two_databases_in_one_directory_keep_sources_caches_and_collections_separate(env):
    other = env.db.with_name('other.sqlite')
    with closing(connect(other)) as conn:
        init_schema(conn)
    mid = upload_material(other, b'%PDF untouched other database', 'other.pdf')
    cache = other.parent / 'processing' / other.name / 'pdf' / str(mid) / 'blocks.json'
    cache.parent.mkdir(parents=True)
    cache.write_text('untouched other cache', 'utf-8')
    with closing(connect(other)) as conn:
        repo.add_note(conn, material_id=mid, section='other', text='other local body', page=1)
        with conn:
            conn.execute('UPDATE materials SET notes_merged_at=1 WHERE id=?', (mid,))
        env.factory(conn).rebuild(mid)
        Bm25Index(conn).rebuild(mid)
    assert run(env, 'delete').is_ok
    with closing(connect(other)) as conn:
        assert env.factory(conn)._open().count() == 1
        assert body_rows(SimpleNamespace(conn=conn), mid)['notes_bm25'] == 1
        assert Path(repo.get_material(conn, mid)['local_path']).is_file()
    assert cache.read_text('utf-8') == 'untouched other cache'


def test_fresh_generation_can_run_four_stages_and_publish_only_new_note(env):
    with env.conn:
        env.conn.execute('UPDATE materials SET duration_ms=2400000 WHERE id=1')
    assert run(env).is_ok
    client = VideoMCPClient(env.db, servers={name: parameters(env.db, name) for name in ('materials', 'notes')})
    task = TaskContext('fresh-four-stages', 'local', (1,), authorization_scope=(
        {'material_id': 1, 'operations': NAMES, 'generation': 1},))
    try:
        for stage in NAMES:
            result = client.call(stage, 1, task, lambda *args: None)
            assert result.is_ok, result.reason
        notes = repo.list_notes(env.conn, 1)
        assert notes and all('unique body material 1' not in row['text'] for row in notes)
        assert repo.get_material(env.conn, 1)['status'] == 'done'
        assert len(list_approvals(env.conn, 'fresh-four-stages')) == 1
    finally:
        client.close()


def test_receipt_storage_failure_prevents_marker_and_cleanup(env):
    env.conn.execute("CREATE TRIGGER fail_receipt BEFORE INSERT ON approval_receipts BEGIN SELECT RAISE(ABORT,'receipt unavailable'); END")
    env.conn.commit()
    before = body_rows(env, 1)
    with pytest.raises(Exception, match='receipt unavailable'):
        run(env)
    assert before == body_rows(env, 1) and not cleanup_marker(env.db, 1).exists()
    assert repo.get_material(env.conn, 1)['generation'] == 0


def test_old_receipt_migration_is_idempotent_and_preserves_first_confirmation(env):
    env.conn.execute('ALTER TABLE approval_receipts DROP COLUMN generation')
    env.conn.commit()
    old = [dict(r) for r in env.conn.execute('SELECT * FROM approval_receipts ORDER BY material_id')]
    init_schema(env.conn)
    init_schema(env.conn)
    now = [dict(r) for r in env.conn.execute('SELECT * FROM approval_receipts ORDER BY material_id')]
    assert all(row.pop('generation') == 0 for row in now) and now == old


class NoVectors:
    def __init__(self, conn):
        pass
    def remove(self, mid):
        pass


@pytest.mark.parametrize('operation', ['delete', 'reset'])
def test_ui_explicit_confirmation_and_refresh_do_not_repeat_cleanup(tmp_path, monkeypatch, operation):
    db = tmp_path / 'ui.sqlite'
    with closing(connect(db)) as conn:
        init_schema(conn)
    mid = upload_material(db, b'%PDF local fixture', 'local.pdf')
    calls = []
    def manage(*args, **kwargs):
        calls.append((args, kwargs))
        return manage_material(*args, **kwargs, vector_factory=NoVectors)
    monkeypatch.setattr('studypilot.ui.lifecycle.manage_material', manage)
    at = app(db)
    assert button(at, '执行所选操作').disabled
    next(s for s in at.selectbox if s.label == '操作').set_value(operation).run()
    next(c for c in at.checkbox if c.label.startswith('确认')).check().run()
    assert not calls and not button(at, '执行所选操作').disabled
    button(at, '执行所选操作').click().run()
    assert not at.exception and len(calls) == 1
    assert any(f'材料 #{mid}' in row.value for row in at.main.success)
    at.run()
    button(at, '刷新').click().run()
    assert not at.exception and len(calls) == 1
    with closing(connect(db)) as conn:
        assert repo.get_material(conn, mid)['status'] == ('deleted' if operation == 'delete' else 'ready')


def test_ui_management_is_disabled_during_current_task(tmp_path, monkeypatch):
    db = tmp_path / 'ui.sqlite'
    with closing(connect(db)) as conn:
        init_schema(conn)
    upload_material(db, b'%PDF fixture', 'local.pdf')
    monkeypatch.setattr('studypilot.ui.lifecycle.agent_session', lambda *args: SimpleNamespace(snapshot=lambda: {'busy': True}))
    at = app(db)
    assert not at.exception and button(at, '执行所选操作').disabled
    assert next(s for s in at.selectbox if s.label == '操作').disabled
    assert next(c for c in at.checkbox if c.label.startswith('确认')).disabled
