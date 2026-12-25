"""Real stdio/SDK interoperability, reuse and disconnects; no cloud/model requests."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
import pytest

from studypilot.errors import DataError, ParamError
from studypilot.mcp.client import MCPClient
from studypilot.mcp.knowledge import create_server
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from test_mcp_knowledge import env as knowledge_env, events, payload

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/mcp_client.py'
CATALOGS = {
    'materials': {'ping', 'transcribe_video', 'segment_video', 'describe_video', 'parse_document', 'read_source'},
    'knowledge': {'ping', 'search_notes'},
    'notes': {'ping', 'generate_video_notes', 'generate_paper_notes', 'ensure_indexes'},
}
SECRET = 'TEST_SENTINEL_NOT_A_REAL_SECRET'


def environment():
    return dict(os.environ, PYTHONPATH=str(ROOT), LLM_BASE_URL='http://127.0.0.1:1/v1', LLM_API_KEY=SECRET,
        LLM_TEXT_MODEL='local-fixture', LLM_VLM_MODEL='local-fixture', KB_BASE_URL='http://127.0.0.1:1/v1',
        KB_API_KEY=SECRET, KB_EMBEDDING_MODEL='local-fixture', KB_RERANK_MODEL='local-fixture')


def parameters(db, domain=None, *, mode='normal'):
    args = ['-B', '-m', 'studypilot.mcp.' + domain, '--db', str(db)] if domain else [
        '-B', str(ROOT / 'tests/mcp_connection_server.py'), '--db', str(db), '--mode', mode]
    return StdioServerParameters(command=sys.executable, args=args, cwd=str(ROOT), env=environment())


def transport_events(db):
    path = db.parent / 'transport-events.jsonl'
    return [json.loads(line) for line in path.read_text('utf-8').splitlines()] if path.exists() else []


def run_script(db, *args):
    return subprocess.run([sys.executable, '-B', '-X', 'utf8', str(SCRIPT), '--db', str(db), *args],
        cwd=db.parent, env=environment(), capture_output=True, text=True, encoding='utf-8', timeout=40)


def wire_payload(result):
    structured = result.get('structuredContent')
    return structured if structured is not None else json.loads(next(c['text'] for c in result['content'] if c['type'] == 'text'))


@pytest.fixture
def db(tmp_path):
    path = tmp_path / 'mount.sqlite'
    with closing(connect(path)) as conn:
        init_schema(conn)
        for title in ('source', 'unprocessed'):
            repo.create_material(conn, kind='video', status='ready', title=title, duration_ms=2000)
        repo.add_transcript_segment(conn, material_id=1, start_ms=0, end_ms=2000, text='local stored subtitle')
    return path


@pytest.mark.parametrize('domain', CATALOGS)
def test_production_servers_mount_in_plain_sdk_and_reject_untrusted_writes(db, domain):
    async def go():
        async with stdio_client(parameters(db, domain)) as (read, write):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                catalog = await session.list_tools()
                assert initialized.server_info.name == domain + '-mcp'
                assert {tool.name for tool in catalog.tools} == CATALOGS[domain]
                ping = await session.call_tool('ping', {})
                assert not ping.is_error and json.loads(ping.content[0].text)['status'] == 'ok'
                if domain == 'materials':
                    result = payload(await session.call_tool('read_source', {'material_id': 1, 'start_ms': 0, 'end_ms': 1000}))
                    assert result['outcome'] == 'ok' and result['data']['text'] == 'local stored subtitle'
                    rejected = payload(await session.call_tool('transcribe_video', {'material_id': 1}))
                    assert rejected['data']['confirmation_required']
                elif domain == 'knowledge':
                    result = payload(await session.call_tool('search_notes', {'question': 'local question', 'material_id': 2}))
                    assert result['data']['state'] == 'unprocessed' and result['outcome'] == 'incomplete'
                else:
                    result = payload(await session.call_tool('generate_video_notes', {'material_id': 1}))
                    assert result['data']['confirmation_required']
                    assert payload(await session.call_tool('ensure_indexes', {'material_id': 1}))['outcome'] == 'incomplete'
                assert SECRET not in json.dumps([tool.model_dump(mode='json') for tool in catalog.tools]) + json.dumps(result)
    asyncio.run(go())
    with closing(connect(db)) as conn:
        assert not repo.list_notes(conn, 1) and not repo.list_topic_segments(conn, 1)
        assert conn.execute('SELECT COUNT(*) FROM approval_receipts').fetchone()[0] == 0


@pytest.mark.parametrize('domain', CATALOGS)
def test_standalone_client_script_calls_production_server_without_project_wrapper(tmp_path, domain):
    db = tmp_path / 'not-created.sqlite'
    result = run_script(db, '--server', domain)
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    assert output['server'] == domain + '-mcp'
    assert {item['name'] for item in output['tools']} == CATALOGS[domain]
    assert not output['result']['isError'] and SECRET not in result.stdout
    assert not db.exists(), 'Discovery/ping must not create material state'


def test_standalone_read_and_unapproved_write_use_real_existing_products(db):
    result = run_script(db, '--server', 'materials', '--tool', 'read_source', '--arguments',
                        json.dumps({'material_id': 1, 'start_ms': 0, 'end_ms': 1000}))
    assert result.returncode == 0, result.stderr
    assert wire_payload(json.loads(result.stdout)['result'])['data']['text'] == 'local stored subtitle'
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    result = run_script(db, '--server', 'notes', '--tool', 'generate_video_notes', '--arguments', '{"material_id":1}')
    assert result.returncode == 0, result.stderr
    assert wire_payload(json.loads(result.stdout)['result'])['data']['confirmation_required']
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before


def test_mount_config_contains_fixed_absolute_commands_but_no_inherited_secrets(tmp_path):
    db = tmp_path / 'no-side-effect.sqlite'
    result = run_script(db, '--config')
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)['mcpServers']
    assert set(config) == set(CATALOGS) and SECRET not in result.stdout
    for domain, entry in config.items():
        assert Path(entry['command']).resolve() == Path(sys.executable).resolve()
        assert entry['args'] == ['-B', '-m', 'studypilot.mcp.' + domain, '--db', str(db)]
        assert entry['cwd'] == str(ROOT) and entry['env'] == {'PYTHONPATH': str(ROOT)}
    assert not db.exists()


@pytest.mark.parametrize('extra', [('--tool', 'unknown_tool'), ('--arguments', '[]'), ('--meta', 'not json')])
def test_demo_rejects_legacy_or_invalid_input_without_processing(tmp_path, extra):
    db = tmp_path / 'never-created.sqlite'
    result = run_script(db, '--server', 'notes', *extra)
    assert result.returncode != 0 and 'no automatic retry or replay' in result.stderr
    assert not db.exists()


def test_multiple_calls_and_concurrent_metadata_share_one_process_and_session(tmp_path):
    db = tmp_path / 'local.sqlite'
    client = MCPClient(db, domains=(), servers={'materials': parameters(db)})
    try:
        first = client.request('materials', 'echo', {'value': 'first'})
        session = client._sessions['materials']
        def call(i):
            return client.request('materials', 'echo', {'value': str(i)}, meta={'studypilot': {'task_id': f'task-{i}'}})
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(call, range(8)))
        assert client._sessions['materials'] is session
        assert {row.data['pid'] for row in results} == {first.data['pid']}
        assert [(r.data['value'], r.data['task_id']) for r in results] == [(str(i), f'task-{i}') for i in range(8)]
        assert len([e for e in transport_events(db) if e['kind'] == 'started']) == 1
    finally:
        client.close()
    assert not client._thread.is_alive() and not client._sessions


def test_domain_connections_are_separate_and_reused(tmp_path):
    db = tmp_path / 'local.sqlite'
    client = MCPClient(db, domains=(), servers={name: parameters(db) for name in ('materials', 'notes')})
    try:
        pids = {domain: client.request(domain, 'echo', {}).data['pid'] for domain in ('materials', 'notes')}
        assert len(set(pids.values())) == 2
        assert all(client.request(domain, 'echo', {}).data['pid'] == pid for domain, pid in pids.items())
        assert len([e for e in transport_events(db) if e['kind'] == 'started']) == 2
    finally:
        client.close()


def test_disconnect_reports_unknown_execution_never_replays_and_new_instance_can_connect(tmp_path):
    db = tmp_path / 'local.sqlite'
    client = MCPClient(db, domains=(), servers={'materials': parameters(db)})
    try:
        pid = client.request('materials', 'echo', {}).data['pid']
        with pytest.raises(DataError, match='执行状态未知.*不自动重放'):
            client.request('materials', 'disconnect', {})
        with pytest.raises(DataError):
            client.request('materials', 'echo', {})
    finally:
        client.close()
    log = transport_events(db)
    assert len([e for e in log if e['kind'] == 'disconnect']) == 1
    assert len([e for e in log if e['kind'] == 'started']) == 1
    with pytest.raises(ParamError, match='已关闭'):
        client.request('materials', 'echo', {})
    newer = MCPClient(db, domains=(), servers={'materials': parameters(db)})
    try:
        result = newer.request('materials', 'echo', {})
        assert result.data['pid'] != pid and result.data['task_id'] is None
    finally:
        newer.close()
    assert len([e for e in transport_events(db) if e['kind'] == 'disconnect']) == 1


def test_early_process_exit_is_readable_and_not_restarted_implicitly(tmp_path):
    db = tmp_path / 'local.sqlite'
    client = MCPClient(db, domains=(), servers={'materials': parameters(db, mode='early-exit')})
    try:
        for _ in range(2):
            with pytest.raises(DataError, match='materials.*连接未就绪.*未重试'):
                client.request('materials', 'echo', {})
    finally:
        client.close()
    assert [e['kind'] for e in transport_events(db)] == ['started']


def test_missing_executable_and_unknown_domain_never_execute_tool(tmp_path):
    bad = StdioServerParameters(command=str(tmp_path / 'not-installed.exe'))
    client = MCPClient(tmp_path / 'local.sqlite', domains=(), servers={'notes': bad})
    try:
        with pytest.raises(ParamError, match='未配置'):
            client.request('other', 'echo', {})
        assert client._thread is None
        with pytest.raises(DataError, match='notes.*连接未就绪'):
            client.request('notes', 'echo', {})
    finally:
        client.close()


def test_invalid_response_is_not_empty_result_not_replayed_and_session_still_works(tmp_path):
    db = tmp_path / 'local.sqlite'
    client = MCPClient(db, domains=(), servers={'materials': parameters(db)})
    try:
        pid = client.request('materials', 'echo', {}).data['pid']
        with pytest.raises(DataError, match='响应无效.*不自动重放'):
            client.request('materials', 'malformed', {})
        assert client.request('materials', 'echo', {}).data['pid'] == pid
    finally:
        client.close()
    assert len([e for e in transport_events(db) if e['kind'] == 'malformed']) == 1


def test_closed_loop_during_submission_closes_coroutine_and_does_not_execute(tmp_path, monkeypatch):
    operations = []
    client = MCPClient(tmp_path / 'local.sqlite', domains=('notes',))
    client._sessions['notes'] = object()
    monkeypatch.setattr(client, '_start', lambda: None)
    def fail(operation, loop):
        operations.append(operation)
        raise RuntimeError('Event loop is closed')
    monkeypatch.setattr('studypilot.mcp.client.asyncio.run_coroutine_threadsafe', fail)
    with pytest.raises(DataError, match='执行状态未知'):
        client.request('notes', 'generate_video_notes', {'material_id': 1})
    assert len(operations) == 1 and operations[0].cr_frame is None


def process_alive(pid):
    if os.name == 'nt':
        result = subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/FO', 'CSV', '/NH'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=5)
        assert result.returncode == 0
        return any(len(row) > 1 and row[1] == str(pid) for row in csv.reader(result.stdout.splitlines()))
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_knowledge_server_reuses_notes_process_across_queries_and_releases_children(knowledge_env):
    e = knowledge_env
    first = e.tools.search_notes('local final', e.first[0])
    second = e.tools.search_notes('local final', e.second[0])
    assert first.data['found'] and second.data['found']
    log = events(e.db)
    repairs = [r for r in log if r['kind'] == 'index_repair']
    assert len(repairs) == 2 and len({r['pid'] for r in repairs}) == 1
    assert {r['material_id'] for r in repairs} == {e.first[0], e.second[0]}
    pids = {r['pid'] for r in log}
    assert len(pids) == 2
    e.tools.close()
    deadline = time.monotonic() + 10
    while any(process_alive(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(.1)
    assert not any(process_alive(pid) for pid in pids)


def test_server_lifespan_closes_one_lazy_writer_even_without_any_repair(tmp_path, monkeypatch):
    created = []
    class Writer:
        def __init__(self, *args, **kwargs):
            self.closed = 0
            created.append(self)
        def close(self):
            self.closed += 1
    monkeypatch.setattr('studypilot.mcp.knowledge.MCPClient', Writer)
    server = create_server(tmp_path / 'local.sqlite')
    async def go():
        async with server.settings.lifespan(server):
            assert len(created) == 1 and created[0].closed == 0
    asyncio.run(go())
    assert len(created) == 1 and created[0].closed == 1
