"""Real SQLite and Streamlit widgets; no model, parsing or processing calls."""

import ast
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from studypilot.errors import DataError, ParamError
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.ui.materials import initialize, material_snapshot, upload_material


@pytest.fixture
def db(tmp_path):
    path = tmp_path / 'db.sqlite'
    initialize(path)
    return path


def seed(db, *, title='测试论文.pdf', kind='pdf', status='ready', at=100):
    conn = connect(db)
    try:
        mid = repo.create_material(conn, kind=kind, status=status, title=title)
        with conn:
            conn.execute('UPDATE materials SET last_active_at=? WHERE id=?', (at, mid))
        return mid
    finally:
        conn.close()


def app(db):
    return AppTest.from_string(f'from studypilot.ui.app import main\nmain({str(db)!r})', default_timeout=20).run()


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_snapshot_order_deleted_filter_and_viewing_does_not_touch_activity(db):
    first = seed(db, at=20)
    second = seed(db, title='材料二.pdf', at=40)
    third = seed(db, title='材料三.pdf', at=40)
    seed(db, title='已删除.pdf', status='deleted', at=100)
    assert [r['id'] for r in material_snapshot(db)] == [third, second, first]
    assert [r['last_active_at'] for r in material_snapshot(db)] == [40, 40, 20]


def test_snapshot_does_not_treat_done_or_unmerged_rows_as_published_notes(db):
    mid = seed(db, status='done')
    conn = connect(db)
    try:
        repo.add_note(conn, material_id=mid, section='临时', text='中间正文', page=1)
        assert not material_snapshot(db)[0]['final_note_ready']
        with conn:
            conn.execute('UPDATE materials SET notes_merged_at=1,indexed_at=2 WHERE id=?', (mid,))
        row = material_snapshot(db)[0]
        assert row['final_note_ready'] and row['vector_index_complete'] and not row['bm25_index_complete']
    finally:
        conn.close()


def test_pdf_upload_only_receives_and_saves_locally(db, monkeypatch):
    monkeypatch.setattr('studypilot.pipeline.ingest.probe_media', lambda *a: pytest.fail('PDF does not probe video'))
    mid = upload_material(db, b'%PDF-1.4\nlocal fixture', '论文.pdf')
    conn = connect(db)
    try:
        material = repo.get_material(conn, mid)
        assert material['status'] == 'ready' and material['kind'] == 'pdf'
        assert Path(material['local_path']).read_bytes() == b'%PDF-1.4\nlocal fixture'
        assert not repo.list_notes(conn, mid)
    finally:
        conn.close()


def test_video_upload_reuses_ingest_probe(db, monkeypatch):
    monkeypatch.setattr('studypilot.pipeline.ingest.probe_media', lambda *a: SimpleNamespace(duration_ms=125000))
    mid = upload_material(db, b'local video fixture', '样例.MP4')
    row = next(r for r in material_snapshot(db) if r['id'] == mid)
    assert row['kind'] == 'video' and row['duration_ms'] == 125000 and row['status'] == 'ready'


def test_databases_in_same_directory_do_not_overwrite_uploaded_files(db):
    other = db.with_name('other.sqlite')
    initialize(other)
    assert upload_material(db, b'first database', '同名.pdf') == 1
    assert upload_material(other, b'second database', '同名.pdf') == 1
    for path, expected in ((db, b'first database'), (other, b'second database')):
        conn = connect(path)
        try:
            assert Path(repo.get_material(conn, 1)['local_path']).read_bytes() == expected
        finally:
            conn.close()


@pytest.mark.parametrize('content,name', [(b'', '空.pdf'), (b'x', '程序.exe')])
def test_bad_upload_is_reported_without_material_creation(db, content, name):
    with pytest.raises(ParamError):
        upload_material(db, content, name)
    assert material_snapshot(db) == []


def test_probe_failure_retains_failed_material(db, monkeypatch):
    def fail(*args):
        raise DataError('损坏视频')
    monkeypatch.setattr('studypilot.pipeline.ingest.probe_media', fail)
    with pytest.raises(DataError):
        upload_material(db, b'broken', '损坏.mp4')
    assert material_snapshot(db)[0]['status'] == 'failed'


def test_empty_app_and_no_processing_entrypoints(db, monkeypatch):
    monkeypatch.setattr('studypilot.llm.LLMClient.invoke', lambda *a, **k: pytest.fail('UI must not invoke models'))
    at = app(db)
    assert not at.exception and not at.radio
    assert any(e.value == '暂无材料' for e in at.info)
    assert [b.label for b in at.button] == ['导入材料', '刷新']
    assert len(at.chat_input) == 1 and not at.chat_input[0].disabled


def test_upload_click_then_rerun_does_not_duplicate_material(db):
    seed(db, title='新论文.pdf')
    at = app(db)
    at.file_uploader[0].upload('新论文.pdf', b'%PDF local fixture', 'application/pdf')
    button(at, '导入材料').click().run()
    assert not at.exception and len(material_snapshot(db)) == 2
    assert at.session_state['selected_material_id'] == 2 and at.radio[0].value == 2
    assert at.session_state['upload_epoch'] == 1
    assert at.file_uploader[0].value is None
    at.run()
    button(at, '刷新').click().run()
    assert not at.exception and len(material_snapshot(db)) == 2
    assert at.session_state['selected_material_id'] == 2 and at.radio[0].value == 2


def test_upload_error_visible_and_rerun_does_not_repeat_failed_probe(db, monkeypatch):
    calls = []
    def fail(*args):
        calls.append(1)
        raise DataError('视频无法探测')
    monkeypatch.setattr('studypilot.pipeline.ingest.probe_media', fail)
    at = app(db)
    at.file_uploader[0].upload('坏视频.mp4', b'broken', 'video/mp4')
    button(at, '导入材料').click().run()
    assert not at.exception and any('视频无法探测' in e.value for e in at.error)
    at.run()
    assert len(calls) == 1 and len(material_snapshot(db)) == 1 and at.error
    button(at, '关闭提示').click().run()
    assert not at.exception and not at.error


def test_material_selection_filter_sort_and_refresh_show_new_state(db):
    first = seed(db, title='早期论文.pdf', at=100)
    second = seed(db, title='近期视频.mp4', kind='video', at=200)
    at = app(db)
    assert not at.exception and at.radio[0].value == second
    assert at.radio[0].options[0].startswith('近期视频.mp4')
    at.radio[0].set_value(first).run()
    assert not at.exception and at.session_state['selected_material_id'] == first
    conn = connect(db)
    try:
        repo.update_material_status(conn, first, 'processing')
    finally:
        conn.close()
    button(at, '刷新').click().run()
    assert not at.exception and at.metric[0].value == '处理中'
    assert at.radio[0].value == first
    at.text_input[0].set_value('不存在的材料').run()
    assert not at.exception and any('没有匹配' in e.value for e in at.info)
    assert at.session_state['selected_material_id'] is None
    at.text_input[0].set_value('').run()
    next(s for s in at.selectbox if s.label == '状态').set_value('processing').run()
    assert not at.exception and len(at.radio[0].options) == 1


def test_radio_values_exclude_mutating_status_note_and_index_details(db):
    selected = seed(db, title='重名材料.pdf', at=100)
    seed(db, title='重名材料.pdf', at=200)
    at = app(db)
    at.radio[0].set_value(selected).run()
    labels = list(at.radio[0].options)
    assert labels == ['重名材料.pdf · #2', '重名材料.pdf · #1']
    assert at.radio[0].proto.captions[1] == '待整理 · 无笔记 · 未建索引'
    conn = connect(db)
    try:
        for status in ('processing', 'ready'):
            with conn:
                conn.execute('UPDATE materials SET status=? WHERE id=?', (status, selected))
            at.run()
            assert not at.exception and at.radio[0].options == labels
            assert at.session_state['selected_material_id'] == selected
        repo.add_note(conn, material_id=selected, section='章节', text='已提交正文', page=1)
        with conn:
            conn.execute('UPDATE materials SET notes_merged_at=1,indexed_at=2 WHERE id=?', (selected,))
        at.run()
        assert not at.exception and at.radio[0].options == labels
        assert at.radio[0].proto.captions[1] == '待整理 · 有笔记 · 向量已建'
        assert at.session_state['selected_material_id'] == selected
    finally:
        conn.close()


def test_selected_material_survives_activity_reordering(db):
    first = seed(db, title='材料一.pdf', at=100)
    selected = seed(db, title='材料二.pdf', at=200)
    third = seed(db, title='材料三.pdf', at=300)
    at = app(db)
    at.radio[0].set_value(selected).run()
    with connect(db) as conn:
        conn.execute('UPDATE materials SET last_active_at=400 WHERE id=?', (first,))
    at.run()
    assert not at.exception and at.session_state['selected_material_id'] == selected
    assert at.radio[0].options == [f'材料一.pdf · #{first}', f'材料三.pdf · #{third}', f'材料二.pdf · #{selected}']


@pytest.mark.parametrize('choice,reply', [('确认', '确认'), ('取消', '取消')])
def test_confirmation_returns_bound_reply_only_without_authorizing(db, choice, reply):
    seed(db)
    at = AppTest.from_string(f'from studypilot.ui.app import main\nmain({str(db)!r})', default_timeout=20)
    at.session_state['pending_confirmation'] = {'task_id': 'task-a', 'wait_id': 'task-a:3', 'material_ids': [1],
        'question': '是否整理材料1？可能产生模型费用，金额未知。'}
    at.run()
    button(at, choice).click().run()
    assert not at.exception
    assert at.session_state['confirmation_reply'] == {'task_id': 'task-a', 'wait_id': 'task-a:3', 'material_ids': [1], 'reply': reply}
    assert button(at, '确认').disabled and button(at, '取消').disabled
    assert material_snapshot(db)[0]['status'] == 'ready'


def test_list_read_error_is_visible_without_exception(db, monkeypatch):
    def fail(*args):
        raise sqlite3.OperationalError('database unavailable')
    monkeypatch.setattr('studypilot.ui.app.material_snapshot', fail)
    at = app(db)
    assert not at.exception and at.error


def test_streamlit_stays_in_ui_only():
    root = Path(__file__).resolve().parents[1] / 'studypilot'
    for path in root.rglob('*.py'):
        tree = ast.parse(path.read_text('utf-8'))
        modules = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        modules += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
        if path.parent.name != 'ui':
            assert not any(m and m.startswith('streamlit') for m in modules), path
