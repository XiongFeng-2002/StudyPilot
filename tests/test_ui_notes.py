"""Read-only notes, true source text and Streamlit rendering; no model calls."""
from dataclasses import asdict
import json

import pytest
from streamlit.testing.v1 import AppTest

from studypilot.errors import ParamError
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.mineru import _directory, _save
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.tools.readers import ReadTools
from studypilot.ui.materials import note_snapshot
from studypilot.ui.notes import position
from test_ui_materials import db, app, button, seed


def published(db, *, kind='video', section='背景', text='笔记总结，不是原文', start_ms=1000, end_ms=3000):
    mid = seed(db, kind=kind, title='可读材料', at=10)
    with connect(db) as conn:
        if kind == 'video':
            with conn:
                conn.execute('UPDATE materials SET duration_ms=10000 WHERE id=?', (mid,))
        nid = repo.add_note(conn, material_id=mid, section=section, text=text,
            start_ms=start_ms if kind == 'video' else None, end_ms=end_ms if kind == 'video' else None,
            page=2 if kind == 'pdf' else None)
        with conn:
            conn.execute('UPDATE materials SET notes_merged_at=1 WHERE id=?', (mid,))
    return mid, nid


def transcript(db, mid, start=0, end=5000, text='真实字幕原文'):
    with connect(db) as conn:
        repo.add_transcript_segment(conn, material_id=mid, start_ms=start, end_ms=end, text=text)


def test_passive_note_and_source_reads_never_touch_material_or_database_rows(db):
    mid, nid = published(db)
    transcript(db, mid)
    with connect(db) as conn:
        before = list(conn.iterdump())
    for _ in range(3):
        result, selected, source = note_snapshot(db, mid, nid)
        assert result.data['final_note_ready'] and selected['note_id'] == nid
        assert source.data['text'] == '真实字幕原文' and '笔记总结' not in source.data['text']
    with connect(db) as conn:
        assert list(conn.iterdump()) == before


def test_read_tools_opt_out_operates_on_a_query_only_connection_and_default_still_touches(db):
    mid, _ = published(db)
    transcript(db, mid)
    with connect(db) as conn:
        conn.execute('PRAGMA query_only=ON')
        reads = ReadTools(conn, track_access=False)
        reads.get_note(mid)
        reads.read_source(mid, start_ms=0, end_ms=2000)
        reads.list_materials()
        assert repo.get_material(conn, mid)['last_active_at'] == 10
        conn.execute('PRAGMA query_only=OFF')
        ReadTools(conn).get_note(mid)
        assert repo.get_material(conn, mid)['last_active_at'] > 10


@pytest.mark.parametrize('invalid', [0, None, 'false'])
def test_track_access_requires_a_boolean(db, invalid):
    with connect(db) as conn, pytest.raises(ParamError):
        ReadTools(conn, track_access=invalid)


def test_timepoint_reads_only_actual_covering_transcript_and_retains_anchor(db):
    mid, nid = published(db, end_ms=None)
    transcript(db, mid, 0, 2000, '覆盖锚点的字幕')
    transcript(db, mid, 3000, 4000, '不能借用的后文')
    result, selected, source = note_snapshot(db, mid, nid)
    assert selected['start_ms'] == 1000 and selected['end_ms'] is None
    assert source.data['requested_range'] == {'start_ms': 0, 'end_ms': 2000}
    assert source.data['text'] == '覆盖锚点的字幕'
    assert position(selected) == '00:01' and position(source.data) == '00:00 – 00:02'


def test_timepoint_in_gap_has_no_neighbor_substitution(db):
    mid, nid = published(db, end_ms=None)
    transcript(db, mid, 0, 1000, '左侧字幕，右端不包含')
    transcript(db, mid, 1500, 2000, '右侧邻近字幕')
    _, selected, source = note_snapshot(db, mid, nid)
    assert selected and '不以邻近片段' in source.reason and not source.data


def test_cross_material_and_deleted_or_replaced_note_ids_cannot_read_a_source(db):
    first, old = published(db)
    second, other = published(db)
    transcript(db, first, text='材料一原文')
    transcript(db, second, text='材料二原文')
    assert note_snapshot(db, first, other)[1:] == (None, None)
    with connect(db) as conn:
        with conn:
            conn.execute('DELETE FROM notes WHERE id=?', (old,))
    assert note_snapshot(db, first, old)[1:] == (None, None)


def test_unmerged_body_never_reaches_ui_and_failed_marker_remains_visible(db):
    mid = seed(db)
    with connect(db) as conn:
        repo.add_note(conn, material_id=mid, section='临时', text='UNCOMMITTED_SECRET', page=1)
        repo.add_note(conn, material_id=mid, section='失败章节', text='[本节未完成]', page=2)
    at = app(db)
    assert not at.exception and any('[本节未完成]' in w.value for w in at.warning)
    assert not at.text and not any(b.label.startswith('[材料') for b in at.button)
    assert 'UNCOMMITTED_SECRET' not in str(at)


def test_cached_pdf_multi_page_source_keeps_noncontiguous_pages_and_degradation(db):
    mid, nid = published(db, kind='pdf')
    with connect(db) as conn:
        with conn:
            conn.execute('UPDATE notes SET pages_json=? WHERE id=?', (json.dumps([2, 5]), nid))
    directory = _directory(db, mid)
    _save(directory / 'blocks.json', {'version': 1, 'backend': 'pdfplumber', 'blocks': [
        asdict(PdfBlock(f'Original physical page {p}', 'text', p)) for p in range(1, 6)]})
    result, selected, source = note_snapshot(db, mid, nid)
    assert result.reason and '降级' in result.reason
    assert position(selected) == '第2、5页'
    assert [p['page'] for p in source.data['pages']] == [2, 5]
    assert source.data['text'] == 'Original physical page 2\n\nOriginal physical page 5'
    at = app(db)
    assert not at.exception and any('降级' in w.value for w in at.warning)
    next(b for b in at.button if b.label.startswith('[材料')).click().run()
    assert not at.exception and at.code[0].value == '第2、5页'
    assert any(t.value == 'Original physical page 2' for t in at.text)
    assert not any(t.value == 'Original physical page 3' for t in at.text)


def test_missing_source_is_visible_without_replacing_it_with_note_body(db):
    _, _ = published(db, kind='pdf')
    at = app(db)
    next(b for b in at.button if b.label.startswith('[材料')).click().run()
    assert not at.exception and any('逐页正文缓存' in w.value for w in at.warning)
    assert sum(t.value == '笔记总结，不是原文' for t in at.text) == 1
    assert at.code[0].value == '第2页'


def test_video_source_render_refresh_and_material_switch_do_not_mix_quotes(db):
    first, nid = published(db)
    second, _ = published(db, text='另一份笔记')
    transcript(db, first, text='材料一字幕')
    at = app(db)
    at.radio[0].set_value(first).run()
    next(b for b in at.button if b.key == f'source-{first}-{nid}').click().run()
    assert not at.exception and any(t.value == '材料一字幕' for t in at.text)
    assert at.code[0].value == '00:01 – 00:03'
    button(at, '刷新').click().run()
    assert any(t.value == '材料一字幕' for t in at.text)
    at.radio[0].set_value(second).run()
    assert not at.exception and not at.code
    assert not any(t.value == '材料一字幕' for t in at.text)
    with connect(db) as conn:
        assert repo.get_material(conn, first)['last_active_at'] == 10


def test_chapter_switch_clears_quote_and_long_note_renders_without_processing(db):
    mid, nid = published(db, text='长内容' * 4000)
    transcript(db, mid)
    with connect(db) as conn:
        repo.add_note(conn, material_id=mid, section='第二章', text='第二章正文', start_ms=4000)
    at = app(db)
    assert not at.exception and any(t.value == '长内容' * 4000 for t in at.text)
    next(b for b in at.button if b.key == f'source-{mid}-{nid}').click().run()
    chapter = next(s for s in at.selectbox if s.label == '章节')
    chapter.set_value('第二章').run()
    assert not at.exception and not at.code and any(t.value == '第二章正文' for t in at.text)


def test_missing_visual_marker_and_invalid_location_are_not_source_buttons(db):
    mid, nid = published(db)
    with connect(db) as conn:
        repo.add_note(conn, material_id=mid, section='背景', text='[画面缺失]', start_ms=0)
        with conn:
            conn.execute('UPDATE notes SET start_ms=-1 WHERE id=?', (nid,))
    at = app(db)
    assert not at.exception and any('[画面缺失]' in w.value for w in at.warning)
    assert any('定位不可用' in c.value for c in at.caption)
    assert not any(b.label.startswith('[材料') for b in at.button)


@pytest.mark.parametrize('data,expected', [
    ({'material_id': 3, 'phase': 'asr', 'completed': 2, 'total': 4}, '音频转写 · 已完成2 / 共4片'),
    ({'material_id': 3, 'phase': 'paper_draft', 'completed': 3, 'total': 3}, '论文草稿 · 已完成3 / 共3批'),
    ({'material_id': 3, 'phase': 'describe_pdf_figures', 'completed': 0, 'total': 5}, '图表描述 · 已完成0 / 共5张'),
])
def test_progress_uses_real_completed_count_and_phase_unit(data, expected):
    at = AppTest.from_string(f'from studypilot.ui.notes import render_progress\nrender_progress({data!r})').run()
    assert not at.exception and at.get('progress')[0].proto.value == data['completed'] / data['total'] * 100
    assert expected in at.get('progress')[0].proto.text


@pytest.mark.parametrize('data', [{}, {'completed': 0, 'total': 0}, {'completed': 4, 'total': 2},
    {'completed': True, 'total': 2}, {'completed': 1.5, 'total': 2}])
def test_unknown_progress_does_not_invent_a_percentage(data):
    at = AppTest.from_string(f'from studypilot.ui.notes import render_progress\nrender_progress({data!r})').run()
    assert not at.exception and not at.get('progress') and at.caption[0].value == '正在处理'


def test_copy_position_preserves_milliseconds_and_does_not_collapse_page_gaps():
    assert position({'start_ms': 750123, 'end_ms': 1100000}) == '12:30.123 – 18:20'
    assert position({'page': 2, 'pages': [2, 5]}) == '第2、5页'
