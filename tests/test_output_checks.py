"""Offline fixtures are not real model outputs or real PDF/ASR quality scores."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import sqlite3
from zipfile import ZipFile

import pytest

from eval import output_checks as checks
from studypilot.citations import citation_label
from studypilot.pipeline.pdf.mineru import _directory
from studypilot.storage.db import connect, init_schema
from studypilot.storage import repository as repo


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), 'utf-8')


def pdf_cache(db, mid, backend='pdfplumber'):
    folder = _directory(db, mid)
    texts = ['Measured value is 3 V.', 'Equation: y = x + 1.']
    dump(folder / 'blocks.json', dict(version=1, backend=backend,
        blocks=[dict(type='text', page=i + 1, text=t) for i, t in enumerate(texts)]))
    if backend == 'mineru':
        with ZipFile(folder / 'result.zip', 'w') as archive:
            archive.writestr('layout.json', json.dumps(dict(pdf_info=[dict(page_idx=i,
                preproc_blocks=[dict(type='text', lines=[dict(spans=[dict(content=t)])])]) for i, t in enumerate(texts)])))


@pytest.fixture
def data(tmp_path):
    db = tmp_path / 'db.sqlite'
    video, paper = tmp_path / 'video.mp4', tmp_path / 'paper.pdf'
    video.write_bytes(b'explicit video fixture')
    paper.write_bytes(b'explicit PDF fixture, never parsed')
    with connect(db) as conn:
        init_schema(conn)
        vid = repo.create_material(conn, kind='video', title='video', local_path=str(video), duration_ms=1000, status='done')
        pid = repo.create_material(conn, kind='pdf', title='paper', local_path=str(paper), status='done')
        repo.add_transcript_segment(conn, material_id=vid, start_ms=0, end_ms=500, text='The measured value is 3 V.')
        vnote = repo.add_note(conn, material_id=vid, section='value', text='Measured 3 V.', start_ms=0, end_ms=500)
        pnote = repo.add_note(conn, material_id=pid, section='value', text='Measured 3 V.', page=1)
        conn.execute('UPDATE materials SET notes_merged_at=1')
    pdf_cache(db, pid)
    catalog = dict(version=1, materials={
        'video': dict(title='video fixture', kind='video', source_url='https://example.invalid/video', sha256=checks.file_digest(video)),
        'paper': dict(title='paper fixture', kind='pdf', source_url='https://example.invalid/paper', sha256=checks.file_digest(paper))},
        scenarios=[dict(id='v', task='Explain the value with citation.', anchors={'video': dict(start_ms=0, end_ms=500)}),
                   dict(id='p', task='Explain the value with citation.', anchors={'paper': dict(pages=[1, 2])})])
    bindings = {'video': dict(db='db.sqlite', material_id=vid), 'paper': dict(db='db.sqlite', material_id=pid)}
    citations = [dict(material='video', material_id=vid, note_id=vnote, start_ms=0, end_ms=500),
                 dict(material='paper', material_id=pid, note_id=pnote, page=1)]
    outputs = [dict(scenario_id=sid, text='Measured 3 V. ' + citation_label(c), citations=[c]) for sid, c in zip(('v', 'p'), citations)]
    return SimpleNamespace(db=db, video=video, paper=paper, catalog=catalog, bindings=bindings, outputs=outputs,
        vid=vid, pid=pid, vnote=vnote, pnote=pnote, base=tmp_path)


def run(data, reviews=(), **kwargs):
    return checks.evaluate(data.catalog, data.bindings, data.outputs, reviews, base=data.base, **kwargs)


def reviewed(data):
    report = run(data)
    return [dict(scenario_id=row['scenario_id'], review_key=row['review_key'], reviewer='fixture reviewer',
        numbers_formulas=dict(verdict='pass', reason='The value and unit agree with saved source.', checkpoints=['3 V and its subject match the indicated source.']),
        grounding=dict(verdict='pass', reason='Claim supported by saved source.', checkpoints=['No additional claims in this fixture.'])) for row in report['cases']]


def test_shipped_catalog_has_twenty_tasks_four_materials_and_explicit_missing_links():
    catalog = checks.validate_catalog(checks.read_json(checks.ROOT / 'eval/scenarios.json'))
    assert len(catalog['scenarios']) == 20 and len(catalog['materials']) == 4
    assert sum(m['source_url'] is None for m in catalog['materials'].values()) == 2
    assert any(m.get('layout') == 'two_column' for m in catalog['materials'].values())
    assert not any(key in m for m in catalog['materials'].values() for key in ('text', 'body', 'transcripts'))


def test_known_positive_separates_automatic_and_human_metrics_and_degraded_group(data):
    result = run(data, reviewed(data))
    assert result['status'] == 'pass' and result['scope']['full_catalog']
    assert result['primary_group'] == 'normal' and result['degraded_material_rate'] == .5
    assert result['groups']['normal']['cases'] == result['groups']['degraded']['cases'] == 1
    for metric in checks.METRICS:
        assert result['summary']['metrics'][metric]['pass_rate'] == 1
        assert result['summary']['metrics'][metric]['coverage'] == 1
    assert result['metric_methods']['grounding'] == 'human_checkpoints'


def test_missing_reviews_are_pending_not_perfect_scores(data):
    result = run(data)
    assert result['status'] == 'pending'
    assert result['summary']['metrics']['citation_location']['pass'] == 2
    for metric in checks.METRICS[1:]:
        assert result['summary']['metrics'][metric]['pending'] == 2
        assert result['summary']['metrics'][metric]['pass_rate'] is None
        assert result['summary']['metrics'][metric]['coverage'] == 0


@pytest.mark.parametrize('metric', checks.METRICS[1:])
def test_known_human_counterexamples_fail_even_with_valid_citations(data, metric):
    data.outputs[0]['text'] = 'Measured 30 V and the device cures illness. ' + citation_label(data.outputs[0]['citations'][0])
    reviews = reviewed(data)
    reviews[0][metric] = dict(verdict='fail', reason='Known fixture counterexample.', checkpoints=['30 V conflicts with 3 V; the source makes no medical claim.'])
    result = run(data, reviews)
    assert result['cases'][0]['metrics']['citation_location'] == 'pass'
    assert result['status'] == 'fail' and result['cases'][0]['metrics'][metric] == 'fail'


@pytest.mark.parametrize('change', ('missing_label', 'invented_label', 'unknown_note', 'wrong_note_range', 'wrong_material', 'wrong_type', 'boolean_id', 'out_of_bounds', 'gap'))
def test_citation_counterexamples_are_failures_not_valid_locations(data, change):
    output = data.outputs[0]
    citation = output['citations'][0]
    if change == 'missing_label':
        output['text'] = 'Measured 3 V.'
    elif change == 'invented_label':
        output['text'] += ' [材料999/第99页]'
    elif change == 'unknown_note':
        citation['note_id'] = 999
    elif change == 'wrong_note_range':
        citation['end_ms'] = 400
    elif change == 'wrong_material':
        citation['material'] = 'paper'
    elif change == 'wrong_type':
        citation.update(page=1)
    elif change == 'boolean_id':
        citation['material_id'] = True
    elif change == 'out_of_bounds':
        citation.pop('note_id')
        citation['end_ms'] = 1001
    else:
        citation.pop('note_id')
        citation.update(start_ms=600, end_ms=900)
    result = run(data)
    assert result['cases'][0]['metrics']['citation_location'] == 'fail'
    assert result['status'] == 'fail'


def test_pdf_physical_pages_and_multi_page_note_locations(data):
    with connect(data.db) as conn:
        conn.execute('UPDATE notes SET pages_json=? WHERE id=?', ('[1,2]', data.pnote))
    citation = data.outputs[1]['citations'][0]
    citation['pages'] = [1, 2]
    data.outputs[1]['text'] = 'Measured 3 V. ' + citation_label(citation)
    assert run(data)['cases'][1]['metrics']['citation_location'] == 'pass'
    citation['pages'] = [1, 3]
    assert run(data)['cases'][1]['metrics']['citation_location'] == 'fail'


@pytest.mark.parametrize('change', ('output', 'source'))
def test_old_reviews_do_not_grade_changed_outputs_or_source_snapshots(data, change):
    reviews = reviewed(data)
    if change == 'output':
        data.outputs[0]['text'] = 'A paraphrase. ' + citation_label(data.outputs[0]['citations'][0])
    else:
        with connect(data.db) as conn:
            conn.execute('UPDATE transcript_segments SET text=?', ('Revised saved transcription.',))
    result = run(data, reviews)
    assert result['cases'][0]['review_state'] == 'stale'
    assert result['cases'][0]['metrics']['grounding'] == 'pending'
    assert result['summary']['metrics']['grounding']['coverage'] == .5


def test_numeric_not_applicable_is_explicit_not_a_pass(data):
    data.outputs[0]['text'] = 'The measurement is reported. ' + citation_label(data.outputs[0]['citations'][0])
    reviews = reviewed(data)
    reviews[0]['numbers_formulas'] = dict(verdict='not_applicable', reason='This reviewed output contains no numbers or formulas.')
    result = run(data, reviews)
    metric = result['summary']['metrics']['numbers_formulas']
    assert metric['not_applicable'] == 1 and metric['pass'] == 1
    reviews[0]['grounding'] = dict(verdict='not_applicable', reason='Not allowed.')
    assert run(data, reviews)['cases'][0]['status'] == 'error'


def test_index_status_changes_do_not_expire_native_source_fact_reviews(data):
    reviews = reviewed(data)
    with connect(data.db) as conn:
        conn.execute('UPDATE materials SET indexed_at=2')
    result = run(data, reviews)
    assert result['status'] == 'pass'
    assert all(row['review_state'] == 'matched' for row in result['cases'])


@pytest.mark.parametrize('change', ('binding', 'database', 'material', 'file', 'hash', 'cache', 'output', 'anchor', 'unmerged', 'deleted', 'old_schema'))
def test_missing_or_inconsistent_inputs_are_reported_not_skipped(data, change):
    if change == 'binding':
        data.bindings.pop('video')
    elif change == 'database':
        data.bindings['video']['db'] = 'missing.sqlite'
    elif change == 'material':
        data.bindings['video']['material_id'] = 999
    elif change == 'file':
        data.video.unlink()
    elif change == 'hash':
        data.catalog['materials']['video']['sha256'] = '0' * 64
    elif change == 'cache':
        (_directory(data.db, data.pid) / 'blocks.json').unlink()
    elif change == 'output':
        data.outputs.pop(0)
    elif change == 'anchor':
        data.catalog['scenarios'][0]['anchors']['video']['end_ms'] = 2000
    elif change in ('unmerged', 'deleted'):
        with connect(data.db) as conn:
            conn.execute('UPDATE materials SET ' + ('notes_merged_at=NULL' if change == 'unmerged' else "status='deleted'") + ' WHERE id=?', (data.vid,))
    elif change == 'old_schema':
        with connect(data.db) as conn:
            conn.execute('ALTER TABLE notes DROP COLUMN pages_json')
    result = run(data)
    assert result['status'] == 'error' and result['summary']['cases'] == 2
    assert result['summary']['errors'] >= 1
    assert any(row.get('error') for row in result['cases'])
    assert not (data.base / 'missing.sqlite').exists()


def test_normal_parser_is_not_mislabeled_as_fallback(data):
    pdf_cache(data.db, data.pid, 'mineru')
    result = run(data)
    assert result['groups']['normal']['cases'] == 2
    assert result['groups']['degraded']['cases'] == 0 and result['degraded_material_rate'] == 0


def test_read_only_evaluation_does_not_touch_database_cache_or_external_services(data, monkeypatch):
    import socket
    def denied(*args, **kwargs):
        raise AssertionError('Evaluation must not access network')
    monkeypatch.setattr(socket.socket, 'connect', denied)
    files = [p for p in data.base.rglob('*') if p.is_file()]
    before = {str(p): checks.file_digest(p) for p in files}
    assert run(data)['status'] == 'pending'
    assert {str(p): checks.file_digest(p) for p in files} == before


@pytest.mark.parametrize('change', ('duplicate_case', 'duplicate_output', 'unknown_output', 'bad_range', 'bad_url', 'bad_hash', 'bad_review'))
def test_malformed_scenario_inputs_are_rejected(data, change):
    if change == 'duplicate_case':
        data.catalog['scenarios'].append(deepcopy(data.catalog['scenarios'][0]))
    elif change == 'duplicate_output':
        data.outputs.append(deepcopy(data.outputs[0]))
    elif change == 'unknown_output':
        data.outputs[0]['scenario_id'] = 'unknown'
    elif change == 'bad_range':
        data.catalog['scenarios'][0]['anchors']['video']['start_ms'] = True
    elif change == 'bad_url':
        data.catalog['materials']['video']['source_url'] = 'file:///local'
    elif change == 'bad_hash':
        data.catalog['materials']['video']['sha256'] = 'not a hash'
    else:
        with pytest.raises(ValueError):
            run(data, [dict(scenario_id='unknown')])
        return
    with pytest.raises(ValueError):
        run(data)


@pytest.mark.parametrize('text', ('{"x":1,"x":2}', '{"x":NaN}'))
def test_duplicate_json_keys_and_nonfinite_values_are_not_silently_loaded(tmp_path, text):
    path = tmp_path / 'bad.json'
    path.write_text(text, 'utf-8')
    with pytest.raises(ValueError):
        checks.read_json(path)


def test_selected_scope_and_missing_links_do_not_claim_complete_benchmark(data):
    data.catalog['materials']['video']['source_url'] = None
    result = run(data, reviewed(data), selected=['v'])
    assert result['scope'] == dict(selected=1, total=2, full_catalog=False)
    assert not result['catalog_ready'] and result['status'] == 'pending'
    assert result['missing_source_links'] == ['video']
    with pytest.raises(ValueError):
        run(data, selected=['unknown'])


@pytest.mark.parametrize('status', ('pass', 'fail', 'pending', 'error'))
def test_cli_exit_codes_persisted_reports_and_no_overwriting(data, status, capsys):
    reviews = reviewed(data)
    if status == 'fail':
        reviews[0]['grounding']['verdict'] = 'fail'
    elif status == 'pending':
        reviews = []
    elif status == 'error':
        data.bindings.pop('video')
    for name, value in (('catalog', data.catalog), ('bindings', data.bindings), ('outputs', data.outputs), ('reviews', reviews)):
        dump(data.base / (name + '.json'), value)
    report = data.base / 'report.json'
    args = [part for name in ('catalog', 'bindings', 'outputs', 'reviews') for part in ('--' + name, str(data.base / (name + '.json')))]
    args.extend(['--report', str(report)])
    assert checks.main(args) == {'pass': 0, 'fail': 1, 'error': 2, 'pending': 3}[status]
    assert checks.read_json(report)['status'] == status
    original = report.read_bytes()
    assert checks.main(args) == 2 and report.read_bytes() == original
