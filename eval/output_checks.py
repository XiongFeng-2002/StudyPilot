"""Offline citation checks and explicitly human-reviewed factual metrics."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import urlsplit

from studypilot.citations import citation_label
from studypilot.errors import DataError
from studypilot.pipeline.pdf.source import read_cached_pages
from studypilot.tools.readers import ReadTools

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('citation_location', 'numbers_formulas', 'grounding')
MARKER = re.compile(r'\[材料[^\]\n]*\]')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('重复JSON字段：' + key)
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text('utf-8'), object_pairs_hook=_unique,
        parse_constant=_invalid_constant)


def _invalid_constant(value):
    raise ValueError('非法JSON数值：' + value)


def _positive(value):
    return type(value) is int and value > 0


def _range(location, kind):
    if kind == 'pdf':
        pages = location.get('pages')
        if not isinstance(pages, list) or not pages or any(not _positive(p) for p in pages) or pages != sorted(set(pages)):
            raise ValueError('PDF定位须为递增、去重的物理页列表')
    else:
        start, end = location.get('start_ms'), location.get('end_ms')
        if type(start) is not int or start < 0 or type(end) is not int or end <= start:
            raise ValueError('视频定位须为非空毫秒区间')


def validate_catalog(catalog):
    if not isinstance(catalog, dict) or catalog.get('version') != 1:
        raise ValueError('场景清单版本无效')
    materials, cases = catalog.get('materials'), catalog.get('scenarios')
    if not isinstance(materials, dict) or not materials or not isinstance(cases, list) or not cases:
        raise ValueError('场景清单缺材料或任务')
    for key, material in materials.items():
        if not key or not isinstance(material, dict) or material.get('kind') not in ('video', 'pdf') or not material.get('title'):
            raise ValueError('材料声明无效')
        if not re.fullmatch(r'[0-9a-f]{64}', material.get('sha256', '')):
            raise ValueError('材料缺原文件SHA256：' + key)
        url = material.get('source_url')
        if url is not None and (not isinstance(url, str) or urlsplit(url).scheme not in ('http', 'https') or not urlsplit(url).netloc):
            raise ValueError('来源链接无效：' + key)
    seen = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) or not case['id'] or case['id'] in seen:
            raise ValueError('场景ID缺失或重复')
        seen.add(case['id'])
        if not isinstance(case.get('task'), str) or not case['task'].strip() or not isinstance(case.get('anchors'), dict) or not case['anchors']:
            raise ValueError('场景缺任务或参考定位：' + case['id'])
        for key, location in case['anchors'].items():
            if key not in materials or not isinstance(location, dict):
                raise ValueError('场景引用未知材料：' + key)
            _range(location, materials[key]['kind'])
    return catalog


def index_rows(rows, known, label):
    if not isinstance(rows, list):
        raise ValueError(label + '须为JSON数组')
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.get('scenario_id') not in known or row['scenario_id'] in result:
            raise ValueError(label + '场景ID缺失、重复或不在清单中')
        result[row['scenario_id']] = row
    return result


def load_material(spec, binding, base):
    if not isinstance(binding, dict) or not isinstance(binding.get('db'), str) or not _positive(binding.get('material_id')):
        raise ValueError('缺少有效数据库/材料ID绑定')
    db = (base / binding['db']).resolve()
    with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        material = conn.execute('SELECT * FROM materials WHERE id=?', (binding['material_id'],)).fetchone()
        if material is None or material['kind'] != spec['kind']:
            raise ValueError('材料不存在或类型不匹配')
        source = Path(material['local_path'] or '')
        source = source if source.is_absolute() else ROOT / source
        if not source.is_file() or file_digest(source) != spec['sha256']:
            raise ValueError('原文件缺失或SHA256与清单不一致')
        notes = ReadTools(conn, track_access=False).get_note(material['id'])
        if not notes.data.get('final_note_ready') or notes.outcome.value == 'incomplete':
            raise ValueError('最终笔记不可用：' + str(notes.reason))
        pages, transcripts = None, []
        if spec['kind'] == 'pdf':
            pages = read_cached_pages(db, material['id'])
            if not pages:
                raise ValueError('缺少逐物理页正文缓存')
        else:
            transcripts = [dict(r) for r in conn.execute(
                'SELECT start_ms,end_ms,text FROM transcript_segments WHERE material_id=? ORDER BY start_ms,id', (material['id'],))]
            if not transcripts:
                raise ValueError('缺少转写原文')
        return dict(material=dict(material), notes=notes.data['notes'], pages=pages, transcripts=transcripts,
            degraded=notes.outcome.value == 'degraded', degradation_reason=notes.reason,
            coverage_complete=notes.data.get('coverage_complete'),
            snapshot=digest(dict(source=spec['sha256'], pages=pages, transcripts=transcripts)))


def location_exists(source, location):
    material = source['material']
    if material['kind'] == 'pdf':
        pages = location.get('pages', [location.get('page')])
        return all(_positive(p) and p <= len(source['pages']) and source['pages'][p - 1].strip() for p in pages)
    start, end = location.get('start_ms'), location.get('end_ms')
    end = start + 1 if end is None and type(start) is int else end
    return (type(start) is int and type(end) is int and 0 <= start < end <= material['duration_ms']
        and any(t['start_ms'] < end and t['end_ms'] > start and t['text'].strip() for t in source['transcripts']))


def check_citations(output, sources):
    text, citations = output.get('text'), output.get('citations')
    if not isinstance(text, str) or not text.strip() or not isinstance(citations, list):
        raise ValueError('输出须有非空text和citations数组')
    errors, labels = [], {}
    for index, citation in enumerate(citations):
        try:
            if not isinstance(citation, dict) or citation.get('material') not in sources:
                raise ValueError('引用不属于本场景材料')
            source = sources[citation['material']]
            material = source['material']
            location = {**citation, 'material_id': material['id']}
            if type(citation.get('material_id', material['id'])) is not int or citation.get('material_id', material['id']) != material['id']:
                raise ValueError('引用材料ID与绑定冲突')
            label = citation_label(location)
            if material['kind'] == 'pdf' and location.get('page') is None or material['kind'] == 'video' and location.get('page') is not None:
                raise ValueError('引用定位与材料类型不一致')
            if not location_exists(source, location):
                raise ValueError('原文定位不存在或没有已存原文')
            if location.get('note_id') is not None:
                note = next((n for n in source['notes'] if n['note_id'] == location['note_id']), None)
                if note is None or note.get('label') != label or note['text'] in ('[本节未完成]', '[画面缺失]'):
                    raise ValueError('引用条目不存在或定位不一致')
            if citation.get('label', label) != label or label in labels and labels[label] != citation['material']:
                raise ValueError('引用标签冲突或跨库材料ID歧义')
            labels[label] = citation['material']
        except (ValueError, TypeError, KeyError, DataError) as exc:
            errors.append(f'引用{index}：{exc}')
    markers = set(MARKER.findall(text))
    if not citations or not markers or markers != set(labels) or '[材料' in MARKER.sub('', text):
        errors.append('正文中的引用标签缺失、无效或与结构化引用不一致')
    return ('fail' if errors else 'pass'), errors


def human_metric(review, metric, review_key):
    if review is None or review.get('review_key') != review_key:
        return 'pending'
    if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip():
        raise ValueError('人工复核缺reviewer')
    check = review.get(metric)
    if check is None:
        return 'pending'
    if not isinstance(check, dict) or check.get('verdict') not in ('pass', 'fail', 'pending', 'not_applicable'):
        raise ValueError('人工复核判定无效：' + metric)
    if not isinstance(check.get('reason'), str) or not check['reason'].strip():
        raise ValueError('人工复核须说明判定原因')
    if check['verdict'] == 'not_applicable':
        if metric != 'numbers_formulas':
            raise ValueError('事实支持不能标为不适用')
    elif check['verdict'] in ('pass', 'fail'):
        points = check.get('checkpoints')
        if not isinstance(points, list) or not points or any(not isinstance(p, str) or not p.strip() for p in points):
            raise ValueError('人工复核须填写逐项对照的检查点')
    return check['verdict']


def summarize(rows, metrics=METRICS):
    result = {}
    for metric in metrics:
        counts = Counter(row['metrics'][metric] for row in rows)
        checked = counts['pass'] + counts['fail']
        eligible = len(rows) - counts['not_applicable']
        result[metric] = {status: counts[status] for status in ('pass', 'fail', 'pending', 'not_applicable')}
        result[metric].update(pass_rate=counts['pass'] / checked if checked else None,
            coverage=checked / eligible if eligible else None)
    return dict(cases=len(rows), errors=sum(r['status'] == 'error' for r in rows), metrics=result)


def evaluate(catalog, bindings, outputs, reviews=(), *, base=ROOT, selected=None):
    validate_catalog(catalog)
    known = {case['id'] for case in catalog['scenarios']}
    if selected is not None and (not selected or len(selected) != len(set(selected)) or set(selected) - known):
        raise ValueError('所选场景为空、重复或不存在')
    if not isinstance(bindings, dict):
        raise ValueError('材料绑定须为JSON对象')
    output_rows = index_rows(outputs, known, '输出')
    review_rows = index_rows(list(reviews), known, '复核')
    cached, rows = {}, []
    for case in catalog['scenarios']:
        if selected is not None and case['id'] not in selected:
            continue
        row = dict(scenario_id=case['id'], status='pending', group='unavailable',
            metrics={m: 'pending' for m in METRICS})
        try:
            sources = {}
            for key, anchor in case['anchors'].items():
                if key not in cached:
                    cached[key] = load_material(catalog['materials'][key], bindings.get(key), Path(base))
                sources[key] = cached[key]
                anchor_location = anchor if 'pages' not in anchor else {**anchor, 'page': anchor['pages'][0]}
                if not location_exists(sources[key], anchor_location):
                    raise ValueError('场景参考定位不可用：' + key)
            row['group'] = 'degraded' if any(s['degraded'] for s in sources.values()) else 'normal'
            row['degradation_reasons'] = {k: s['degradation_reason'] for k, s in sources.items() if s['degraded']}
            if case['id'] not in output_rows:
                raise ValueError('缺少本场景输出，不跳过')
            output = output_rows[case['id']]
            row['review_key'] = digest(dict(output=output, scenario=case,
                sources={k: s['snapshot'] for k, s in sources.items()}))
            row['metrics']['citation_location'], row['citation_errors'] = check_citations(output, sources)
            review = review_rows.get(case['id'])
            row['review_state'] = 'missing' if review is None else 'matched' if review.get('review_key') == row['review_key'] else 'stale'
            for metric in METRICS[1:]:
                row['metrics'][metric] = human_metric(review, metric, row['review_key'])
            row['status'] = 'fail' if 'fail' in row['metrics'].values() else 'pending' if 'pending' in row['metrics'].values() else 'pass'
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        rows.append(row)
    pending_links = [key for key, m in catalog['materials'].items() if not m.get('source_url')]
    status = ('error' if any(r['status'] == 'error' for r in rows) else 'fail' if any(r['status'] == 'fail' for r in rows)
        else 'pending' if pending_links or any(r['status'] == 'pending' for r in rows) else 'pass')
    return dict(version=1, status=status, catalog_ready=not pending_links, missing_source_links=pending_links,
        scope=dict(selected=len(rows), total=len(known), full_catalog=len(rows) == len(known)),
        primary_group='normal', degraded_material_rate=sum(s['degraded'] for s in cached.values()) / len(cached) if cached else None,
        material_provenance={k: dict(degraded=s['degraded'], reason=s['degradation_reason'],
            coverage_complete=s['coverage_complete'], snapshot=s['snapshot']) for k, s in cached.items()},
        metric_methods=dict(citation_location='automatic_location_only', numbers_formulas='human_checkpoints', grounding='human_checkpoints'),
        reference_scope='已存ASR/物理页解析正文；不是对原音视频或PDF解析准确率的再次评测',
        summary=summarize(rows), groups={group: summarize([r for r in rows if r['group'] == group])
            for group in ('normal', 'degraded', 'unavailable')}, cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=ROOT / 'eval/scenarios.json')
    parser.add_argument('--bindings', type=Path, required=True)
    parser.add_argument('--outputs', type=Path, required=True)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate(read_json(args.catalog), read_json(args.bindings), read_json(args.outputs),
            read_json(args.reviews) if args.reviews else [], base=args.bindings.resolve().parent, selected=args.cases)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps(dict(status=report['status'], primary=report['groups']['normal'],
            degraded_material_rate=report['degraded_material_rate'], catalog_ready=report['catalog_ready']), ensure_ascii=False))
        return {'pass': 0, 'fail': 1, 'error': 2, 'pending': 3}[report['status']]
    except Exception as exc:
        print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}'), ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
