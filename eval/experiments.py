"""Three fixed-input experiments; providers are explicitly injected, never auto-loaded."""
import argparse
from dataclasses import asdict, is_dataclass
import json
import math
from pathlib import Path
import time

from studypilot.kb.retrieval import rrf
from studypilot.pipeline.video.asr import plan_slices
from .output_checks import digest, file_digest, read_json

MODES = ('vector', 'hybrid', 'hybrid_rerank')
MINUTES = (1, 5, 10, 20, 30)
BATCHES = (1, 3, 5, 10, 20)


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def start(directory, kind, inputs, metadata):
    if (not isinstance(metadata, dict) or set(metadata) != {'provider', 'models', 'versions', 'run_id'}
            or any(not isinstance(metadata[k], str) or not metadata[k].strip() for k in metadata)):
        raise ValueError('实验须记录服务商、模型、版本说明及本轮ID，不含凭据')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = dict(kind=kind, inputs=inputs, fingerprint=digest(inputs), metadata=metadata, started_at=time.time())
    write(directory / 'manifest.json', manifest)
    return directory, manifest


def capture(directory, name, operation, partial=None):
    started = time.perf_counter()
    record = dict(name=name, started_at=time.time(), status='error')
    try:
        value = operation()
        record.update(status='ok', raw=asdict(value) if is_dataclass(value) else value)
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
        if partial is not None:
            record['raw_partial'] = partial
    record.update(elapsed_s=time.perf_counter()-started, ended_at=time.time())
    write(directory / (name+'.json'), record)
    return record


def ranking_metrics(ranking, relevance):
    if (not isinstance(ranking, list) or any(not isinstance(n, str) or not n for n in ranking)
            or len(ranking) != len(set(ranking)) or not isinstance(relevance, dict) or not relevance
            or any(not isinstance(n, str) or type(g) is not int or not 1 <= g <= 3 for n, g in relevance.items())):
        raise ValueError('排序须为去重ID列表，相关性须为非空ID到1–3级人工标签')
    top = ranking[:5]
    hits = [i for i, nid in enumerate(top, 1) if nid in relevance]
    dcg = sum((2**relevance.get(nid, 0)-1)/math.log2(i+1) for i, nid in enumerate(top, 1))
    ideal = sum((2**g-1)/math.log2(i+1) for i, g in enumerate(sorted(relevance.values(), reverse=True)[:5], 1))
    return dict(recall_at_5=len(hits)/len(relevance), mrr_at_5=1/hits[0] if hits else 0.0, ndcg_at_5=dcg/ideal)


def retrieval_experiment(corpus, queries, vector, lexical, rerank, directory, metadata):
    """Callbacks read the same frozen corpus; rerank returns one finite score per text."""
    if (not isinstance(corpus, dict) or not corpus or any(not isinstance(k, str) or not k
            or not isinstance(v, str) or not v.strip() for k, v in corpus.items()) or not queries):
        raise ValueError('冻结语料和查询不能为空')
    seen = set()
    for query in queries:
        if (set(query) != {'id', 'text', 'relevance'} or not isinstance(query['id'], str) or not query['id']
                or query['id'] in seen or not isinstance(query['text'], str) or not query['text'].strip()
                or set(query['relevance']) - set(corpus)):
            raise ValueError('查询/人工标签无效、重复或指向语料外')
        ranking_metrics([], query['relevance'])
        seen.add(query['id'])
    directory, _ = start(directory, 'retrieval', dict(corpus=corpus, queries=queries, candidates=20, top_k=5), metadata)
    records = []
    for index, query in enumerate(queries):
        partial = {}
        def run():
            rankings = []
            for callback in (vector, lexical):
                ids = callback(query['text'])
                ranking_metrics(ids, query['relevance'])
                if len(ids) > 20 or set(ids) - set(corpus):
                    raise ValueError('候选越界或超20条；禁止静默降级代替实验组')
                rankings.append(ids)
                partial['vector' if len(rankings) == 1 else 'lexical'] = ids
            hybrid = [r['id'] for r in rrf(*[[{'id': nid} for nid in ids] for ids in rankings], limit=20)]
            partial['hybrid'] = hybrid
            scores = list(rerank(query['text'], [corpus[nid] for nid in hybrid])) if hybrid else []
            if len(scores) != len(hybrid) or any(type(s) not in (int, float) or not math.isfinite(s) for s in scores):
                raise ValueError('重排序分数不完整或非有限数')
            ordered = sorted(zip(hybrid, scores), key=lambda pair: -pair[1])
            results = dict(vector=rankings[0], hybrid=hybrid, hybrid_rerank=[p[0] for p in ordered])
            return dict(query_id=query['id'], lexical=rankings[1], scores=scores, rankings=results,
                metrics={m: ranking_metrics(ids, query['relevance']) for m, ids in results.items()})
        record = capture(directory, f'query-{index:03d}', run, partial)
        records.append(record)
        if record['status'] != 'ok':
            break
    return finish(directory, 'retrieval', records, len(queries))


def asr_experiment(audio, duration_ms, silence_cuts, transcribe_clip, directory, metadata):
    """Callback(start,end,target_ms) binds cached clips plus existing ASR; no production DB writes."""
    if type(duration_ms) is not int or duration_ms <= 0 or any(type(c) is not int or not 0 < c < duration_ms for c in silence_cuts):
        raise ValueError('音频时长或静音切点无效')
    source = dict(audio_sha256=file_digest(audio), duration_ms=duration_ms, silence_cuts=silence_cuts,
        targets=list(MINUTES), concurrency=1, baseline_minutes=20)
    directory, _ = start(directory, 'asr', source, metadata)
    records = []
    plans = {str(m): plan_slices(silence_cuts, duration_ms, target_ms=m*60000) for m in MINUTES}
    write(directory / 'slice-plans.json', plans)
    expected = sum(map(len, plans.values()))
    for minutes in MINUTES:
        for index, (start_ms, end_ms) in enumerate(plans[str(minutes)]):
            def run():
                value = transcribe_clip(start_ms, end_ms, minutes*60000)
                value = asdict(value) if is_dataclass(value) else value
                if not isinstance(value, dict) or not isinstance(value.get('text'), str) or not isinstance(value.get('segments'), list):
                    raise ValueError('转写回调须返回完整文本及时间戳段列表')
                return value
            record = capture(directory, f'{minutes}m-{index:03d}', run)
            records.append(record)
            if record['status'] != 'ok':
                return finish(directory, 'asr', records, expected)
    if file_digest(audio) != source['audio_sha256']:
        raise ValueError('实验期间音频发生变化，结果不可比较')
    return finish(directory, 'asr', records, expected)


def vlm_experiment(frames, describe, directory, metadata):
    """One manual comparison, fixed ordered frames from one material/topic, no resampling."""
    if (len(frames) < 20 or len({f['image_path'] for f in frames}) != len(frames)
            or len({(f['material_id'], f['segment_index']) for f in frames}) != 1
            or any(type(f['ts_ms']) is not int for f in frames)
            or [f['ts_ms'] for f in frames] != sorted({f['ts_ms'] for f in frames})):
        raise ValueError('至少20张同材料/同话题的去重有序缓存帧，不补图凑批量')
    frozen = [{**f, 'sha256': file_digest(f['image_path'])} for f in frames]
    directory, _ = start(directory, 'vlm', dict(frames=frozen, batches=list(BATCHES), repeats=1,
        comparison='human_review_not_repeated_average'), metadata)
    records = []
    expected = sum(math.ceil(len(frames)/size) for size in BATCHES)
    for size in BATCHES:
        for index, offset in enumerate(range(0, len(frames), size)):
            batch = frames[offset:offset+size]
            def run():
                for f in frozen[offset:offset+size]:
                    if file_digest(f['image_path']) != f['sha256']:
                        raise ValueError('缓存帧变化')
                text = describe(batch)
                if not isinstance(text, str) or not text.strip() or text == '[缺画面]':
                    raise ValueError('画面描述缺失/降级，不作为正常实验数据')
                return dict(frame_timestamps=[f['ts_ms'] for f in batch], actual_size=len(batch), text=text)
            record = capture(directory, f'batch{size}-{index:03d}', run)
            records.append(record)
            if record['status'] != 'ok':
                return finish(directory, 'vlm', records, expected)
    return finish(directory, 'vlm', records, expected)


def finish(directory, kind, records, expected):
    successful = [r for r in records if r['status'] == 'ok']
    report = dict(kind=kind, expected=expected, attempted=len(records), succeeded=len(successful),
        complete=len(successful) == expected, observed_failure_rate=(len(records)-len(successful))/len(records) if records else None,
        elapsed_s=sum(r['elapsed_s'] for r in records), quality_review='pending' if kind != 'retrieval' else 'human_qrels',
        measurement='sequential_callback_wall_time_including_its_retries_not_individual_http_attempts',
        results=[r['name'] for r in records], finished_at=time.time(), conclusion='pending_real_measurement_and_review')
    if kind == 'retrieval':
        report['metrics'] = {m: {k: sum(r['raw']['metrics'][m][k] for r in successful)/len(successful) if successful else None
            for k in ('recall_at_5', 'mrr_at_5', 'ndcg_at_5')} for m in MODES}
        report['query_count_ready'] = 30 <= expected <= 50 and report['complete']
    else:
        plans = read_json(Path(directory)/'slice-plans.json') if kind == 'asr' else None
        frames = read_json(Path(directory)/'manifest.json')['inputs'].get('frames', [])
        groups = {}
        for setting in MINUTES if kind == 'asr' else BATCHES:
            prefix = f'{setting}m-' if kind == 'asr' else f'batch{setting}-'
            group = [r for r in records if r['name'].startswith(prefix)]
            total = len(plans[str(setting)]) if plans else math.ceil(len(frames)/setting)
            failed = sum(r['status'] != 'ok' for r in group)
            groups[setting] = dict(expected=total, attempted=len(group), failed=failed,
                complete=len(group) == total and not failed,
                observed_failure_rate=failed/len(group) if group else None,
                wall_elapsed_s=group[-1]['ended_at']-group[0]['started_at'] if group else None)
        report['settings'] = groups
    write(Path(directory) / 'report.json', report)
    return report


def quality_review(run_directory, review):
    """Aggregate actual human listening/image inspection; never auto-score model text."""
    directory = Path(run_directory)
    manifest, report = read_json(directory / 'manifest.json'), read_json(directory / 'report.json')
    if (review.get('run_key') != digest(dict(manifest=manifest, records=[read_json(directory/(n+'.json')) for n in report['results']]))
            or not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip()):
        raise ValueError('复核未绑定本轮原始结果或缺人工复核人')
    groups = {}
    for row in review.get('groups', []):
        key = row['setting']
        if (key in groups or not isinstance(row.get('checkpoints'), list) or not row['checkpoints']
                or any(not isinstance(p, str) or not p.strip() for p in row['checkpoints'])):
            raise ValueError('设置重复或缺实际检查点')
        if manifest['kind'] == 'asr':
            if key not in MINUTES or any(type(row.get(k)) is not int or row[k] < 0 for k in
                    ('boundary_reference_units', 'boundary_errors', 'term_occurrences', 'term_consistent')):
                raise ValueError('音频人工计数无效')
            if row['term_consistent'] > row['term_occurrences']:
                raise ValueError('一致术语次数大于已核对次数')
            groups[key] = dict(boundary_error_rate=row['boundary_errors']/row['boundary_reference_units'] if row['boundary_reference_units'] else None,
                term_consistency=row['term_consistent']/row['term_occurrences'] if row['term_occurrences'] else None,
                checkpoints=row['checkpoints'])
        elif manifest['kind'] == 'vlm':
            if key not in BATCHES or row.get('verdict') not in ('pass', 'fail', 'pending'):
                raise ValueError('画面批量/人工判断无效')
            groups[key] = dict(verdict=row['verdict'], checkpoints=row['checkpoints'])
        else:
            raise ValueError('检索使用相关性标签，不复用音视频复核')
    ready = (all(g['boundary_error_rate'] is not None and g['term_consistency'] is not None for g in groups.values())
        if manifest['kind'] == 'asr' else all(g['verdict'] != 'pending' for g in groups.values()))
    return dict(run_key=review['run_key'], reviewer=review['reviewer'], groups=groups,
        complete=report['complete'] and set(groups) == set(MINUTES if manifest['kind'] == 'asr' else BATCHES) and ready,
        automatic_parameter_change=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description='离线读取实验报告；不执行外部调用')
    parser.add_argument('directory', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    report = quality_review(args.directory, read_json(args.review)) if args.review else read_json(args.directory/'report.json')
    write(args.output, report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
