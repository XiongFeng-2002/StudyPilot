"""Blinded judge requests and offline human/judge agreement; no automatic model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from .output_checks import ROOT, digest, read_json

METRICS = ('numbers_formulas', 'grounding', 'task_completion')
PROMPT = Path(__file__).with_name('judge_prompt.md').read_text('utf-8')
RUBRIC_KEY = digest(PROMPT)


def samples_by_id(samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError('样本须为非空数组')
    output = {}
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != {'id', 'scenario_id', 'origin', 'task', 'answer', 'evidence', 'context_complete'}:
            raise ValueError('样本字段不完整或混入评分；使用独立样本格式')
        if any(not isinstance(sample[k], str) or not sample[k].strip() for k in ('id', 'scenario_id', 'task', 'answer')):
            raise ValueError('样本ID、场景、任务和实际回复须非空')
        if sample['id'] in output or sample['origin'] not in ('real', 'synthetic') or type(sample['context_complete']) is not bool:
            raise ValueError('样本ID重复或来源/完整性标注无效')
        if not isinstance(sample['evidence'], list) or any(not isinstance(e, dict) or set(e) != {'location', 'text'}
                or any(not isinstance(v, str) or not v.strip() for v in e.values()) for e in sample['evidence']):
            raise ValueError('证据须为带实际定位和正文的数组，可明确为空')
        output[sample['id']] = sample
    return output


def validate_scores(value):
    if not isinstance(value, dict) or set(value) != set(METRICS):
        raise ValueError('评分须包含全部三项，不接受额外字段')
    for name, check in value.items():
        if (not isinstance(check, dict) or set(check) != {'verdict', 'reason', 'checkpoints'}
                or check['verdict'] not in ('pass', 'fail', 'pending', 'not_applicable')
                or check['verdict'] == 'not_applicable' and name != 'numbers_formulas'
                or not isinstance(check['reason'], str) or not check['reason'].strip()
                or not isinstance(check['checkpoints'], list) or not check['checkpoints']
                or any(not isinstance(p, str) or not p.strip() for p in check['checkpoints'])):
            raise ValueError('评分标签、原因或检查点无效')
    return value


def judge_sample(sample, model, model_info):
    """Caller supplies an explicitly authorized model; one invocation, no hidden retries."""
    samples_by_id([sample])
    if not isinstance(model_info, dict) or any(not isinstance(model_info.get(k), str) or not model_info[k].strip()
            for k in ('provider', 'model', 'run_id')) or set(model_info) != {'provider', 'model', 'run_id'}:
        raise ValueError('须记录服务商、实际模型和本轮标识，不接受凭据字段')
    messages = [dict(role='system', content=PROMPT), dict(role='user', content=json.dumps(sample, ensure_ascii=False))]
    record = dict(sample_id=sample['id'], sample_key=digest(sample), rubric_key=RUBRIC_KEY,
        model_info=model_info, status='error')
    try:
        record['raw'] = model(messages)
        # Reuse strict JSON parsing, including duplicate-key and non-finite rejection.
        from .output_checks import _unique, _invalid_constant
        record['scores'] = validate_scores(json.loads(record['raw'], object_pairs_hook=_unique, parse_constant=_invalid_constant))
        record['status'] = 'ok'
    except Exception as exc:
        record['error'] = f'{type(exc).__name__}: {exc}'
    return record


def records_by_id(records, known):
    if not isinstance(records, list):
        raise ValueError('评分记录须为数组')
    output = {}
    for row in records:
        if not isinstance(row, dict) or row.get('sample_id') not in known or row['sample_id'] in output:
            raise ValueError('评分记录的样本ID未知或重复')
        output[row['sample_id']] = row
    return output


def compare(samples, humans, judges, *, threshold=0.8):
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise ValueError('一致率阈值须为0到1')
    known = samples_by_id(samples)
    humans, judges = records_by_id(humans, known), records_by_id(judges, known)
    rows = []
    for sid, sample in known.items():
        row = dict(sample_id=sid, origin=sample['origin'], state='pending', comparisons={m: 'pending' for m in METRICS})
        try:
            human, judge = humans.get(sid), judges.get(sid)
            if human is None or judge is None:
                row['reason'] = '缺人工或judge评分'
            elif any(r.get('sample_key') != digest(sample) or r.get('rubric_key') != RUBRIC_KEY for r in (human, judge)):
                row['reason'] = '样本或标准变化，评分过期'
            elif judge.get('status') != 'ok':
                row['reason'] = 'judge失败，不作为有效评分'
            else:
                if not isinstance(human.get('reviewer'), str) or not human['reviewer'].strip():
                    raise ValueError('缺实际人工复核人')
                validate_scores(human.get('scores'))
                validate_scores(judge.get('scores'))
                for name in METRICS:
                    left, right = human['scores'][name]['verdict'], judge['scores'][name]['verdict']
                    row['comparisons'][name] = ('pending' if 'pending' in (left, right) else 'both_not_applicable'
                        if left == right == 'not_applicable' else 'agree' if left == right else 'disagree')
                row['state'] = 'pending' if 'pending' in row['comparisons'].values() else 'complete'
        except ValueError as exc:
            row.update(state='error', reason=str(exc))
        rows.append(row)
    metrics = {}
    for name in METRICS:
        counts = Counter(r['comparisons'][name] for r in rows)
        paired = counts['agree'] + counts['disagree']
        eligible = len(rows) - counts['both_not_applicable']
        metrics[name] = dict(counts, agreement=counts['agree']/paired if paired else None,
            coverage=paired/eligible if eligible else None, paired=paired)
    complete = sum(r['state'] == 'complete' for r in rows)
    low = [m for m, v in metrics.items() if v['agreement'] is not None and v['agreement'] < threshold]
    ready = 30 <= len(rows) <= 50 and complete == len(rows) and not any(r['state'] == 'error' for r in rows)
    return dict(rubric_key=RUBRIC_KEY, threshold=threshold, samples=len(rows), completed_samples=complete,
        independent_scenarios=len({s['scenario_id'] for s in samples}), origins=dict(Counter(s['origin'] for s in samples)),
        metrics=metrics, low_agreement_metrics=low, calibration_size_ready=ready,
        real_calibration_complete=ready and all(s['origin'] == 'real' for s in samples) and not low,
        status='error' if any(r['state'] == 'error' for r in rows) else 'needs_revision' if low else 'pending' if not ready else 'consistent',
        next_step='保留本轮；人工分析分歧，调整标准后盲评全部固定样本，不只重跑错例' if low else '补齐真实样本与独立评分；不据一致率证明模型事实正确',
        cases=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('samples', 'humans', 'judges', 'report'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.8)
    args = parser.parse_args(argv)
    try:
        report = compare(read_json(args.samples), read_json(args.humans), read_json(args.judges), threshold=args.threshold)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps(report['metrics'], ensure_ascii=False))
        return {'consistent': 0, 'needs_revision': 1, 'error': 2, 'pending': 3}[report['status']]
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
