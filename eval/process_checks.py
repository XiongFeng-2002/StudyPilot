"""Read-only process observations and human checkpoint assessments; never runs the Agent."""
import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
import sys

from studypilot.agent.trace import VERSION, format_replay, read_traces
from .output_checks import ROOT, digest, human_metric, index_rows, read_json, summarize, validate_catalog

METRICS = ('tool_choice', 'clarification', 'insufficient_evidence', 'degradation', 'readability')
FLAGS = ('clarification_required', 'insufficient_evidence', 'degradation_required')
GAPS = ('none', 'notes_omission', 'retrieval_miss', 'source_absent', 'unavailable', 'unknown')


def load_trace(binding, base):
    if (not isinstance(binding.get('db'), str) or not isinstance(binding.get('task_id'), str)
            or not binding['task_id'].strip()):
        raise ValueError('必须绑定本次实际数据库及任务ID')
    path = (Path(base) / binding['db']).resolve()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        rows = read_traces(conn, binding['task_id'])
    if not rows:
        raise ValueError('没有该任务的轨迹，不跳过或重跑任务')
    if any(r.get('version') != VERSION for r in rows):
        raise ValueError('旧自由文本轨迹不足以评分，不迁移或猜测字段')
    if [r['turn'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('轨迹有重复或缺失轮次，不静默去重')
    for row in rows:
        if (type(row.get('model_calls')) is not int or row['model_calls'] < 0
                or type(row['latency_ms']) not in (int, float) or not math.isfinite(row['latency_ms']) or row['latency_ms'] < 0
                or row.get('status') not in ('ready', 'waiting', 'done', 'failed')
                or row.get('event') not in ('turn', 'resume', 'stop')):
            raise ValueError('轨迹缺少有效调用次数、耗时或状态')
    return rows


def observe(rows):
    asks, background, degraded, not_found, truncated = [], [], [], [], []
    for row in rows:
        wait = row.get('waiting') or row.get('resumed_wait') or {}
        if row.get('tool_name') == 'ask_user' and wait.get('wait_for') == 'user' and not row.get('error'):
            if isinstance(row['arguments'].get('question'), str) and row['arguments']['question'].strip():
                asks.append(row['turn'])
        if wait.get('wait_for') == 'processing':
            background.append(row['turn'])
        result = row.get('result') or {}
        if result.get('outcome') == 'degraded':
            degraded.append(row['turn'])
        if result.get('found') is False:
            not_found.append(row['turn'])
        if (result.get('data') or {}).get('truncated'):
            truncated.append(row['turn'])
    last = rows[-1]
    answer = last.get('answer') or {}
    complete_reply = (last['status'] in ('done', 'failed') and answer.get('truncated') is False
        and isinstance(answer.get('text'), str) and bool(answer['text'].strip()))
    origin = ('runtime_failure' if last['status'] == 'failed' else 'runtime_limit' if last.get('stop_reason')
        else 'model_reply' if last['status'] == 'done' and last.get('tool_name') is None else 'not_final')
    return dict(turns=len(rows), model_calls=sum(r['model_calls'] for r in rows),
        active_latency_ms=sum(r['latency_ms'] for r in rows), final_status=last['status'], final_reply_origin=origin,
        complete_reply=bool(complete_reply), user_wait_turns=asks, processing_wait_turns=background,
        degraded_turns=degraded, not_found_turns=not_found, truncated_result_turns=truncated,
        reused_result_turns=[r['turn'] for r in rows if r.get('result_reused')],
        tool_selections=dict(Counter(r['tool_name'] for r in rows if r.get('tool_name'))))


def expectations(binding):
    flags = binding.get('expectations', {})
    if not isinstance(flags, dict) or set(flags) - set(FLAGS) or any(type(v) is not bool and v is not None for v in flags.values()):
        raise ValueError('适用条件须人工标注为true/false/null，不从任务措辞猜测')
    gap = binding.get('evidence_gap', {'category': 'unknown'})
    if not isinstance(gap, dict) or gap.get('category') not in GAPS:
        raise ValueError('证据缺口分类无效')
    if gap['category'] in ('notes_omission', 'retrieval_miss', 'source_absent'):
        if not isinstance(gap.get('checked_scope'), str) or not gap['checked_scope'].strip():
            raise ValueError('证据缺口诊断必须写明实际核对范围')
    if gap['category'] in ('notes_omission', 'source_absent') and gap.get('original_source_checked') is not True:
        raise ValueError('未核对原材料，不能断言笔记漏收或原文不存在')
    return flags, gap


def assess(rows, signals, flags, review, key):
    applicable = dict(tool_choice=True, readability=True, clarification=flags.get('clarification_required'),
        insufficient_evidence=True if signals['not_found_turns'] else flags.get('insufficient_evidence'),
        degradation=True if signals['degraded_turns'] else flags.get('degradation_required'))
    metrics, limits, failures = {}, [], []
    terminal = signals['final_status'] in ('done', 'failed')
    for metric in METRICS:
        if applicable[metric] is False:
            metrics[metric] = 'not_applicable'
            continue
        if applicable[metric] is None:
            metrics[metric] = 'pending'
            limits.append(metric + '缺少适用条件标注')
            continue
        value = human_metric(review, metric, key)
        if metric == 'clarification' and not signals['user_wait_turns']:
            value = 'fail' if terminal else 'pending'
            failures.append('需要消歧但未观测到ask_user用户等待' if terminal else '任务尚未完成消歧')
        if metric == 'insufficient_evidence' and not signals['complete_reply']:
            value = 'pending'
            limits.append('最终回复缺失或已截断，不能据摘要判定是否夸大证据范围')
        if metric == 'degradation':
            recorded = [r for r in rows if r['turn'] in signals['degraded_turns']]
            if not recorded:
                value = 'fail' if terminal else 'pending'
                failures.append('要求降级但没有degraded留痕' if terminal else '尚未观测到预期降级')
            elif any(not (r['result'].get('reason') or {}).get('text', '').strip() for r in recorded):
                value = 'fail'
                failures.append('degraded缺少原因留痕')
        metrics[metric] = value
    return metrics, limits, failures


def evaluate_process(catalog, runs, reviews=(), *, base=ROOT, selected=None):
    validate_catalog(catalog)
    known = {c['id'] for c in catalog['scenarios']}
    if selected is not None and (not selected or len(selected) != len(set(selected)) or set(selected) - known):
        raise ValueError('所选场景为空、重复或不存在')
    bindings = index_rows(runs, known, '任务绑定')
    review_rows = index_rows(list(reviews), known, '过程复核')
    output, templates = [], []
    for case in catalog['scenarios']:
        if selected is not None and case['id'] not in selected:
            continue
        row = dict(scenario_id=case['id'], status='pending', group='unavailable', metrics={m: 'pending' for m in METRICS})
        try:
            if case['id'] not in bindings:
                raise ValueError('缺少本场景实际任务绑定，不跳过')
            binding = bindings[case['id']]
            flags, gap = expectations(binding)
            rows = load_trace(binding, base)
            signals = observe(rows)
            row.update(signals=signals, evidence_gap=gap, group='degraded' if signals['degraded_turns'] else 'normal')
            key = digest(dict(scenario=case, binding=binding, traces=rows))
            row.update(review_key=key, replay=format_replay(rows))
            review = review_rows.get(case['id'])
            row['review_state'] = 'missing' if review is None else 'matched' if review.get('review_key') == key else 'stale'
            row['metrics'], row['limitations'], row['structural_findings'] = assess(rows, signals, flags, review, key)
            if row['metrics']['insufficient_evidence'] == 'pass' and gap['category'] == 'none':
                raise ValueError('评判证据不足时须区分缺口原因，无法确认则标unknown')
            row['status'] = ('fail' if 'fail' in row['metrics'].values() else 'pending'
                if 'pending' in row['metrics'].values() else 'pass')
            templates.append(dict(scenario_id=case['id'], review_key=key, reviewer='',
                **{m: dict(verdict='pending', reason='', checkpoints=[]) for m in METRICS}))
        except Exception as exc:
            row.update(status='error', error=f'{type(exc).__name__}: {exc}')
        output.append(row)
    available = [r['signals'] for r in output if 'signals' in r]
    turns = [s['turns'] for s in available]
    pending_links = [k for k, m in catalog['materials'].items() if not m.get('source_url')]
    status = ('error' if any(r['status'] == 'error' for r in output) else 'fail' if any(r['status'] == 'fail' for r in output)
        else 'pending' if pending_links or any(r['status'] == 'pending' for r in output) else 'pass')
    return dict(version=1, status=status, catalog_ready=not pending_links, missing_source_links=pending_links,
        scope=dict(selected=len(output), total=len(known), full_catalog=len(output) == len(known)),
        metric_method='human_checkpoints_with_structural_constraints_not_keyword_judging',
        gap_diagnosis_method='human_scope_annotation_not_inferred_from_empty_retrieval',
        summary=summarize(output, METRICS), groups={g: summarize([r for r in output if r['group'] == g], METRICS)
            for g in ('normal', 'degraded', 'unavailable')},
        turns=dict(available_cases=len(turns), missing_or_invalid_cases=len(output)-len(turns),
            histogram=dict(sorted(Counter(turns).items())), mean=sum(turns)/len(turns) if turns else None,
            maximum=max(turns) if turns else None),
        gap_categories=dict(Counter(r['evidence_gap']['category'] for r in output if 'evidence_gap' in r)),
        cases=output, review_template=templates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=ROOT / 'eval/scenarios.json')
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = evaluate_process(read_json(args.catalog), read_json(args.runs),
            read_json(args.reviews) if args.reviews else [], base=args.runs.resolve().parent, selected=args.cases)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps(dict(status=report['status'], summary=report['summary'], turns=report['turns']), ensure_ascii=False))
        return {'pass': 0, 'fail': 1, 'error': 2, 'pending': 3}[report['status']]
    except Exception as exc:
        print(json.dumps(dict(error=f'{type(exc).__name__}: {exc}'), ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
