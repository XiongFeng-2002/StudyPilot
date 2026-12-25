"""Arithmetic and runner controls: synthetic callbacks, no external requests."""
from copy import deepcopy
import math

import pytest

from eval import experiments as exp
from eval.output_checks import digest, read_json

META = dict(provider='fixture', models='stub', versions='fixture-v1', run_id='offline')


def test_known_recall_mrr_and_graded_ndcg():
    result = exp.ranking_metrics(['x', 'a', 'b'], {'a': 3, 'b': 1, 'c': 1})
    assert result['recall_at_5'] == 2/3 and result['mrr_at_5'] == .5
    assert result['ndcg_at_5'] == pytest.approx((7/math.log2(3)+1/math.log2(4))/(7+1/math.log2(3)+1/math.log2(4)))
    assert exp.ranking_metrics(['x']*0, {'a': 1}) == dict(recall_at_5=0, mrr_at_5=0, ndcg_at_5=0)
    assert exp.ranking_metrics(['x','y','z','w','v','a'], {'a':1})['mrr_at_5'] == 0


@pytest.mark.parametrize('ranking,gold', [(['a','a'], {'a':1}), ([], {}), ([], {'a':True}), ([1], {'a':1}), ([], {'a':4})])
def test_invalid_rankings_are_not_silently_deduplicated(ranking, gold):
    with pytest.raises(ValueError):
        exp.ranking_metrics(ranking, gold)


def retrieval(tmp_path, vector=None, rerank=None, queries=None):
    return exp.retrieval_experiment({'a':'alpha', 'b':'beta', 'x':'extra'},
        queries or [dict(id='q', text='question', relevance={'a':2})],
        vector or (lambda q:['b','a']), lambda q:['a','x'], rerank or (lambda q, texts:[1 if t=='alpha' else 0 for t in texts]),
        tmp_path/'retrieval', META)


def test_retrieval_three_modes_share_candidates_and_record_scores(tmp_path):
    report = retrieval(tmp_path)
    assert report['complete'] and not report['query_count_ready']
    assert report['metrics']['vector']['mrr_at_5'] == .5
    assert report['metrics']['hybrid_rerank']['mrr_at_5'] == 1
    raw = read_json(tmp_path/'retrieval/query-000.json')['raw']
    assert set(raw['rankings']) == set(exp.MODES) and len(raw['scores']) == 3
    assert read_json(tmp_path/'retrieval/manifest.json')['metadata'] == META
    with pytest.raises(FileExistsError):
        retrieval(tmp_path)


@pytest.mark.parametrize('failure', ('vector', 'rerank', 'outside', 'nan', 'missing_score'))
def test_failed_retrieval_is_not_replaced_with_another_arm(tmp_path, failure):
    def broken(*args):
        raise TimeoutError('fixture service failure')
    vector = broken if failure=='vector' else lambda q:['unknown'] if failure=='outside' else ['a']
    rerank = broken if failure=='rerank' else lambda q,texts:[float('nan')] if failure=='nan' else [] if failure=='missing_score' else [1]*len(texts)
    report = retrieval(tmp_path, vector, rerank)
    assert not report['complete'] and report['observed_failure_rate'] == 1
    assert all(v is None for v in report['metrics']['vector'].values())
    assert read_json(tmp_path/'retrieval/query-000.json')['status'] == 'error'
    if failure=='rerank':
        assert read_json(tmp_path/'retrieval/query-000.json')['raw_partial']['vector']==['a']


def test_unlabelled_or_duplicate_queries_fail_before_call(tmp_path):
    with pytest.raises(ValueError):
        retrieval(tmp_path, queries=[dict(id='q',text='q',relevance={})])
    assert not (tmp_path/'retrieval').exists()


def test_asr_plans_cover_same_audio_and_keep_target20_baseline(tmp_path):
    audio = tmp_path/'audio.mp3'
    audio.write_bytes(b'not-real-audio-injected-callback-only')
    seen = []
    def transcribe(start, end, target):
        seen.append((start,end,target))
        return dict(text='fixture', segments=[dict(start_ms=0,end_ms=end-start,text='fixture')])
    report = exp.asr_experiment(audio, 31*60000, [], transcribe, tmp_path/'asr', META)
    assert report['complete'] and report['quality_review']=='pending'
    plans = read_json(tmp_path/'asr/slice-plans.json')
    for m in exp.MINUTES:
        rows = plans[str(m)]
        assert rows[0][0] == 0 and rows[-1][1] == 31*60000
        assert all(a[1]==b[0] for a,b in zip(rows,rows[1:]))
        assert report['settings'][m]['complete']
    assert len(plans['20'])==2 and len(plans['30'])==2
    assert report['measurement'].startswith('sequential_callback')


def test_asr_failure_stops_remaining_requests(tmp_path):
    audio = tmp_path/'audio.mp3'
    audio.write_bytes(b'fixture')
    calls=[]
    def failed(*args):
        calls.append(args)
        raise RuntimeError('fixture')
    report=exp.asr_experiment(audio, 200000, [], failed, tmp_path/'asr', META)
    assert len(calls)==1 and not report['complete']
    assert report['settings'][30]['attempted']==0


@pytest.mark.parametrize('value', (None, {'text':'only text'}, {'text':12,'segments':[]}))
def test_asr_invalid_return_is_not_a_success(tmp_path, value):
    audio=tmp_path/'audio.mp3'
    audio.write_bytes(b'fixture')
    report=exp.asr_experiment(audio, 200000, [], lambda *a:value, tmp_path/'asr', META)
    assert not report['complete'] and report['attempted']==1 and report['succeeded']==0


def frames(tmp_path, count=20):
    output=[]
    for i in range(count):
        path=tmp_path/f'{i}.png'
        path.write_bytes(b'not-real-image-injected-callback-only'+str(i).encode())
        output.append(dict(image_path=str(path), ts_ms=i*4000, material_id=1, segment_index=0))
    return output


def test_vlm_same_frame_set_for_every_batch_with_tail_visible(tmp_path):
    source=frames(tmp_path, 21)
    report=exp.vlm_experiment(source, lambda batch:'fixture description', tmp_path/'vlm', META)
    assert report['complete'] and report['quality_review']=='pending'
    for size in exp.BATCHES:
        rows=[read_json(tmp_path/'vlm'/f'batch{size}-{i:03d}.json')['raw'] for i in range(math.ceil(21/size))]
        assert [t for r in rows for t in r['frame_timestamps']]==[f['ts_ms'] for f in source]
        assert rows[-1]['actual_size'] <= size
    assert read_json(tmp_path/'vlm/manifest.json')['inputs']['repeats']==1


@pytest.mark.parametrize('change', ('too_few', 'mixed_segment', 'out_of_order', 'duplicate', 'missing_file'))
def test_vlm_bad_frames_fail_before_model(tmp_path, change):
    source=frames(tmp_path)
    if change=='too_few': source.pop()
    elif change=='mixed_segment': source[1]['segment_index']=2
    elif change=='out_of_order': source.reverse()
    elif change=='duplicate': source[1]=source[0]
    else: source[1]['image_path']=str(tmp_path/'missing.png')
    with pytest.raises((ValueError, FileNotFoundError)):
        exp.vlm_experiment(source, lambda batch:pytest.fail('must not call'), tmp_path/'vlm', META)


def test_vlm_degraded_output_is_a_failure_not_a_success(tmp_path):
    report=exp.vlm_experiment(frames(tmp_path), lambda b:'[缺画面]', tmp_path/'vlm', META)
    assert not report['complete'] and report['attempted']==1


def review_key(directory):
    manifest=read_json(directory/'manifest.json')
    report=read_json(directory/'report.json')
    return digest(dict(manifest=manifest, records=[read_json(directory/(n+'.json')) for n in report['results']]))


def test_human_image_review_bound_to_actual_outputs_and_pending(tmp_path):
    directory=tmp_path/'vlm'
    exp.vlm_experiment(frames(tmp_path), lambda b:'fixture', directory, META)
    review=dict(run_key=review_key(directory), reviewer='fixture inspector', groups=[dict(setting=n,verdict='pass',checkpoints=['Inspected fixed frames and descriptions.']) for n in exp.BATCHES])
    assert exp.quality_review(directory, review)['complete']
    review['groups'][0]['verdict']='pending'
    assert not exp.quality_review(directory, review)['complete']
    review['run_key']='stale'
    with pytest.raises(ValueError): exp.quality_review(directory, review)


def test_human_audio_rates_are_counts_not_model_self_scores(tmp_path):
    audio=tmp_path/'audio.mp3'
    audio.write_bytes(b'fixture')
    directory=tmp_path/'asr'
    exp.asr_experiment(audio, 31*60000, [], lambda *a:dict(text='fixture',segments=[]), directory, META)
    review=dict(run_key=review_key(directory), reviewer='fixture inspector', groups=[dict(setting=n,
        boundary_reference_units=10,boundary_errors=2,term_occurrences=8,term_consistent=6,
        checkpoints=['Listened to boundary windows; counted characters and term occurrences.']) for n in exp.MINUTES])
    report=exp.quality_review(directory, review)
    assert report['complete'] and report['groups'][20]['boundary_error_rate']==.2
    assert report['groups'][20]['term_consistency']==.75
    review['groups'][0]['boundary_reference_units']=0
    assert not exp.quality_review(directory, review)['complete']


def test_cli_only_reads_local_report_and_never_overwrites(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket,'connect',lambda *a,**k:pytest.fail('no network'))
    retrieval(tmp_path)
    output=tmp_path/'copy.json'
    exp.main([str(tmp_path/'retrieval'),'--output',str(output)])
    before=output.read_bytes()
    with pytest.raises(FileExistsError): exp.main([str(tmp_path/'retrieval'),'--output',str(output)])
    assert output.read_bytes()==before
