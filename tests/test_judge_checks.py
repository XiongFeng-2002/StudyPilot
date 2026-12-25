"""Synthetic judge-check fixtures only; no real model or manual calibration claims."""
from copy import deepcopy
import json

import pytest

from eval import judge_checks as checks
from eval.output_checks import digest


def sample(sid='one'):
    return dict(id=sid, scenario_id='fixture', origin='synthetic', task='State the measured temperature.',
        answer='The measured temperature was 20 C.', context_complete=True,
        evidence=[dict(location='fixture page 1', text='The measured temperature was 20 C.')])


def scores(verdict='pass'):
    return {m: dict(verdict=verdict, reason='Explicit synthetic control.',
        checkpoints=['Compare 20 C in the answer with 20 C in fixture page 1.']) for m in checks.METRICS}


def records(s):
    human = dict(sample_id=s['id'], sample_key=digest(s), rubric_key=checks.RUBRIC_KEY,
        reviewer='Synthetic control inspector', scores=scores())
    judge = checks.judge_sample(s, lambda messages: json.dumps(scores()),
        dict(provider='fixture', model='stub', run_id='offline'))
    return human, judge


def test_blinded_request_and_known_high_low_controls():
    s = sample()
    seen = []
    def model(messages):
        seen.append(messages)
        return json.dumps(scores('pass' if json.loads(messages[1]['content'])['answer'].endswith('20 C.') else 'fail'))
    metadata = dict(provider='fixture', model='stub', run_id='offline')
    assert checks.judge_sample(s, model, metadata)['scores']['grounding']['verdict'] == 'pass'
    s['answer'] = 'The measured temperature was 200 C.'
    assert checks.judge_sample(s, model, metadata)['scores']['grounding']['verdict'] == 'fail'
    assert all(set(json.loads(m[1]['content'])) == set(s) for m in seen)
    assert 'reviewer' not in json.dumps(seen) and len(seen) == 2


def test_exact_agreement_disagreement_and_missing_coverage():
    s = sample()
    h, j = records(s)
    j['scores']['grounding']['verdict'] = 'fail'
    report = checks.compare([s, sample('two')], [h], [j])
    assert report['metrics']['grounding']['agreement'] == 0
    assert report['metrics']['grounding']['coverage'] == .5
    assert report['metrics']['task_completion']['agreement'] == 1
    assert report['low_agreement_metrics'] == ['grounding']
    assert report['status'] == 'needs_revision' and not report['real_calibration_complete']


def test_not_applicable_does_not_inflate_agreement():
    s = sample()
    h, j = records(s)
    h['scores']['numbers_formulas']['verdict'] = j['scores']['numbers_formulas']['verdict'] = 'not_applicable'
    report = checks.compare([s], [h], [j])
    assert report['metrics']['numbers_formulas']['agreement'] is None
    j['scores']['numbers_formulas']['verdict'] = 'pass'
    assert checks.compare([s], [h], [j])['metrics']['numbers_formulas']['agreement'] == 0


def test_no_labels_no_fake_perfect_score():
    report = checks.compare([sample()], [], [])
    assert report['status'] == 'pending'
    assert all(v['agreement'] is None and v['coverage'] == 0 for v in report['metrics'].values())


@pytest.mark.parametrize('change', ('answer', 'evidence', 'rubric'))
def test_old_labels_are_stale(change):
    s = sample()
    h, j = records(s)
    if change == 'rubric':
        j['rubric_key'] = 'old'
    else:
        s[change] = 'Different answer' if change == 'answer' else []
    assert checks.compare([s], [h], [j])['completed_samples'] == 0


@pytest.mark.parametrize('count', (29, 30, 50, 51))
def test_calibration_size_and_synthetic_origin_are_explicit(count):
    samples = [sample(str(n)) for n in range(count)]
    pairs = [records(s) for s in samples]
    report = checks.compare(samples, [p[0] for p in pairs], [p[1] for p in pairs])
    assert report['calibration_size_ready'] == (30 <= count <= 50)
    assert not report['real_calibration_complete']
    assert report['independent_scenarios'] == 1


@pytest.mark.parametrize('raw', ('not json', '{}', 'null', '{"a":1,"a":2}', 'NaN'))
def test_invalid_model_output_is_recorded_without_retry(raw):
    calls = []
    result = checks.judge_sample(sample(), lambda m: calls.append(m) or raw,
        dict(provider='fixture', model='stub', run_id='offline'))
    assert result['status'] == 'error' and result['raw'] == raw and len(calls) == 1


def test_request_failure_does_not_turn_into_valid_score():
    def failed(messages):
        raise TimeoutError('fixture timeout')
    s = sample()
    h, _ = records(s)
    j = checks.judge_sample(s, failed, dict(provider='fixture', model='stub', run_id='offline'))
    assert j['status'] == 'error' and 'scores' not in j
    assert checks.compare([s], [h], [j])['completed_samples'] == 0


@pytest.mark.parametrize('change', ('duplicate', 'unknown', 'bad_label', 'no_reviewer', 'wrong_na'))
def test_invalid_review_records_are_not_accepted(change):
    s = sample()
    h, j = records(s)
    humans = [h]
    if change == 'duplicate':
        humans.append(deepcopy(h))
    elif change == 'unknown':
        h['sample_id'] = 'not-known'
    elif change == 'bad_label':
        h['scores']['grounding']['verdict'] = 'great'
    elif change == 'no_reviewer':
        h.pop('reviewer')
    else:
        h['scores']['grounding']['verdict'] = 'not_applicable'
    if change in ('duplicate', 'unknown'):
        with pytest.raises(ValueError):
            checks.compare([s], humans, [j])
    else:
        assert checks.compare([s], humans, [j])['status'] == 'error'


def test_cli_is_offline_and_does_not_overwrite(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket, 'connect', lambda *a, **k: pytest.fail('No network allowed'))
    args = []
    for name, data in (('samples', [sample()]), ('humans', []), ('judges', [])):
        path = tmp_path / (name+'.json')
        path.write_text(json.dumps(data), 'utf-8')
        args += ['--'+name, str(path)]
    path = tmp_path / 'report.json'
    args += ['--report', str(path)]
    assert checks.main(args) == 3
    before = path.read_bytes()
    assert checks.main(args) == 2 and path.read_bytes() == before


@pytest.mark.parametrize('value', (-1, 2, float('nan'), True))
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        checks.compare([sample()], [], [], threshold=value)
