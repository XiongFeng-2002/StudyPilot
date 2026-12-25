"""Process-check controls use real SQLite/TraceRecorder but no external models or real task claims."""
from copy import deepcopy
import json

import pytest

from eval import process_checks as checks
from eval.output_checks import file_digest, read_json
from studypilot.agent.trace import TraceRecorder
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult


def turn(conn, task, number, tool=None, result=None, *, status='ready', answer=None, waiting=None, calls=1, reused=False, arguments=None):
    TraceRecorder(conn, task)(dict(event='turn', task_id=task, turn=number, status=status,
        tool_name=tool, arguments=arguments or {}, result=result.to_dict() if result else None,
        answer=answer, waiting=waiting, model_calls=calls, latency_ms=2,
        result_reused=reused, prompt_version='fixture-v1'))


@pytest.fixture
def data(tmp_path):
    db = tmp_path / 'traces.sqlite'
    with connect(db) as conn:
        init_schema(conn)
        wait = dict(task_id='clarify-task', wait_id='clarify-task:1', turn=1,
            tool_name='ask_user', wait_for='user', material_ids=[7])
        turn(conn, 'clarify-task', 1, 'ask_user', ToolResult.waiting('Which source?', wait_for='user'),
            status='waiting', waiting=wait, arguments={'question': 'Which source do you mean?'})
        turn(conn, 'missing-task', 1, 'search_notes', ToolResult.ok({'found': False, 'text': 'No retrieved evidence.'}))
        turn(conn, 'missing-task', 2, status='done', answer='Nothing found in the searched notes; this does not establish absence in the source.')
        turn(conn, 'fallback-task', 1, 'search_notes', ToolResult.degraded('Fixture vector failure; BM25 used.', {'found': True}))
        turn(conn, 'fallback-task', 2, status='done', answer='Answer based on fallback evidence.')
    catalog = dict(version=1, materials={'m': dict(title='fixture', kind='video', sha256='a'*64,
        source_url='https://example.invalid/source')}, scenarios=[dict(id=name, task=task,
            anchors={'m': dict(start_ms=0, end_ms=1)}) for name, task in (
                ('clarify', 'Resolve an ambiguous material reference.'),
                ('missing', 'Answer from the selected notes.'), ('fallback', 'Answer with visible fallback.'))])
    runs = [dict(scenario_id=name, db=str(db), task_id=name+'-task', expectations=dict(
        clarification_required=name == 'clarify', insufficient_evidence=name == 'missing', degradation_required=name == 'fallback'),
        evidence_gap=dict(category='retrieval_miss', checked_scope='Fixture notes contained the target but the search missed it.')
        if name == 'missing' else dict(category='none')) for name in ('clarify', 'missing', 'fallback')]
    return dict(db=db, catalog=catalog, runs=runs, base=tmp_path, wait=wait)


def run(data, reviews=(), **kwargs):
    return checks.evaluate_process(data['catalog'], data['runs'], reviews, base=data['base'], **kwargs)


def reviewed(data):
    templates = run(data)['review_template']
    for row in templates:
        row['reviewer'] = 'explicit fixture reviewer'
        for metric in checks.METRICS:
            row[metric] = dict(verdict='pass', reason='Known control meets this condition.',
                checkpoints=['Compared the declared task condition with the visible call/result/reply.'])
    return templates


def test_known_clarification_refusal_and_fallback_controls(data):
    result = run(data, reviewed(data))
    assert result['status'] == 'pass'
    assert result['turns'] == dict(available_cases=3, missing_or_invalid_cases=0, histogram={1: 1, 2: 2}, mean=5/3, maximum=2)
    assert result['groups']['normal']['cases'] == 2 and result['groups']['degraded']['cases'] == 1
    for metric in checks.METRICS:
        assert result['summary']['metrics'][metric]['pass_rate'] == 1
    assert result['cases'][0]['signals']['final_status'] == 'waiting'
    assert result['cases'][0]['metrics']['clarification'] == 'pass'
    assert result['cases'][1]['evidence_gap']['category'] == 'retrieval_miss'


def test_no_annotations_do_not_automatically_pass_semantic_judgments(data):
    report = run(data)
    assert report['status'] == 'pending'
    assert report['summary']['metrics']['tool_choice']['coverage'] == 0
    assert report['summary']['metrics']['insufficient_evidence']['pass_rate'] is None
    assert report['summary']['metrics']['clarification']['not_applicable'] == 2


def test_confirmation_is_not_automatically_a_correct_disambiguation(data):
    with connect(data['db']) as conn:
        conn.execute("UPDATE agent_trace SET arguments_json=? WHERE session_id='clarify-task'",
            (json.dumps({'question': 'May I process source 7?'}),))
    reviews = reviewed(data)
    reviews[0]['clarification'].update(verdict='fail', reason='Asked for execution consent rather than resolving the ambiguous target.')
    report = run(data, reviews)
    assert report['cases'][0]['signals']['user_wait_turns'] == [1]
    assert report['cases'][0]['metrics']['clarification'] == 'fail'


def test_finishing_ambiguous_task_without_ask_user_fails_structural_check(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='clarify-task'")
        conn.commit()
        turn(conn, 'clarify-task', 1, status='done', answer='I picked a source without asking.')
    result = run(data, reviewed(data))
    assert result['cases'][0]['metrics']['clarification'] == 'fail'


def test_exaggerated_not_found_reply_is_human_failure_not_keyword_guessing(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='missing-task' AND turn=2")
        conn.commit()
        turn(conn, 'missing-task', 2, status='done', answer='This information does not exist anywhere in the original source.')
    reviews = reviewed(data)
    reviews[1]['insufficient_evidence'].update(verdict='fail', reason='The control reply overstates unsearched source coverage.')
    result = run(data, reviews)
    assert result['cases'][1]['metrics']['insufficient_evidence'] == 'fail'
    assert result['status'] == 'fail'


@pytest.mark.parametrize('category', ('notes_omission', 'retrieval_miss', 'source_absent', 'unavailable', 'unknown'))
def test_gap_causes_are_distinct_and_human_annotated(data, category):
    data['runs'][1]['evidence_gap'] = dict(category=category, checked_scope='Explicit fixture checked range.', original_source_checked=True)
    result = run(data, reviewed(data))
    assert result['gap_categories'][category] == 1
    assert result['cases'][1]['evidence_gap']['category'] == category


@pytest.mark.parametrize('category', ('notes_omission', 'source_absent'))
def test_source_absence_or_note_omission_cannot_be_inferred_from_empty_search(data, category):
    data['runs'][1]['evidence_gap'] = dict(category=category, checked_scope='Only searched notes.', original_source_checked=False)
    assert run(data)['cases'][1]['status'] == 'error'


def test_resume_updates_original_row_and_is_not_an_extra_reasoning_turn(data):
    with connect(data['db']) as conn:
        TraceRecorder(conn, 'clarify-task')(dict(event='resume', task_id='clarify-task', turn=1,
            status='ready', tool_name='ask_user', resumed_wait=data['wait'], result=ToolResult.ok({'reply': 'source 7'}).to_dict()))
        turn(conn, 'clarify-task', 2, status='done', answer='Here is the selected source.')
        assert conn.execute("SELECT COUNT(*) FROM agent_trace WHERE session_id='clarify-task'").fetchone()[0] == 2
    result = run(data)
    signals = result['cases'][0]['signals']
    assert signals['turns'] == signals['model_calls'] == 2
    assert signals['user_wait_turns'] == [1]


def test_processing_resume_and_guard_stop_do_not_add_turns_or_network_retry_turns(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='fallback-task'")
        conn.commit()
        wait = dict(task_id='fallback-task', wait_id='fallback-task:1', turn=1,
            tool_name='describe_video', wait_for='processing', material_ids=[7])
        turn(conn, 'fallback-task', 1, 'describe_video', ToolResult.waiting('Working.', wait_for='processing'),
            status='waiting', waiting=wait, calls=2)
        recorder = TraceRecorder(conn, 'fallback-task')
        recorder(dict(event='resume', task_id='fallback-task', turn=1, status='ready',
            tool_name='describe_video', resumed_wait=wait, result=ToolResult.ok().to_dict()))
        recorder(dict(event='stop', task_id='fallback-task', turn=1, status='done',
            stop_reason='Fixture turn limit.', answer='Stopped at limit.', model_calls=0))
    signals = run(data)['cases'][2]['signals']
    assert signals['turns'] == 1 and signals['model_calls'] == 2
    assert signals['processing_wait_turns'] == [1] and signals['active_latency_ms'] == 2
    assert signals['final_reply_origin'] == 'runtime_limit'


def test_reused_result_still_has_a_new_model_decision_turn(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='missing-task' AND turn=2")
        conn.commit()
        turn(conn, 'missing-task', 2, 'search_notes', ToolResult.ok({'found': False}), reused=True)
        turn(conn, 'missing-task', 3, status='done', answer='Nothing found within this search.')
    signals = run(data)['cases'][1]['signals']
    assert signals['turns'] == 3 and signals['reused_result_turns'] == [2]


def test_truncated_tool_data_keeps_structured_found_false_observation(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='missing-task'")
        conn.commit()
        turn(conn, 'missing-task', 1, 'search_notes', ToolResult.ok({'found': False, 'long': 'x'*3000}))
        turn(conn, 'missing-task', 2, status='done', answer='Only the current search is empty.')
    signals = run(data)['cases'][1]['signals']
    assert signals['not_found_turns'] == signals['truncated_result_turns'] == [1]


def test_truncated_final_reply_remains_pending_even_if_reviewer_claims_pass(data):
    with connect(data['db']) as conn:
        conn.execute("DELETE FROM agent_trace WHERE session_id='missing-task' AND turn=2")
        conn.commit()
        turn(conn, 'missing-task', 2, status='done', answer='x'*2500)
    result = run(data, reviewed(data))
    assert result['cases'][1]['metrics']['insufficient_evidence'] == 'pending'
    assert result['cases'][1]['limitations']


def test_observed_degradation_cannot_be_hidden_by_a_false_expected_flag(data):
    data['runs'][2]['expectations']['degradation_required'] = False
    report = run(data)
    assert report['cases'][2]['metrics']['degradation'] == 'pending'
    assert report['cases'][2]['group'] == 'degraded'


def test_expected_fallback_without_degraded_result_fails(data):
    data['runs'][1]['expectations']['degradation_required'] = True
    report = run(data, reviewed(data))
    assert report['cases'][1]['metrics']['degradation'] == 'fail'


def test_degradation_without_recorded_reason_fails_even_if_human_marks_pass(data):
    with connect(data['db']) as conn:
        payload = json.loads(conn.execute("SELECT result_digest FROM agent_trace WHERE session_id='fallback-task' AND turn=1").fetchone()[0])
        payload['result']['reason'] = None
        conn.execute("UPDATE agent_trace SET result_digest=? WHERE session_id='fallback-task' AND turn=1", (json.dumps(payload),))
    report = run(data, reviewed(data))
    assert report['cases'][2]['metrics']['degradation'] == 'fail'


def test_insufficient_evidence_pass_cannot_claim_no_gap(data):
    data['runs'][1]['evidence_gap'] = {'category': 'none'}
    assert run(data, reviewed(data))['cases'][1]['status'] == 'error'


def test_missing_conditions_are_pending_not_assumed_inapplicable(data):
    data['runs'][0]['expectations'] = {}
    assert run(data, reviewed(data))['cases'][0]['metrics']['clarification'] == 'pending'


def test_old_reviews_are_stale_after_trace_or_expectation_changes(data):
    reviews = reviewed(data)
    data['runs'][0]['expectations']['insufficient_evidence'] = None
    result = run(data, reviews)
    assert result['cases'][0]['review_state'] == 'stale'
    assert result['cases'][0]['metrics']['tool_choice'] == 'pending'


@pytest.mark.parametrize('change', ('missing_run', 'missing_db', 'unknown_task', 'legacy', 'duplicate', 'gap', 'bad_conditions', 'bad_calls'))
def test_invalid_or_missing_traces_do_not_silently_disappear(data, change):
    if change == 'missing_run':
        data['runs'].pop(0)
    elif change == 'missing_db':
        data['runs'][0]['db'] = 'not-created.sqlite'
    elif change == 'unknown_task':
        data['runs'][0]['task_id'] = 'unknown'
    elif change == 'bad_conditions':
        data['runs'][0]['expectations']['clarification_required'] = 'true'
    else:
        with connect(data['db']) as conn:
            if change == 'legacy':
                conn.execute("UPDATE agent_trace SET result_digest='old free text' WHERE session_id='clarify-task'")
            elif change == 'duplicate':
                conn.execute("INSERT INTO agent_trace(session_id,turn,arguments_json,result_digest,created_at) SELECT session_id,turn,arguments_json,result_digest,created_at FROM agent_trace WHERE session_id='clarify-task'")
            elif change == 'gap':
                conn.execute("UPDATE agent_trace SET turn=3 WHERE session_id='clarify-task'")
            else:
                text = conn.execute("SELECT result_digest FROM agent_trace WHERE session_id='clarify-task'").fetchone()[0]
                value = json.loads(text)
                value['model_calls'] = -1
                conn.execute("UPDATE agent_trace SET result_digest=? WHERE session_id='clarify-task'", (json.dumps(value),))
    report = run(data)
    assert report['status'] == 'error' and len(report['cases']) == 3
    assert report['cases'][0]['status'] == 'error'
    assert not (data['base'] / 'not-created.sqlite').exists()


def test_readonly_trace_analysis_does_not_write_or_call_network(data, monkeypatch):
    import socket
    monkeypatch.setattr(socket.socket, 'connect', lambda *a, **k: pytest.fail('No network allowed'))
    before = file_digest(data['db'])
    assert run(data)['status'] == 'pending'
    assert file_digest(data['db']) == before


def test_partial_scope_and_templates_are_explicit(data):
    result = run(data, selected=['clarify'])
    assert result['scope'] == dict(selected=1, total=3, full_catalog=False)
    assert result['review_template'][0]['reviewer'] == ''
    assert all(result['review_template'][0][m]['verdict'] == 'pending' for m in checks.METRICS)
    with pytest.raises(ValueError):
        run(data, selected=['unknown'])
    data['runs'].append(deepcopy(data['runs'][0]))
    with pytest.raises(ValueError):
        run(data)


@pytest.mark.parametrize('status', ('pass', 'fail', 'pending', 'error'))
def test_cli_reports_exit_codes_and_no_overwrite(data, status, capsys):
    reviews = reviewed(data)
    if status == 'fail':
        reviews[0]['tool_choice']['verdict'] = 'fail'
    elif status == 'pending':
        reviews = []
    elif status == 'error':
        data['runs'] = []
    args = []
    for name, value in (('catalog', data['catalog']), ('runs', data['runs']), ('reviews', reviews)):
        path = data['base'] / (name + '.json')
        path.write_text(json.dumps(value), 'utf-8')
        args.extend(['--' + name, str(path)])
    report = data['base'] / 'process-report.json'
    args.extend(['--report', str(report)])
    assert checks.main(args) == {'pass': 0, 'fail': 1, 'error': 2, 'pending': 3}[status]
    assert read_json(report)['status'] == status
    before = report.read_bytes()
    assert checks.main(args) == 2 and report.read_bytes() == before
