"""Positioned syntax feedback and bounded correction; no external model calls."""
import json

import pytest

from studypilot.agent.runtime import RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import ContextConfig
from studypilot.storage.db import connect, init_schema
from studypilot.tools.contract import ToolResult
from test_action_feedback import feedback, make
from test_runtime import reply, tool


@pytest.mark.parametrize('raw,expected', [
    ('{"type":"reply","text":"完成"', '右花括号 }'),
    ('{"type":"reply" "text":"完成"}', '逗号'),
    ('{"type":"reply","text":"未闭合}', '结束双引号'),
    ('{"type":"reply","text":"完成"} trailing', '多余内容'),
    ('{"type":"reply","text":"错误\\q"}', '非法转义'),
    ("{'type':'reply','text':'完成'}", '双引号'),
])
def test_syntax_feedback_identifies_location_context_and_correction(raw, expected):
    with pytest.raises(json.JSONDecodeError) as source:
        json.loads(raw)

    def corrected(messages):
        details = feedback(messages)['syntax_error']
        assert (details['line'], details['column']) == (source.value.lineno, source.value.colno)
        assert details['parser_message'] == source.value.msg
        assert expected in details['guidance'] and details['near_error']['text']
        return reply('完成')

    runtime, model = make(raw, corrected)
    assert runtime.run(max_steps=2).status is RuntimeStatus.DONE
    assert len(model.calls) == 2


@pytest.mark.parametrize('config', [ContextConfig(), ContextConfig(0, 0), ContextConfig(1, 8)])
def test_long_fenced_output_exposes_missing_end_and_keeps_feedback_under_zero_history(config):
    body = '练习需要反馈。' * 150 + 'TAIL_SENTINEL'
    raw_json = json.dumps({'type': 'reply', 'text': body}, ensure_ascii=False)[:-1]
    raw = '```json\n' + raw_json + '\n```'

    def corrected(messages):
        value = feedback(messages)
        assert 'TAIL_SENTINEL' not in value['output_preview']['text']
        assert 'TAIL_SENTINEL' in value['syntax_error']['near_error']['text']
        assert value['syntax_error']['column'] == len(raw_json) + 1
        assert value['tool_executed'] is False and '右花括号 }' in value['syntax_error']['guidance']
        return reply('已按格式重新输出。')

    runtime, _ = make(raw, corrected, config=config)
    assert runtime.run(max_steps=2).status is RuntimeStatus.DONE


def test_positioned_excerpt_redacts_complete_credentials_before_cutting_window():
    secret = 'LONG_PRIVATE_TOKEN_' * 20
    raw = json.dumps({'type': 'wrong', 'access_token': secret, 'text': 'x' * 200})[:-1]
    # A missing comma places the error after a long secret; its key lies outside the excerpt.
    raw = raw.replace(', "text"', ' "text"')
    runtime, _ = make(raw)
    value = runtime.step().history[-1].result.data
    excerpt = value['syntax_error']['near_error']['text']
    assert len(excerpt) <= 240 and 'LONG_PRIVATE_TOKEN' not in excerpt
    assert '*' in excerpt and 'text' in excerpt


def test_detailed_feedback_does_not_reexecute_successful_tools_or_repair_outputs():
    calls = []
    bad = '{"type":"reply","text":"完成"'
    runtime, model = make(tool('get_note', material_id=6), bad, bad, reply('must not run'))
    runtime.registry.bind('get_note', lambda **kwargs: calls.append(1) or ToolResult.ok())
    state = runtime.run(max_steps=10)
    assert state.status is RuntimeStatus.FAILED and state.stop_reason == '动作格式连续校验失败'
    assert len(model.calls) == 3 and calls == [1]
    assert all(row.result.data['tool_executed'] is False for row in state.history[1:])


def test_concrete_details_survive_existing_trace_without_schema_change():
    conn = connect(':memory:')
    try:
        init_schema(conn)
        runtime, _ = make('{\n"type":"reply",\n"text":"完成"', reply(),
            on_event=TraceRecorder(conn, 'correction-task'))
        assert runtime.run(max_steps=2).status is RuntimeStatus.DONE
        data = json.loads(read_traces(conn, 'correction-task')[0]['result']['data']['text'])
        assert data['syntax_error']['line'] == 3 and '右花括号 }' in data['syntax_error']['guidance']
        assert data['tool_executed'] is False
    finally:
        conn.close()
