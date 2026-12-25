"""Tests: semantic choices use scripted models."""

import json

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.config import LlmConfig
from studypilot.errors import NetworkError, ParamError
from studypilot.net.budget import remaining_seconds
from studypilot.net.retry import call_with_retry
from studypilot.tools.contract import ToolResult
from test_runtime import unit_registry


def action(name, **arguments):
    return json.dumps({"type": "tool", "name": name, "arguments": arguments})


def reply(text):
    return json.dumps({"type": "reply", "text": text})


def make(*responses, **options):
    calls, registry, scripted = [], unit_registry(), iter(responses)

    class Model:
        def invoke(self, messages, *, model):
            calls.append(messages)
            response = next(scripted)
            return response(messages) if callable(response) else response

    runtime = AgentRuntime(TaskContext("task", "解释材料7的结论", (7,)), registry,
                           LlmConfig("https://unused.invalid", "unused", "text", "vlm"),
                           model=Model(), **options)
    return runtime, calls, runtime.registry


@pytest.fixture
def clock(monkeypatch):
    value = [100.0]
    monkeypatch.setattr("studypilot.agent.runtime.time.monotonic", lambda: value[0])
    return value


def test_cited_reply_keeps_tool_citations_in_context():
    def finish(messages):
        assert '"page":2' in messages[1]["content"].replace(" ", "")
        return reply("结论见材料7第2页。")

    runtime, calls, registry = make(action("search_notes", question="why", material_id=7), finish)
    registry.bind("search_notes", lambda **kwargs: ToolResult.ok({"found": True, "evidence": [{"material_id": 7, "page": 2}]}))
    state = runtime.run(max_steps=5)
    assert state.status is RuntimeStatus.DONE and state.answer == "结论见材料7第2页。"
    assert state.stop_reason is None and len(calls) == 2


@pytest.mark.parametrize("reason", ["目标不清，请选择材料。", "是否确认处理材料7的笔记？可能产生费用，金额未知。"])
def test_real_ask_user_waits_then_continues_original_goal(clock, reason):
    runtime, calls, _ = make(action("ask_user", question=reason), reply("继续原问题"))
    waiting = runtime.step()
    assert waiting.status is RuntimeStatus.WAITING and waiting.task.pending_question == reason
    assert waiting.history[0].result.data["question"] == reason
    clock[0] += 1000
    for _ in range(3):
        assert runtime.step() == waiting
    ready = runtime.resume("task", waiting.waiting.wait_id, user_reply="只看材料7")
    assert ready.active_elapsed_s == waiting.active_elapsed_s and ready.task.authorization_scope == ()
    assert runtime.step().status is RuntimeStatus.DONE and len(calls) == 2
    assert "解释材料7的结论" in calls[-1][1]["content"] and "只看材料7" in calls[-1][1]["content"]


@pytest.mark.parametrize("question", ["", " ", None, 7])
def test_invalid_question_does_not_enter_waiting(question):
    result = default_registry().invoke("ask_user", {"question": question})
    assert not result.is_waiting and result.reason


def test_not_found_is_scoped_and_identical_query_not_reissued():
    query, executed, events = action("search_notes", question="不存在的词", material_id=7), [], []
    runtime, calls, registry = make(query, query, reply("当前笔记中未找到；不能据此断言原材料不存在。"), on_event=events.append)
    registry.bind("search_notes", lambda **kwargs: executed.append(kwargs) or ToolResult.ok({"found": False, "citations": []}))
    state = runtime.run(max_steps=5)
    assert state.status is RuntimeStatus.DONE and "当前笔记中未找到" in state.answer
    assert len(executed) == 1 and len(calls) == 3
    assert events[0]["result_reused"] is False and events[1]["result_reused"] is True


@pytest.mark.parametrize('filters', [({}, {'material_id': None}), ({'material_id': None}, {})])
def test_nullable_scope_reuse_is_visible_without_changing_the_failed_result(filters):
    executed, events = [], []

    def finish(messages):
        rows = json.loads(messages[1]['content'].split('[工具历史]\n', 1)[1])
        assert rows[-1]['execution']['reused_from_turn'] == 1
        assert rows[-1]['execution']['new_information'] is False
        assert '未重新执行工具' in rows[-1]['execution']['message']
        assert rows[-1]['reason']['text'] == '缺少另一份材料的证据'
        assert json.loads(rows[-1]['data']['text'])['state'] == 'insufficient_evidence'
        return reply('需要补充另一份材料的证据。')

    runtime, _, registry = make(action('search_notes', question='比较两份学习材料', **filters[0]),
        action('search_notes', question='比较两份学习材料', **filters[1]),
        action('search_notes', question='比较两份学习材料', **filters[0]), finish, on_event=events.append)
    registry.bind('search_notes', lambda **kw: executed.append(kw) or ToolResult.incomplete(
        '缺少另一份材料的证据', {'state': 'insufficient_evidence'}))
    state = runtime.run(max_steps=5)
    assert state.status is RuntimeStatus.DONE and len(executed) == 1
    assert [row.reused_from_turn for row in state.history] == [None, 1, 1]
    assert state.history[1].arguments == {'question': '比较两份学习材料', **filters[1]}
    assert events[2]['reused_from_turn'] == 1


def test_changed_material_scope_still_executes_after_a_reused_result():
    executed = []
    runtime, _, registry = make(action('search_notes', question='学习目标是什么？'),
        action('search_notes', question='学习目标是什么？', material_id=None),
        action('search_notes', question='学习目标是什么？', material_id=2), reply('已检查第二份材料'))
    registry.bind('search_notes', lambda **kw: executed.append(kw.get('material_id')) or ToolResult.incomplete('本次证据不足'))
    assert runtime.run(max_steps=5).status is RuntimeStatus.DONE
    assert executed == [None, 2]


def test_refusal_can_change_route_but_identical_call_not_reissued():
    query, executed = action("search_notes", question="why", material_id=7), []
    runtime, _, registry = make(query, query, action("get_note", material_id=7), reply("服务拒绝，已有笔记可读。"))
    registry.bind("search_notes", lambda **kwargs: executed.append("search_notes") or ToolResult.incomplete("服务拒绝"))
    registry.bind("get_note", lambda **kwargs: executed.append("get_note") or ToolResult.ok({"notes": []}))
    assert runtime.run(max_steps=6).status is RuntimeStatus.DONE
    assert executed == ["search_notes", "get_note"]


def test_changed_query_and_query_after_user_reply_can_run_again():
    executed = []
    query = action("search_notes", question="first", material_id=7)
    runtime, _, registry = make(query, action("search_notes", question="second", material_id=7),
                               action("ask_user", question="补充信息？"), query, reply("未找到说明"))
    registry.bind("search_notes", lambda **kwargs: executed.append(kwargs["question"]) or ToolResult.ok({"found": False}))
    waiting = runtime.run(max_steps=5)
    runtime.resume("task", waiting.waiting.wait_id, user_reply="补充后的信息")
    assert runtime.run(max_steps=5).status is RuntimeStatus.DONE
    assert executed == ["first", "second", "first"]


def test_normal_reply_can_finish_on_last_allowed_turn():
    runtime, _, _ = make(reply("明确未找到"), max_turns=1)
    state = runtime.step()
    assert state.status is RuntimeStatus.DONE and state.stop_reason is None
    assert state.answer == "明确未找到"


def test_turn_guard_is_cumulative_and_preserves_progress():
    events = []
    runtime, calls, registry = make(action("get_note", material_id=7), "not-json", reply("must not run"),
                                   max_turns=2, on_event=events.append)
    registry.bind("get_note", lambda **kwargs: ToolResult.ok({"notes": []}))
    assert runtime.run(max_steps=1).status is RuntimeStatus.READY
    state = runtime.run(max_steps=1)
    assert state.status is RuntimeStatus.DONE and state.stop_reason == "轮数护栏触顶"
    assert "第1轮 get_note" in state.answer and "model_output" in state.answer
    assert events[-1]["stop_reason"] == state.stop_reason
    assert runtime.run(max_steps=5) == state and len(calls) == 2


def test_model_consuming_time_prevents_tool_side_effects(clock):
    executed = []

    def slow(messages):
        clock[0] += 5
        return action("get_note", material_id=7)

    runtime, calls, registry = make(slow, budget_s=5)
    registry.bind("get_note", lambda **kwargs: executed.append(1) or ToolResult.ok())
    state = runtime.step()
    assert state.stop_reason == "时间预算触顶" and state.active_elapsed_s == 5
    assert "尚未取得" in state.answer and executed == [] and len(calls) == 1
    assert remaining_seconds() is None


def test_short_tool_time_and_retry_use_the_same_budget(clock, monkeypatch):
    attempts = []

    def sleep(seconds):
        clock[0] += seconds

    def fail():
        attempts.append(1)
        clock[0] += 4.5
        raise NetworkError("slow")

    monkeypatch.setattr("studypilot.net.retry.time.sleep", sleep)
    runtime, calls, registry = make(action("search_notes", question="why"), budget_s=5)
    registry.bind("search_notes", lambda **kwargs: call_with_retry(fail, base_delay=10, jitter=0))
    state = runtime.step()
    assert state.status is RuntimeStatus.DONE and state.stop_reason == "时间预算触顶"
    assert "search_notes" in state.answer and attempts == [1] and len(calls) == 1


@pytest.mark.parametrize("wait_for", ["user", "processing"])
def test_waiting_does_not_count_and_remaining_budget_is_not_reset(clock, wait_for):
    balances = []

    def slow(messages):
        balances.append(remaining_seconds())
        clock[0] += 4
        return action("ask_user", question="确认？") if wait_for == "user" else action("describe_video", material_id=7)

    def later(messages):
        balances.append(remaining_seconds())
        clock[0] += 2
        return reply("over budget")

    runtime, calls, registry = make(slow, later, budget_s=5)
    registry.bind("describe_video", lambda **kwargs: ToolResult.waiting("working", wait_for="processing"))
    old = runtime.step()
    assert old.status is RuntimeStatus.WAITING and old.active_elapsed_s == 4
    clock[0] += 1000
    assert runtime.run(max_steps=5) == old
    runtime.resume("task", old.waiting.wait_id, **({"user_reply": "是"} if wait_for == "user" else {"result": ToolResult.ok()}))
    state = runtime.step()
    assert state.stop_reason == "时间预算触顶" and state.active_elapsed_s == 6
    assert balances == [5, 1] and len(calls) == 2


@pytest.mark.parametrize("bound", ["turn", "time"])
def test_wait_at_bound_stays_bound_until_matched_completion(clock, bound):
    events = []
    runtime, calls, registry = make(action("describe_video", material_id=7),
                                   max_turns=1 if bound == "turn" else 20, budget_s=5, on_event=events.append)

    def launch(**kwargs):
        clock[0] += 5 if bound == "time" else 1
        return ToolResult.waiting("working", wait_for="processing")

    registry.bind("describe_video", launch)
    old = runtime.step()
    assert old.status is RuntimeStatus.WAITING and old.waiting is not None
    runtime.resume("task", old.waiting.wait_id, result=ToolResult.ok({"material_id": 7}))
    done = runtime.step()
    assert done.status is RuntimeStatus.DONE and len(calls) == 1 and done.turn == 1
    assert events[-1]["event"] == "stop" and "describe_video" in done.answer


@pytest.mark.parametrize("field,value", [("max_turns", 0), ("max_turns", True), ("max_turns", 1.5),
                                         ("budget_s", 0), ("budget_s", True), ("budget_s", float("inf")),
                                         ("budget_s", float("nan"))])
def test_invalid_bounds_rejected(field, value):
    with pytest.raises(ParamError):
        make(**{field: value})
