"""Main-process stage waiting, trusted scopes and material ownership; no real service calls."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest

from studypilot.agent.context import TaskContext
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.agent.trace import TraceRecorder, read_traces
from studypilot.config import LlmConfig
from studypilot.errors import ParamError
from studypilot.net.budget import execution_budget, remaining_seconds
from studypilot.storage.db import connect, init_schema
from studypilot.storage import repository as repo
from studypilot.tools.contract import ToolResult
from studypilot.tools.video import NAMES, VideoTools
from test_runtime import Model, tool, reply


CONFIG = LlmConfig("http://unused.invalid", "stub", "text", "vlm")


class Client:
    def __init__(self):
        self.calls, self.started, self.unblock = [], threading.Event(), threading.Event()
        self.unblock.set()
        self.result = None

    def call(self, stage, mid, task, progress):
        self.calls.append((stage, mid, task, remaining_seconds()))
        self.started.set()
        assert self.unblock.wait(10)
        progress("unit", 1, 1)
        return self.result or ToolResult.ok({"material_id": mid, "stage": stage, "stage_complete": True})

    def close(self):
        pass


@pytest.fixture
def env(tmp_path):
    db = tmp_path / "video.sqlite"
    conn = connect(db)
    init_schema(conn)
    mid = repo.create_material(conn, kind="video", status="ready", duration_ms=1000)
    client = Client()
    tools = VideoTools(db, client=client)
    yield SimpleNamespace(db=db, conn=conn, mid=mid, client=client, tools=tools)
    client.unblock.set()
    tools.close()
    conn.close()


def task(name="task", operations=NAMES):
    return TaskContext(name, "original goal", (1,), authorization_scope=({"material_id": 1, "operations": operations},))


def view(env, context, tools=None):
    registry = default_registry(env.conn, video_tools=tools or env.tools).for_task(context.task_id)
    assert registry.invoke("load_tools", {"group": "video-notes"}, task=context).is_ok
    return registry


@pytest.mark.parametrize("stage", NAMES)
def test_each_stage_uses_current_task_scope_and_background_call(env, stage):
    context = task(operations=(stage,))
    registry = view(env, context)
    with execution_budget(0.5):
        result = registry.invoke(stage, {"material_id": 1}, task=context)
    assert result.is_waiting
    assert env.tools.wait(context.task_id, stage, 1, 10)
    final = env.tools.progress(context.task_id, stage, 1)
    assert final.is_ok and final.data["stage"] == stage
    assert env.client.calls[0][:3] == (stage, 1, context) and env.client.calls[0][3] is None


@pytest.mark.parametrize("operations", [(), ("summarize_video",), ("generate_video_notes",)])
def test_unconfirmed_or_wrong_stage_scope_does_not_call_mcp_or_touch_material(env, operations):
    context = task(operations=operations)
    before = repo.get_material(env.conn, 1)
    result = view(env, context).invoke("transcribe_video", {"material_id": 1}, task=context)
    assert result.data["confirmation_required"] and not result.is_waiting
    assert not env.client.calls and repo.get_material(env.conn, 1) == before


def test_concurrent_same_stage_shares_worker_across_tool_instances(env):
    env.client.unblock.clear()
    other = VideoTools(env.db, client=env.client)
    contexts = [task(f"task-{i}") for i in range(20)]
    views = [view(env, context, tools=env.tools if i % 2 else other) for i, context in enumerate(contexts)]
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda i: views[i].invoke(NAMES[0], {"material_id": 1}, task=contexts[i]), range(20)))
        assert env.client.started.wait(10) and len(env.client.calls) == 1
        assert all(r.is_waiting for r in results)
        assert len({r.data["job_id"] for r in results}) == 1
        assert len({r.data["task_id"] for r in results}) == 20
    finally:
        env.client.unblock.set()
        other.close()


def test_different_stage_cannot_modify_same_material_concurrently(env):
    env.client.unblock.clear()
    context = task()
    registry = view(env, context)
    assert registry.invoke(NAMES[0], {"material_id": 1}, task=context).is_waiting
    result = registry.invoke(NAMES[1], {"material_id": 1}, task=context)
    assert not result.is_waiting and result.data["busy_stage"] == NAMES[0]
    assert len(env.client.calls) <= 1
    env.client.unblock.set()
    assert env.tools.wait(context.task_id, NAMES[0], 1, 10)
    assert registry.invoke(NAMES[1], {"material_id": 1}, task=context).is_waiting
    assert env.tools.wait(context.task_id, NAMES[1], 1, 10)
    assert [r[0] for r in env.client.calls] == [NAMES[0], NAMES[1]]


def test_real_runtime_waits_without_model_polling_and_consumes_completion_once(env):
    env.client.unblock.clear()
    model = Model(tool("load_tools", group="video-notes"), tool(NAMES[0], material_id=1), reply())
    runtime = AgentRuntime(task(), default_registry(env.conn, video_tools=env.tools), CONFIG,
                           model=model, on_event=TraceRecorder(env.conn, "task"))
    state = runtime.run(max_steps=2)
    assert state.status is RuntimeStatus.WAITING and env.client.started.wait(10)
    for _ in range(50):
        assert runtime.step().status is RuntimeStatus.WAITING
    assert len(model.calls) == 2 and len(env.client.calls) == 1 and not env.tools.resume(runtime)
    env.client.unblock.set()
    assert env.tools.wait("task", NAMES[0], 1, 10)
    assert env.tools.resume(runtime) and not env.tools.resume(runtime)
    assert runtime.step().status is RuntimeStatus.DONE
    assert len(read_traces(env.conn, "task")) == 3 and not env.tools._waiting
    assert runtime.snapshot().task.goal == "original goal"


def test_new_trusted_confirmation_invalidates_cached_rejection(env):
    model = Model(tool(NAMES[0], material_id=1), tool(NAMES[0], material_id=1))
    runtime = AgentRuntime(task(operations=()), default_registry(env.conn, video_tools=env.tools), CONFIG, model=model)
    assert runtime.registry.invoke("load_tools", {"group": "video-notes"}, task=runtime.snapshot().task).is_ok
    assert runtime.step().history[-1].result.data["confirmation_required"] and not env.client.calls
    runtime.update_task_context(task())
    assert runtime.step().status is RuntimeStatus.WAITING
    assert env.tools.wait("task", NAMES[0], 1, 10)
    assert env.tools.resume(runtime)


def test_failed_stage_can_resume_in_same_confirmed_task_without_new_approval(env):
    env.client.result = ToolResult.incomplete("injected failure")
    model = Model(tool(NAMES[0], material_id=1), tool(NAMES[0], material_id=1))
    runtime = AgentRuntime(task(), default_registry(env.conn, video_tools=env.tools), CONFIG, model=model)
    runtime.registry.invoke("load_tools", {"group": "video-notes"}, task=runtime.snapshot().task)
    assert runtime.step().status is RuntimeStatus.WAITING
    assert env.tools.wait("task", NAMES[0], 1, 10) and env.tools.resume(runtime)
    env.client.result = None
    state = runtime.step()
    assert state.status is RuntimeStatus.WAITING
    assert env.tools.wait("task", NAMES[0], 1, 10) and env.tools.resume(runtime)
    assert len(env.client.calls) == 2 and runtime.snapshot().task.authorization_scope == task().authorization_scope


@pytest.mark.parametrize("result", [ToolResult.waiting("invalid nested wait", wait_for="processing"),
                                     ToolResult.ok({"material_id": 999}), ToolResult.ok({"stage": "wrong"})])
def test_bad_mcp_result_is_terminal_failure_not_another_wait(env, result):
    env.client.result = result
    context = task()
    view(env, context).invoke(NAMES[0], {"material_id": 1}, task=context)
    assert env.tools.wait(context.task_id, NAMES[0], 1, 10)
    result = env.tools.progress(context.task_id, NAMES[0], 1)
    assert not result.is_ok and not result.is_waiting


def test_worker_start_failure_does_not_leave_a_material_lock(env, monkeypatch):
    context = task()
    registry = view(env, context)
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("thread failure")))
        assert not registry.invoke(NAMES[0], {"material_id": 1}, task=context).is_waiting
    assert not env.client.calls
    newer = task("new")
    assert view(env, newer).invoke(NAMES[0], {"material_id": 1}, task=newer).is_waiting
    assert env.tools.wait(newer.task_id, NAMES[0], 1, 10)


def test_trace_failure_releases_subscription_but_does_not_cancel_worker(env):
    env.client.unblock.clear()
    runtime = AgentRuntime(task(), default_registry(env.conn, video_tools=env.tools), CONFIG,
                           model=Model(tool(NAMES[0], material_id=1)),
                           on_event=lambda event: (_ for _ in ()).throw(RuntimeError("trace failure")))
    runtime.registry.invoke("load_tools", {"group": "video-notes"}, task=runtime.snapshot().task)
    assert runtime.step().status is RuntimeStatus.FAILED and not env.tools._waiting
    env.client.unblock.set()
    env.tools.close()
    assert len(env.client.calls) == 1


def test_mismatched_database_is_rejected(env, tmp_path):
    other = VideoTools(tmp_path / "other.sqlite", client=Client())
    with pytest.raises(ParamError):
        default_registry(env.conn, video_tools=other)
    other.close()


def test_releasing_one_task_does_not_cancel_shared_stage(env):
    env.client.unblock.clear()
    first, second = task("first"), task("second")
    view(env, first).invoke(NAMES[0], {"material_id": 1}, task=first)
    view(env, second).invoke(NAMES[0], {"material_id": 1}, task=second)
    env.tools.release(first.task_id)
    assert env.tools.progress(first.task_id, NAMES[0], 1) is None
    assert env.tools.progress(second.task_id, NAMES[0], 1).is_waiting
    env.client.unblock.set()
    assert env.tools.wait(second.task_id, NAMES[0], 1, 10)
    assert env.tools.progress(second.task_id, NAMES[0], 1).is_ok and len(env.client.calls) == 1


def test_unserializable_copy_failure_is_terminal_not_a_stuck_job(env):
    class BadCopy:
        def __deepcopy__(self, memo):
            raise RuntimeError("copy failed")

    env.client.result = ToolResult.ok({"bad": BadCopy()})
    context = task()
    view(env, context).invoke(NAMES[0], {"material_id": 1}, task=context)
    assert env.tools.wait(context.task_id, NAMES[0], 1, 10)
    result = env.tools.progress(context.task_id, NAMES[0], 1)
    assert not result.is_ok and not result.is_waiting
