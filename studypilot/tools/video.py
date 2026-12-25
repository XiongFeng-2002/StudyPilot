"""Main-process stage ownership and completion subscriptions; no media/model work on the driving thread."""

from contextvars import Context
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import os
from pathlib import Path
import threading
import uuid

from ..agent.context import TaskContext
from ..agent.registry import current_task
from ..errors import ParamError, error_summary
from .contract import STAGE_TOOL_SPECS, VIDEO_TOOL_SPECS, ToolResult


NAMES = tuple(s.name for s in VIDEO_TOOL_SPECS)
STAGE_NAMES = tuple(s.name for s in STAGE_TOOL_SPECS)
_lock = threading.RLock()
_active = {}


@contextmanager
def material_maintenance(db_path, material_id):
    """Reserve pending main-process work too, before taking the shared OS lock."""
    from ..storage.ownership import material_ownership
    key = (os.path.normcase(str(Path(db_path).resolve())), material_id)
    run = _Run("material_cleanup", material_id)
    with _lock:
        if key in _active:
            raise ParamError("同一材料已有阶段在执行，请等待完成", step="material.cleanup")
        _active[key] = run
    try:
        with material_ownership(db_path, material_id, cleanup=True):
            yield
    finally:
        with _lock:
            if _active.get(key) is run:
                del _active[key]
            run.finished.set()


@dataclass
class _Run:
    stage: str
    material_id: int
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    progress: dict = field(default_factory=lambda: {"phase": "starting", "completed": 0, "total": 1})
    result: ToolResult | None = None
    finished: threading.Event = field(default_factory=threading.Event)


class VideoTools:
    def __init__(self, db_path, *, client=None):
        if str(db_path) == ":memory:":
            raise ParamError("后台阶段需要文件数据库")
        self.db_path = Path(db_path).resolve()
        if client is None:
            from ..mcp.client import VideoMCPClient
            client = VideoMCPClient(self.db_path)
        self.client = client
        self._waiting, self._workers, self._closed = {}, set(), False

    def submit(self, stage, material_id):
        task = current_task()
        if stage not in STAGE_NAMES or type(material_id) is not int or material_id <= 0:
            return ToolResult.incomplete("阶段名称或材料 ID 非法")
        if not isinstance(task, TaskContext) or not any(s["material_id"] == material_id and stage in s["operations"] for s in task.authorization_scope):
            return ToolResult.incomplete("尚未取得当前任务对此材料、阶段的确认，请先询问用户",
                                         {"material_id": material_id, "confirmation_required": True})
        key, target = (os.path.normcase(str(self.db_path)), material_id), (task.task_id, stage, material_id)
        with _lock:
            if self._closed:
                return ToolResult.incomplete("阶段工具已关闭")
            if target in self._waiting:
                return self._view(self._waiting[target], task.task_id)
            run = _active.get(key)
            if run is not None:
                if run.stage != stage:
                    return ToolResult.incomplete("同一材料的其他阶段仍在执行，请等待完成",
                                                 {"material_id": material_id, "busy_stage": run.stage})
                self._waiting[target] = run
                return self._view(run, task.task_id)
            run = _Run(stage, material_id)
            _active[key], self._waiting[target] = run, run
            worker = threading.Thread(target=Context().run, args=(self._execute, key, run, deepcopy(task)), daemon=True)
            self._workers.add(worker)
            try:
                worker.start()
            except Exception as exc:
                self._workers.discard(worker)
                run.result = ToolResult.incomplete(error_summary(exc, step="video.start"), {"material_id": material_id})
                _active.pop(key, None)
                run.finished.set()
            return self._view(run, task.task_id)

    @staticmethod
    def _view(run, task_id):
        data = {"task_id": task_id, "job_id": run.job_id, "material_id": run.material_id,
                "stage": run.stage, **run.progress}
        if run.result is None:
            return ToolResult.waiting("阶段正在后台处理，等待完成事件", wait_for="processing", data=data)
        return ToolResult.from_dict({**run.result.to_dict(), "data": {**run.result.data, **data}})

    def _execute(self, key, run, task):
        def progress(phase, completed, total):
            with _lock:
                if run.result is None:
                    run.progress = {"phase": phase, "completed": completed, "total": total}

        try:
            result = self.client.call(run.stage, run.material_id, task, progress)
            result = deepcopy(ToolResult.from_dict(result.to_dict()))
            if (result.is_waiting or result.data.get("material_id", run.material_id) != run.material_id
                    or result.data.get("stage", run.stage) != run.stage):
                raise ParamError("MCP 返回了非法等待或其他材料结果")
        except Exception as exc:
            result = ToolResult.incomplete(error_summary(exc, step="video." + run.stage), {"material_id": run.material_id})
        with _lock:
            run.result, run.progress = result, {"phase": "finished", "completed": 1, "total": 1}
            if _active.get(key) is run:
                del _active[key]
            self._workers.discard(threading.current_thread())
            run.finished.set()

    def progress(self, task_id, stage, material_id):
        with _lock:
            run = self._waiting.get((task_id, stage, material_id))
            return deepcopy(self._view(run, task_id)) if run is not None else None

    def wait(self, task_id, stage, material_id, timeout=None):
        with _lock:
            run = self._waiting.get((task_id, stage, material_id))
        return run is not None and run.finished.wait(timeout)

    def resume(self, runtime):
        state = runtime.snapshot()
        waiting = state.waiting
        if waiting is None or waiting.tool_name not in STAGE_NAMES or waiting.wait_for != "processing":
            return False
        target = (waiting.task_id, waiting.tool_name, state.history[-1].arguments["material_id"])
        with _lock:
            run = self._waiting.get(target)
            if run is None or run.result is None or run.job_id != state.history[-1].result.data.get("job_id"):
                return False
            runtime.resume(waiting.task_id, waiting.wait_id, result=self._view(run, waiting.task_id))
            self._waiting.pop(target, None)
            return True

    def release(self, task_id):
        with _lock:
            self._waiting = {k: v for k, v in self._waiting.items() if k[0] != task_id}

    def close(self):
        with _lock:
            self._closed = True
            workers = tuple(self._workers)
        for worker in workers:
            worker.join()
        self.client.close()
        with _lock:
            self._waiting.clear()
