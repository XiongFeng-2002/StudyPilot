"""One foreground task per browser session; the driving thread owns SQLite/MCP."""

from contextlib import ExitStack
from contextvars import Context
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import threading
import uuid

from ..config import load_context_config, load_llm_config
from ..errors import ParamError, error_summary
from ..storage import repository as repo
from ..storage.db import connect, init_schema
from ..storage.approvals import record_approvals
from ..tools.contract import PAPER_TOOL_SPECS, VIDEO_TOOL_SPECS
from ..tools.knowledge import KnowledgeTools
from ..tools.video import VideoTools
from .context import TaskContext
from .registry import default_registry
from .runtime import AgentRuntime, RuntimeStatus
from .trace import TraceRecorder, read_traces


class AgentSession:
    def __init__(self, db_path, *, config_loader=load_llm_config, model=None,
                 stages_factory=VideoTools, knowledge_factory=KnowledgeTools):
        self.db_path = Path(db_path).resolve()
        self._config_loader, self._model = config_loader, model
        self._stages_factory, self._knowledge_factory = stages_factory, knowledge_factory
        self._lock, self._stop, self._reply_ready = threading.RLock(), threading.Event(), threading.Event()
        self._thread, self._stages, self._reply = None, None, None
        self._conversation = ()
        self._view = dict(busy=False, state=None, task_id=None, messages=[], traces=[], pending=None, error=None, reply_pending=False)

    def start(self, goal, material_ids=(), *, selected_material_id=None):
        if selected_material_id is not None and (type(selected_material_id) is not int or selected_material_id <= 0):
            raise ParamError('选中材料ID必须是正整数', step='agent.session')
        task = TaskContext(uuid.uuid4().hex, goal, tuple(material_ids))
        with self._lock:
            if self._stop.is_set() or self._view['busy']:
                raise ParamError('会话已关闭或已有任务，不能重复提交', step='agent.session')
            self._reply, self._view = None, dict(busy=True, state=None, task_id=task.task_id,
                messages=[*self._conversation, {'role': 'user', 'content': goal}], traces=[], pending=None, error=None, reply_pending=False)
            self._reply_ready.clear()
            self._thread = threading.Thread(target=Context().run, args=(self._run, task, selected_material_id), daemon=True)
            try:
                self._thread.start()
            except Exception:
                self._view['busy'] = False
                raise
        return task.task_id

    def snapshot(self):
        with self._lock:
            view = deepcopy(self._view)
            state, stages = view['state'], self._stages
            if stages is not None and state is not None and state.waiting is not None and state.waiting.wait_for == 'processing':
                result = stages.progress(state.task.task_id, state.waiting.tool_name, state.history[-1].arguments['material_id'])
                view['progress'] = result.to_dict() if result else None
            return view

    def respond(self, task_id, wait_id, text, *, approve=False):
        with self._lock:
            pending = self._view['pending']
            if (self._stop.is_set() or not pending or self._view['reply_pending']
                    or (task_id, wait_id) != (pending['task_id'], pending['wait_id'])):
                raise ParamError('答复不匹配当前等待或已提交', step='agent.session')
            if not isinstance(text, str) or not text.strip() or type(approve) is not bool:
                raise ParamError('答复必须是非空文本', step='agent.session')
            if approve and (text != '确认' or not pending['authorization_scope']):
                raise ParamError('处理授权必须由明确确认和已列出的材料范围共同给出', step='agent.session')
            self._reply = (text, deepcopy(pending['authorization_scope']) if approve else ())
            self._view['reply_pending'] = True
            self._reply_ready.set()

    def close(self):
        self._stop.set()
        self._reply_ready.set()

    def wait(self, timeout=None):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return thread is None or not thread.is_alive()

    def _publish(self, runtime, conn, dialogue):
        state = runtime.snapshot()
        pending = None
        if state.waiting is not None and state.waiting.wait_for == 'user':
            scopes = []
            for mid in state.waiting.material_ids:
                material = repo.get_material(conn, mid)
                if material and material['status'] != 'deleted':
                    specs = VIDEO_TOOL_SPECS if material['kind'] == 'video' else PAPER_TOOL_SPECS
                    scopes.append({'material_id': mid, 'operations': tuple(s.name for s in specs), 'generation': material['generation']})
            pending = dict(task_id=state.task.task_id, wait_id=state.waiting.wait_id,
                material_ids=list(state.waiting.material_ids), question=state.task.pending_question, authorization_scope=scopes)
        messages = [*dialogue, *([{'role': 'assistant', 'content': state.answer}] if state.answer else [])]
        traces = read_traces(conn, state.task.task_id)
        with self._lock:
            previous = self._view['pending']
            replied = bool(pending and previous and pending['wait_id'] == previous['wait_id'] and self._view['reply_pending'])
            self._view.update(state=state, pending=pending, messages=messages, traces=traces, error=state.error, reply_pending=replied)

    def _run(self, task, selected_material_id):
        runtime = None
        dialogue = [*self._conversation, {'role': 'user', 'content': task.goal}]
        try:
            with ExitStack() as resources:
                conn = connect(self.db_path)
                resources.callback(conn.close)
                init_schema(conn)
                if selected_material_id is not None:
                    selected = repo.get_material(conn, selected_material_id)
                    if selected and selected['status'] != 'deleted':
                        task = replace(task, ui_selection={
                            'material_id': selected['id'], 'title': selected['title'], 'kind': selected['kind']})
                stages = self._stages_factory(self.db_path)
                resources.callback(stages.close)
                knowledge = self._knowledge_factory(conn)
                resources.callback(knowledge.close)
                context = load_context_config()
                runtime = AgentRuntime(task, default_registry(conn, video_tools=stages, knowledge_tools=knowledge),
                    self._config_loader(), model=self._model, context_config=context, conversation=self._conversation,
                    on_event=TraceRecorder(conn, task.task_id))
                with self._lock:
                    self._stages = stages
                while not self._stop.is_set():
                    self._publish(runtime, conn, dialogue)
                    state = runtime.snapshot()
                    if state.status in (RuntimeStatus.DONE, RuntimeStatus.FAILED):
                        break
                    if state.status is RuntimeStatus.READY:
                        runtime.step()
                    elif state.waiting.wait_for == 'processing':
                        mid = state.history[-1].arguments['material_id']
                        if stages.wait(task.task_id, state.waiting.tool_name, mid, .25):
                            if not stages.resume(runtime):
                                raise ParamError('后台完成事件与原等待不匹配', step='agent.session')
                    else:
                        self._reply_ready.wait()
                        if self._stop.is_set():
                            break
                        with self._lock:
                            text, scopes = self._reply
                            self._reply = None
                            self._reply_ready.clear()
                        runtime.resume(task.task_id, state.waiting.wait_id, user_reply=text)
                        if scopes:
                            current = runtime.snapshot().task
                            record_approvals(conn, task.task_id, scopes, actor='local_user', source='user_confirmation')
                            merged = {s['material_id']: s for s in (*current.authorization_scope, *scopes)}
                            runtime.update_task_context(replace(current, authorization_scope=tuple(merged.values())))
                        dialogue.extend(({'role': 'assistant', 'content': state.task.pending_question}, {'role': 'user', 'content': text}))
                self._publish(runtime, conn, dialogue)
                with self._lock:
                    self._conversation = tuple(self._view['messages'][-context.history_turns:]) if context.history_turns else ()
        except Exception as exc:
            with self._lock:
                self._view.update(error=error_summary(exc, step='agent.session'), pending=None)
        finally:
            if runtime is not None:
                runtime.registry.close()
            with self._lock:
                self._stages, self._view['busy'] = None, False
