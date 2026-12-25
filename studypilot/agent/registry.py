"""工具注册表。

三件事：

```
登记     register(spec, handler=None) / bind(name, handler)
         声明五要素齐全才允许登记（ToolSpec 自己把关），重名一律拒绝。

列出     names() / specs() / describe_all()
         describe_all() 只给出基础/已加载工具；组目录由 load_tools() 按需返回。

执行     invoke(name, arguments) —— **永不抛异常**
         未注册的名字、没绑定实现、缺必填参数、工具内部报错，
         一律收敛成「未完成 + 原因」的 ToolResult，交给 agent 决定
         是等、换路，还是告诉用户。
```

两层错误的处理方式不同，这里刻意分开：

  · `spec()` / `bind()` 拿到未注册的名字 → 抛 `ParamError`（调用方的编程错误，fail fast）；
  · `invoke()` 拿到未注册的名字 → 返回未完成的 ToolResult（这是**模型的输出**，
    属于不可信输入，不该让循环崩掉；未注册动作会被明确拒绝）。

不做什么：不在注册表内部实现工具行为（实现由具体模块绑定），
         不组装上下文、不落轨迹、不写提示词。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any

from ..errors import DataError, ParamError, error_summary
from ..tools.ask_user import ask_user
from ..tools.contract import BASE_TOOL_NAMES, LOAD_TOOLS_SPEC, TOOL_GROUPS, TOOL_SPECS, STAGE_TOOL_SPECS, ToolResult, ToolSpec

ToolHandler = Callable[..., ToolResult]
_task_context = ContextVar("tool_task_context", default=None)


def current_task():
    """Trusted invocation context, never taken from model arguments."""
    return _task_context.get()


class ToolRegistry:
    """工具声明与实现的登记处；`invoke` 是它对外的唯一执行入口。"""

    def __init__(self, specs: Iterable[ToolSpec] | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self._base: set[str] = set()
        self._active: set[str] = set()
        self._groups: dict[str, tuple[str, tuple[str, ...]]] = {}
        self._loaded: set[str] = set()
        self._task_id: str | None = None
        self._closed = False
        self.reply_validator = None
        self.task_cleanup = None
        self.skill_metadata: tuple[dict, ...] = ()
        for spec in tuple(specs) if specs is not None else ():
            self.register(spec)

    # ---- 登记 ----

    def register(self, spec: ToolSpec, handler: ToolHandler | None = None) -> None:
        """登记一个工具；重名抛 ParamError（同一份名单里不允许两个同名工具）。"""
        if not isinstance(spec, ToolSpec):
            raise ParamError(f"只能登记 ToolSpec，收到 {type(spec).__name__}")
        if spec.name in self._specs:
            raise ParamError(f"工具重复登记：{spec.name}")
        if handler is not None and not callable(handler):
            raise ParamError("handler 必须可调用")
        self._specs[spec.name] = spec
        self._base.add(spec.name)
        self._active.add(spec.name)
        if handler is not None:
            self._handlers[spec.name] = handler

    def register_group(self, name: str, purpose: str, specs: Iterable[ToolSpec]) -> None:
        """Trusted configuration only; validate the entire group before changing the catalog."""
        members = tuple(specs)
        if (not isinstance(name, str) or not name.strip() or name in self._groups
                or not isinstance(purpose, str) or not purpose.strip() or not members
                or any(not isinstance(s, ToolSpec) for s in members)):
            raise ParamError("工具组声明无效或重复")
        if len({s.name for s in members}) != len(members):
            raise ParamError("组内工具重复")
        if any(s.name in self._specs and self._specs[s.name] != s for s in members):
            raise ParamError("共享工具声明冲突")
        self._specs.update((s.name, s) for s in members)
        self._groups[name] = (purpose, tuple(s.name for s in members))

    def load_tools(self, group: str | None = None) -> ToolResult:
        if self._closed:
            return ToolResult.incomplete("当前任务已结束，不能加载工具")
        if group is None:
            return ToolResult.ok({"groups": [{"name": name, "purpose": purpose}
                                            for name, (purpose, _) in self._groups.items()]})
        if not isinstance(group, str) or group not in self._groups:
            return ToolResult.incomplete("未登记的工具组", {"groups": list(self._groups)})
        _, names = self._groups[group]
        missing = [name for name in names if name not in self._handlers]
        if missing:
            return ToolResult.incomplete("工具组尚未接入，未激活任何新工具", {"group": group, "unavailable": missing})
        result = ToolResult.ok({"group": group, "already_loaded": group in self._loaded,
                                "tools": [{"name": name, "description": self._specs[name].render()} for name in names]})
        self._active.update(names)
        self._loaded.add(group)
        return result

    def for_task(self, task_id: str) -> ToolRegistry:
        """A fresh activation view; bindings may be shared, activation never is."""
        if not isinstance(task_id, str) or not task_id.strip():
            raise ParamError("工具视图必须绑定非空任务 ID")
        view = ToolRegistry()
        view._specs, view._handlers = self._specs.copy(), self._handlers.copy()
        view._groups, view._base = self._groups.copy(), self._base.copy()
        view._active, view._task_id = view._base.copy(), task_id
        view.reply_validator, view.skill_metadata = self.reply_validator, deepcopy(self.skill_metadata)
        view.task_cleanup = self.task_cleanup
        if view._handlers.get("load_tools") == self.load_tools:
            view._handlers["load_tools"] = view.load_tools
        return view

    def close(self) -> None:
        was_closed = self._closed
        self._active.clear()
        self._loaded.clear()
        self._closed = True
        if not was_closed and self._task_id is not None and self.task_cleanup is not None:
            self.task_cleanup(self._task_id)

    def bind(self, name: str, handler: ToolHandler) -> None:
        """给已登记的工具挂上实现。"""
        if name not in self._specs:
            raise ParamError(f"未登记的工具不能绑定实现：{name}")
        if not callable(handler):
            raise ParamError(f"handler 必须可调用：{type(handler).__name__}")
        self._handlers[name] = handler

    # ---- 列出 ----

    def names(self) -> tuple[str, ...]:
        return tuple(name for name in self._specs if name in self._active)

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs[name] for name in self.names())

    def __len__(self) -> int:
        return len(self._active)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._active

    def spec(self, name: str) -> ToolSpec:
        """按名字取声明；未登记抛 ParamError。"""
        try:
            return self._specs[name]
        except KeyError as exc:
            raise ParamError(f"未登记的工具：{name}（已登记：{self._known()}）") from exc

    def handler(self, name: str) -> ToolHandler:
        """按名字取实现；未登记 / 未绑定都抛 ParamError。"""
        spec = self.spec(name)  # 未登记在这里就抛了
        try:
            return self._handlers[name]
        except KeyError as exc:
            raise ParamError(f"工具 {spec.name} 还没绑定实现") from exc

    def describe_all(self) -> str:
        """Only base/loaded tools; neither group catalog nor unloaded schemas."""
        return "\n\n".join(spec.render() for spec in self.specs())

    # ---- 执行 ----

    def invoke(self, name: str, arguments: Mapping[str, Any] | None = None, *, task=None) -> ToolResult:
        """执行一次工具调用，**始终返回 ToolResult，绝不抛异常**。

        arguments 缺省视为空；必填参数在调用前先查一遍，缺了就返回未完成 +
        缺哪几个参数——比让 handler 抛 TypeError 更早也更清楚。
        """
        if self._closed or (self._task_id is not None and getattr(task, "task_id", None) != self._task_id):
            return ToolResult.incomplete("工具视图已结束或不属于当前任务")
        if self._task_id is None and task is not None:
            return ToolResult.incomplete("任务调用必须使用独立工具视图")
        if not isinstance(name, str):
            return ToolResult.incomplete(
                f"工具名字必须是字符串，收到 {type(name).__name__}",
                data={"known_tools": list(self.names())},
            )
        spec = self._specs.get(name)
        if spec is None or name not in self._active:
            return ToolResult.incomplete(
                f"未注册的工具或尚未加载：{name}（当前可用：{self._known()}）",
                data={"known_tools": list(self.names())},
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return ToolResult.incomplete(
                f"工具参数必须是键值映射，收到 {type(arguments).__name__}",
                data={"tool": name},
            )
        missing = [p.name for p in spec.params if p.required and p.name not in arguments]
        if missing:
            return ToolResult.incomplete(
                f"工具 {name} 缺少必填参数：{'、'.join(missing)}",
                data={"tool": name, "missing_params": missing},
            )

        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult.incomplete(
                f"工具 {name} 尚未绑定实现",
                data={"tool": name},
            )

        token = _task_context.set(task)
        try:
            result = handler(**dict(arguments))
        except Exception as exc:  # noqa: BLE001 - 第八节原则一：失败是返回值，不是异常
            return ToolResult.incomplete(
                error_summary(exc, step=f"tool.{name}"),
                data={"tool": name, "exception": exc.__class__.__name__},
            )
        finally:
            _task_context.reset(token)
        if not isinstance(result, ToolResult):
            # 实现违反了契约：与其把它漏给上层，不如在这里挡住，保证"出去的都合规"
            return ToolResult.incomplete(
                f"工具 {name} 的返回值不是 ToolResult：{type(result).__name__}",
                data={"tool": name},
            )
        # data 可由实现填充，返回前再核对结构，避免非法等待状态进入运行时。
        try:
            ToolResult.from_dict(result.to_dict())
        except DataError as exc:
            return ToolResult.incomplete(
                f"工具 {name} 的返回结构不合法：{exc}", data={"tool": name},
            )
        return result

    def _known(self) -> str:
        return "、".join(self.names()) if self.names() else "无"


def default_registry(conn=None, *, pdf_body_reader=None, search_retriever=None,
                     skill_loader=None, video_tools=None, knowledge_tools=None) -> ToolRegistry:
    """构建默认工具注册表；提供连接时绑定读工具，不自行打开库。

    声明供状态呈现与系统提示使用；读、处理与问答实现由装配代码
    通过 `bind()` 挂接。
    """
    if conn is None and pdf_body_reader is not None:
        raise ParamError("绑定 PDF 正文读取器时必须提供数据库连接")
    if search_retriever is not None and conn is None:
        raise ParamError("绑定 search_notes 必须提供数据库连接")
    if knowledge_tools is not None:
        if conn is None or search_retriever is not None or pdf_body_reader is not None:
            raise ParamError("MCP 问答必须提供同库连接，不能同时混用进程内问答或 PDF 读取器")
        database = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
        if not database or Path(database).resolve() != knowledge_tools.db_path:
            raise ParamError("MCP 问答与读工具必须使用同一文件数据库")
    specs = {spec.name: spec for spec in TOOL_SPECS}
    registry = ToolRegistry(specs[name] for name in BASE_TOOL_NAMES)
    for name, (purpose, members) in TOOL_GROUPS.items():
        registry.register_group(name, purpose, (specs[member] for member in members))
    registry.register(LOAD_TOOLS_SPEC, registry.load_tools)
    from ..skills.loader import LOAD_SKILL_SPEC, SkillLoader
    loader = skill_loader if skill_loader is not None else SkillLoader()
    registry.skill_metadata = loader.metadata()
    registry.register(LOAD_SKILL_SPEC, loader.load_skill)
    registry.bind("ask_user", ask_user)
    if conn is not None:
        from ..tools.readers import ReadTools
        reads = ReadTools(conn, pdf_body_reader=pdf_body_reader)
        for name in ("list_materials", "get_note", "read_source"):
            registry.bind(name, getattr(reads, name))
    if conn is not None and knowledge_tools is None:
        from ..kb.search import SearchTool
        search = SearchTool(conn, retriever=search_retriever)
        registry.bind("search_notes", search.search)
        registry.reply_validator = search.validate_reply
    if knowledge_tools is not None:
        registry.bind("search_notes", knowledge_tools.search_notes)
        registry.bind("read_source", knowledge_tools.read_source)
        registry.reply_validator = knowledge_tools.validate_reply
    if video_tools is not None:
        if conn is not None:
            database = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
            if not database or Path(database).resolve() != video_tools.db_path:
                raise ParamError("阶段工具与读工具必须使用同一文件数据库")
        for spec in STAGE_TOOL_SPECS:
            registry.bind(spec.name, partial(video_tools.submit, spec.name))
        registry.task_cleanup = video_tools.release
    return registry
