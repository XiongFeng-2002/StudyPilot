"""Owned stdio connections. Stages run in the background; short calls share the Agent budget."""

import asyncio
from contextlib import AsyncExitStack
from contextvars import Context
from concurrent.futures import TimeoutError as FutureTimeout
import json
import os
from pathlib import Path
import sys
import threading

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from ..errors import DataError, ParamError, StudyPilotError
from ..net.budget import BudgetExceeded, bounded_timeout, remaining_seconds
from ..tools.contract import ToolResult


class MCPClient:
    def __init__(self, db_path, *, domains, servers=None):
        self.db_path = Path(db_path).resolve()
        root = Path(__file__).resolve().parents[2]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")])))
        self.servers = servers if servers is not None else {
            name: StdioServerParameters(command=sys.executable,
                args=["-B", "-m", "studypilot.mcp." + name, "--db", str(self.db_path)], env=env, cwd=str(root))
            for name in domains}
        self._lock, self._ready = threading.Lock(), threading.Event()
        self._thread, self._loop, self._stop, self._error = None, None, None, None
        self._sessions = {}
        self._connecting = None
        self._closed = False

    async def _serve(self):
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                async with asyncio.timeout(25):
                    for name, parameters in self.servers.items():
                        self._connecting = name
                        read, write = await stack.enter_async_context(stdio_client(parameters))
                        session = await stack.enter_async_context(ClientSession(read, write))
                        await session.initialize()
                        await session.list_tools()
                        self._sessions[name] = session
                self._connecting = None
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:
            self._error = exc
        finally:
            self._sessions.clear()
            self._ready.set()

    def _start(self):
        with self._lock:
            if self._closed:
                raise ParamError("MCP 连接已关闭")
            if self._thread is None:
                self._thread = threading.Thread(target=Context().run,
                    args=(lambda: asyncio.run(self._serve()),), daemon=True)
                self._thread.start()
        ready = self._ready.wait(bounded_timeout(30))
        remaining_seconds()
        if not ready or self._error is not None or not self._sessions:
            raise DataError(f"MCP {self._connecting or 'Server'} 连接未就绪，请检查挂载配置；未重试或重放调用", step="mcp.connect")

    def request(self, server, name, arguments, *, meta=None, progress_callback=None, short=True):
        remaining_seconds()
        if server not in self.servers:
            raise ParamError("未配置此 MCP Server，请检查固定域挂载", step="mcp.connect")
        self._start()
        session = self._sessions.get(server)
        if session is None:
            raise DataError(f"MCP {server} 已断开；未重试或重放调用", step="mcp.connect")
        remaining = remaining_seconds()
        metadata = dict(meta or {})
        if short:
            metadata["studypilot"] = {**metadata.get("studypilot", {}), "budget_s": min(60.0, remaining) if remaining is not None else 60.0}

        async def invoke():
            result = await session.call_tool(name, arguments, meta=metadata, progress_callback=progress_callback)
            if result.is_error:
                raise DataError(f"MCP {server}.{name} 调用失败；不自动重放请求", step="mcp.call")
            try:
                payload = result.structured_content
                if payload is None:
                    payload = json.loads(next(c.text for c in result.content if c.type == "text"))
                return ToolResult.from_dict(payload)
            except (ValueError, TypeError, StopIteration, DataError) as exc:
                raise DataError(f"MCP {server}.{name} 响应无效；执行状态未知，不自动重放，请先核对产物", step="mcp.call") from exc

        timeout = bounded_timeout(60) if short else None
        operation = invoke()
        try:
            try:
                future = asyncio.run_coroutine_threadsafe(operation, self._loop)
            except RuntimeError:
                operation.close()
                raise
            result = future.result(timeout=timeout)
        except FutureTimeout as exc:
            future.cancel()
            raise BudgetExceeded("MCP 问答执行时间预算已耗尽；不自动重放请求", step="mcp.call") from exc
        except StudyPilotError:
            raise
        except Exception as exc:
            raise DataError(f"MCP {server}.{name} 连接中断或响应无效；执行状态未知，不自动重放，请先核对产物", step="mcp.call") from exc
        remaining_seconds()
        if short and result.data.get("state") == "budget_exceeded":
            raise BudgetExceeded(result.reason, step="mcp.call")
        if short and result.is_waiting:
            raise DataError("MCP 短工具不能返回后台等待", step="mcp.call")
        return result

    def close(self):
        with self._lock:
            self._closed = True
            thread = self._thread
        if thread is not None:
            self._ready.wait(30)
            if thread.is_alive() and self._stop is not None:
                self._loop.call_soon_threadsafe(self._stop.set)
            thread.join(10)
            if thread.is_alive():
                raise DataError("MCP 连接尚未退出，不能丢弃后台资源", step="mcp.close")


class VideoMCPClient(MCPClient):
    def __init__(self, db_path, *, servers=None):
        super().__init__(db_path, domains=("materials", "notes"), servers=servers)

    def call(self, stage, material_id, task, on_progress):
        async def progress(done, total=None, message=None):
            on_progress(message or stage, done, total)

        operations = sorted({op for scope in task.authorization_scope if scope["material_id"] == material_id for op in scope["operations"]})
        generation = next((scope.get("generation", 0) for scope in task.authorization_scope if scope["material_id"] == material_id), 0)
        return self.request("notes" if stage in ("generate_video_notes", "generate_paper_notes") else "materials", stage,
            {"material_id": material_id}, meta={"studypilot": {"task_id": task.task_id,
            "material_id": material_id, "operations": operations, "generation": generation}}, progress_callback=progress, short=False)
