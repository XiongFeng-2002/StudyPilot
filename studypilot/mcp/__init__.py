"""三个 MCP Server。

职责：materials-mcp / knowledge-mcp / notes-mcp 的 stdio 入口与工具注册；
凭据各自落在对应 Server 进程。
不做什么：不在主流程里直连解析 / 检索 / 写笔记服务（都走 Server）。
"""

from .base import PING_TOOL_NAME, build_server

__all__ = ["PING_TOOL_NAME", "build_server"]
