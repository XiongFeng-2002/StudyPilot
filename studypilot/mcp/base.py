"""三个 MCP Server 共用的骨架。

只提供"起一个 stdio Server + 注册 ping 工具"的最小能力。业务工具（解析 / 检索 /
写笔记）由各自的 Server 模块提供，本模块不实现任何业务。

Server 进程仅从环境读取所需能力的配置；ping 与工具描述都不携带凭据。
"""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

PING_TOOL_NAME = "ping"


def _ping_description(server_name: str) -> str:
    return (
        f"{server_name} 的连通性检查工具。"
        "用途：验证这个 MCP Server 已启动、可被调用，并确认进程与调用方之间通信正常。"
        "参数：无。边界：只返回 Server 名与状态，不返回任何凭据、key 或内部配置。"
        "何时用：首次挂载或怀疑连接中断时调用一次；业务动作请用各自的业务工具，不要用它代替。"
    )


def build_server(name: str, *, instructions: str, lifespan=None) -> MCPServer:
    """建一个只带 ping 工具的 stdio Server。业务工具由各 Server 模块自行追加。"""
    server = MCPServer(name=name, description=instructions, instructions=instructions, lifespan=lifespan)

    @server.tool(name=PING_TOOL_NAME, description=_ping_description(name))
    async def ping() -> str:
        return json.dumps({"server": name, "status": "ok"}, ensure_ascii=False)

    return server
