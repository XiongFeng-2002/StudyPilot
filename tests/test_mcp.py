"""三个 MCP Server 的骨架——启动、工具注册、ping 往返、错误处理。

只测外部行为：Server 能列工具、ping 返回状态、未知工具报错、工具崩溃给可读错误、
stdio 下能真实起进程完成一次往返。业务工具由各自的测试覆盖。
"""

import asyncio
import os
import sys

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from studypilot.mcp import PING_TOOL_NAME
from studypilot.mcp.knowledge import create_server as knowledge_server
from studypilot.mcp.materials import create_server as materials_server
from studypilot.mcp.notes import create_server as notes_server


def _run(coro):
    return asyncio.run(coro)


def _ping_result_text(result):
    return result.content[0].text


@pytest.mark.parametrize(
    "factory,expected_name",
    [
        (materials_server, "materials-mcp"),
        (knowledge_server, "knowledge-mcp"),
        (notes_server, "notes-mcp"),
    ],
)
def test_each_server_registers_ping(factory, expected_name):
    server = factory()

    async def go():
        tools = await server.list_tools()
        return [t.name for t in tools]

    names = _run(go())
    assert PING_TOOL_NAME in names
    # ping 的调用回包要带 Server 名，且不泄漏 key
    result = _run(server.call_tool(PING_TOOL_NAME, {}))
    text = _ping_result_text(result)
    assert expected_name in text
    assert "ok" in text
    assert "key" not in text.lower()


def test_ping_has_description_covering_registry_fields():
    server = materials_server()

    async def go():
        tools = await server.list_tools()
        return next(t for t in tools if t.name == PING_TOOL_NAME)

    tool = _run(go())
    for field in ("用途", "参数", "边界", "何时用"):
        assert field in tool.description


def test_unknown_tool_returns_clear_error():
    server = materials_server()

    async def go():
        await server.call_tool("no_such_tool", {})

    with pytest.raises(ToolError) as exc:
        _run(go())
    assert "no_such_tool" in str(exc.value)


def test_tool_crash_is_readable_not_hang():
    server = materials_server()

    @server.tool(name="boom", description="故意崩溃")
    async def boom() -> str:
        raise RuntimeError("内部故障")

    async def go():
        await server.call_tool("boom", {})

    with pytest.raises(UnexpectedToolError):
        _run(go())


@pytest.mark.parametrize(
    "module,expected_name",
    [
        ("studypilot.mcp.materials", "materials-mcp"),
        ("studypilot.mcp.knowledge", "knowledge-mcp"),
        ("studypilot.mcp.notes", "notes-mcp"),
    ],
)
def test_stdio_roundtrip_via_subprocess(module, expected_name):
    """真正起一个子进程走 stdio，完成初始化 + list_tools + ping 往返。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(_project_root()), env.get("PYTHONPATH", "")]))
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", module],
        env=env,
        cwd=str(_project_root()),
    )

    async def go():
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                result = await session.call_tool(PING_TOOL_NAME, {})
                return tools.tools, result

    tools, result = _run(go())
    assert any(t.name == PING_TOOL_NAME for t in tools)
    assert expected_name in _ping_result_text(result)


def _project_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
