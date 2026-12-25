"""Knowledge queries; the Server owns one lazy notes connection for derived repairs."""
from contextlib import asynccontextmanager
import uuid
import anyio
from mcp.server.mcpserver import Context
from pydantic import StrictInt, StrictStr

from .base import build_server
from .client import MCPClient
from .requests import run_short
from .video import server_db_argument
from ..kb.search import SearchTool
from ..storage.db import DEFAULT_DB_PATH, connect, init_schema
from ..tools.contract import TOOL_SPECS


def create_server(db_path=None, *, search_factory=None, notes_servers=None):
    database = db_path or DEFAULT_DB_PATH
    writer = MCPClient(database, domains=("notes",), servers=notes_servers)

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield
        finally:
            await anyio.to_thread.run_sync(writer.close)

    server = build_server("knowledge-mcp", lifespan=lifespan,
        instructions="检索已提交最终笔记并返回证据与真实定位，不生成回答或判断问题是否答全；缺索引委托 notes-mcp，原文核对由 materials-mcp 提供。")

    def search(question, material_id, task_id):
        conn = connect(database)
        try:
            init_schema(conn)

            def rebuild(mid):
                return writer.request("notes", "ensure_indexes", {"material_id": mid},
                                      meta={"studypilot": {"index_repair": True, "task_id": task_id}})

            lookup = search_factory(conn, rebuild) if search_factory is not None else SearchTool(conn, rebuild_material=rebuild)
            return lookup.search(question, material_id)
        finally:
            conn.close()

    @server.tool(name="search_notes", description=next(s.render() for s in TOOL_SPECS if s.name == "search_notes"))
    async def search_notes(question: StrictStr, ctx: Context, material_id: StrictInt | None = None) -> dict:
        metadata = (ctx.request_context.meta or {}).get("studypilot", {})
        task_id = metadata.get("task_id") if isinstance(metadata, dict) else None
        return await run_short(ctx, ("question", "material_id"), lambda: search(question, material_id, task_id or uuid.uuid4().hex))

    return server


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    create_server(server_db_argument()).run(transport="stdio")


if __name__ == "__main__":
    main()
