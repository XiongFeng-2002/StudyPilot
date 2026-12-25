"""Stage request adapters. Trusted client metadata is separate from model tool arguments.

The stdio client is the local trust boundary, not a multi-user authentication system.
Receipts are audit-only; external stdio clients can use the standalone SDK example.
"""

import anyio
from mcp.server.mcpserver import Context
from pydantic import StrictInt

from ..errors import error_summary
from ..storage.db import DEFAULT_DB_PATH, connect, init_schema
from ..storage.approvals import record_approvals
from ..storage.ownership import stage_generation
from ..tools.contract import STAGE_TOOL_SPECS, ToolResult


def add_video_tools(server, names, *, runner, db_path):
    specs = {s.name: s for s in STAGE_TOOL_SPECS}

    async def invoke(stage, material_id, ctx):
        meta = ctx.request_context.meta or {}
        arguments = (ctx.request_context.params or {}).get("arguments", {})
        if set(arguments) - {"material_id"}:
            return ToolResult.incomplete("阶段工具只接受 material_id，不接受路径或授权参数").to_dict()
        approval = meta.get("studypilot", {})
        if (not isinstance(approval, dict) or not isinstance(approval.get("task_id"), str)
                or not approval["task_id"].strip() or type(approval.get("material_id")) is not int
                or approval["material_id"] != material_id or not isinstance(approval.get("operations"), list)
                or stage not in approval["operations"]):
            return ToolResult.incomplete("当前任务未确认此材料的这个阶段", {"confirmation_required": True}).to_dict()

        def progress(stage, done, total):
            anyio.from_thread.run(ctx.report_progress, done, total, stage)

        def execute():
            conn = connect(db_path)
            try:
                init_schema(conn)
                with stage_generation(db_path, material_id, approval.get("generation", 0)):
                    record_approvals(conn, approval["task_id"], ({"material_id": material_id, "operations": approval["operations"],
                                     "generation": approval.get("generation", 0)},), actor="trusted_stdio_client", source="trusted_stdio")
                    return runner(stage, material_id, progress)
            finally:
                conn.close()

        try:
            result = await anyio.to_thread.run_sync(execute)
            return ToolResult.from_dict(result.to_dict()).to_dict()
        except Exception as exc:
            return ToolResult.incomplete(error_summary(exc, step="mcp." + stage),
                                         {"material_id": material_id, "stage": stage}).to_dict()

    # Named wrappers keep the public schema to material_id; Context is SDK-injected.
    async def transcribe_video(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("transcribe_video", material_id, ctx)

    async def segment_video(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("segment_video", material_id, ctx)

    async def describe_video(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("describe_video", material_id, ctx)

    async def generate_video_notes(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("generate_video_notes", material_id, ctx)

    async def parse_document(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("parse_document", material_id, ctx)

    async def generate_paper_notes(material_id: StrictInt, ctx: Context) -> dict:
        return await invoke("generate_paper_notes", material_id, ctx)

    implementations = (transcribe_video, segment_video, describe_video, generate_video_notes, parse_document, generate_paper_notes)
    for fn in implementations:
        if fn.__name__ in names:
            server.tool(name=fn.__name__, description=specs[fn.__name__].render())(fn)


def server_db_argument():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    return parser.parse_args().db
