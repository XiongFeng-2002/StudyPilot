"""notes-mcp：笔记生成与派生索引写入。

索引写入入口由本模块持有；生成后内部调用，查询时经可信 ensure_indexes 补建派生索引。
该内部入口不在 Agent 工具组中；审批回执只审计，外部挂载不绕过可信宿主授权。
"""

from __future__ import annotations

import uuid
from mcp.server.mcpserver import Context
from pydantic import StrictInt

from .base import build_server
from .video import add_video_tools, server_db_argument
from ..errors import error_summary
from ..kb.bm25 import Bm25Index
from ..kb.vector import VectorIndex
from ..net.budget import BudgetExceeded
from ..storage.db import connect, init_schema
from ..storage.approvals import record_approvals
from ..tools.contract import ToolResult


def rebuild_bm25_material(db_path, material_id):
    """Trusted local-only repair entry; errors propagate and no vector API is touched."""
    conn = connect(db_path)
    try:
        return Bm25Index(conn).rebuild(material_id)
    finally:
        conn.close()


def index_material(db_path, material_id):
    """Trusted post-generation callback, not an Agent tool or a remote authorization bypass."""
    conn = None
    try:
        conn = connect(db_path)
        data, errors = {"material_id": material_id, "indexes": {}}, []
        for name, factory, flag in (("bm25", Bm25Index, "bm25_index_complete"),
                                     ("vector", VectorIndex, "vector_index_complete")):
            try:
                indexed = factory(conn).rebuild(material_id)
                data["indexes"][name] = indexed
                data[flag] = indexed[flag]
                if not indexed[flag]:
                    errors.append(name + "：" + indexed["reason"])
            except BudgetExceeded:
                raise
            except Exception as exc:
                data[flag] = False
                errors.append(error_summary(exc, step="index.material." + name))
        return ToolResult.degraded("笔记已保留，部分索引未完成；" + "；".join(errors), data) if errors else ToolResult.ok(data)
    except BudgetExceeded:
        raise
    except Exception as exc:
        return ToolResult.degraded("笔记已保留，索引未完成；" + error_summary(exc, step="index.material"),
                                   {"material_id": material_id, "bm25_index_complete": False, "vector_index_complete": False})
    finally:
        if conn is not None:
            conn.close()


def create_server(db_path=None, *, runner=None, paper_runner=None):
    server = build_server(
        "notes-mcp",
        instructions=(
            "生成视频/论文笔记并更新派生索引；处理阶段需可信宿主确认，索引修复限已提交的最终笔记。"
        ),
    )
    from ..pipeline.stages import VideoStages
    from ..storage.db import DEFAULT_DB_PATH
    stages = VideoStages(db_path or DEFAULT_DB_PATH, indexer=index_material)
    add_video_tools(server, ("generate_video_notes",), runner=runner or stages.execute, db_path=stages.db_path)
    from ..pipeline.pdf.notes import PaperNotesStage
    papers = PaperNotesStage(stages.db_path, indexer=index_material)
    add_video_tools(server, ("generate_paper_notes",), runner=paper_runner or papers.execute, db_path=stages.db_path)
    from .requests import run_short
    from ..storage.ownership import material_ownership

    @server.tool(name="ensure_indexes", description="内部派生索引补建入口；仅供可信查询进程调用，不是 Agent 工具，不处理媒体或生成笔记。")
    async def ensure_indexes(material_id: StrictInt, ctx: Context) -> dict:
        metadata = (ctx.request_context.meta or {}).get("studypilot", {})
        if not isinstance(metadata, dict) or metadata.get("index_repair") is not True:
            return ToolResult.incomplete("索引补建需要可信查询入口，不接受模型自填授权").to_dict()

        def repair():
            if material_id <= 0:
                return ToolResult.incomplete("材料 ID 必须为正整数")
            with material_ownership(stages.db_path, material_id):
                conn = connect(stages.db_path)
                try:
                    init_schema(conn)
                    record_approvals(conn, metadata.get("task_id") or uuid.uuid4().hex,
                        ({"material_id": material_id, "operations": ("ensure_indexes",)},),
                        actor="system", source="derived_index_repair")
                finally:
                    conn.close()
                return index_material(stages.db_path, material_id)

        return await run_short(ctx, ("material_id",), repair)
    return server


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    create_server(server_db_argument()).run(transport="stdio")


if __name__ == "__main__":
    main()
