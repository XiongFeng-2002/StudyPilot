"""materials-mcp：材料解析与探测。

视频三个阶段、文献解析与逐页原文读取；笔记生成归 notes-mcp。
"""

from __future__ import annotations

from mcp.server.mcpserver import Context
from pydantic import StrictInt

from .base import build_server
from .video import add_video_tools, server_db_argument
from ..pipeline.stages import VideoStages


def create_server(db_path=None, *, runner=None, document_runner=None):
    server = build_server(
        "materials-mcp",
        instructions=(
            "材料解析与探测：PDF → 版面 / 阅读顺序 / 公式 / 表格 / 正文；"
            "视频 → 转写 / 分段 / 画面理解；读取已存字幕/描述与PDF正文或物理页范围。处理阶段需确认，读取不重新处理。"
        ),
    )
    from ..storage.db import DEFAULT_DB_PATH
    stages = VideoStages(db_path or DEFAULT_DB_PATH)
    add_video_tools(server, ("transcribe_video", "segment_video", "describe_video"), runner=runner or stages.execute, db_path=stages.db_path)
    from ..pipeline.pdf.document import DocumentStage
    documents = DocumentStage(stages.db_path)
    add_video_tools(server, ("parse_document",), runner=document_runner or documents.execute, db_path=stages.db_path)
    from .requests import run_short
    from ..storage.db import connect, init_schema
    from ..tools.contract import TOOL_SPECS
    from ..tools.readers import ReadTools
    from ..pipeline.pdf.mineru import cached_body_reader

    def read(mid, start_ms, end_ms, page, page_end, pages):
        conn = connect(stages.db_path)
        try:
            init_schema(conn)
            return ReadTools(conn, pdf_body_reader=cached_body_reader(stages.db_path)).read_source(mid, start_ms, end_ms, page, page_end, pages)
        finally:
            conn.close()

    @server.tool(name="read_source", description=next(s.render() for s in TOOL_SPECS if s.name == "read_source"))
    async def read_source(material_id: StrictInt, ctx: Context, start_ms: StrictInt | None = None,
                          end_ms: StrictInt | None = None, page: StrictInt | None = None,
                          page_end: StrictInt | None = None, pages: list[StrictInt] | None = None) -> dict:
        return await run_short(ctx, ("material_id", "start_ms", "end_ms", "page", "page_end", "pages"),
                               lambda: read(material_id, start_ms, end_ms, page, page_end, pages))
    return server


def main() -> None:
    from dotenv import load_dotenv
    load_dotenv()
    create_server(server_db_argument()).run(transport="stdio")


if __name__ == "__main__":
    main()
