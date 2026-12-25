"""Agent bindings use MCP; final citation checks stay beside the driving SQLite connection."""
from functools import partial
from pathlib import Path

from ..errors import ParamError
from ..agent.registry import current_task
from ..kb.search import validate_reply
from ..mcp.client import MCPClient


class KnowledgeTools:
    def __init__(self, conn, *, client=None):
        database = next(row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main")
        if not database:
            raise ParamError("MCP 问答需要文件数据库")
        self.conn = conn
        self.db_path = Path(database).resolve()
        self.client = client if client is not None else MCPClient(self.db_path, domains=("knowledge", "materials"))
        self.validate_reply = partial(validate_reply, conn)

    def search_notes(self, question, material_id=None):
        return self._request("knowledge", "search_notes", {"question": question, "material_id": material_id})

    def read_source(self, material_id, start_ms=None, end_ms=None, page=None, page_end=None, pages=None):
        arguments = dict(material_id=material_id, start_ms=start_ms, end_ms=end_ms, page=page)
        if page_end is not None:
            arguments["page_end"] = page_end
        if pages is not None:
            arguments["pages"] = pages
        return self._request("materials", "read_source", arguments)

    def _request(self, server, name, arguments):
        if self.conn.in_transaction:
            raise ParamError("读工具连接含未提交事务，请先提交或使用独立连接")
        task = current_task()
        metadata = {"meta": {"studypilot": {"task_id": task.task_id}}} if task is not None else {}
        return self.client.request(server, name, arguments, **metadata)

    def close(self):
        self.client.close()
