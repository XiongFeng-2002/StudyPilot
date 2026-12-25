"""Subprocess fixture: real MCP/answer/BM25; paid models, vectors and media are local stubs."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time

from mcp.client.stdio import StdioServerParameters

from studypilot.config import KbConfig, RetrievalConfig
from studypilot.errors import QuotaError
from studypilot.kb.search import SearchTool
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.retrieval import HybridRetriever
from studypilot.mcp import notes
from studypilot.mcp.knowledge import create_server
from studypilot.net.budget import remaining_seconds
from studypilot.storage.db import connect
from studypilot.tools.contract import ToolResult

parser = argparse.ArgumentParser()
parser.add_argument("--db", required=True)
parser.add_argument("--domain", required=True)
options = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]


def event(kind, **data):
    with (Path(options.db).parent / "rpc-events.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps({"kind": kind, "pid": os.getpid(), "remaining_s": remaining_seconds(), **data}) + "\n")


def index(db, mid):
    event("index_repair", material_id=mid)
    conn = connect(db)
    try:
        Bm25Index(conn).rebuild(mid)
    finally:
        conn.close()
    return ToolResult.degraded("fixture vector service unavailable; BM25 available",
        {"material_id": mid, "bm25_index_complete": True, "vector_index_complete": False})


class UnavailableVector:
    def _open(self):
        raise QuotaError("fixture vectors unavailable")


class NoVectorService:
    def _embeddings(self, *args, **kwargs):
        raise QuotaError("fixture vector service unavailable")


class FixtureRetriever(HybridRetriever):
    def query(self, question, **kwargs):
        if question == "slow local final":
            time.sleep(0.4)
            remaining_seconds()
        return super().query(question, **kwargs)


def search_factory(conn, rebuild):
    event("search_request")
    retriever = FixtureRetriever(conn, config=KbConfig("http://unused.invalid", "stub", "embed", "rerank"),
        settings=RetrievalConfig(attempts=1), client=NoVectorService(), vector=UnavailableVector())
    return SearchTool(conn, retriever=retriever, rebuild_material=rebuild)


if options.domain == "knowledge":
    parameters = StdioServerParameters(command=sys.executable,
        args=["-B", str(Path(__file__)), "--db", options.db, "--domain", "notes"],
        cwd=str(ROOT), env=dict(os.environ, PYTHONPATH=str(ROOT)))
    create_server(options.db, search_factory=search_factory, notes_servers={"notes": parameters}).run(transport="stdio")
else:
    notes.index_material = index
    runpy.run_path(str(ROOT / "tests/mcp_video_server.py"), run_name="__main__")
