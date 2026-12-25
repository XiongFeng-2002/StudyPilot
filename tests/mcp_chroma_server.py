"""Real MCP/index/HTTP paths; only model providers are synthetic and never contacted."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcp.client.stdio import StdioServerParameters
from studypilot.config import load_index_config
from studypilot.kb.search import SearchTool
from studypilot.kb.retrieval import HybridRetriever
from studypilot.kb.vector import VectorIndex
from studypilot.mcp import knowledge, notes
from test_vector import KB, Client

parser = argparse.ArgumentParser()
parser.add_argument("--db", required=True)
parser.add_argument("--domain", choices=("notes", "knowledge"), required=True)
args = parser.parse_args()


def event(kind):
    with (Path(args.db).parent / "chroma-events.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps({"kind": kind, "pid": os.getpid()}) + "\n")


class Models(Client):
    def _embeddings(self, texts, *, model):
        event("embedding_" + args.domain)
        return super()._embeddings(texts, model=model)

    def request(self, path, body):
        assert path == "/rerank"
        event("rerank")
        return {"results": [{"index": i, "relevance_score": 1. / (i + 1)}
                            for i in range(len(body["documents"]))]}



def index_factory(conn):
    return VectorIndex(conn, config=KB, settings=load_index_config(), client=Models())


def search_factory(conn, rebuild):
    event("search")
    retriever = HybridRetriever(conn, config=KB, index_settings=load_index_config(), client=Models())
    return SearchTool(conn, retriever=retriever, rebuild_material=rebuild)



if args.domain == "notes":
    notes.VectorIndex = index_factory
    server = notes.create_server(args.db)
else:
    parameters = StdioServerParameters(command=sys.executable,
        args=["-B", str(Path(__file__)), "--db", args.db, "--domain", "notes"],
        env=dict(os.environ, PYTHONPATH=str(ROOT)), cwd=str(ROOT))
    server = knowledge.create_server(args.db, search_factory=search_factory, notes_servers={"notes": parameters})
server.run(transport="stdio")
