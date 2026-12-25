"""HTTP boundaries and the actual cross-process cold-repair regression, offline."""
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import SimpleNamespace

from mcp.client.stdio import StdioServerParameters
import pytest
import requests

from studypilot.config import IndexConfig, load_index_config
from studypilot.errors import DataError, NetworkError, ParamError
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.chroma import ChromaCollection
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.mcp.client import MCPClient
from studypilot.storage.db import connect, init_schema
from studypilot.kb.vector import VectorIndex
from conftest import running_chroma
from test_search import seed
from test_vector import Client, KB, vector


@pytest.mark.parametrize("field,value", [("host", "0.0.0.0"), ("host", "example.com"), ("host", "http://localhost"),
    ("port", 0), ("port", 65536), ("port", True), ("request_timeout", 0),
    ("request_timeout", float("inf")), ("request_timeout", True)])
def test_only_loopback_and_valid_chroma_settings(field, value):
    with pytest.raises(ParamError):
        replace(IndexConfig(), **{field: value})


def test_load_chroma_service_settings():
    settings = load_index_config({"KB_CHROMA_HOST": "::1", "KB_CHROMA_PORT": "8123", "KB_CHROMA_TIMEOUT": "2.5"})
    assert (settings.host, settings.port, settings.request_timeout) == ("::1", 8123, 2.5)


@pytest.fixture
def http(monkeypatch):
    state = SimpleNamespace(calls=[], status=200, fault=None, response={"id": "00000000-0000-0000-0000-000000000001"})

    class Session:
        trust_env = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, method, url, **kwargs):
            state.calls.append((method, url, kwargs, self.trust_env))
            if state.fault:
                raise state.fault
            return SimpleNamespace(status_code=state.status, content=b"json", json=lambda: state.response)

    monkeypatch.setattr("studypilot.kb.chroma.requests.Session", Session)
    return state


def test_all_http_calls_have_timeout_no_proxy_no_redirect_and_no_retry(http):
    with execution_budget(.5):
        collection = ChromaCollection("fixture", IndexConfig())
        http.response = {"ids": []}
        collection.get()
        collection.query(query_embeddings=[[1.]], n_results=1, where={"material_id": 1}, include=["distances"])
    assert len(http.calls) == 3
    assert all(0 < kwargs["timeout"] <= .5 and kwargs["allow_redirects"] is False and proxy is False
               for _, _, kwargs, proxy in http.calls)


@pytest.mark.parametrize("status,expected", [(503, NetworkError), (404, DataError), (302, DataError)])
def test_chroma_http_errors_do_not_retry_or_open_embedded_store(http, status, expected):
    http.status = status
    with pytest.raises(expected):
        ChromaCollection("fixture", IndexConfig())
    assert len(http.calls) == 1


def test_unreachable_chroma_fails_without_retry(http):
    http.fault = requests.ConnectionError("down")
    with pytest.raises(NetworkError, match="本地Chroma"):
        ChromaCollection("fixture", IndexConfig())
    assert len(http.calls) == 1


def test_invalid_json_is_data_error_not_network_retry(http):
    http.fault = requests.exceptions.JSONDecodeError("invalid", "x", 0)
    with pytest.raises(DataError, match="无效JSON"):
        ChromaCollection("fixture", IndexConfig())
    assert len(http.calls) == 1


def test_chroma_cli_uses_config_without_models_and_restores_arguments(monkeypatch, tmp_path):
    from studypilot import cli
    settings = IndexConfig(str(tmp_path), port=8123)
    seen = []
    previous = sys.argv
    monkeypatch.setattr(cli, "load_index_config", lambda: settings)
    monkeypatch.setattr(cli, "_load_main_config", lambda: pytest.fail("Chroma must not require model keys"))
    monkeypatch.setattr("chromadb.cli.cli.app", lambda: seen.append(sys.argv.copy()))
    assert cli.main(["chroma"]) == 0
    assert seen == [["chroma", "run", "--path", str(tmp_path), "--host", "127.0.0.1", "--port", "8123"]]
    assert sys.argv is previous


def test_chroma_cli_restores_arguments_on_failure(monkeypatch, tmp_path):
    from studypilot import cli
    previous = sys.argv
    monkeypatch.setattr(cli, "load_index_config", lambda: IndexConfig(str(tmp_path)))

    def fail():
        raise SystemExit(1)

    monkeypatch.setattr("chromadb.cli.cli.app", fail)
    with pytest.raises(SystemExit):
        cli.main(["chroma"])
    assert sys.argv is previous


@pytest.mark.parametrize("arguments", [["chroma", "6"], ["chroma", "--db", "x.sqlite"]])
def test_chroma_cli_rejects_ignored_arguments(arguments):
    from studypilot import cli
    with pytest.raises(SystemExit) as exc:
        cli.main(arguments)
    assert exc.value.code == 2


@pytest.mark.parametrize("response", [None, {}, {"id": "not-a-uuid"}])
def test_malformed_collection_is_explicit_error(http, response):
    http.response = response
    with pytest.raises(DataError):
        ChromaCollection("fixture", IndexConfig())


def test_exhausted_budget_never_starts_request(http):
    with execution_budget(0):
        with pytest.raises(BudgetExceeded):
            ChromaCollection("fixture", IndexConfig())
    assert not http.calls


def test_real_mcp_cold_repair_then_query_and_reopen_use_one_chroma_server(tmp_path, chroma_server):
    db = tmp_path / "cold.sqlite"
    conn = connect(db)
    init_schema(conn)
    mid, nid = seed(conn, "cold repair final fact", indexed=True)
    Bm25Index(conn).rebuild(mid)
    conn.close()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, KB_CHROMA_HOST=chroma_server.host, KB_CHROMA_PORT=str(chroma_server.port),
               KB_CHROMA_TIMEOUT="10", PYTHONPATH=str(root))
    parameters = StdioServerParameters(command=sys.executable,
        args=["-B", str(root / "tests/mcp_chroma_server.py"), "--db", str(db), "--domain", "knowledge"],
        cwd=str(root), env=env)
    for _ in range(2):
        client = MCPClient(db, domains=(), servers={"knowledge": parameters})
        try:
            with execution_budget(30):
                result = client.request("knowledge", "search_notes", {"question": "cold repair final fact", "material_id": mid})
            assert result.is_ok, result.to_dict()
            assert result.data["retrieval_path"] == "hybrid" and result.data["ordering"] == "rerank"
            assert not result.data["fallbacks"]
            assert result.data["evidence"][0]["note_id"] == nid
        finally:
            client.close()
    events = [json.loads(line) for line in (tmp_path / "chroma-events.jsonl").read_text("utf-8").splitlines()]
    assert sum(row["kind"] == "embedding_notes" for row in events) == 1
    writers = {row["pid"] for row in events if row["kind"] == "embedding_notes"}
    readers = {row["pid"] for row in events if row["kind"] == "search"}
    assert writers.isdisjoint(readers) and len(readers) == 2


def test_service_restart_keeps_small_index_queryable_without_reembedding(tmp_path):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    settings = IndexConfig(str(tmp_path / "chroma"), port=port)
    conn = connect(tmp_path / "restart.sqlite")
    init_schema(conn)
    mid, nid = seed(conn, "restart final fact", indexed=False)
    try:
        with running_chroma(settings, tmp_path / "first.log"):
            index = VectorIndex(conn, config=KB, settings=settings, client=Client())
            assert index.rebuild(mid)["vector_index_complete"]
            assert index.query(vector("restart final fact"), material_id=mid)[0]["id"] == nid
        with running_chroma(settings, tmp_path / "second.log"):
            client = Client(lambda _: pytest.fail("Service restart must not call embedding provider"))
            assert index.query(vector("restart final fact"), material_id=mid)[0]["id"] == nid
            reopened = VectorIndex(conn, config=KB, settings=settings, client=client)
            assert reopened.rebuild(mid)["reused"] and not client.calls
            assert reopened.query(vector("restart final fact"), material_id=mid)[0]["id"] == nid
    finally:
        conn.close()


def test_duplicate_service_cannot_open_same_directory_on_another_port(chroma_server):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    result = subprocess.run([sys.executable, "-B", "-m", "studypilot", "chroma"],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, encoding="utf-8", timeout=30,
        env=dict(os.environ, KB_CHROMA_HOST=chroma_server.host, KB_CHROMA_PORT=str(port),
                 KB_CHROMA_PATH=chroma_server.path, PYTHONIOENCODING="utf-8"))
    assert result.returncode == 1 and "已有服务运行" in result.stdout


def test_service_opens_previous_embedded_store_without_reembedding(tmp_path):
    db = tmp_path / "legacy.sqlite"
    conn = connect(db)
    init_schema(conn)
    mid, nid = seed(conn, "previous embedded final fact", indexed=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    settings = IndexConfig(str(tmp_path / "legacy-chroma"), port=port)
    root = Path(__file__).resolve().parents[1]
    script = '''
import hashlib, json, sys
from pathlib import Path
import chromadb
from chromadb.config import Settings
from studypilot.config import IndexConfig
from studypilot.kb.vector import VectorIndex
from studypilot.storage.db import connect
from test_vector import KB, Client
db, path, mid = sys.argv[1:]
conn = connect(db)
scope = json.dumps([str(Path(db).resolve()).casefold(), KB.base_url, KB.embedding_model])
name = "notes_" + hashlib.sha256(scope.encode()).hexdigest()[:24]
client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
collection = client.get_or_create_collection(name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}})
assert VectorIndex(conn, config=KB, settings=IndexConfig(path), client=Client(), collection=collection).rebuild(int(mid))["vector_index_complete"]
client.close()
conn.close()
'''
    try:
        subprocess.run([sys.executable, "-B", "-c", script, str(db), settings.path, str(mid)],
            cwd=root, env=dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(root / "tests")))),
            check=True, capture_output=True, timeout=30)
        with running_chroma(settings, tmp_path / "legacy-service.log"):
            client = Client(lambda _: pytest.fail("Existing vectors must be reused"))
            index = VectorIndex(conn, config=KB, settings=settings, client=client)
            assert index.rebuild(mid)["reused"] and not client.calls
            assert index.query(vector("previous embedded final fact"), material_id=mid)[0]["id"] == nid
    finally:
        conn.close()
