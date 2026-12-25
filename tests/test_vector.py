"""Tests: real local Chroma + SQLite, synthetic embeddings, no external models."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import sqlite3
import threading
from types import SimpleNamespace

import pytest

from studypilot.config import IndexConfig, KbConfig, load_index_config
from studypilot.errors import DataError, NetworkError, ParamError, QuotaError
from studypilot.kb.embedding import embed
from studypilot.kb.vector import VectorIndex
from studypilot.mcp import notes as notes_service
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema

KB = KbConfig("http://unused.local/v1", "test-only", "synthetic-embedding", "unused-rerank")


def vector(text):
    return [float(b + 1) for b in hashlib.sha256(text.encode()).digest()[:8]]


class Client:
    def __init__(self, fault=None):
        self.calls, self.fault = [], fault

    def _embeddings(self, texts, *, model):
        self.calls.append(list(texts))
        if self.fault:
            self.fault(texts)
        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=vector(t)) for i, t in enumerate(texts)])


def seed(conn, *, count=5, merged=True):
    mid = repo.create_material(conn, kind="video", title="fixture", status="done", duration_ms=100000)
    for i in range(count):
        repo.add_note(conn, material_id=mid, section="section", text=f"材料{mid}完整条目{i}", start_ms=i * 1000)
    with conn:
        conn.execute("UPDATE materials SET notes_merged_at=? WHERE id=?", (1.0 if merged else None, mid))
    return mid


@pytest.fixture
def env(tmp_path, chroma_server):
    db = tmp_path / "notes.sqlite"
    conn = connect(db)
    init_schema(conn)
    client = Client()
    settings = replace(chroma_server, batch_size=4)
    index = VectorIndex(conn, config=KB, settings=settings, client=client)
    try:
        yield SimpleNamespace(db=db, conn=conn, index=index, client=client, settings=settings)
    finally:
        conn.close()


def test_real_chroma_roundtrip_counts_locations_and_exact_self_recall(env):
    mid = seed(env.conn)
    result = env.index.rebuild(mid)
    rows = repo.list_notes(env.conn, mid)
    assert result == dict(material_id=mid, vector_index_complete=True, note_count=5, reused=False)
    assert [len(c) for c in env.client.calls] == [4, 1]
    assert env.index.collection.count() == len(rows)
    for row in rows:
        hits = env.index.query(vector(row["text"]), material_id=mid, limit=1)
        assert len(hits) == 1 and hits[0]["id"] == row["id"] and hits[0]["text"] == row["text"]
        assert hits[0]["start_ms"] == row["start_ms"] and hits[0]["distance"] == pytest.approx(0, abs=1e-6)
    metadata = env.index.collection.get(include=["metadatas"])["metadatas"]
    assert {m["note_id"] for m in metadata} == {r["id"] for r in rows}


def test_reopen_and_repeated_rebuild_reuse_without_embedding(env):
    mid = seed(env.conn)
    env.index.rebuild(mid)
    marker = repo.get_material(env.conn, mid)["indexed_at"]
    other = connect(env.db)
    try:
        client = Client(lambda _: pytest.fail("complete index must not re-embed"))
        reopened = VectorIndex(other, config=KB, settings=env.settings, client=client)
        assert reopened.rebuild(mid)["reused"] is True
        assert reopened.rebuild(mid)["reused"] is True
        assert reopened.query(vector(repo.list_notes(other, mid)[0]["text"]), limit=1)
        assert repo.get_material(other, mid)["indexed_at"] == marker and not client.calls
    finally:
        other.close()


@pytest.mark.parametrize("merged,count", [(False, 3), (True, 0)])
def test_no_final_body_never_opens_chroma_or_calls_embedding(env, monkeypatch, merged, count):
    mid = seed(env.conn, count=count, merged=merged)
    monkeypatch.setattr(env.index, "_open", lambda: pytest.fail("must not open vector store"))
    assert not env.index.rebuild(mid)["vector_index_complete"]
    assert not env.client.calls and repo.get_material(env.conn, mid)["indexed_at"] is None


def test_no_secondary_chunking_and_annotations_excluded(env):
    mid = seed(env.conn, count=0)
    text = "完整公式与论证 " * 1000
    repo.add_note(env.conn, material_id=mid, section="math", text=text, page=3)
    for text_marker in ("[本节未完成]", "[画面缺失]", "  "):
        repo.add_note(env.conn, material_id=mid, section="status", text=text_marker)
    assert env.index.rebuild(mid)["note_count"] == 1
    assert env.client.calls == [[text]] and env.index.collection.count() == 1
    assert env.index.query(vector(text))[0]["page"] == 3


def test_batch_network_failure_splits_once(env):
    mid = seed(env.conn, count=4)

    def fault(texts):
        if len(texts) == 4:
            raise NetworkError("batch unavailable")

    env.client.fault = fault
    assert env.index.rebuild(mid)["vector_index_complete"]
    assert [len(c) for c in env.client.calls] == [4, 2, 2]


def test_failed_small_batch_stops_and_next_material_rebuild_recovers(env):
    mid = seed(env.conn)
    env.client.fault = lambda _: (_ for _ in ()).throw(NetworkError("down"))
    with pytest.raises(NetworkError):
        env.index.rebuild(mid)
    assert [len(c) for c in env.client.calls] == [4, 2]
    assert repo.get_material(env.conn, mid)["indexed_at"] is None
    assert env.index.query(vector("anything")) == []
    env.client.fault = None
    assert env.index.rebuild(mid)["vector_index_complete"]
    assert env.index.collection.count() == 5


@pytest.mark.parametrize("error", [QuotaError("quota"), ParamError("auth"), DataError("invalid response")])
def test_unretryable_error_does_not_multiply_requests(env, error):
    mid = seed(env.conn)
    env.client.fault = lambda _: (_ for _ in ()).throw(error)
    with pytest.raises(type(error)):
        env.index.rebuild(mid)
    assert len(env.client.calls) == 1 and repo.get_material(env.conn, mid)["indexed_at"] is None


def test_request_size_error_can_split_but_auth_cannot(env):
    mid = seed(env.conn, count=4)

    def fault(texts):
        if len(texts) == 4:
            error = ParamError("too large")
            error.__cause__ = SimpleException(413)
            raise error

    env.client.fault = fault
    assert env.index.rebuild(mid)["vector_index_complete"]
    assert [len(c) for c in env.client.calls] == [4, 2, 2]


class SimpleException(Exception):
    def __init__(self, status):
        self.status_code = status


def test_old_results_hidden_after_note_change_and_material_rebuild(env):
    mid = seed(env.conn, count=1)
    other_mid = seed(env.conn, count=1)
    env.index.rebuild(mid)
    env.index.rebuild(other_mid)
    other_before = env.index.collection.get(where={"material_id": other_mid}, include=["metadatas", "documents"])
    old = repo.list_notes(env.conn, mid)[0]
    with env.conn:
        env.conn.execute("UPDATE materials SET notes_merged_at=2,indexed_at=NULL WHERE id=?", (mid,))
        env.conn.execute("DELETE FROM notes WHERE material_id=?", (mid,))
    nid = repo.add_note(env.conn, material_id=mid, section="new", text="新的最终笔记", start_ms=100)
    assert env.index.query(vector(old["text"]), material_id=mid) == []
    assert env.index.rebuild(mid)["note_count"] == 1
    assert env.index.collection.get(where={"material_id": mid})["ids"] == [str(nid)]
    assert env.index.query(vector("新的最终笔记"), material_id=mid)[0]["id"] == nid
    assert env.index.collection.get(where={"material_id": other_mid}, include=["metadatas", "documents"]) == other_before


@pytest.mark.parametrize("change", ["unmerged", "deleted", "text-with-stale-marker"])
def test_query_filters_invalid_final_notes_even_with_old_vectors(env, change):
    mid = seed(env.conn, count=1)
    env.index.rebuild(mid)
    with env.conn:
        if change == "unmerged":
            env.conn.execute("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (mid,))
        elif change == "deleted":
            env.conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
        else:
            env.conn.execute("UPDATE notes SET text='replaced' WHERE material_id=?", (mid,))
    if change == "text-with-stale-marker":
        with pytest.raises(DataError, match="不能当作未命中"):
            env.index.query(vector("anything"), material_id=mid)
    else:
        assert env.index.query(vector("anything"), material_id=mid) == []


def test_missing_vectors_with_stale_complete_marker_are_rebuilt(env):
    mid = seed(env.conn)
    env.index.rebuild(mid)
    env.index.collection.delete(ids=[str(repo.list_notes(env.conn, mid)[0]["id"])])
    with pytest.raises(DataError, match="不能当作未命中"):
        env.index.query(vector("anything"), material_id=mid)
    env.client.calls.clear()
    assert env.index.rebuild(mid)["reused"] is False
    assert len(env.client.calls) == 2 and env.index.collection.count() == 5


class FaultStore:
    def __init__(self, collection):
        self.collection = collection

    def __getattr__(self, name):
        return getattr(self.collection, name)

    def upsert(self, **kwargs):
        self.collection.upsert(**kwargs)
        raise OSError("interrupted after a vector batch")


def test_partial_chroma_write_is_invisible_and_rebuild_idempotent(env):
    mid = seed(env.conn)
    env.index._open()
    real = env.index.collection
    env.index.collection = FaultStore(real)
    with pytest.raises(OSError):
        env.index.rebuild(mid)
    assert real.count() == 4 and repo.get_material(env.conn, mid)["indexed_at"] is None
    env.index.collection = real
    assert env.index.query(vector("anything")) == []
    assert env.index.rebuild(mid)["vector_index_complete"] and real.count() == 5
    assert env.index.rebuild(mid)["reused"] and real.count() == 5


def test_sql_completion_failure_leaves_vectors_unpublished(env):
    mid = seed(env.conn)
    env.conn.execute("CREATE TRIGGER no_marker BEFORE UPDATE OF indexed_at ON materials "
                     "WHEN NEW.indexed_at IS NOT NULL BEGIN SELECT RAISE(ABORT,'marker failed'); END")
    env.conn.commit()
    with pytest.raises(sqlite3.IntegrityError):
        env.index.rebuild(mid)
    assert env.index.collection.count() == 5 and repo.get_material(env.conn, mid)["indexed_at"] is None
    assert env.index.query(vector("anything")) == []
    env.conn.execute("DROP TRIGGER no_marker")
    env.conn.commit()
    assert env.index.rebuild(mid)["vector_index_complete"]


def test_change_during_embedding_does_not_publish_stale_result(env):
    mid = seed(env.conn)

    def change(_):
        with env.conn:
            env.conn.execute("UPDATE materials SET notes_merged_at=2,indexed_at=NULL WHERE id=?", (mid,))
            env.conn.execute("UPDATE notes SET text=text||'new' WHERE material_id=?", (mid,))

    env.client.fault = change
    with pytest.raises(DataError, match="变化"):
        env.index.rebuild(mid)
    assert env.index.collection.count() == 0 and repo.get_material(env.conn, mid)["indexed_at"] is None


def test_failed_stale_builder_does_not_clear_newer_success_marker(env):
    mid = seed(env.conn)
    fired = False

    def change_once(_):
        nonlocal fired
        if fired:
            return
        fired = True
        other = connect(env.db)
        try:
            with other:
                other.execute("UPDATE materials SET notes_merged_at=2,indexed_at=NULL WHERE id=?", (mid,))
                other.execute("UPDATE notes SET text=text||'new' WHERE material_id=?", (mid,))
            assert VectorIndex(other, config=KB, settings=env.settings, client=Client()).rebuild(mid)["vector_index_complete"]
        finally:
            other.close()

    env.client.fault = change_once
    with pytest.raises(DataError, match="变化"):
        env.index.rebuild(mid)
    assert repo.get_material(env.conn, mid)["indexed_at"] is not None
    assert env.index.query(vector(repo.list_notes(env.conn, mid)[0]["text"]), material_id=mid)


def test_changed_dimension_between_batches_does_not_publish(env):
    mid = seed(env.conn)

    class Dimensions:
        def _embeddings(self, texts, **kwargs):
            return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=[1.0] * len(texts))
                                         for i in range(len(texts))])

    env.index.client = Dimensions()
    with pytest.raises(DataError, match="不同批次"):
        env.index.rebuild(mid)
    assert repo.get_material(env.conn, mid)["indexed_at"] is None and env.index.collection.count() == 0


def test_concurrent_publish_serialized_without_duplicate_vectors(env):
    mid = seed(env.conn)
    barrier = threading.Barrier(2)

    def run():
        conn = connect(env.db)
        client = Client()
        waited = False

        def wait_once(_):
            nonlocal waited
            if not waited:
                waited = True
                barrier.wait(10)

        client.fault = wait_once
        try:
            return VectorIndex(conn, config=KB, settings=env.settings, client=client).rebuild(mid)
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: run(), range(2)))
    assert sorted(r["reused"] for r in results) == [False, True]
    assert env.index._open().count() == 5


def test_database_and_embedding_model_namespaces_are_isolated(env):
    mid = seed(env.conn, count=1)
    env.index.rebuild(mid)
    other = connect(env.db.parent / "other.sqlite")
    try:
        init_schema(other)
        other_mid = seed(other, count=2)
        different_db = VectorIndex(other, config=KB, settings=env.settings, client=Client())
        different_db.rebuild(other_mid)
        different_model = VectorIndex(env.conn, config=replace(KB, embedding_model="other-model"),
                                      settings=env.settings, client=Client())
        different_model.rebuild(mid)
        assert len({i.collection.name for i in (env.index, different_db, different_model)}) == 3
        assert env.index.collection.count() == 1 and different_db.collection.count() == 2
    finally:
        other.close()


def test_budget_exhaustion_is_not_split_or_hidden(env, monkeypatch):
    mid = seed(env.conn)
    env.index._open()
    monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: 100)
    with execution_budget(1):
        monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: 102)
        with pytest.raises(BudgetExceeded):
            env.index.rebuild(mid)
    assert not env.client.calls and repo.get_material(env.conn, mid)["indexed_at"] is None


def test_uncommitted_call_does_not_rollback_callers_transaction(env):
    mid = seed(env.conn)
    env.conn.execute("UPDATE materials SET title='pending' WHERE id=?", (mid,))
    with pytest.raises(ParamError, match="未提交"):
        env.index.rebuild(mid)
    assert env.conn.in_transaction and repo.get_material(env.conn, mid)["title"] == "pending"
    env.conn.rollback()


def test_notes_owned_entry_returns_degradation_without_touching_final_notes(env, monkeypatch):
    mid = seed(env.conn)
    before = repo.list_notes(env.conn, mid)
    client = Client(lambda _: (_ for _ in ()).throw(QuotaError("quota")))
    monkeypatch.setattr(notes_service, "VectorIndex", lambda conn: VectorIndex(conn, config=KB,
                        settings=env.settings, client=client))
    result = notes_service.index_material(env.db, mid)
    assert result.outcome.value == "degraded" and not result.data["vector_index_complete"]
    assert "index.material" in result.reason and repo.list_notes(env.conn, mid) == before


def test_notes_entry_does_not_swallow_short_call_budget(env, monkeypatch):
    mid = seed(env.conn)

    class Exhausted:
        def rebuild(self, mid):
            raise BudgetExceeded("exhausted")

    monkeypatch.setattr(notes_service, "VectorIndex", lambda _: Exhausted())
    with pytest.raises(BudgetExceeded):
        notes_service.index_material(env.db, mid)


@pytest.mark.parametrize("field,value", [("KB_EMBEDDING_BATCH_SIZE", "0"), ("KB_EMBEDDING_BATCH_SIZE", "257"),
    ("KB_EMBEDDING_BATCH_SIZE", "abc"), ("KB_EMBEDDING_TIMEOUT", "nan"), ("KB_EMBEDDING_TIMEOUT", "0"),
    ("KB_CHROMA_PATH", " ")])
def test_index_settings_validation(field, value):
    with pytest.raises(ParamError):
        load_index_config({field: value})


def test_index_settings_defaults_and_overrides():
    assert load_index_config({}) == IndexConfig()
    assert load_index_config({"KB_CHROMA_PATH": "local-index", "KB_EMBEDDING_BATCH_SIZE": "8",
                              "KB_EMBEDDING_TIMEOUT": "15"}) == IndexConfig("local-index", 8, 15)


@pytest.mark.parametrize("pairs", [[(0, [1.0])], [(0, [1.0]), (0, [1.0])], [(0, [1.0]), (2, [1.0])],
    [(0, [1.0]), (1, [])], [(0, [1.0]), (1, [1.0, 2.0])], [(0, [float("nan")]), (1, [1.0])],
    [(0, [float("inf")]), (1, [1.0])], [(0, [0.0]), (1, [1.0])]])
def test_embedding_rejects_misaligned_or_invalid_vectors(pairs):
    client = SimpleNamespace(_embeddings=lambda *a, **k: SimpleNamespace(data=[
        SimpleNamespace(index=i, embedding=v) for i, v in pairs]))
    with pytest.raises(DataError):
        embed(client, ["first", "second"], model="test")


def test_empty_embedding_has_no_client_or_service_call():
    assert embed(None, [], model="test") == []
