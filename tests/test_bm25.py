"""Tests: local jieba/FTS5, no external model calls."""

from concurrent.futures import ThreadPoolExecutor
import sqlite3
from unittest.mock import Mock

import pytest

from studypilot.errors import DataError, ParamError
from studypilot.kb import bm25
from studypilot.kb.bm25 import Bm25Index
from studypilot.mcp import notes as service
from studypilot.net.budget import BudgetExceeded, execution_budget
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.readers import ReadTools


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "notes.sqlite")
    init_schema(connection)
    try:
        yield connection
    finally:
        connection.close()


def seed(conn, texts, *, merged=True, kind="video", status="done"):
    mid = repo.create_material(conn, kind=kind, title="fixture", status=status, duration_ms=100000)
    for i, text in enumerate(texts):
        repo.add_note(conn, material_id=mid, section="章节", text=text,
                      start_ms=i * 1000 if kind == "video" else None, page=i + 1 if kind == "pdf" else None)
    with conn:
        conn.execute("UPDATE materials SET notes_merged_at=?, indexed_at=123 WHERE id=?", (1 if merged else None, mid))
    return mid


def saved(conn):
    return [tuple(r) for r in conn.execute("SELECT rowid,material_id,version,tokens FROM notes_bm25 ORDER BY rowid")]


def local_index(conn):
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    return Bm25Index(conn, rebuild_material=lambda mid: service.rebuild_bm25_material(path, mid))


def test_hit_miss_and_material_filter(conn):
    one = seed(conn, ["注意力机制 attention 根据权重聚合信息。", "位置编码保留序列顺序。"])
    two = seed(conn, ["注意力机制用于图像识别。"])
    index = local_index(conn)
    hits = index.query("注意力机制")
    assert {r["material_id"] for r in hits} == {one, two}
    assert all("注意力" in r["text"] and r["score"] > 0 for r in hits)
    assert {r["material_id"] for r in index.query("注意力机制", material_id=one)} == {one}
    assert index.query("不存在的专用术语 zzq8675309", material_id=one) == []
    assert index.query("注意力", material_id=999) == []


def test_chinese_english_case_and_width_normalization(conn):
    mid = seed(conn, ["Transformer 注意力通过 Softmax 计算权重", "全连接前馈网络"])
    index = local_index(conn)
    for query in ("transformer", "TRANSFORMER", "Ｔｒａｎｓｆｏｒｍｅｒ", "注意力 softmax"):
        hit = index.query(query, material_id=mid, limit=1)[0]
        assert hit["id"] == repo.list_notes(conn, mid)[0]["id"]


def test_formula_text_is_indexed_without_removing_latex(conn):
    mid = seed(conn, [r"Attention(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V", "无关的普通正文"], kind="pdf")
    hit = local_index(conn).query(r"sqrt d_k", material_id=mid, limit=1)[0]
    assert hit["text"].startswith("Attention") and hit["page"] == 1 and hit["start_ms"] is None
    assert "sqrt" in conn.execute("SELECT tokens FROM notes_bm25 WHERE rowid=?", (hit["id"],)).fetchone()[0]


def test_query_operators_and_quotes_are_literals_not_fts_or_sql_syntax(conn):
    mid = seed(conn, ['literal OR quotedword', '其它正文'])
    index = local_index(conn)
    for query in ('"quotedword"', 'quotedword*', 'tokens:quotedword', 'quotedword); DROP TABLE notes; --'):
        assert index.query(query, material_id=mid)[0]["text"] == 'literal OR quotedword'
    assert len(repo.list_notes(conn, mid)) == 2
    assert index.query("+-*/()\"", material_id=mid) == []


def test_rebuild_twice_and_query_are_idempotent_without_retokenizing_notes(conn, monkeypatch):
    mid = seed(conn, ["注意力机制", "序列位置编码"])
    index = local_index(conn)
    assert index.rebuild(mid)["reused"] is False
    before = saved(conn)
    spy = Mock(wraps=bm25.tokenize)
    monkeypatch.setattr(bm25, "tokenize", spy)
    assert index.rebuild(mid)["reused"] is True
    assert index.is_ready(mid) and spy.call_count == 0
    first = index.query("注意力机制")
    assert spy.call_count == 1
    assert index.query("注意力机制") == first and saved(conn) == before
    assert spy.call_count == 2
    assert repo.get_material(conn, mid)["indexed_at"] == 123


def test_reopen_connection_uses_persisted_inverted_index(conn):
    mid = seed(conn, ["持久化索引 persistence"])
    local_index(conn).rebuild(mid)
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    other = connect(path)
    try:
        reopened = local_index(other)
        assert reopened.is_ready(mid) and reopened.rebuild(mid)["reused"]
        assert reopened.query("persistence")[0]["material_id"] == mid
    finally:
        other.close()


@pytest.mark.parametrize("texts,merged", [([], True), (["[本节未完成]", "[画面缺失]", "  "], True), (["中间私有笔记"], False)])
def test_empty_annotation_and_unmerged_notes_are_not_indexed(conn, texts, merged):
    mid = seed(conn, texts, merged=merged)
    index = local_index(conn)
    assert index.rebuild(mid)["note_count"] == 0
    assert not index.is_ready(mid) and saved(conn) == []
    assert not index.query("中间私有笔记")


def test_section_and_source_locations_are_kept(conn):
    mid = seed(conn, ["正文内容"], kind="pdf")
    conn.execute("UPDATE notes SET section='特殊主题章节' WHERE material_id=?", (mid,))
    conn.commit()
    hit = local_index(conn).query("特殊主题", material_id=mid)[0]
    expected = repo.list_notes(conn, mid)[0]
    assert all(hit[k] == expected[k] for k in expected)


def test_missing_row_is_repaired_before_use(conn):
    mid = seed(conn, ["损坏一条的注意力机制", "注意力机制第二条"])
    index = local_index(conn)
    index.rebuild(mid)
    with conn:
        conn.execute("DELETE FROM notes_bm25 WHERE rowid=?", (repo.list_notes(conn, mid)[0]["id"],))
    assert not index.is_ready(mid)
    assert len(index.query("注意力机制", material_id=mid)) == 2 and index.is_ready(mid)


def test_missing_entire_table_is_rebuilt_before_query(conn):
    mid = seed(conn, ["缺失索引 missingtable"])
    index = local_index(conn)
    index.rebuild(mid)
    with conn:
        conn.execute("DROP TABLE notes_bm25")
    assert not index.is_ready(mid)
    assert index.query("missingtable")[0]["material_id"] == mid


@pytest.mark.parametrize("change", ["content", "merged_marker", "new_ids", "tokenizer_version"])
def test_outdated_index_is_rebuilt_without_returning_old_content(conn, monkeypatch, change):
    mid = seed(conn, ["oldkeyword 旧笔记"])
    index = local_index(conn)
    index.rebuild(mid)
    with conn:
        if change == "content":
            conn.execute("UPDATE notes SET text='newkeyword 新笔记' WHERE material_id=?", (mid,))
        elif change == "merged_marker":
            conn.execute("UPDATE materials SET notes_merged_at=2 WHERE id=?", (mid,))
        elif change == "new_ids":
            conn.execute("DELETE FROM notes WHERE material_id=?", (mid,))
    if change == "new_ids":
        repo.add_note(conn, material_id=mid, section="新章节", text="newkeyword 新笔记", start_ms=1000)
    elif change == "tokenizer_version":
        monkeypatch.setattr(bm25, "_FORMAT", "new-tokenizer-version")
    assert not index.is_ready(mid)
    assert index.query("newkeyword" if change in ("content", "new_ids") else "oldkeyword")
    assert index.is_ready(mid)
    if change in ("content", "new_ids"):
        assert index.query("oldkeyword") == []


@pytest.mark.parametrize("change", ["unmerged", "deleted", "empty"])
def test_no_stale_results_after_invalidation(conn, change):
    mid = seed(conn, ["privatekeyword 私有笔记"])
    index = local_index(conn)
    index.rebuild(mid)
    with conn:
        if change == "unmerged":
            conn.execute("UPDATE materials SET notes_merged_at=NULL WHERE id=?", (mid,))
        elif change == "deleted":
            conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
        else:
            conn.execute("DELETE FROM notes WHERE material_id=?", (mid,))
    assert not index.is_ready(mid)
    assert not index.query("privatekeyword") and not index.query("privatekeyword", material_id=mid)


def test_rebuilding_one_material_preserves_other_material_index(conn):
    one = seed(conn, ["第一份材料 alpha"])
    two = seed(conn, ["第二份材料 beta"])
    index = local_index(conn)
    index.rebuild(one)
    index.rebuild(two)
    before = [r for r in saved(conn) if r[1] == two]
    with conn:
        conn.execute("UPDATE notes SET text='updated alpha' WHERE material_id=?", (one,))
    index.rebuild(one)
    assert [r for r in saved(conn) if r[1] == two] == before
    assert index.query("beta", material_id=two)[0]["material_id"] == two


def test_failure_mid_rebuild_rolls_back_and_query_repair_does_not_fake_a_miss(conn, monkeypatch):
    mid = seed(conn, ["oldkeyword first", "oldkeyword second"])
    index = local_index(conn)
    index.rebuild(mid)
    before = saved(conn)
    with conn:
        conn.execute("UPDATE notes SET text=replace(text,'oldkeyword','newkeyword') WHERE material_id=?", (mid,))
    original = bm25.tokenize

    def fail_second(text):
        if "second" in text:
            raise DataError("injected tokenizer failure")
        return original(text)

    monkeypatch.setattr(bm25, "tokenize", fail_second)
    with pytest.raises(DataError, match="injected"):
        index.query("newkeyword")
    assert saved(conn) == before and not index.is_ready(mid)
    monkeypatch.setattr(bm25, "tokenize", original)
    assert len(index.query("newkeyword")) == 2 and not index.query("oldkeyword")


def test_sql_index_write_failure_keeps_notes_and_no_half_index(conn):
    mid = seed(conn, ["firstkeyword", "secondkeyword"])
    index = local_index(conn)
    notes = repo.list_notes(conn, mid)
    index.rebuild(mid)
    before = saved(conn)
    with conn:
        conn.execute("UPDATE notes SET text=text||' updated' WHERE material_id=?", (mid,))
    # An authorizer denies writes to the persistent FTS shadow storage, not source notes.
    conn.set_authorizer(lambda action, table, *rest: sqlite3.SQLITE_DENY
                        if action == sqlite3.SQLITE_INSERT and table == "notes_bm25_content" else sqlite3.SQLITE_OK)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            index.rebuild(mid)
    finally:
        conn.set_authorizer(None)
    assert saved(conn) == before and not index.is_ready(mid)
    assert len(repo.list_notes(conn, mid)) == len(notes)
    assert index.rebuild(mid)["bm25_index_complete"]


def test_readiness_is_readonly_and_does_not_initialize_tokenizer(conn, monkeypatch):
    mid = seed(conn, ["最终笔记"])
    tables = conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall()
    monkeypatch.setattr(bm25, "_tokenizer", lambda: pytest.fail("readiness must not initialize jieba"))
    assert not local_index(conn).is_ready(mid)
    result = ReadTools(conn).get_note(mid)
    assert result.is_ok and result.data["vector_index_complete"]
    assert not result.data["bm25_index_complete"] and result.data["retrieval_paths"] == ["sqlite"]
    assert conn.execute("SELECT name FROM sqlite_master ORDER BY name").fetchall() == tables


def test_local_complete_flag_is_independent_of_vector_index(conn):
    mid = seed(conn, ["本地索引注意力机制"])
    local_index(conn).rebuild(mid)
    with conn:
        conn.execute("UPDATE materials SET indexed_at=NULL WHERE id=?", (mid,))
    result = ReadTools(conn).get_note(mid)
    assert result.data["bm25_index_complete"] and not result.data["vector_index_complete"]
    assert result.data["retrieval_paths"] == ["sqlite", "bm25"]


def test_notes_callback_builds_local_even_without_vector_config(conn, monkeypatch):
    mid = seed(conn, ["独立本地索引 attention"])
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    monkeypatch.setattr("studypilot.kb.vector.load_kb_config", lambda: (_ for _ in ()).throw(ParamError("missing config")))
    before = repo.list_notes(conn, mid)
    result = service.index_material(path, mid)
    assert result.outcome.value == "degraded" and result.data["bm25_index_complete"]
    assert not result.data["vector_index_complete"] and "index.material.vector" in result.reason
    assert local_index(conn).query("attention")[0]["material_id"] == mid
    assert repo.list_notes(conn, mid) == before


def test_bm25_failure_does_not_prevent_vector_callback(conn, monkeypatch):
    mid = seed(conn, ["正文笔记"])
    calls = []

    class FailedLocal:
        def rebuild(self, material_id):
            raise DataError("local index failed")

    class Vector:
        def rebuild(self, material_id):
            calls.append(material_id)
            return {"vector_index_complete": True}

    monkeypatch.setattr(service, "Bm25Index", lambda c: FailedLocal())
    monkeypatch.setattr(service, "VectorIndex", lambda c: Vector())
    result = service.index_material(conn.execute("PRAGMA database_list").fetchone()[2], mid)
    assert calls == [mid] and result.data["vector_index_complete"] and not result.data["bm25_index_complete"]
    assert "index.material.bm25" in result.reason


def test_limits_and_tie_order_are_stable(conn):
    mid = seed(conn, ["samekeyword 相同笔记"] * 5)
    hits = local_index(conn).query("samekeyword", material_id=mid, limit=2)
    assert [r["id"] for r in hits] == [n["id"] for n in repo.list_notes(conn, mid)][:2]


@pytest.mark.parametrize("kwargs", [{"question": ""}, {"question": "  "}, {"question": 1},
    {"question": "a" * 2001}, {"limit": 0}, {"limit": True}, {"limit": 201}, {"material_id": 0}, {"material_id": True}])
def test_bad_query_arguments(conn, kwargs):
    args = {"question": "attention", **kwargs}
    with pytest.raises(ParamError):
        local_index(conn).query(**args)


def test_uncommitted_transaction_is_not_rolled_back(conn):
    mid = seed(conn, ["正文"])
    conn.execute("UPDATE notes SET text='pending' WHERE material_id=?", (mid,))
    with pytest.raises(ParamError, match="未提交"):
        local_index(conn).rebuild(mid)
    assert conn.in_transaction and repo.list_notes(conn, mid)[0]["text"] == "pending"
    conn.rollback()


def test_expired_budget_is_not_hidden_as_empty_results(conn, monkeypatch):
    seed(conn, ["注意力机制"])
    monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: 10)
    with execution_budget(1):
        monkeypatch.setattr("studypilot.net.budget.time.monotonic", lambda: 12)
        with pytest.raises(BudgetExceeded):
            local_index(conn).query("注意力")


def test_concurrent_rebuilds_do_not_duplicate_entries(conn):
    mid = seed(conn, ["并发注意力机制", "并发序列位置编码"])
    path = conn.execute("PRAGMA database_list").fetchone()[2]

    def run(_):
        other = connect(path)
        try:
            return local_index(other).rebuild(mid)
        finally:
            other.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))
    assert sorted(r["reused"] for r in results) == [False, True]
    assert len(saved(conn)) == 2


def test_query_without_repair_callback_never_creates_or_writes_index(conn):
    mid = seed(conn, ["注意力机制"])
    with pytest.raises(DataError, match="notes 入口"):
        Bm25Index(conn).query("注意力", material_id=mid)
    assert conn.execute("SELECT 1 FROM sqlite_master WHERE name='notes_bm25'").fetchone() is None


def test_ready_query_works_on_readonly_database_without_callback(conn):
    mid = seed(conn, ["只读查询 readonlyquery"])
    Bm25Index(conn).rebuild(mid)
    from pathlib import Path
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    readonly = sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)
    readonly.row_factory = sqlite3.Row
    try:
        assert Bm25Index(readonly).query("readonlyquery")[0]["material_id"] == mid
    finally:
        readonly.close()


def test_repair_once_outside_read_transaction_then_recheck_current_notes(conn):
    mid = seed(conn, ["oldkeyword"])
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    calls = []

    def repair(material_id):
        assert not conn.in_transaction
        calls.append(material_id)
        other = connect(path)
        try:
            with other:
                other.execute("UPDATE notes SET text='newkeyword' WHERE material_id=?", (material_id,))
        finally:
            other.close()
        return service.rebuild_bm25_material(path, material_id)

    index = Bm25Index(conn, rebuild_material=repair)
    assert index.query("oldkeyword") == [] and calls == [mid]
    assert index.query("newkeyword")[0]["material_id"] == mid and calls == [mid]


def test_noop_repair_reports_not_ready_without_looping(conn):
    mid = seed(conn, ["注意力机制"])
    callback = Mock(return_value={"bm25_index_complete": True})
    with pytest.raises(DataError, match="仍未就绪"):
        Bm25Index(conn, rebuild_material=callback).query("注意力")
    callback.assert_called_once_with(mid)


def test_failed_repair_is_not_hidden_or_repeated(conn):
    mid = seed(conn, ["注意力机制"])
    callback = Mock(side_effect=DataError("repair failed"))
    with pytest.raises(DataError, match="repair failed"):
        Bm25Index(conn, rebuild_material=callback).query("注意力")
    callback.assert_called_once_with(mid)


def test_repair_scopes_to_requested_material_without_vector_config(conn, monkeypatch):
    one, two = seed(conn, ["alpha 注意力"]), seed(conn, ["beta 位置编码"])
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    monkeypatch.setattr("studypilot.kb.vector.load_kb_config", lambda: pytest.fail("local repair must not load credentials"))
    calls = []

    def repair(mid):
        calls.append(mid)
        return service.rebuild_bm25_material(path, mid)

    index = Bm25Index(conn, rebuild_material=repair)
    assert index.query("alpha", material_id=one) and calls == [one]
    assert not index.is_ready(two)


def test_noncallable_repair_is_rejected(conn):
    with pytest.raises(ParamError, match="回调"):
        Bm25Index(conn, rebuild_material="not callable")
