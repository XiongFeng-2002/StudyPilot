"""Jieba tokens + SQLite FTS5 inverted index and native BM25 scoring."""

from functools import lru_cache
from importlib.metadata import version as package_version
from pathlib import Path
import re
import sqlite3
import unicodedata

from ..errors import DataError, ParamError
from ..net.budget import remaining_seconds
from .entries import BODY_FILTER, final_entries, index_transaction, scope_filter, validate_scope

_FORMAT = "jieba-search-fts5-v1:" + package_version("jieba")


@lru_cache(maxsize=1)
def _tokenizer():
    import jieba

    cache = Path("var/cache")
    cache.mkdir(parents=True, exist_ok=True)
    tokenizer = jieba.Tokenizer()
    tokenizer.tmp_dir = str(cache.resolve())
    tokenizer.cache_file = "jieba-" + package_version("jieba") + ".cache"
    return tokenizer


def tokenize(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return [word for piece in _tokenizer().cut_for_search(normalized, HMM=False)
            for word in re.findall(r"[^\W_]+", piece)]


class Bm25Index:
    def __init__(self, conn, *, rebuild_material=None):
        if rebuild_material is not None and not callable(rebuild_material):
            raise ParamError("索引补建回调必须可调用", step="bm25.query")
        self.conn = conn
        self.rebuild_material = rebuild_material

    def _create(self):
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS notes_bm25 USING fts5("
                              "material_id UNINDEXED, version UNINDEXED, tokens, "
                              "tokenize='unicode61 remove_diacritics 0')")
        except sqlite3.OperationalError as exc:
            raise DataError("本机 SQLite 无法建立 BM25/FTS5 索引", step="index.bm25") from exc

    def _snapshot(self, material_id):
        revision, rows = final_entries(self.conn, material_id)
        return (revision + ":" + _FORMAT if revision else None), rows

    def _matches(self, material_id, revision, rows):
        if not revision or not rows or self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes_bm25'").fetchone() is None:
            return False
        stored = self.conn.execute("SELECT rowid,version FROM notes_bm25 WHERE material_id=?", (material_id,))
        return {r[0]: r[1] for r in stored} == {r["id"]: revision for r in rows}

    def is_ready(self, material_id):
        """Readiness inspection never creates tables, tokenizes or writes markers."""
        return self._matches(material_id, *self._snapshot(material_id))

    def _rebuild(self, material_id):
        remaining_seconds()
        revision, rows = self._snapshot(material_id)
        reused = self._matches(material_id, revision, rows)
        if not reused:
            self.conn.execute("DELETE FROM notes_bm25 WHERE material_id=?", (material_id,))
            for row in rows:
                remaining_seconds()
                tokens = " ".join(tokenize(row["section"] + "\n" + row["text"]))
                self.conn.execute("INSERT INTO notes_bm25(rowid,material_id,version,tokens) VALUES(?,?,?,?)",
                                  (row["id"], material_id, revision, tokens))
            remaining_seconds()
        return {"material_id": material_id, "bm25_index_complete": bool(rows), "note_count": len(rows),
                "reused": reused, **({"reason": "没有已合并的非空正文条目"} if not rows else {})}

    def rebuild(self, material_id):
        if type(material_id) is not int or material_id <= 0:
            raise ParamError("material_id 必须是正整数", step="index.bm25")
        with index_transaction(self.conn):
            self._create()
            return self._rebuild(material_id)

    def _targets(self, material_id, start_ms=None, end_ms=None):
        scope, params = scope_filter(material_id, start_ms, end_ms)
        return [r[0] for r in self.conn.execute("SELECT id FROM materials WHERE status!='deleted' "
                "AND notes_merged_at IS NOT NULL "
                f"AND EXISTS(SELECT 1 FROM notes n WHERE n.material_id=materials.id AND {BODY_FILTER} AND {scope}) ORDER BY id",
                params)]

    def query(self, question, *, material_id=None, start_ms=None, end_ms=None, limit=10):
        validate_scope(material_id, start_ms, end_ms, limit)
        if not isinstance(question, str) or not question.strip() or len(question) > 2000:
            raise ParamError("查询须为 1–2000 字", step="bm25.query")
        scope, params = scope_filter(material_id, start_ms, end_ms)
        remaining_seconds()
        terms = list(dict.fromkeys(tokenize(question)))
        if not terms:
            return []
        # Tokens are quoted literal terms, never FTS operators or raw user query syntax.
        expression = " OR ".join('"' + t + '"' for t in terms)
        with index_transaction(self.conn, write=False):
            pending = [mid for mid in self._targets(material_id, start_ms, end_ms) if not self.is_ready(mid)]
        if pending and self.rebuild_material is None:
            raise DataError("BM25 索引缺失或失效，需要通过 notes 入口补建", step="bm25.query")
        # Never hold a read transaction across a write callback (later an MCP call).
        for mid in pending:
            remaining_seconds()
            self.rebuild_material(mid)
        with index_transaction(self.conn, write=False):
            mids = self._targets(material_id, start_ms, end_ms)
            if any(not self.is_ready(mid) for mid in mids):
                raise DataError("BM25 补建后仍未就绪或笔记又发生变化，本次不返回旧结果", step="bm25.query")
            if not mids:
                return []
            remaining_seconds()
            result = [dict(r) for r in self.conn.execute(
                "SELECT n.*, -bm25(notes_bm25) AS score FROM notes_bm25 "
                "JOIN notes n ON n.id=notes_bm25.rowid AND n.material_id=notes_bm25.material_id "
                "JOIN materials m ON m.id=n.material_id WHERE notes_bm25 MATCH ? "
                f"AND m.status!='deleted' AND m.notes_merged_at IS NOT NULL AND {scope} "
                "ORDER BY score DESC,n.id LIMIT ?", (expression, *params, limit))]
            remaining_seconds()
            return result
