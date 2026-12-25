"""Material-level derived index; SQLite alone decides publication and freshness."""

import hashlib
import json
from pathlib import Path
import time

from ..config import load_index_config, load_kb_config
from ..errors import DataError, NetworkError, ParamError
from ..llm import LLMClient
from ..net.budget import remaining_seconds
from ..storage import repository
from .embedding import embed
from .chroma import ChromaCollection
from .entries import final_entries, index_transaction, scope_filter, validate_scope


class VectorIndex:
    def __init__(self, conn, *, config=None, settings=None, collection=None, client=None):
        self.conn, self.config, self.settings = conn, config, settings
        self.collection, self.client = collection, client

    def _open(self):
        self.settings = self.settings or load_index_config()
        self.config = self.config or load_kb_config()
        if self.collection is None:
            db = self.conn.execute("PRAGMA database_list").fetchone()[2]
            if not db:
                raise ParamError("持久向量索引需要文件数据库", step="index.open")
            scope = json.dumps([str(Path(db).resolve()).casefold(), self.config.base_url, self.config.embedding_model])
            name = "notes_" + hashlib.sha256(scope.encode()).hexdigest()[:24]
            self.collection = ChromaCollection(name, self.settings)
        return self.collection

    def _snapshot(self, material_id):
        return final_entries(self.conn, material_id)

    def remove(self, material_id):
        """Remove this material from the configured derived collection; never embed."""
        if type(material_id) is not int or material_id <= 0:
            raise ParamError("material_id 必须是正整数", step="index.delete")
        self._open().delete(where={"material_id": material_id})
        if self.collection.get(where={"material_id": material_id}, include=[])["ids"]:
            raise DataError("向量删除后仍有残留", step="index.delete")

    def _transaction(self):
        return index_transaction(self.conn)

    def _matches(self, material_id, version, rows):
        saved = self.collection.get(where={"material_id": material_id}, include=["metadatas", "documents"])
        actual = {nid: (meta.get("version"), text) for nid, meta, text in
                  zip(saved["ids"], saved["metadatas"], saved["documents"])}
        return actual == {str(r["id"]): (version, r["text"]) for r in rows}

    def _embed_batch(self, texts):
        remaining_seconds()
        self.client = self.client or LLMClient(self.config, timeout=self.settings.timeout)
        try:
            return embed(self.client, texts, model=self.config.embedding_model)
        except (NetworkError, ParamError) as exc:
            # Split once, not recursively. Quota/auth/data failures must not multiply requests.
            status = getattr(exc.__cause__, "status_code", None)
            if len(texts) < 2 or (isinstance(exc, ParamError) and status not in (400, 413, 422)):
                raise
            split = len(texts) // 2
            result = []
            for part in (texts[:split], texts[split:]):
                remaining_seconds()
                result.extend(embed(self.client, part, model=self.config.embedding_model))
            return result

    def rebuild(self, material_id):
        if type(material_id) is not int or material_id <= 0:
            raise ParamError("material_id 必须是正整数", step="index")
        # Commit invalidation before touching the second store, so crashes fail closed.
        with self._transaction():
            version, rows = self._snapshot(material_id)
            material = repository.get_material(self.conn, material_id)
            old_marker = material["indexed_at"] if material else None
            self.conn.execute("UPDATE materials SET indexed_at=NULL WHERE id=?", (material_id,))
        if not version or not rows:
            return {"material_id": material_id, "vector_index_complete": False, "note_count": 0,
                    "reason": "没有已合并的非空正文条目"}
        self._open()
        reusable = old_marker is not None and self._matches(material_id, version, rows)
        vectors = []
        if not reusable:
            for offset in range(0, len(rows), self.settings.batch_size):
                vectors.extend(self._embed_batch([r["text"] for r in rows[offset:offset + self.settings.batch_size]]))
            if any(len(v) != len(vectors[0]) for v in vectors):
                raise DataError("不同批次向量维数不一致", step="index.embed")
        remaining_seconds()
        with self._transaction():
            if self._snapshot(material_id) != (version, rows):
                raise DataError("向量化期间最终笔记发生变化，本次结果未发布", step="index.publish")
            current = repository.get_material(self.conn, material_id)
            if current["indexed_at"] is not None and self._matches(material_id, version, rows):
                reusable = True
            elif not reusable:
                self.collection.delete(where={"material_id": material_id})
                for offset in range(0, len(rows), self.settings.batch_size):
                    batch = rows[offset:offset + self.settings.batch_size]
                    self.collection.upsert(
                        ids=[str(r["id"]) for r in batch], documents=[r["text"] for r in batch],
                        embeddings=vectors[offset:offset + len(batch)],
                        metadatas=[{"material_id": material_id, "note_id": r["id"], "version": version,
                                    **{k: r[k] for k in ("start_ms", "end_ms", "page") if r[k] is not None}} for r in batch])
            if not self._matches(material_id, version, rows):
                raise DataError("向量库写入后核对失败", step="index.publish")
            self.conn.execute("UPDATE materials SET indexed_at=? WHERE id=?",
                              (current["indexed_at"] or (old_marker if reusable else None) or time.time(), material_id))
        return {"material_id": material_id, "vector_index_complete": True, "note_count": len(rows), "reused": reusable}

    def query(self, embedding, *, material_id=None, start_ms=None, end_ms=None, limit=10):
        """Precomputed query vector only; hybrid retrieval and query embedding use this result."""
        validate_scope(material_id, start_ms, end_ms, limit)
        scope, params = scope_filter(material_id, start_ms, end_ms)
        remaining_seconds()
        self._open()
        with index_transaction(self.conn, write=False):
            eligible = {r[0] for r in self.conn.execute(f"SELECT n.id FROM notes n WHERE {scope}", params)}
            versions, notes = [], {}
            for m in self.conn.execute("SELECT id FROM materials WHERE status!='deleted' AND notes_merged_at IS NOT NULL "
                                       "AND indexed_at IS NOT NULL AND (? IS NULL OR id=?)", (material_id, material_id)):
                version, rows = self._snapshot(m["id"])
                scoped = [r for r in rows if r["id"] in eligible]
                if not scoped:
                    continue
                if not self._matches(m["id"], version, rows):
                    raise DataError("向量索引缺失或失效，需要按材料补建；不能当作未命中", step="index.query")
                versions.append(version)
                notes.update({str(r["id"]): (version, r) for r in scoped})
            if not notes:
                return []
            result = self.collection.query(query_embeddings=[embedding], n_results=min(limit, len(notes)),
                                           where={"$and": [{"version": {"$in": versions}},
                                                           {"note_id": {"$in": [int(nid) for nid in notes]}}]},
                                           include=["metadatas", "distances"])
            return [{**notes[nid][1], "distance": distance} for nid, meta, distance in
                    zip(result["ids"][0], result["metadatas"][0], result["distances"][0])
                    if nid in notes and meta["version"] == notes[nid][0]]
