"""MinerU-first parsing with durable, visible text-only fallback provenance."""

from dataclasses import asdict
from pathlib import Path

from ...errors import DataError, NetworkError, ParamError, QuotaError
from ...net.budget import BudgetExceeded, remaining_seconds
from ...storage import repository as repo
from ...storage.db import connect
from ...storage.ownership import material_ownership
from ...tools.contract import ToolResult
from .fallback import DEGRADED_WARNING, extract_text
from .mineru import MinerUClient, _directory, _json, _save, read_cached_blocks


def read_parse_state(db_path, material_id):
    path = _directory(db_path, material_id) / "blocks.json"
    if not path.is_file():
        return None
    data = _json(path)
    backend = data.get("backend", "mineru")  # Older caches may predate provenance metadata.
    if data.get("version") != 1 or backend not in ("mineru", "pdfplumber"):
        raise DataError("PDF 解析状态缓存无效", step="pdf.cache")
    degraded = backend == "pdfplumber"
    return {"backend": backend, "degraded": degraded, "warning": DEGRADED_WARNING if degraded else None}


def _material(db_path, material_id):
    conn = connect(db_path)
    try:
        material = repo.get_material(conn, material_id)
    finally:
        conn.close()
    if not material or material["kind"] != "pdf" or material["status"] not in ("ready", "processing", "failed", "done"):
        raise ParamError("材料不是可处理的 PDF", step="pdf.parse")
    return material


def _result(db_path, material_id, blocks):
    state = read_parse_state(db_path, material_id)
    data = {"material_id": material_id, "blocks": [asdict(b) for b in blocks], "pdf_parse": state}
    return ToolResult.degraded(state["warning"], data) if state["degraded"] else ToolResult.ok(data)


class PdfParser:
    def __init__(self, primary=None):
        self.primary = primary if primary is not None else MinerUClient()

    def parse(self, db_path, material_id):
        _directory(db_path, material_id)
        with material_ownership(db_path, material_id):
            return self._parse_owned(db_path, material_id)

    def _parse_owned(self, db_path, material_id):
        """Internal entry for a stage already holding material ownership."""
        directory = _directory(db_path, material_id)
        _material(db_path, material_id)
        cached = read_cached_blocks(db_path, material_id)
        if cached is not None:
            return _result(db_path, material_id, cached)
        remaining_seconds()
        try:
            parse = self.primary._parse_owned if isinstance(self.primary, MinerUClient) else self.primary.parse
            blocks = parse(db_path, material_id)
        except BudgetExceeded:
            raise
        except (NetworkError, QuotaError, DataError, ParamError) as exc:
            if exc.step in ("pdf.cache", "pdf.resume", "pdf.parse", "pdf.config", "video.ownership"):
                raise
            remaining_seconds()
            material = _material(db_path, material_id)
            blocks = read_cached_blocks(db_path, material_id)
            if blocks is None:
                source = Path(material["local_path"] or "")
                if not source.is_file() or not 0 < source.stat().st_size <= 200 * 1024 * 1024:
                    raise ParamError("PDF 原文件不可用或超过 200MB", step="pdf.parse") from exc
                blocks = extract_text(source)
                remaining_seconds()
                _save(directory / "blocks.json", {"version": 1, "backend": "pdfplumber",
                      "warning": DEGRADED_WARNING,
                      "primary_error": {"kind": exc.kind, "step": exc.step, "service": exc.service},
                      "blocks": [asdict(b) for b in blocks]})
        return _result(db_path, material_id, blocks)
