"""材料接收服务。

纯函数层：收文件字节 → 判断类型 → 存盘 → 探测 → 登记 → 进入状态机。
不依赖 Streamlit / HTTP；界面上传入口拿到文件后调用本模块。

状态机：
  视频：received → probing → ready（探测成功）/ failed（损坏或非视频）
  PDF ：received → ready（只登记不解析，解析由 PDF 阶段负责）
  产线：ready → processing → done / failed
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from ..errors import ParamError
from ..storage.repository import (
    create_material,
    transition,
    update_material_duration,
    update_material_path,
)
from .video.media import probe_media

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".avi", ".webm"}
PDF_EXTENSIONS = {".pdf"}


def _kind_from_filename(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext in VIDEO_EXTENSIONS:
        return "video"
    if ext in PDF_EXTENSIONS:
        return "pdf"
    raise ParamError(f"不支持的文件格式：{ext or '(无扩展名)'}", step="ingest")


def receive_material(
    file_bytes: bytes,
    filename: str,
    *,
    conn: sqlite3.Connection,
    materials_dir: Path,
) -> int:
    """接收一份材料，返回 material_id。

    非法扩展名直接抛 ParamError、不落库；损坏视频登记后转 failed 并抛探测错误。
    """
    kind = _kind_from_filename(filename)
    ext = Path(filename).suffix.lower()

    # 1. 登记（received，last_active_at = 上传时间）
    material_id = create_material(conn, kind=kind, source="upload", title=filename)

    # 2. 存盘到 var/materials/<id><ext>，回填路径
    materials_dir.mkdir(parents=True, exist_ok=True)
    target = materials_dir / f"{material_id}{ext}"
    target.write_bytes(file_bytes)
    update_material_path(conn, material_id, str(target))

    # 3. 探测 / 进入状态机
    if kind == "pdf":
        transition(conn, material_id, "ready")
        return material_id

    transition(conn, material_id, "probing")
    try:
        probe = probe_media(target)
    except Exception:
        transition(conn, material_id, "failed")
        raise
    update_material_duration(conn, material_id, duration_ms=probe.duration_ms)
    transition(conn, material_id, "ready")
    return material_id
