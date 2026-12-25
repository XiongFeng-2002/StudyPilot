"""Short-lived OS ownership across stage MCP processes; no SQLite transaction during model calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from contextlib import closing
import os
from pathlib import Path
import sqlite3

from ..errors import ParamError

_generation = ContextVar("stage_generation", default=None)


def cleanup_marker(db_path, material_id):
    db = Path(db_path).resolve()
    return db.parent / "processing" / db.name / "locks" / f"{material_id}.cleanup"


def cleanup_pending(conn, material_id):
    db = conn.execute("PRAGMA database_list").fetchone()[2]
    return bool(db and cleanup_marker(db, material_id).exists())


def _check_generation(db_path, material_id, generation):
    if type(generation) is not int or generation < 0:
        raise ParamError("材料授权代次非法", step="approval.generation")
    with closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        row = conn.execute("SELECT generation FROM materials WHERE id=?", (material_id,)).fetchone()
    if row is None or row[0] != generation:
        raise ParamError("材料已重做或不存在，旧任务授权失效，请重新确认", step="approval.generation")


@contextmanager
def stage_generation(db_path, material_id, generation):
    _check_generation(db_path, material_id, generation)
    token = _generation.set(generation)
    try:
        yield
    finally:
        _generation.reset(token)


@contextmanager
def material_ownership(db_path, material_id, *, cleanup=False):
    db = Path(db_path).resolve()
    directory = db.parent / "processing" / db.name / "locks"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{material_id}.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ParamError("同一材料已有阶段在执行，请等待当前阶段完成", step="video.ownership") from exc
        try:
            if not cleanup and cleanup_marker(db, material_id).exists():
                raise ParamError("材料清理未完成，请先重试已确认的删除或重做", step="material.cleanup")
            if not cleanup and _generation.get() is not None:
                _check_generation(db, material_id, _generation.get())
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
