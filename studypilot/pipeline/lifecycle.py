"""Explicit local material deletion/reset, serialized with production stages."""

from contextlib import closing
from pathlib import Path
import shutil
import stat
import time
import uuid

from ..errors import DataError, ParamError, error_summary
from ..kb.vector import VectorIndex
from ..storage import repository as repo
from ..storage.approvals import record_approvals
from ..storage.db import connect, init_schema
from ..storage.ownership import cleanup_marker
from ..tools.contract import ToolResult
from ..tools.video import material_maintenance
from .pdf.mineru import _json, _save


def _checked(path, root):
    """Never follow a symlink/junction out of the database-owned file namespace."""
    path, root = Path(path).absolute(), Path(root).resolve()
    if path == root or not path.is_relative_to(root):
        raise DataError("清理路径不在材料库目录内", step="material.cleanup")
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink() or (part.exists() and getattr(part.stat(follow_symlinks=False), 'st_file_attributes', 0)
                                 & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
            raise DataError("清理路径包含链接或联接点，保留文件，请先核对", step="material.cleanup")
    if not path.resolve().is_relative_to(root):
        raise DataError("清理路径越界", step="material.cleanup")
    return path


def _remove(path, root):
    path = _checked(path, root)
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def manage_material(db_path, material_id, operation, *, confirmed=False, generation=None, vector_factory=VectorIndex):
    """Trusted UI/local entry; resetting prepares a fresh run, never calls a model."""
    if (str(db_path) == ':memory:' or type(material_id) is not int or material_id <= 0
            or operation not in ('delete', 'reset') or confirmed is not True
            or type(generation) is not int or generation < 0):
        raise ParamError("删除/重做需要明确确认、材料ID及当前代次", step="material.cleanup")
    db = Path(db_path).resolve()
    mid = material_id
    with material_maintenance(db, mid), closing(connect(db)) as conn:
        init_schema(conn)
        material = repo.get_material(conn, mid)
        marker = _checked(cleanup_marker(db, mid), db.parent)
        pending = _json(marker) if marker.exists() else None
        if not material or material['status'] == 'deleted' and pending is None:
            raise ParamError("材料不存在或已删除", step="material.cleanup")
        if generation != material['generation']:
            raise ParamError("材料已变化，请重新确认当前材料", step="material.cleanup")
        if operation == 'reset' and material['status'] not in ('ready', 'processing', 'failed', 'done'):
            raise ParamError("材料尚未完成接收探测，不能重做", step="material.cleanup")
        source = Path(material['local_path']) if material['local_path'] else None
        if operation == 'reset' and (source is None or not source.is_file() or
                material['kind'] == 'video' and (type(material['duration_ms']) is not int or material['duration_ms'] <= 0)):
            raise DataError("重做需要可用原文件，视频还需有效时长；旧产物未清理", step="material.cleanup")
        if pending and (pending.get('operation') != operation or type(pending.get('generation')) is not int
                        or pending['generation'] not in (generation, generation + 1)
                        or not isinstance(pending.get('task_id'), str)):
            raise DataError("已有未完成清理，请重试原删除/重做操作，不切换操作", step="material.cleanup")
        if material['status'] == 'deleted':
            marker.unlink()
            return ToolResult.ok({'material_id': mid, 'operation': operation, 'generation': generation,
                'status': 'deleted', 'processing_started': False, 'external_source_retained': False})
        cache = db.parent / 'processing' / db.name
        paths = [cache / 'audio' / f'{mid}.mp3', cache / 'frames' / f'material_{mid}', cache / 'pdf' / str(mid)]
        paths.extend((cache / 'audio').glob(f'{mid}-*'))
        owned_source = bool(source and material['source'] == 'upload' and
            source.absolute() == db.parent / 'materials' / db.name / f'{mid}{source.suffix}')
        if operation == 'delete' and owned_source:
            if conn.execute("SELECT 1 FROM materials WHERE id!=? AND status!='deleted' AND local_path=?",
                            (mid, str(source))).fetchone():
                raise DataError("原文件被其他材料共用，保留文件，请先核对", step="material.cleanup")
            paths.append(source)
        for path in paths:
            _checked(path, db.parent)
        journal = pending or dict(operation=operation, generation=generation + 1, task_id=uuid.uuid4().hex)
        record_approvals(conn, journal['task_id'], ({'material_id': mid, 'operations': [operation + '_material']},),
                         actor='local_user', source='user_lifecycle')
        # Publish the marker before invalidation: a crash must not make old caches reusable.
        _save(marker, journal)
        try:
            with conn:
                conn.execute("UPDATE materials SET status='failed',notes_merged_at=NULL,indexed_at=NULL,transcribed_at=NULL,"
                             "generation=?,last_active_at=? WHERE id=?", (journal['generation'], time.time(), mid))
            vector_factory(conn).remove(mid)
            for path in paths:
                _remove(path, db.parent)
            with conn:
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='notes_bm25' AND type='table'").fetchone():
                    conn.execute('DELETE FROM notes_bm25 WHERE material_id=?', (mid,))
                for table in ('transcript_segments', 'frames', 'frame_groups', 'topic_segments', 'notes'):
                    conn.execute(f'DELETE FROM {table} WHERE material_id=?', (mid,))
                if operation == 'delete':
                    conn.execute('DELETE FROM approval_receipts WHERE material_id=?', (mid,))
                conn.execute("UPDATE materials SET status=?,local_path=?,last_active_at=? WHERE id=?",
                    ('deleted' if operation == 'delete' else 'ready', None if operation == 'delete' else material['local_path'], time.time(), mid))
            marker.unlink()
        except Exception as exc:
            return ToolResult.incomplete('清理未完成，旧索引/笔记不再发布；请重试原操作。' + error_summary(exc, step='material.cleanup'),
                {'material_id': mid, 'operation': operation, 'cleanup_pending': True})
        return ToolResult.ok({'material_id': mid, 'operation': operation, 'generation': journal['generation'],
            'status': 'deleted' if operation == 'delete' else 'ready', 'processing_started': False,
            'external_source_retained': bool(operation == 'delete' and source and not owned_source),
            'trace_policy': '任务轨迹保留审计，不作为材料内容或重新授权依据'})
