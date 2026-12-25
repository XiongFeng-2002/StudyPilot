"""材料接收——登记、存盘、探测、状态机、last_active_at。

只测外部行为：上传后材料记录字段正确、状态落到 ready/failed、文件落盘、
非法格式不落库、last_active_at 被更新。探测用桩（probe_media 是 ffprobe 封装，
其命令构造与解析在 test_media.py 里测）。
"""

import sqlite3
import tempfile
import time
from pathlib import Path

import pytest

from studypilot.errors import DataError, ParamError
from studypilot.pipeline import ingest
from studypilot.pipeline.video.media import MediaProbe
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture
def conn():
    c = connect(":memory:")
    init_schema(c)
    yield c
    c.close()


@pytest.fixture
def materials_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def test_receive_video_registers_fields_and_file(monkeypatch, conn, materials_dir):
    monkeypatch.setattr(
        ingest, "probe_media",
        lambda path: MediaProbe(duration_ms=61000, width=1920, height=1080),
    )
    before = time.time()

    mid = ingest.receive_material(
        b"fake-video-bytes", "lesson.mp4",
        conn=conn, materials_dir=materials_dir,
    )

    row = repository.get_material(conn, mid)
    assert row["kind"] == "video"
    assert row["source"] == "upload"
    assert row["title"] == "lesson.mp4"
    assert row["status"] == "ready"
    assert row["duration_ms"] == 61000
    assert row["last_active_at"] >= before
    path = Path(row["local_path"])
    assert path.exists()
    assert path.read_bytes() == b"fake-video-bytes"
    assert path.parent == materials_dir


def test_receive_pdf_registers_ready_without_probe(monkeypatch, conn, materials_dir):
    probed = {"n": 0}

    def fake_probe(path):
        probed["n"] += 1
        return MediaProbe(0, 0, 0)

    monkeypatch.setattr(ingest, "probe_media", fake_probe)

    mid = ingest.receive_material(
        b"%PDF-1.4 fake", "paper.pdf",
        conn=conn, materials_dir=materials_dir,
    )

    row = repository.get_material(conn, mid)
    assert row["kind"] == "pdf"
    assert row["status"] == "ready"
    assert row["duration_ms"] is None
    assert probed["n"] == 0  # PDF 不做 ffprobe 探测


def test_receive_unsupported_extension_raises_and_does_not_register(conn, materials_dir):
    with pytest.raises(ParamError):
        ingest.receive_material(
            b"hello", "notes.txt",
            conn=conn, materials_dir=materials_dir,
        )
    assert repository.list_materials(conn) == []


def test_receive_corrupt_video_marks_failed_and_raises_readable_error(monkeypatch, conn, materials_dir):
    def fail(path):
        raise DataError("ffprobe 无法读取该文件（可能已损坏）", step="media", service="ffprobe")

    monkeypatch.setattr(ingest, "probe_media", fail)

    with pytest.raises(DataError) as exc:
        ingest.receive_material(
            b"broken", "broken.mp4",
            conn=conn, materials_dir=materials_dir,
        )

    assert "损坏" in str(exc.value)
    failed = repository.list_materials(conn, status="failed")
    assert len(failed) == 1
    assert failed[0]["kind"] == "video"
    # 失败的材料不应出现在默认清单里（默认排除 deleted，但 failed 应该还在）
    assert len(repository.list_materials(conn)) == 1


def test_transition_rejects_illegal_state_change(conn):
    """集中状态机：合法转换成功，非法转换抛 ParamError。"""
    mid = repository.create_material(conn, kind="video")

    assert repository.transition(conn, mid, "probing") is True
    assert repository.get_material(conn, mid)["status"] == "probing"

    # probing → done 非法（转换表里 probing 只有 ready / failed）
    with pytest.raises(ParamError):
        repository.transition(conn, mid, "done")
