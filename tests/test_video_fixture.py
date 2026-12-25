"""Fixture reuse must not mutate its baseline or invoke ffmpeg."""

import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile

import pytest

from scripts.video_fixture import VideoFixture, _sha


@pytest.fixture
def tmpdir():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory)


@pytest.fixture
def fixture_files(tmpdir):
    video = tmpdir / "video.mp4"
    image = tmpdir / "frame_00001.png"
    database = tmpdir / "fixture.sqlite"
    video.write_bytes(b"video")
    image.write_bytes(b"image")
    conn = sqlite3.connect(database)
    conn.execute("CREATE TABLE frame_groups (description TEXT, model TEXT)")
    conn.execute("INSERT INTO frame_groups VALUES ('accepted stub', 'stub')")
    conn.commit()
    conn.close()
    manifest = tmpdir / "fixture-manifest.json"
    manifest.write_text(json.dumps({
        "database": database.name, "database_sha256": _sha(database),
        "materials": [{"video": str(video), "source_sha256": _sha(video),
                       "segments": [{"start_ms": 0, "end_ms": 8000, "interval_s": 4,
                                     "candidates": [{"path": image.name, "sha256": _sha(image)}]}]}],
    }), encoding="utf-8")
    return manifest, video, image, database


def test_fixture_returns_only_manifest_frames_without_ffmpeg(fixture_files, monkeypatch, tmpdir):
    manifest, video, image, _ = fixture_files

    def forbid(*args, **kwargs):
        raise AssertionError("ffmpeg must not be invoked")

    monkeypatch.setattr(subprocess, "run", forbid)
    (tmpdir / "frame_00002.png").write_bytes(b"stale")
    fixture = VideoFixture(manifest)
    assert fixture.extract_frames(video, tmpdir / "unused", 0, 8000) == [image]
    with pytest.raises(ValueError):
        fixture.extract_frames(video, tmpdir / "unused", 0, 4000)
    with pytest.raises(ValueError):
        fixture.extract_frames(video, tmpdir / "unused", 0, 8000, 3)


def test_fixture_database_copy_can_clear_stub_without_changing_baseline(fixture_files, tmpdir):
    manifest, _, image, database = fixture_files
    baseline = _sha(database), _sha(image)
    fixture = VideoFixture(manifest)
    target = fixture.copy_database(tmpdir / "work.sqlite", clear_descriptions=True)
    copy = sqlite3.connect(target)
    assert copy.execute("SELECT * FROM frame_groups").fetchall() == [(None, None)]
    copy.close()
    assert (_sha(database), _sha(image)) == baseline
    with pytest.raises(FileExistsError):
        fixture.copy_database(target)
    assert VideoFixture(manifest).database == database


@pytest.mark.parametrize("index", [1, 2, 3])
def test_changed_fixture_is_rejected(fixture_files, index):
    path = fixture_files[index]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Fixture changed"):
        VideoFixture(fixture_files[0])
