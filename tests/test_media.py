"""ffmpeg 封装——命令构造、静音解析、错误处理。"""

import subprocess
import shutil
import tempfile
from pathlib import Path

import pytest
from PIL import Image

from studypilot.errors import DataError, ParamError
from studypilot.pipeline.video import media


@pytest.fixture
def tmpdir():
    """用 Python 自带的 tempfile，避开 pytest 临时目录在本机的权限问题。"""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _fake_proc(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def _mk(tmpdir, name="v.mp4"):
    p = tmpdir / name
    p.write_bytes(b"")
    return p


def test_extract_audio_builds_expected_command(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out = tmpdir / "a.mp3"
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        return _fake_proc()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    media.extract_audio(video, out)
    assert captured["cmd"] == [
        "ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out),
    ]


def test_extract_frames_rejects_bad_interval(tmpdir):
    video = _mk(tmpdir)
    with pytest.raises(ParamError):
        media.extract_frames(video, tmpdir / "f", 1000, 500)
    with pytest.raises(ParamError):
        media.extract_frames(video, tmpdir / "f", 0, 1000, interval_s=0)


def test_extract_frames_returns_sorted_files(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out_dir = tmpdir / "frames"

    def fake_run(cmd, **kw):
        staging = Path(cmd[-1]).parent
        assert staging.parent == out_dir
        assert staging.name.startswith(".extract-")
        (staging / "frame_00002.png").write_bytes(b"second")
        (staging / "frame_00001.png").write_bytes(b"first")
        return _fake_proc()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    frames = media.extract_frames(video, out_dir, 0, 4000, interval_s=2)
    assert [f.name for f in frames] == ["frame_00001.png", "frame_00002.png"]
    assert all(f.parent == out_dir and f.exists() for f in frames)
    assert not list(out_dir.glob(".extract-*"))


def test_extract_frames_limits_input_before_fps(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        return _fake_proc()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    assert media.extract_frames(video, tmpdir / "frames", 6000, 10000) == []
    cmd = captured["cmd"]
    assert cmd[:-1] == [
        "ffmpeg", "-y", "-ss", "6.000", "-t", "4.000",
        "-i", str(video), "-vf", "fps=1/4",
    ]


def test_extract_frames_zero_output_ignores_old_cache(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out = tmpdir / "frames"
    out.mkdir()
    old = out / "frame_00001.png"
    old.write_bytes(b"old")
    monkeypatch.setattr(media.subprocess, "run", lambda *a, **k: _fake_proc())
    assert media.extract_frames(video, out, 0, 1000) == []
    assert old.read_bytes() == b"old"
    assert not list(out.glob(".extract-*"))


def test_extract_frames_shorter_retry_returns_only_new_files(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out = tmpdir / "frames"
    out.mkdir()
    (out / "frame_00001.png").write_bytes(b"old first")
    extra = out / "frame_00002.png"
    extra.write_bytes(b"old extra")

    def fake_run(cmd, **kw):
        (Path(cmd[-1]).parent / "frame_00001.png").write_bytes(b"new")
        return _fake_proc()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    frames = media.extract_frames(video, out, 0, 4000)
    assert frames == [out / "frame_00001.png"]
    assert frames[0].read_bytes() == b"new"
    assert extra.read_bytes() == b"old extra"


def test_extract_frames_failure_keeps_cache_and_cleans_staging(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out = tmpdir / "frames"
    out.mkdir()
    old = out / "frame_00001.png"
    old.write_bytes(b"old")

    def fake_run(cmd, **kw):
        (Path(cmd[-1]).parent / "frame_00001.png").write_bytes(b"partial")
        return _fake_proc(stderr="broken video", returncode=1)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    with pytest.raises(DataError):
        media.extract_frames(video, out, 0, 4000)
    assert old.read_bytes() == b"old"
    assert not list(out.glob(".extract-*"))


def test_extract_frames_each_attempt_has_fresh_staging(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    out = tmpdir / "frames"
    out.mkdir()
    abandoned = out / ".extract-abandoned"
    abandoned.mkdir()
    (abandoned / "frame_00001.png").write_bytes(b"abandoned")
    attempts = []

    def fake_run(cmd, **kw):
        staging = Path(cmd[-1]).parent
        assert not list(staging.iterdir())
        attempts.append(staging)
        return _fake_proc()

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    assert media.extract_frames(video, out, 0, 4000) == []
    assert media.extract_frames(video, out, 0, 4000) == []
    assert attempts[0] != attempts[1]
    assert all(not p.exists() for p in attempts)
    assert abandoned.exists()


@pytest.fixture
def color_video(tmpdir):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is required for real frame boundary checks")
    video = tmpdir / "colors.mp4"
    media._run([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=4:d=1",
        "-f", "lavfi", "-i", "color=c=blue:s=64x64:r=4:d=4",
        "-f", "lavfi", "-i", "color=c=green:s=64x64:r=4:d=3",
        "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
        "-map", "[v]", "-pix_fmt", "yuv420p", str(video),
    ])
    return video


@pytest.mark.parametrize("interval_s", [1, 4])
def test_extract_frames_real_short_interval_never_uses_later_color(
    color_video, tmpdir, interval_s,
):
    out = tmpdir / "frames"
    out.mkdir()
    Image.new("RGB", (64, 64), "blue").save(out / "frame_00001.png")
    paths = media.extract_frames(color_video, out, 0, 1000, interval_s)
    if interval_s == 1:
        assert len(paths) == 1
    for path in paths:
        with Image.open(path) as img:
            r, g, b = img.convert("RGB").getpixel((32, 32))
        assert r > 200 and g < 30 and b < 30
    assert not list(out.glob(".extract-*"))


def test_extract_frames_real_nonzero_start_respects_both_boundaries(color_video, tmpdir):
    paths = media.extract_frames(color_video, tmpdir / "frames", 1000, 5000, 4)
    assert len(paths) == 1
    with Image.open(paths[0]) as img:
        r, g, b = img.convert("RGB").getpixel((32, 32))
    assert b > 200 and r < 30 and g < 30


def test_detect_silence_returns_midpoints(monkeypatch, tmpdir):
    audio = _mk(tmpdir, "a.mp3")
    stderr = (
        "[silencedetect @ 0x1] silence_start: 2.0\n"
        "[silencedetect @ 0x1] silence_end: 3.5 | silence_duration: 1.5\n"
        "[silencedetect @ 0x1] silence_start: 10.0\n"
        "[silencedetect @ 0x1] silence_end: 11.0 | silence_duration: 1.0\n"
    )
    monkeypatch.setattr(media.subprocess, "run", lambda *a, **k: _fake_proc(stderr=stderr))
    assert media.detect_silence(audio) == [2750, 10500]


def test_detect_silence_no_silence_returns_empty(monkeypatch, tmpdir):
    audio = _mk(tmpdir, "a.mp3")
    monkeypatch.setattr(media.subprocess, "run", lambda *a, **k: _fake_proc(stderr=""))
    assert media.detect_silence(audio) == []


def test_missing_file_raises(tmpdir):
    with pytest.raises(ParamError):
        media.extract_audio(tmpdir / "nope.mp4", tmpdir / "a.mp3")


def test_ffmpeg_failure_raises_data_error(monkeypatch, tmpdir):
    video = _mk(tmpdir)
    monkeypatch.setattr(
        media.subprocess, "run",
        lambda *a, **k: _fake_proc(stderr="Invalid data", returncode=1),
    )
    with pytest.raises(DataError):
        media.extract_audio(video, tmpdir / "a.mp3")
