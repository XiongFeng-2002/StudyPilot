"""段内抽帧 → dHash 去重 → 分组 → 落库。"""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
import random
from pathlib import Path

import pytest
from PIL import Image

from studypilot.errors import DataError, ParamError
from studypilot.pipeline.video import frames as frames_module
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture
def conn():
    c = connect(":memory:")
    init_schema(c)
    yield c
    c.close()


@pytest.fixture
def tmpdir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _mk(tmpdir, name="v.mp4"):
    p = tmpdir / name
    p.write_bytes(b"")
    return p


def _make_frame(path, seed):
    """生成一张确定性随机噪声灰度图，不同 seed 的图内容明显不同。"""
    rng = random.Random(seed)
    img = Image.new("L", (64, 64))
    px = img.load()
    for y in range(64):
        for x in range(64):
            px[x, y] = rng.randint(0, 255)
    img.save(path)
    return path


def _mock_frames(monkeypatch, paths):
    monkeypatch.setattr(frames_module, "extract_frames", lambda *a, **k: paths)


def _material(conn, start_ms, end_ms):
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, start_ms, end_ms, "test")])
    return mid


def test_dhash_stable_and_distinguishes(tmpdir):
    a = _make_frame(tmpdir / "a.png", 1)
    b = _make_frame(tmpdir / "b.png", 2)
    assert frames_module.dhash(a) == frames_module.dhash(a)
    assert frames_module.hamming(frames_module.dhash(a), frames_module.dhash(b)) > 0


def test_dedup_and_group_store(monkeypatch, tmpdir, conn):
    out = tmpdir / "frames"
    out.mkdir()
    f1 = _make_frame(out / "f1.png", 1)
    f2 = out / "f2.png"
    shutil.copy(f1, f2)  # 与 f1 相同画面
    f3 = _make_frame(out / "f3.png", 2)
    f4 = out / "f4.png"
    shutil.copy(f3, f4)  # 与 f3 相同画面
    _mock_frames(monkeypatch, [f1, f2, f3, f4])

    mid = _material(conn, 0, 16000)
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 16000, out)

    assert result == frames_module.SegmentFramesResult(2, 1, False)
    frames = repository.list_frames(conn, mid)
    groups = repository.list_frame_groups(conn, mid)
    assert len(frames) == 2
    assert len(groups) == 1
    assert all(f["group_id"] == groups[0]["id"] for f in frames)
    assert all(len(f["phash"]) == 16 for f in frames)


def test_group_sizes_in_range(monkeypatch, tmpdir, conn):
    out = tmpdir / "frames"
    out.mkdir()
    paths = [_make_frame(out / f"f{i}.png", i + 1) for i in range(12)]
    _mock_frames(monkeypatch, paths)

    mid = _material(conn, 0, 48000)
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 48000, out)

    groups = repository.list_frame_groups(conn, mid)
    assert result.group_count == len(groups) == 3
    for g in groups:
        n = len([f for f in repository.list_frames(conn, mid) if f["group_id"] == g["id"]])
        assert 3 <= n <= 5


def test_density_reduction(monkeypatch, tmpdir, conn):
    out = tmpdir / "frames"
    out.mkdir()
    paths = [_make_frame(out / f"f{i}.png", i + 1) for i in range(310)]
    _mock_frames(monkeypatch, paths)

    mid = _material(conn, 0, 1240000)
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 1240000, out)

    assert result.density_reduced is True
    assert result.frame_count == 300


def test_empty_interval_raises(tmpdir, conn):
    video = _mk(tmpdir, "v.mp4")
    mid = _material(conn, 0, 1000)
    with pytest.raises(ParamError):
        frames_module.extract_frames_for_segment(video, conn, mid, 1000, 500, tmpdir / "out")


def test_short_interval_zero_frames(monkeypatch, tmpdir, conn):
    video = _mk(tmpdir, "v.mp4")
    mid = _material(conn, 0, 1000)
    _mock_frames(monkeypatch, [])
    result = frames_module.extract_frames_for_segment(video, conn, mid, 0, 1000, tmpdir / "out")
    assert result == frames_module.SegmentFramesResult(0, 0, False)


def test_deterministic(monkeypatch, tmpdir, conn):
    out = tmpdir / "frames"
    out.mkdir()
    f1 = _make_frame(out / "f1.png", 1)
    f3 = _make_frame(out / "f3.png", 2)
    _mock_frames(monkeypatch, [f1, f3])

    mid1 = _material(conn, 0, 8000)
    mid2 = _material(conn, 0, 8000)
    r1 = frames_module.extract_frames_for_segment("v.mp4", conn, mid1, 0, 8000, out)
    r2 = frames_module.extract_frames_for_segment("v.mp4", conn, mid2, 0, 8000, out)

    assert r1 == r2
    ts1 = [f["ts_ms"] for f in repository.list_frames(conn, mid1)]
    ts2 = [f["ts_ms"] for f in repository.list_frames(conn, mid2)]
    assert ts1 == ts2


def _paths(monkeypatch, tmpdir, n=8):
    paths = [_make_frame(tmpdir / f"frame_{i}.png", i + 1) for i in range(n)]
    _mock_frames(monkeypatch, paths)
    return paths


def test_repeat_reuses_ids_and_descriptions(monkeypatch, tmpdir, conn):
    _paths(monkeypatch, tmpdir)
    mid = _material(conn, 0, 32000)
    first = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    for g in repository.list_frame_groups(conn, mid):
        repository.update_frame_group(conn, g["id"], description="saved description", model="saved model")
    saved_groups = repository.list_frame_groups(conn, mid)
    saved_frames = repository.list_frames(conn, mid)
    second = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir, segment_index=0)
    assert first == second == frames_module.SegmentFramesResult(8, 2, False)
    assert repository.list_frame_groups(conn, mid) == saved_groups
    assert repository.list_frames(conn, mid) == saved_frames


@pytest.mark.parametrize("table,condition", [
    ("frames", "NEW.ts_ms = 4000"),
    ("frame_groups", "NEW.group_index = 1"),
])
def test_interrupted_batch_rolls_back_and_retries(monkeypatch, tmpdir, conn, table, condition):
    _paths(monkeypatch, tmpdir)
    mid = _material(conn, 0, 32000)
    conn.execute(f"""
        CREATE TEMP TRIGGER interrupt_frames BEFORE INSERT ON {table}
        WHEN {condition}
        BEGIN SELECT RAISE(ABORT, 'injected interruption'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="injected interruption"):
        frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    assert repository.list_frames(conn, mid) == []
    assert repository.list_frame_groups(conn, mid) == []
    conn.execute("DROP TRIGGER interrupt_frames")
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    assert result == frames_module.SegmentFramesResult(8, 2, False)
    assert len(repository.list_frames(conn, mid)) == 8
    assert len(repository.list_frame_groups(conn, mid)) == 2


@pytest.mark.parametrize("damage", ["frame", "group", "hash", "extra"])
def test_partial_unit_is_repaired_and_complete_groups_are_preserved(monkeypatch, tmpdir, conn, damage):
    _paths(monkeypatch, tmpdir)
    mid = _material(conn, 0, 32000)
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    groups = repository.list_frame_groups(conn, mid)
    first_group = groups[0]
    repository.update_frame_group(conn, first_group["id"], description="keep this", model="saved model")
    preserved = repository.list_frame_groups(conn, mid)[0]
    preserved_frames = [f for f in repository.list_frames(conn, mid) if f["group_id"] == first_group["id"]]
    if damage == "frame":
        conn.execute("DELETE FROM frames WHERE id = (SELECT MAX(id) FROM frames)")
    elif damage == "group":
        conn.execute("DELETE FROM frames WHERE group_id = ?", (groups[1]["id"],))
        conn.execute("DELETE FROM frame_groups WHERE id = ?", (groups[1]["id"],))
    elif damage == "hash":
        conn.execute("UPDATE frames SET phash = 'wrong' WHERE id = (SELECT MAX(id) FROM frames)")
    else:
        gid = repository.add_frame_group(conn, material_id=mid, segment_index=0, group_index=2)
        repository.add_frame(conn, material_id=mid, ts_ms=30000, group_id=gid)
    conn.commit()
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    assert result == frames_module.SegmentFramesResult(8, 2, False)
    assert len(repository.list_frames(conn, mid)) == 8
    assert len(repository.list_frame_groups(conn, mid)) == 2
    assert repository.list_frame_groups(conn, mid)[0] == preserved
    assert [f for f in repository.list_frames(conn, mid) if f["group_id"] == first_group["id"]] == preserved_frames


def test_interrupted_repair_preserves_existing_unit(monkeypatch, tmpdir, conn):
    _paths(monkeypatch, tmpdir)
    mid = _material(conn, 0, 32000)
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    conn.execute("DELETE FROM frames WHERE id = (SELECT MAX(id) FROM frames)")
    conn.commit()
    before_frames = repository.list_frames(conn, mid)
    before_groups = repository.list_frame_groups(conn, mid)
    conn.execute("""
        CREATE TEMP TRIGGER interrupt_repair BEFORE INSERT ON frames
        WHEN NEW.ts_ms = 24000
        BEGIN SELECT RAISE(ABORT, 'injected repair interruption'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="injected repair interruption"):
        frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    assert repository.list_frames(conn, mid) == before_frames
    assert repository.list_frame_groups(conn, mid) == before_groups


def test_overlapping_segments_do_not_share_groups(monkeypatch, tmpdir, conn):
    _paths(monkeypatch, tmpdir, 3)
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 12000, "first"), (1, 2000, 14000, "second")])
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 12000, tmpdir, segment_index=0)
    saved = repository.list_frame_groups(conn, mid, segment_index=0)
    saved_frames = repository.list_frames(conn, mid, segment_index=0)
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 2000, 14000, tmpdir, segment_index=1)
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 12000, tmpdir, segment_index=0)
    assert repository.list_frame_groups(conn, mid, segment_index=0) == saved
    assert repository.list_frames(conn, mid, segment_index=0) == saved_frames
    assert len(repository.list_frame_groups(conn, mid)) == 2
    assert len(repository.list_frames(conn, mid)) == 6
    assert {g["segment_index"] for g in repository.list_frame_groups(conn, mid)} == {0, 1}


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["forward", "reverse"])
def test_short_two_topic_ranges_keep_separate_groups_and_cache_paths(monkeypatch, tmpdir, conn, order):
    # 新计划的真实边界；图片与候选数量为单元测试桩，不代表 ffmpeg 产出。
    plan = [(0, 0, 53480, "第一回合"), (1, 43400, 124920, "第二回合")]
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, plan)
    candidates = {}
    for index, start, end, _ in plan:
        directory = tmpdir / f"candidates_{index}"
        directory.mkdir()
        candidates[(start, end)] = [_make_frame(directory / f"frame_{i}.png", i + 1)
                                    for i in range(13 if index == 0 else 20)]
    calls = []

    def extract(video, out_dir, start_ms, end_ms, interval_s):
        assert video == "short.mp4" and interval_s == 4
        calls.append((Path(out_dir), start_ms, end_ms))
        return candidates[(start_ms, end_ms)]

    monkeypatch.setattr(frames_module, "extract_frames", extract)
    results = {}
    for index in order:
        _, start, end, _ = plan[index]
        results[index] = frames_module.extract_frames_for_segment(
            "short.mp4", conn, mid, start, end, tmpdir / "cache", segment_index=index)
    assert results == {0: frames_module.SegmentFramesResult(13, 3, False),
                       1: frames_module.SegmentFramesResult(20, 4, False)}
    assert {p for p, _, _ in calls} == {
        tmpdir / "cache" / f"material_{mid}" / f"segment_{index}_4s" for index in (0, 1)}
    owners = []
    for index, start, end, _ in plan:
        groups = repository.list_frame_groups(conn, mid, segment_index=index)
        frames = repository.list_frames(conn, mid, segment_index=index)
        ids = {g["id"] for g in groups}
        owners.append(ids)
        assert all(g["material_id"] == mid and g["segment_index"] == index for g in groups)
        assert all(f["group_id"] in ids and start <= f["ts_ms"] < end for f in frames)
        assert all(3 <= sum(f["group_id"] == g["id"] for f in frames) <= 5 for g in groups)
        for group in groups:
            repository.update_frame_group(conn, group["id"], description=f"saved segment {index}", model="stub")
    assert owners[0].isdisjoint(owners[1])
    before = repository.list_frames(conn, mid), repository.list_frame_groups(conn, mid)
    for index in reversed(order):
        _, start, end, _ = plan[index]
        assert frames_module.extract_frames_for_segment(
            "short.mp4", conn, mid, start, end, tmpdir / "cache", segment_index=index) == results[index]
        assert (repository.list_frames(conn, mid), repository.list_frame_groups(conn, mid)) == before


def test_plan_survives_reopen(monkeypatch, tmpdir):
    _paths(monkeypatch, tmpdir)
    path = tmpdir / "frames.sqlite"
    conn = connect(path)
    init_schema(conn)
    mid = _material(conn, 0, 32000)
    first = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    saved_frames = repository.list_frames(conn, mid)
    saved_groups = repository.list_frame_groups(conn, mid)
    conn.close()
    reopened = connect(path)
    try:
        assert frames_module.extract_frames_for_segment("v.mp4", reopened, mid, 0, 32000, tmpdir) == first
        assert repository.list_frames(reopened, mid) == saved_frames
        assert repository.list_frame_groups(reopened, mid) == saved_groups
    finally:
        reopened.close()


def test_legacy_ownership_is_not_guessed(monkeypatch, tmpdir, conn):
    mid = _material(conn, 0, 32000)
    gid = repository.add_frame_group(conn, material_id=mid, group_index=0, start_ms=0, end_ms=8000,
                                    description="old description")
    repository.add_frame(conn, material_id=mid, ts_ms=0, group_id=gid)
    before_groups = repository.list_frame_groups(conn, mid)
    before_frames = repository.list_frames(conn, mid)

    def forbidden_extract(*args, **kwargs):
        raise AssertionError("legacy products must not be overwritten")

    monkeypatch.setattr(frames_module, "extract_frames", forbidden_extract)
    with pytest.raises(DataError, match="主动重做"):
        frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    assert repository.list_frame_groups(conn, mid) == before_groups
    assert repository.list_frames(conn, mid) == before_frames


@pytest.mark.parametrize("index,end_ms", [(1, 32000), (0, 31000)])
def test_wrong_segment_or_bounds_are_rejected(tmpdir, conn, index, end_ms):
    mid = _material(conn, 0, 32000)
    with pytest.raises(ParamError, match="原分段计划"):
        frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, end_ms, tmpdir, segment_index=index)
    assert repository.list_frames(conn, mid) == []
    assert repository.list_frame_groups(conn, mid) == []


def test_zero_frames_can_be_repeated(monkeypatch, tmpdir, conn):
    _mock_frames(monkeypatch, [])
    mid = _material(conn, 0, 1000)
    for _ in range(2):
        assert frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 1000, tmpdir) == (
            frames_module.SegmentFramesResult(0, 0, False)
        )
    assert repository.list_frame_groups(conn, mid) == []
    assert repository.list_frames(conn, mid) == []


def test_only_timestamps_inside_segment_are_saved(monkeypatch, tmpdir, conn):
    _paths(monkeypatch, tmpdir, 4)
    mid = _material(conn, 0, 8000)
    result = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 8000, tmpdir)
    assert result.frame_count == 2
    assert [f["ts_ms"] for f in repository.list_frames(conn, mid)] == [0, 4000]


def test_recreated_cache_updates_paths_without_losing_descriptions(monkeypatch, tmpdir, conn):
    paths = _paths(monkeypatch, tmpdir)
    mid = _material(conn, 0, 32000)
    first = frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, tmpdir)
    for g in repository.list_frame_groups(conn, mid):
        repository.update_frame_group(conn, g["id"], description="keep description", model="saved model")
    before_groups = repository.list_frame_groups(conn, mid)
    before_ids = [f["id"] for f in repository.list_frames(conn, mid)]
    new_dir = tmpdir / "recreated"
    new_dir.mkdir()
    replacements = []
    for p in paths:
        new_path = new_dir / p.name
        shutil.copy(p, new_path)
        replacements.append(new_path)
    _mock_frames(monkeypatch, replacements)
    assert frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 32000, new_dir) == first
    assert repository.list_frame_groups(conn, mid) == before_groups
    saved = repository.list_frames(conn, mid)
    assert [f["id"] for f in saved] == before_ids
    assert [f["image_path"] for f in saved] == [str(p) for p in replacements]


def test_interruption_does_not_change_another_segment(monkeypatch, tmpdir, conn):
    _paths(monkeypatch, tmpdir, 3)
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 12000, "first"), (1, 2000, 14000, "second")])
    frames_module.extract_frames_for_segment("v.mp4", conn, mid, 0, 12000, tmpdir, segment_index=0)
    before_groups = repository.list_frame_groups(conn, mid)
    before_frames = repository.list_frames(conn, mid)
    conn.execute("""
        CREATE TEMP TRIGGER interrupt_other BEFORE INSERT ON frames
        WHEN NEW.ts_ms = 6000
        BEGIN SELECT RAISE(ABORT, 'injected interruption'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="injected interruption"):
        frames_module.extract_frames_for_segment("v.mp4", conn, mid, 2000, 14000, tmpdir, segment_index=1)
    assert repository.list_frame_groups(conn, mid) == before_groups
    assert repository.list_frames(conn, mid) == before_frames


def test_concurrent_submissions_do_not_duplicate_records(tmpdir):
    from concurrent.futures import ThreadPoolExecutor

    path = tmpdir / "concurrent.sqlite"
    conn = connect(path)
    init_schema(conn)
    mid = _material(conn, 0, 32000)
    conn.close()
    groups = [[(i * 4000, str(tmpdir / f"frame_{i}.png"), f"{i:016x}") for i in range(4)],
              [(i * 4000, str(tmpdir / f"frame_{i}.png"), f"{i:016x}") for i in range(4, 8)]]

    def submit(_):
        connection = connect(path)
        try:
            repository.store_segment_frames(connection, mid, 0, groups)
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(submit, range(2)))
    reopened = connect(path)
    try:
        assert len(repository.list_frame_groups(reopened, mid)) == 2
        assert len(repository.list_frames(reopened, mid)) == 8
    finally:
        reopened.close()
