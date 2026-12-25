"""VLM 分组理解——正常写描述、失败标缺画面、并发限流。"""

from __future__ import annotations

import tempfile
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from studypilot.config import LlmConfig
from studypilot.errors import NetworkError, ParamError
from studypilot.pipeline.video import describe as describe_module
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


def _cfg():
    return LlmConfig(
        base_url="http://test.local/v1",
        api_key="k",
        text_model="text-m",
        vlm_model="vlm-m",
    )


def _make_image(path):
    Image.new("RGB", (16, 16), (30, 60, 90)).save(path)


def _material(conn, tmpdir, n_groups=1, n_frames=3):
    mid = repository.create_material(conn, kind="video")
    for gi in range(n_groups):
        gid = repository.add_frame_group(
            conn, material_id=mid, group_index=gi, start_ms=gi * 10000, end_ms=(gi + 1) * 10000
        )
        for fi in range(n_frames):
            p = tmpdir / f"g{gi}_f{fi}.png"
            _make_image(p)
            repository.add_frame(
                conn, material_id=mid, ts_ms=gi * 10000 + fi * 4000,
                image_path=str(p), phash="x", group_id=gid,
            )
    return mid


class _FakeLLM:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = 0

    def invoke(self, messages, *, model=None, temperature=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.response


def _install(monkeypatch, fake):
    monkeypatch.setattr(describe_module, "LLMClient", lambda config: fake)
    return fake


def test_describe_writes_description(monkeypatch, tmpdir, conn):
    mid = _material(conn, tmpdir)
    fake = _install(monkeypatch, _FakeLLM(response="画面里是一块板书"))

    result = describe_module.describe_frame_groups(conn, mid, _cfg())

    assert result == describe_module.DescribeResult(1, 0)
    groups = repository.list_frame_groups(conn, mid)
    assert groups[0]["description"] == "画面里是一块板书"
    assert groups[0]["model"] == "vlm-m"
    assert fake.calls == 1


def test_describe_failure_marks_missing(monkeypatch, tmpdir, conn):
    mid = _material(conn, tmpdir)
    _install(monkeypatch, _FakeLLM(error=NetworkError("超时")))

    result = describe_module.describe_frame_groups(conn, mid, _cfg())

    assert result == describe_module.DescribeResult(0, 1)
    groups = repository.list_frame_groups(conn, mid)
    assert groups[0]["description"] == describe_module.MISSING_DESCRIPTION
    assert groups[0]["model"] is None


def test_describe_empty_group_marks_missing(monkeypatch, tmpdir, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_frame_group(conn, material_id=mid, group_index=0, start_ms=0, end_ms=1000)
    _install(monkeypatch, _FakeLLM(response="不该调用"))

    result = describe_module.describe_frame_groups(conn, mid, _cfg())

    assert result == describe_module.DescribeResult(0, 1)
    assert repository.list_frame_groups(conn, mid)[0]["description"] == describe_module.MISSING_DESCRIPTION


def test_describe_missing_frame_file_marks_missing(monkeypatch, tmpdir, conn):
    mid = repository.create_material(conn, kind="video")
    gid = repository.add_frame_group(conn, material_id=mid, group_index=0, start_ms=0, end_ms=1000)
    repository.add_frame(conn, material_id=mid, ts_ms=0, image_path=str(tmpdir / "gone.png"), phash="x", group_id=gid)
    _install(monkeypatch, _FakeLLM(response="不该调用"))

    result = describe_module.describe_frame_groups(conn, mid, _cfg())

    assert result == describe_module.DescribeResult(0, 1)
    assert repository.list_frame_groups(conn, mid)[0]["description"] == describe_module.MISSING_DESCRIPTION


def test_describe_no_groups(conn):
    mid = repository.create_material(conn, kind="video")
    assert describe_module.describe_frame_groups(conn, mid, _cfg()) == describe_module.DescribeResult(0, 0)


def test_describe_skips_already_described(monkeypatch, tmpdir, conn):
    mid = _material(conn, tmpdir)
    repository.update_frame_group(conn, 1, description="已有描述", model="vlm-m")
    fake = _install(monkeypatch, _FakeLLM(response="不该再调"))

    result = describe_module.describe_frame_groups(conn, mid, _cfg())

    assert result == describe_module.DescribeResult(0, 0)
    assert fake.calls == 0


def test_concurrency_respects_limit(monkeypatch, tmpdir, conn):
    mid = _material(conn, tmpdir, n_groups=2)
    _install(monkeypatch, _FakeLLM(response="描述"))
    captured = {}
    real_executor = ThreadPoolExecutor

    def fake_executor(max_workers, **kw):
        captured["max_workers"] = max_workers
        return real_executor(max_workers, **kw)

    monkeypatch.setattr(describe_module, "ThreadPoolExecutor", fake_executor)
    describe_module.describe_frame_groups(conn, mid, _cfg(), max_concurrency=3)
    assert captured["max_workers"] == 3


def _owned_material(conn, tmpdir, *, same_bounds=False):
    mid = repository.create_material(conn, kind="video")
    plan = [(0, 0, 16000, "first"), (1, 8000, 24000, "second")]
    if same_bounds:
        plan[1] = (1, 0, 16000, "second")
    repository.add_topic_segments(conn, mid, plan)
    paths = {}
    for index, _, _, _ in plan:
        group = []
        for fi in range(3):
            path = tmpdir / f"m{mid}_s{index}_f{fi}.png"
            Image.new("RGB", (16, 16), (40 + index * 120, fi * 60, 20)).save(path)
            group.append((8000 + fi * 1000, str(path), "x"))
        repository.store_segment_frames(conn, mid, index, [group])
        paths[index] = [Path(f[1]) for f in group]
    return mid, paths


class _RecordingLLM(_FakeLLM):
    def __init__(self):
        super().__init__(response="owned description")
        self.images = []

    def invoke(self, messages, **kwargs):
        images = [base64.b64decode(p["image_url"]["url"].split(",", 1)[1])
                  for p in messages[0]["content"] if p["type"] == "image_url"]
        self.images.append(images)
        return super().invoke(messages, **kwargs)


def _forbid_client(*args, **kwargs):
    raise AssertionError("model client must not be constructed")


def test_describe_overlapping_segments_only_sends_owned_images(monkeypatch, tmpdir, conn):
    mid, paths = _owned_material(conn, tmpdir)
    other, _ = _owned_material(conn, tmpdir)
    other_before = repository.list_frame_groups(conn, other)
    frames_before = repository.list_frames(conn, mid)
    fake = _install(monkeypatch, _RecordingLLM())
    second_before = repository.list_frame_groups(conn, mid, segment_index=1)

    result = describe_module.describe_frame_groups(conn, mid, _cfg(), segment_index=0)
    assert result == describe_module.DescribeResult(1, 0)
    assert fake.images == [[p.read_bytes() for p in paths[0]]]
    assert repository.list_frame_groups(conn, mid, segment_index=1) == second_before
    assert repository.list_frame_groups(conn, other) == other_before

    describe_module.describe_frame_groups(conn, mid, _cfg(), segment_index=1)
    assert fake.images[1] == [p.read_bytes() for p in paths[1]]
    assert fake.calls == 2
    assert repository.list_frames(conn, mid) == frames_before
    monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
    for index in (0, 1):
        assert describe_module.describe_frame_groups(
            conn, mid, _cfg(), segment_index=index,
        ) == describe_module.DescribeResult(0, 0)


def test_describe_legacy_range_resolves_plan_not_group_timestamps(monkeypatch, tmpdir, conn):
    mid, paths = _owned_material(conn, tmpdir)
    fake = _install(monkeypatch, _RecordingLLM())
    result = describe_module.describe_frame_groups(conn, mid, _cfg(), start_ms=0, end_ms=16000)
    assert result == describe_module.DescribeResult(1, 0)
    assert fake.images == [[p.read_bytes() for p in paths[0]]]
    assert repository.list_frame_groups(conn, mid, segment_index=1)[0]["description"] is None


@pytest.mark.parametrize("selection", [
    {"segment_index": 9}, {"start_ms": 0}, {"end_ms": 16000},
    {"start_ms": 0, "end_ms": 12000},
    {"segment_index": 1, "start_ms": 0, "end_ms": 16000},
])
def test_describe_bad_segment_selection_fails_before_model(monkeypatch, tmpdir, conn, selection):
    mid, _ = _owned_material(conn, tmpdir)
    before = repository.list_frame_groups(conn, mid)
    monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
    with pytest.raises(ParamError):
        describe_module.describe_frame_groups(conn, mid, _cfg(), **selection)
    assert repository.list_frame_groups(conn, mid) == before


def test_describe_identical_boundaries_need_explicit_segment(monkeypatch, tmpdir, conn):
    mid, paths = _owned_material(conn, tmpdir, same_bounds=True)
    monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
    with pytest.raises(ParamError):
        describe_module.describe_frame_groups(conn, mid, _cfg(), start_ms=0, end_ms=16000)
    fake = _install(monkeypatch, _RecordingLLM())
    result = describe_module.describe_frame_groups(
        conn, mid, _cfg(), segment_index=1, start_ms=0, end_ms=16000,
    )
    assert result == describe_module.DescribeResult(1, 0)
    assert fake.images == [[p.read_bytes() for p in paths[1]]]
    assert repository.list_frame_groups(conn, mid, segment_index=0)[0]["description"] is None


def test_describe_missing_result_is_reused_and_other_segment_untouched(monkeypatch, tmpdir, conn):
    mid, _ = _owned_material(conn, tmpdir)
    monkeypatch.setattr(describe_module, "call_with_retry", lambda fn, **kw: fn())
    fake = _install(monkeypatch, _FakeLLM(error=NetworkError("timeout")))
    result = describe_module.describe_frame_groups(conn, mid, _cfg(), segment_index=0)
    assert result == describe_module.DescribeResult(0, 1)
    assert fake.calls == 1
    group = repository.list_frame_groups(conn, mid, segment_index=0)[0]
    assert group["description"] == describe_module.MISSING_DESCRIPTION and group["model"] is None
    assert repository.list_frame_groups(conn, mid, segment_index=1)[0]["description"] is None
    monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
    assert describe_module.describe_frame_groups(
        conn, mid, _cfg(), segment_index=0,
    ) == describe_module.DescribeResult(0, 0)


def test_describe_owned_empty_segment_does_not_construct_model(monkeypatch, conn):
    mid = repository.create_material(conn, kind="video")
    repository.add_topic_segments(conn, mid, [(0, 0, 1000, "empty")])
    monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
    assert describe_module.describe_frame_groups(
        conn, mid, _cfg(), segment_index=0,
    ) == describe_module.DescribeResult(0, 0)


def test_describe_unknown_owner_is_not_guessed_but_full_material_still_works(monkeypatch, tmpdir, conn):
    mid, _ = _owned_material(conn, tmpdir)
    legacy = repository.add_frame_group(conn, material_id=mid, group_index=0, start_ms=8000, end_ms=10000)
    path = tmpdir / "legacy.png"
    _make_image(path)
    repository.add_frame(conn, material_id=mid, ts_ms=8000, image_path=str(path), phash="x", group_id=legacy)
    fake = _install(monkeypatch, _RecordingLLM())
    assert describe_module.describe_frame_groups(conn, mid, _cfg(), segment_index=0).described == 1
    assert next(g for g in repository.list_frame_groups(conn, mid) if g["id"] == legacy)["description"] is None
    assert describe_module.describe_frame_groups(conn, mid, _cfg()).described == 2
    assert fake.calls == 3


def test_describe_owned_results_survive_connection_reopen(monkeypatch, tmpdir):
    path = tmpdir / "describe.sqlite"
    conn = connect(path)
    init_schema(conn)
    mid, _ = _owned_material(conn, tmpdir)
    _install(monkeypatch, _FakeLLM(response="saved"))
    describe_module.describe_frame_groups(conn, mid, _cfg(), segment_index=0)
    before = repository.list_frame_groups(conn, mid)
    conn.close()
    reopened = connect(path)
    try:
        monkeypatch.setattr(describe_module, "LLMClient", _forbid_client)
        assert describe_module.describe_frame_groups(
            reopened, mid, _cfg(), segment_index=0,
        ) == describe_module.DescribeResult(0, 0)
        assert repository.list_frame_groups(reopened, mid) == before
    finally:
        reopened.close()
