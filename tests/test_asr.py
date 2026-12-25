"""ASR 单次调用封装——请求构造、结果解析、超时公式、错误重试。

只测外部行为：给定桩响应能正确解析出全文与时间戳段、超时按公式算、
网络类错误会重试。这里使用桩（audio.transcriptions.create），不发起真实服务请求。
"""

import httpx2
import openai
import pytest
import tempfile
from pathlib import Path
from openai.types.audio import TranscriptionVerbose

from studypilot.config import AsrConfig
from studypilot.errors import DataError, ParamError
from studypilot.pipeline.video import asr as asr_module
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda s: None)


@pytest.fixture
def tmpdir():
    """用 Python 自带的 tempfile，避开 pytest 临时目录在本机的权限问题。"""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _cfg():
    return AsrConfig(
        base_url="https://test.local/v1",
        api_key="k",
        model="asr-m",
        response_format="verbose_json",
    )


def _verbose(text="重写版全文", segments=None, duration=5.0):
    segs = segments if segments is not None else [
        {"id": 0, "seek": 0, "start": 0.0, "end": 2.5,
         "text": "你好重写", "refined_text": "你好，忠实。",
         "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
         "compression_ratio": 0.0, "no_speech_prob": 0.0},
        {"id": 1, "seek": 0, "start": 2.5, "end": 5.0,
         "text": "世界重写", "refined_text": "世界，忠实。",
         "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
         "compression_ratio": 0.0, "no_speech_prob": 0.0},
    ]
    return TranscriptionVerbose(text=text, segments=segs, duration=duration, language="zh")


class _FakeTranscriptions:
    def __init__(self, respond):
        self.calls = []
        self.respond = respond

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.respond(self.calls)


class _FakeClient:
    def __init__(self, respond):
        self.audio = type("Audio", (), {})()
        self.audio.transcriptions = _FakeTranscriptions(respond)


def _install_fake(monkeypatch, respond):
    fake = _FakeClient(respond)
    monkeypatch.setattr(asr_module.openai, "OpenAI", lambda **kw: fake)
    return fake


def test_transcribe_builds_request_and_parses(monkeypatch, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio-bytes")
    fake = _install_fake(monkeypatch, lambda calls: _verbose())

    result = asr_module.transcribe(audio, config=_cfg(), duration_s=120.0)

    assert result.text == "你好，忠实。世界，忠实。"
    assert [(s.start_ms, s.end_ms, s.text) for s in result.segments] == [
        (0, 2500, "你好，忠实。"),
        (2500, 5000, "世界，忠实。"),
    ]
    assert result.duration_ms == 5000
    assert result.elapsed_s >= 0
    call = fake.audio.transcriptions.calls[-1]
    assert call["model"] == "asr-m"
    assert call["response_format"] == "verbose_json"


def test_missing_segments_returns_empty(monkeypatch, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"x")
    _install_fake(monkeypatch, lambda calls: _verbose(segments=[]))

    result = asr_module.transcribe(audio, config=_cfg())
    assert result.text == ""
    assert result.segments == []


def test_segment_with_end_before_start_does_not_crash(monkeypatch, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"x")
    bad = TranscriptionVerbose(
        text="异常",
        segments=[{"id": 0, "seek": 0, "start": 3.0, "end": 1.0,
                   "text": "反了重写", "refined_text": "反了，忠实。",
                   "tokens": [], "temperature": 0.0, "avg_logprob": 0.0,
                   "compression_ratio": 0.0, "no_speech_prob": 0.0}],
        duration=3.0,
        language="zh",
    )
    _install_fake(monkeypatch, lambda calls: bad)

    result = asr_module.transcribe(audio, config=_cfg())
    assert result.segments[0].end_ms < result.segments[0].start_ms  # 原样保留，不崩溃
    assert result.segments[0].text == "反了，忠实。"


def test_timeout_formula():
    assert asr_module.timeout_for(None) == 120.0
    assert asr_module.timeout_for(0) == 120.0
    assert asr_module.timeout_for(120) == max(120.0, 120 * 0.35 + 60)  # 102 -> 下限 120
    assert asr_module.timeout_for(1200) == 1200 * 0.35 + 60  # 480


def test_network_error_retries_then_recovers(monkeypatch, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"x")
    state = {"n": 0}

    def flaky(calls):
        state["n"] += 1
        if state["n"] < 3:
            raise openai.APIConnectionError(
                message="boom",
                request=httpx2.Request("POST", "https://test.local/v1/audio/transcriptions"),
            )
        return _verbose()

    _install_fake(monkeypatch, flaky)
    result = asr_module.transcribe(audio, config=_cfg())
    assert result.text == "你好，忠实。世界，忠实。"
    assert state["n"] == 3


def test_bad_shape_raises_data_error():
    class BadResp:
        pass

    with pytest.raises(DataError):
        asr_module._parse(BadResp(), 1.0)


# ---- 切片规划 + 材料级转写编排 ----


@pytest.fixture
def conn():
    c = connect(":memory:")
    init_schema(c)
    yield c
    c.close()


def _ready_material(conn):
    mid = repository.create_material(conn, kind="video")
    conn.execute("UPDATE materials SET status='ready' WHERE id=?", (mid,))
    conn.commit()
    return mid


def _fake_transcribe_result():
    return asr_module.AsrResult(
        text="你好世界",
        segments=[
            asr_module.AsrSegment(start_ms=0, end_ms=500, text="你好"),
            asr_module.AsrSegment(start_ms=500, end_ms=1000, text="世界"),
        ],
        duration_ms=1000,
        elapsed_s=0.1,
    )


def test_plan_slices_short_audio_is_single_slice():
    assert asr_module.plan_slices([], 60_000, target_ms=1_200_000) == [(0, 60_000)]


def test_plan_slices_uses_silence_cuts():
    # 60 分钟，20 分钟目标，静音切点在 21/41 分钟
    cuts = [21 * 60_000, 41 * 60_000]
    assert asr_module.plan_slices(cuts, 60 * 60_000) == [
        (0, 21 * 60_000),
        (21 * 60_000, 41 * 60_000),
        (41 * 60_000, 60 * 60_000),
    ]


def test_plan_slices_falls_back_to_fixed_when_no_cuts():
    # 无静音切点 → 按时长硬切三段
    assert asr_module.plan_slices([], 60 * 60_000) == [
        (0, 20 * 60_000),
        (20 * 60_000, 40 * 60_000),
        (40 * 60_000, 60 * 60_000),
    ]


def test_transcribe_material_empty_audio_does_not_crash(conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"")
    mid = _ready_material(conn)
    result = asr_module.transcribe_material(
        audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=0,
    )
    assert result.total == 0
    assert repository.list_transcript_segments(conn, mid) == []


def test_transcribe_material_offsets_and_stores(monkeypatch, conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio")
    mid = _ready_material(conn)
    monkeypatch.setattr(asr_module, "detect_silence", lambda path: [])
    monkeypatch.setattr(asr_module, "extract_audio_clip", lambda audio, out, start, end: Path(out))
    monkeypatch.setattr(asr_module, "transcribe", lambda clip, *, config, duration_s: _fake_transcribe_result())

    result = asr_module.transcribe_material(
        audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=30_000,
    )

    assert result.total == 1  # 30 秒 < 20 分钟，单片
    assert result.completed == 1
    segs = repository.list_transcript_segments(conn, mid)
    starts = [s["start_ms"] for s in segs]
    ends = [s["end_ms"] for s in segs]
    assert starts == sorted(starts)  # 单调
    assert ends == sorted(ends)
    assert repository.get_material(conn, mid)["status"] == "done"


def test_transcribe_material_skips_completed_slices(monkeypatch, conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio")
    mid = _ready_material(conn)
    # 预先落库第 0 片范围内的 segment（模拟该片已完成）
    repository.add_transcript_segment(conn, material_id=mid, start_ms=0, end_ms=500, text="已有")
    calls = []
    monkeypatch.setattr(asr_module, "detect_silence", lambda path: [1_200_000])
    monkeypatch.setattr(asr_module, "extract_audio_clip", lambda audio, out, start, end: Path(out))

    def fake_transcribe(clip, *, config, duration_s):
        calls.append(str(clip))
        return _fake_transcribe_result()

    monkeypatch.setattr(asr_module, "transcribe", fake_transcribe)

    asr_module.transcribe_material(
        audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=2_400_000,
    )
    # 两片 [0,20min)、[20min,40min)：第 0 片已有 segment 被跳过，只转写第 1 片
    assert len(calls) == 1
    assert "clip_1200000" in calls[0]


def test_transcribe_material_reruns_only_failed_slice(monkeypatch, conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio")
    mid = _ready_material(conn)
    monkeypatch.setattr(asr_module, "detect_silence", lambda path: [1_200_000])
    monkeypatch.setattr(asr_module, "extract_audio_clip", lambda audio, out, start, end: Path(out))

    # 第 0 片成功、第 1 片失败
    calls = []

    def fake_transcribe(clip, *, config, duration_s):
        calls.append(str(clip))
        if "clip_1200000" in str(clip):
            raise DataError("该片失败", step="asr", service="语音转写")
        return _fake_transcribe_result()

    monkeypatch.setattr(asr_module, "transcribe", fake_transcribe)

    result = asr_module.transcribe_material(
        audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=2_400_000,
    )
    assert result.failed == 1
    assert result.completed == 1

    # 第 0 片成功落库，第 1 片失败未落库；材料停在 failed
    assert repository.get_material(conn, mid)["status"] == "failed"
    starts = [s["start_ms"] for s in repository.list_transcript_segments(conn, mid)]
    assert starts == [0, 500]  # 只有第 0 片的两个 segment（偏移后 0、500）

    # 重跑：第 0 片被跳过，只重跑第 1 片
    rerun_calls = []

    def rerun_transcribe(clip, *, config, duration_s):
        rerun_calls.append(str(clip))
        return _fake_transcribe_result()

    monkeypatch.setattr(asr_module, "transcribe", rerun_transcribe)
    # 重跑时材料是 failed，不手动置 ready——直接再调，验证 failed 入口能被接受
    asr_module.transcribe_material(
        audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=2_400_000,
    )
    # 第 0 片已完成被跳过，只重跑第 1 片
    assert len(rerun_calls) == 1
    assert "clip_1200000" in rerun_calls[0]
    # 重跑后材料 done，第 1 片 segments 以 1_200_000 偏移落库
    assert repository.get_material(conn, mid)["status"] == "done"
    starts = [s["start_ms"] for s in repository.list_transcript_segments(conn, mid)]
    assert 1_200_000 in starts


def test_transcribe_material_rejects_done(conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio")
    mid = _ready_material(conn)
    conn.execute("UPDATE materials SET status='done' WHERE id=?", (mid,))
    conn.commit()
    with pytest.raises(ParamError):
        asr_module.transcribe_material(
            audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=60_000,
        )


def test_transcribe_material_rejects_deleted(conn, tmpdir):
    audio = tmpdir / "a.mp3"
    audio.write_bytes(b"audio")
    mid = _ready_material(conn)
    conn.execute("UPDATE materials SET status='deleted' WHERE id=?", (mid,))
    conn.commit()
    with pytest.raises(ParamError):
        asr_module.transcribe_material(
            audio, config=_cfg(), conn=conn, material_id=mid, duration_ms=60_000,
        )
