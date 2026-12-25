"""保留模型话题边界、序号查表、时长参考、重叠和等分降级。"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from studypilot.config import LlmConfig
from studypilot.errors import DataError, NetworkError, ParamError
from studypilot.net.retry import FallbackLog
from studypilot.pipeline.video import segment as seg_module
from studypilot.storage import repository
from studypilot.storage.db import connect, init_schema


@pytest.fixture
def conn():
    c = connect(":memory:")
    init_schema(c)
    yield c
    c.close()


@pytest.fixture
def db_path():
    with tempfile.TemporaryDirectory() as directory:
        yield Path(directory) / "segment.sqlite"


def _cfg():
    return LlmConfig(
        base_url="http://test.local/v1",
        api_key="k",
        text_model="text-m",
        vlm_model="vlm-m",
    )


class _FakeLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0
        self.messages = []

    def invoke(self, messages, *, model=None, temperature=None):
        self.calls += 1
        self.messages.append(messages)
        return self.response


class _RaisingLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages, *, model=None, temperature=None):
        self.calls += 1
        raise NetworkError("超时", step="segment", service="模型服务")


class _ParamErrorLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages, *, model=None, temperature=None):
        self.calls += 1
        raise ParamError("模型不存在", step="segment", service="模型服务")


def _install(monkeypatch, fake):
    monkeypatch.setattr(seg_module, "LLMClient", lambda config: fake)
    return fake


def _material(conn, spans):
    mid = repository.create_material(conn, kind="video")
    for start, end, text in spans:
        repository.add_transcript_segment(conn, material_id=mid, start_ms=start, end_ms=end, text=text)
    return mid


def test_segment_flow_and_lookup(monkeypatch, conn):
    # 三段各 3 分钟：0-180000, 180000-360000, 360000-540000
    mid = _material(conn, [(0, 180000, "甲"), (180000, 360000, "乙"), (360000, 540000, "丙")])
    fake = _install(
        monkeypatch,
        _FakeLLM(
            '[{"start_seg_index": 0, "end_seg_index": 1, "topic": "甲乙"}, '
            '{"start_seg_index": 2, "end_seg_index": 2, "topic": "丙"}]'
        ),
    )

    result = seg_module.segment_material(conn, mid, _cfg())

    assert result.degraded is False
    assert [(s.start_ms, s.end_ms, s.topic) for s in result.segments] == [
        (0, 365000, "甲乙"),
        (355000, 540000, "丙"),
    ]
    # 时间只用于分段参考；模型仍按原序号指认，定位由代码查表。
    assert fake.calls >= 1
    prompt = fake.messages[0][0]["content"]
    assert "[0] 甲（时间范围：0-180000毫秒）" in prompt
    assert "[2] 丙（时间范围：360000-540000毫秒）" in prompt
    assert "不是最短时长" in prompt and "即使不足 2 分钟也可独立成段" in prompt
    assert "同一连贯话题的短片段尽量合在一起" in prompt
    assert "输出仍只引用序号，不自行生成时间戳" in prompt


@pytest.mark.parametrize("heading,expected", [
    ("示例一（同一话题的讲解、演示与练习）：", [(0, 2)]),
    ("示例二（明确转向另一项教学目标）：", [(0, 1), (2, 2)]),
])
def test_instructional_examples_have_valid_complete_index_outputs(heading, expected):
    prompt = seg_module._PROMPT_TEMPLATE.format(transcript="[0] 当前材料（时间范围：0-1000毫秒）")
    example = prompt.split(heading + "\n", 1)[1].split("\n\n", 1)[0]
    lines = example.splitlines()
    assert [line.split("]", 1)[0] for line in lines[:-1]] == ["[0", "[1", "[2"]
    output = lines[-1].removeprefix("→ ")
    parsed = seg_module._parse_segments(output, 3)
    assert parsed is not None and [(start, end) for start, end, _ in parsed] == expected
    assert all(type(value[key]) is int for value in json.loads(output)
               for key in ("start_seg_index", "end_seg_index"))
    assert prompt.endswith("转写：\n[0] 当前材料（时间范围：0-1000毫秒）\n")


def test_instructional_examples_do_not_include_specific_material_entities(monkeypatch, conn):
    mid = _material(conn, [(0, 20000, "独立教学材料")])
    fake = _install(monkeypatch, _FakeLLM('[{"start_seg_index":0,"end_seg_index":0,"topic":"教学"}]'))
    result = seg_module.segment_material(conn, mid, _cfg())
    assert not result.degraded and fake.calls == 1
    prompt = fake.messages[0][0]["content"]
    assert "以下是两个独立示例" in prompt and "不限定实际输入的段数" in prompt
    assert not any(name in prompt for name in ("示例实体甲", "示例实体乙", "示例实体丙", "示例实体丁", "示例实体戊", "示例实体己"))
    assert prompt.endswith("转写：\n[0] 独立教学材料（时间范围：0-20000毫秒）\n")


def test_segment_illegal_output_falls_back(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "甲"), (180000, 360000, "乙"), (360000, 540000, "丙")])
    fake = _install(monkeypatch, _FakeLLM("这不是 JSON"))
    log = FallbackLog()

    result = seg_module.segment_material(conn, mid, _cfg(), fallback_log=log)

    assert result.degraded is True
    assert fake.calls == 2  # 非法输出重试一次
    assert len(log) == 1 and "等分" in log.entries()[0].detail


def test_segment_out_of_range_falls_back(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "甲"), (180000, 360000, "乙")])
    _install(monkeypatch, _FakeLLM('[{"start_seg_index": 0, "end_seg_index": 5, "topic": "越界"}]'))

    result = seg_module.segment_material(conn, mid, _cfg())

    assert result.degraded is True


def test_segment_timeout_falls_back(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "甲"), (180000, 360000, "乙")])
    _install(monkeypatch, _RaisingLLM())

    result = seg_module.segment_material(conn, mid, _cfg())

    assert result.degraded is True


def test_segment_param_error_raises_not_fallback(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "甲"), (180000, 360000, "乙")])
    fake = _install(monkeypatch, _ParamErrorLLM())

    with pytest.raises(ParamError):
        seg_module.segment_material(conn, mid, _cfg())
    assert fake.calls == 1  # 参数错误不重试、不降级


def test_single_segment_not_split(monkeypatch, conn):
    mid = _material(conn, [(0, 100000, "甲")])
    _install(monkeypatch, _FakeLLM('[{"start_seg_index": 0, "end_seg_index": 0, "topic": "甲"}]'))

    result = seg_module.segment_material(conn, mid, _cfg())

    assert result.degraded is False
    assert len(result.segments) == 1
    assert result.segments[0] == seg_module.TopicSegment(0, 100000, "甲")


def test_short_middle_topic_is_not_merged_by_duration(monkeypatch, conn):
    # 中间话题只有一分钟，但合法模型边界不能被时长规则抹掉。
    mid = _material(conn, [(0, 180000, "甲"), (180000, 240000, "乙"), (240000, 420000, "丙")])
    _install(
        monkeypatch,
        _FakeLLM(
            '[{"start_seg_index": 0, "end_seg_index": 0, "topic": "甲"}, '
            '{"start_seg_index": 1, "end_seg_index": 1, "topic": "乙"}, '
            '{"start_seg_index": 2, "end_seg_index": 2, "topic": "丙"}]'
        ),
    )

    result = seg_module.segment_material(conn, mid, _cfg())

    assert [(s.start_ms, s.end_ms, s.topic) for s in result.segments] == [
        (0, 185000, "甲"),
        (175000, 245000, "乙"),
        (235000, 420000, "丙"),
    ]


def test_short_distinct_topics_survive_reopen(monkeypatch, db_path):
    conn = connect(db_path)
    init_schema(conn)
    try:
        mid = _material(conn, [
            (0, 24280, "样点甲观测开始"), (24200, 48480, "样点甲观测继续"),
            (48400, 72680, "样点甲观测结束，转向样点乙"),
            (72600, 96880, "样点乙参数变化"), (96800, 121080, "样点乙观测结束"),
            (121000, 122480, "总结"), (123200, 124920, "片尾"),
        ])
        fake = _install(monkeypatch, _FakeLLM(json.dumps([
            {"start_seg_index": 0, "end_seg_index": 1, "topic": "样点甲阶段"},
            {"start_seg_index": 2, "end_seg_index": 6, "topic": "样点乙阶段及总结"},
        ], ensure_ascii=False)))
        result = seg_module.segment_material(conn, mid, _cfg())
        assert not result.degraded and fake.calls == 1
        assert result.segments == [
            seg_module.TopicSegment(0, 53480, "样点甲阶段"),
            seg_module.TopicSegment(43400, 124920, "样点乙阶段及总结"),
        ]
        saved = repository.list_topic_segments(conn, mid)
        assert [r["segment_index"] for r in saved] == [0, 1]
    finally:
        conn.close()

    def no_model(config):
        raise AssertionError("persisted short-topic plan must be reused")

    monkeypatch.setattr(seg_module, "LLMClient", no_model)
    reopened = connect(db_path)
    try:
        assert seg_module.segment_material(reopened, mid, _cfg()) == result
        assert repository.list_topic_segments(reopened, mid) == saved
    finally:
        reopened.close()


def test_model_may_keep_coherent_short_clips_together(monkeypatch, conn):
    mid = _material(conn, [(0, 20000, "同一话题开头"), (20000, 40000, "同一话题展开")])
    fake = _install(monkeypatch, _FakeLLM(
        '[{"start_seg_index":0,"end_seg_index":1,"topic":"连贯话题"}]'))
    result = seg_module.segment_material(conn, mid, _cfg())
    assert not result.degraded and fake.calls == 1
    assert result.segments == [seg_module.TopicSegment(0, 40000, "连贯话题")]


def test_existing_merged_plan_is_not_automatically_resplit(monkeypatch, conn):
    mid = _material(conn, [(0, 60000, "事件一"), (60000, 125000, "事件二")])
    repository.add_topic_segments(conn, mid, [(0, 0, 125000, "旧合并话题")])
    before = repository.list_topic_segments(conn, mid)

    def no_model(config):
        raise AssertionError("rule changes must not invalidate completed plans")

    monkeypatch.setattr(seg_module, "LLMClient", no_model)
    assert seg_module.segment_material(conn, mid, _cfg()) == seg_module.SegmentResult(
        [seg_module.TopicSegment(0, 125000, "旧合并话题")], degraded=False)
    assert repository.list_topic_segments(conn, mid) == before


def test_even_split_count_and_coverage(monkeypatch, conn):
    # 总时长 30 分钟 → 等分 3 段（每 10 分钟），覆盖全程
    mid = _material(conn, [(0, 600000, "甲"), (600000, 1200000, "乙"), (1200000, 1800000, "丙")])
    _install(monkeypatch, _FakeLLM("坏输出"))

    result = seg_module.segment_material(conn, mid, _cfg())

    assert result.degraded is True
    assert len(result.segments) == 3
    assert result.segments[0].start_ms == 0
    assert result.segments[-1].end_ms == 1800000


def test_empty_transcript_raises(conn):
    mid = repository.create_material(conn, kind="video")
    with pytest.raises(DataError):
        seg_module.segment_material(conn, mid, _cfg())


_TWO_TOPICS = (
    '[{"start_seg_index": 0, "end_seg_index": 0, "topic": "first"}, '
    '{"start_seg_index": 1, "end_seg_index": 1, "topic": "second"}]'
)


def test_plan_is_saved_and_reused(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "first"), (180000, 360000, "second")])
    fake = _install(monkeypatch, _FakeLLM(_TWO_TOPICS))
    first = seg_module.segment_material(conn, mid, _cfg())
    saved = repository.list_topic_segments(conn, mid)
    assert [(r["segment_index"], r["start_ms"], r["end_ms"], r["topic"]) for r in saved] == [
        (i, s.start_ms, s.end_ms, s.topic) for i, s in enumerate(first.segments)
    ]
    assert all(row["summary_json"] is None for row in saved)

    fake.response = '[{"start_seg_index": 0, "end_seg_index": 1, "topic": "changed"}]'
    second = seg_module.segment_material(conn, mid, _cfg())
    assert second == first
    assert fake.calls == 1
    assert repository.list_topic_segments(conn, mid) == saved


@pytest.mark.parametrize("response,degraded,calls", [(_TWO_TOPICS, False, 1), ("bad JSON", True, 2)])
def test_plan_survives_reopen_without_model(monkeypatch, db_path, response, degraded, calls):
    conn = connect(db_path)
    init_schema(conn)
    mid = _material(conn, [(0, 180000, "first"), (180000, 360000, "second")])
    fake = _install(monkeypatch, _FakeLLM(response))
    try:
        first = seg_module.segment_material(conn, mid, _cfg())
        assert first.degraded is degraded
        assert fake.calls == calls
    finally:
        conn.close()

    def unexpected_model(config):
        raise AssertionError("saved plan must not construct a model client")

    monkeypatch.setattr(seg_module, "LLMClient", unexpected_model)
    reopened = connect(db_path)
    log = FallbackLog()
    try:
        second = seg_module.segment_material(reopened, mid, _cfg(), fallback_log=log)
        assert second == first
        assert len(log) == int(degraded)
        if degraded:
            assert "复用" in log.entries()[0].detail and "等分" in log.entries()[0].detail
    finally:
        reopened.close()


@pytest.mark.parametrize("response,degraded,count,calls", [
    (_TWO_TOPICS, False, 2, 2), ("bad JSON", True, 3, 4),
])
def test_plan_write_interruption_rolls_back_and_can_retry(monkeypatch, conn, response, degraded, count, calls):
    mid = _material(conn, [(0, 900000, "first"), (900000, 1800000, "second")])
    fake = _install(monkeypatch, _FakeLLM(response))
    conn.execute("""
        CREATE TEMP TRIGGER interrupt_plan BEFORE INSERT ON topic_segments
        WHEN NEW.segment_index = 1
        BEGIN SELECT RAISE(ABORT, 'injected interruption'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="injected interruption"):
        seg_module.segment_material(conn, mid, _cfg())
    assert repository.list_topic_segments(conn, mid) == []

    conn.execute("DROP TRIGGER interrupt_plan")
    result = seg_module.segment_material(conn, mid, _cfg())
    assert result.degraded is degraded
    assert len(result.segments) == len(repository.list_topic_segments(conn, mid)) == count
    assert fake.calls == calls


def test_reusing_plan_does_not_change_summary(monkeypatch, conn):
    mid = _material(conn, [(0, 180000, "first"), (180000, 360000, "second")])
    fake = _install(monkeypatch, _FakeLLM(_TWO_TOPICS))
    result = seg_module.segment_material(conn, mid, _cfg())
    summary = json.dumps({"topic": "first", "summary": "saved summary", "points": []})
    conn.execute(
        "UPDATE topic_segments SET summary_json = ? WHERE material_id = ? AND segment_index = 0",
        (summary, mid),
    )
    conn.commit()
    assert seg_module.segment_material(conn, mid, _cfg()) == result
    assert fake.calls == 1
    assert repository.list_topic_segments(conn, mid)[0]["summary_json"] == summary


def test_material_plans_are_independent(monkeypatch, conn):
    spans = [(0, 180000, "first"), (180000, 360000, "second")]
    first_mid = _material(conn, spans)
    second_mid = _material(conn, spans)
    fake = _install(monkeypatch, _FakeLLM(_TWO_TOPICS))
    seg_module.segment_material(conn, first_mid, _cfg())
    seg_module.segment_material(conn, second_mid, _cfg())
    assert fake.calls == 2
    assert len(repository.list_topic_segments(conn, first_mid)) == 2
    assert len(repository.list_topic_segments(conn, second_mid)) == 2


@pytest.mark.parametrize("topic", ["", "  ", None, {"bad": "topic"}])
def test_invalid_topic_cannot_be_mistaken_for_normal_plan(monkeypatch, conn, topic):
    mid = _material(conn, [(0, 180000, "first")])
    fake = _install(monkeypatch, _FakeLLM(json.dumps([
        {"start_seg_index": 0, "end_seg_index": 0, "topic": topic},
    ])))
    first = seg_module.segment_material(conn, mid, _cfg())
    assert first.degraded is True
    assert fake.calls == 2
    assert seg_module.segment_material(conn, mid, _cfg()) == first
    assert fake.calls == 2
