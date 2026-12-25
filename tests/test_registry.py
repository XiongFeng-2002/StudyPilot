"""测试：工具声明的五要素、统一返回结构、注册表的列出与拒绝。

覆盖以下要求：
  · 描述文本包含五个要素；
  · 三类返回结构均可被下游正确解析；
  · 未注册动作被明确拒绝。
"""

import json

import pytest

from studypilot.agent.registry import ToolRegistry, default_registry
from studypilot.errors import DataError, NetworkError, ParamError
from studypilot.tools.contract import (
    TOOL_SPECS,
    ToolOutcome,
    ToolParam,
    ToolResult,
    ToolSpec,
    spec_names,
)

FIVE_LABELS = ("工具：", "用途：", "参数：", "边界：", "何时用：")


def _spec(name="demo", **over):
    base = dict(
        name=name,
        purpose="做点什么",
        params=(ToolParam("q", "问题"),),
        boundary="只读",
        when_to_use="需要时",
    )
    base.update(over)
    return ToolSpec(**base)


# ---- 声明：五要素 ----


def test_default_registry_covers_d14_names():
    """默认工具声明名单符合公开契约。"""
    assert spec_names() == (
        "list_materials",
        "get_note",
        "search_notes",
        "read_source",
        "ask_user",
        "transcribe_video",
        "segment_video",
        "describe_video",
        "generate_video_notes",
        "parse_document",
        "generate_paper_notes",
    )
    assert default_registry().names() == ("list_materials", "get_note", "ask_user", "search_notes", "load_tools", "load_skill")


@pytest.mark.parametrize("spec", TOOL_SPECS, ids=spec_names())
def test_render_contains_five_elements(spec):
    text = spec.render()
    for label in FIVE_LABELS:
        assert label in text, f"{spec.name} 的描述缺 {label}"
    assert spec.name in text


def test_describe_all_lists_every_tool_with_five_elements():
    text = default_registry().describe_all()
    for spec in default_registry().specs():
        assert spec.render() in text
    assert text.count("工具：") == 6
    assert "可加载工具组" not in text and "knowledge" not in text and "video-notes" not in text


def test_describe_all_empty_registry_is_empty_string():
    assert ToolRegistry().describe_all() == ""


def test_notes_answer_name_is_the_only_public_qa_entry_and_has_explicit_scope():
    registry = default_registry()
    assert "search_notes" in registry and "answer" not in registry
    result = registry.invoke("answer", {"question": "why"})
    assert not result.is_ok and "未注册" in result.reason
    with pytest.raises(ParamError):
        registry.spec("answer")
    spec = registry.spec("search_notes")
    assert all(value in spec.purpose + spec.boundary for value in (
        "最终笔记", "不生成答案", "不判断证据是否足够", "ok仅表示检索执行成功",
        "不代表完整笔记", "不保证覆盖检索范围内的每份材料"))
    assert "省略时检索全库" in next(p.description for p in spec.params if p.name == "material_id")


@pytest.mark.parametrize("missing", ["name", "purpose", "boundary", "when_to_use"])
def test_spec_rejects_missing_element(missing):
    with pytest.raises(ParamError):
        _spec(**{missing: "   "})


def test_spec_rejects_duplicate_param():
    with pytest.raises(ParamError):
        _spec(params=(ToolParam("q", "一"), ToolParam("q", "二")))


def test_param_rejects_empty_name_or_description():
    with pytest.raises(ParamError):
        ToolParam("   ", "说明")
    with pytest.raises(ParamError):
        ToolParam("q", "   ")


def test_spec_accepts_no_params():
    assert "参数：无" in _spec(params=()).render()


# ---- 注册表：登记与拒绝 ----


def test_duplicate_registration_rejected():
    reg = ToolRegistry([_spec("a")])
    with pytest.raises(ParamError):
        reg.register(_spec("a"))


def test_spec_and_bind_reject_unknown_name():
    reg = ToolRegistry([_spec("a")])
    with pytest.raises(ParamError):
        reg.spec("nope")
    with pytest.raises(ParamError):
        reg.bind("nope", lambda **_: ToolResult.ok())


def test_handler_for_unbound_tool_raises():
    with pytest.raises(ParamError):
        ToolRegistry([_spec("a")]).handler("a")


def test_bind_then_handler_roundtrip():
    reg = ToolRegistry([_spec("a")])

    def impl(q):
        return ToolResult.ok({"echo": q})

    reg.bind("a", impl)
    assert reg.handler("a") is impl
    assert reg.invoke("a", {"q": "hi"}).data == {"echo": "hi"}


# ---- 执行：一律返回 ToolResult，不抛异常 ----


def test_invoke_unregistered_tool_is_rejected_clearly():
    result = default_registry().invoke("search_knowledge", {"q": "x"})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "未注册的工具" in result.reason
    assert result.data["known_tools"] == list(default_registry().names())


def test_invoke_unbound_tool_returns_incomplete():
    result = default_registry().invoke("list_materials")
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "尚未绑定实现" in result.reason


def test_invoke_reports_missing_required_params():
    reg = ToolRegistry([_spec("a")])
    reg.bind("a", lambda q: ToolResult.ok())
    result = reg.invoke("a", {})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "缺少必填参数" in result.reason and "q" in result.reason
    assert result.data["missing_params"] == ["q"]


def test_invoke_rejects_non_mapping_arguments():
    result = default_registry().invoke("list_materials", ["not", "a", "mapping"])
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "键值映射" in result.reason


def test_invoke_normalizes_handler_exception():
    reg = ToolRegistry([_spec("a")])

    def boom(q):
        raise NetworkError("超时", step="tool.inner", service="模型服务")

    reg.bind("a", boom)
    result = reg.invoke("a", {"q": "x"})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "网络类" in result.reason and "超时" in result.reason
    assert result.data["exception"] == "NetworkError"


def test_invoke_normalizes_unexpected_handler_exception():
    reg = ToolRegistry([_spec("a")])
    reg.bind("a", lambda q: 1 / 0)
    result = reg.invoke("a", {"q": "x"})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert result.data["exception"] == "ZeroDivisionError"


def test_invoke_normalizes_unknown_argument():
    """模型给了声明里没有的参数 → 不让 TypeError 漏出去。"""
    reg = ToolRegistry([_spec("a")])
    reg.bind("a", lambda q: ToolResult.ok())
    result = reg.invoke("a", {"q": "x", "typo": 1})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert result.data["exception"] == "TypeError"


def test_invoke_blocks_non_conforming_return():
    """实现违反了契约 → 在这里挡住，保证「出去的都合规」。"""
    reg = ToolRegistry([_spec("a")])
    reg.bind("a", lambda q: "这不是 ToolResult")
    result = reg.invoke("a", {"q": "x"})
    assert result.outcome is ToolOutcome.INCOMPLETE
    assert "不是 ToolResult" in result.reason


def test_invoke_passes_through_all_three_outcomes():
    reg = ToolRegistry([_spec("a")])
    for produced in (
        ToolResult.ok({"n": 1}),
        ToolResult.incomplete("没找到", {"n": 2}),
        ToolResult.degraded("退回 BM25", {"n": 3}),
    ):
        reg.bind("a", lambda q, _p=produced: _p)
        assert reg.invoke("a", {"q": "x"}) is produced


# ---- 返回结构：三种结果与双向解析 ----


def test_outcome_kinds_are_exactly_three():
    assert [o.value for o in ToolOutcome] == ["ok", "incomplete", "degraded"]


def test_ok_carries_no_reason():
    with pytest.raises(ParamError):
        ToolResult(outcome=ToolOutcome.OK, reason="不该有原因")


@pytest.mark.parametrize("outcome", [ToolOutcome.INCOMPLETE, ToolOutcome.DEGRADED])
def test_incomplete_and_degraded_require_reason(outcome):
    with pytest.raises(ParamError):
        ToolResult(outcome=outcome, reason=" ")
    assert ToolResult(outcome=outcome, reason="原因").reason == "原因"


@pytest.mark.parametrize(
    "produced",
    [
        ToolResult.ok({"a": 1}),
        ToolResult.incomplete("没找到", {"a": 2}),
        ToolResult.degraded("退回 BM25", {"a": 3}),
    ],
    ids=["ok", "incomplete", "degraded"],
)
def test_three_kinds_roundtrip_through_dict(produced):
    """三类返回结构都能被下游解析回来（to_dict → from_dict）。"""
    payload = produced.to_dict()
    assert payload == {"outcome": produced.outcome.value, "reason": produced.reason, "data": produced.data}
    assert ToolResult.from_dict(payload) == produced


@pytest.mark.parametrize(
    "payload",
    [
        {"outcome": "weird"},
        {"outcome": "ok", "reason": None, "data": "不是映射"},
        {"outcome": "incomplete", "reason": 123, "data": {}},
        {"outcome": "incomplete", "reason": "", "data": {}},
        {"outcome": "ok", "reason": "完成却有原因", "data": {}},
    ],
)
def test_from_dict_rejects_malformed_payload(payload):
    with pytest.raises(DataError):
        ToolResult.from_dict(payload)


def test_from_dict_rejects_non_mapping():
    with pytest.raises(DataError):
        ToolResult.from_dict("不是映射")


def test_from_dict_tolerates_missing_data():
    assert ToolResult.from_dict({"outcome": "ok"}).data == {}


# ---- 现行边界与等待契约 ----


@pytest.mark.parametrize("name,phrases", [
    ("list_materials", ("笔记完成", "可用检索路径", "向量索引完成", "不能仅凭 done")),
    ("get_note", ("最终笔记", "notes_merged_at", "不暴露合并前", "未合并时", "覆盖范围")),
    ("ask_user", ("长任务", "处理范围", "可能费用", "wait_for=user", "原问题", "有效确认")),
    ("generate_video_notes", ("ask_user", "当前任务", "运行时记录和检查", "不是模型", "wait_for=processing",
                          "完成事件", "不让模型反复轮询", "复用其进度/结果", "只补缺失单元", "未完成段", "只补索引")),
    ("search_notes", ("笔记未命中", "不代表原材料没有信息", "索引未完成", "服务失败", "检索范围")),
])
def test_descriptions_match_current_decisions(name, phrases):
    description = default_registry().spec(name).render()
    assert all(phrase in description for phrase in phrases)


def test_material_and_note_descriptions_distinguish_processing_segments_from_sections():
    registry = default_registry()
    assert "segments_total 是处理段数量，不是笔记章节数量" in registry.spec("list_materials").render()
    description = registry.spec("get_note").render()
    assert all(phrase in description for phrase in ("section 是笔记章节名", "section 去重统计",
        "coverage 是处理覆盖", "视频按段", "PDF按物理页输入", "按 section 筛选不代表全部章节"))


def test_note_index_description_does_not_claim_all_saved_sources_are_searchable():
    description = default_registry().spec("get_note").render()
    assert "检索索引针对最终笔记条目" in description
    assert "转写与画面描述已保存不等于全部进入检索索引" in description
    assert "原文核对由 read_source 提供" in description


def test_source_description_separates_cached_visual_groups_from_transcript_evidence():
    spec = default_registry().spec("read_source")
    assert [p.name for p in spec.params] == ["material_id", "start_ms", "end_ms", "page", "page_end", "pages"]
    assert all(rule in spec.render() for rule in ("只读取已落库产物", "visual_groups", "完整VLM描述", "不合并、不裁句", "不用邻近组",
        "不是逐秒原画面", "transcript_available=false", "不使用字幕原文引用标签", "缺失描述不触发重生成"))


@pytest.mark.parametrize("name", ["ask_user", "transcribe_video", "segment_video", "describe_video", "generate_video_notes"])
def test_confirmation_descriptions_do_not_require_processing_time_estimates(name):
    description = default_registry().spec(name).render()
    assert "不估计" in description and "处理耗时" in description
    assert "范围" in description and "费用" in description
    assert "耗时/费用" not in description and "材料、耗时" not in description


def test_authorization_is_not_a_model_supplied_parameter():
    spec = default_registry().spec("generate_video_notes")
    assert [p.name for p in spec.params] == ["material_id"]
    assert "更换材料、主动重做或重启后的新任务重新确认" in spec.boundary
    assert "材料已经是可检索状态时不重复处理" not in spec.boundary


@pytest.mark.parametrize("wait_for", ["user", "processing"])
def test_waiting_roundtrips_through_actual_json(wait_for):
    extra = {"task_id": "task-1", "material_id": 7, "original_question": "我的问题",
             "stage": "summarize", "progress": {"completed": 1, "total": 2}}
    produced = ToolResult.waiting("等待用户确认" if wait_for == "user" else "正在处理", wait_for=wait_for, data=extra)
    assert produced.outcome is ToolOutcome.INCOMPLETE and produced.is_waiting and not produced.is_ok
    assert "state" not in extra and "wait_for" not in extra
    payload = json.loads(json.dumps(produced.to_dict(), ensure_ascii=False))
    parsed = ToolResult.from_dict(payload)
    assert parsed == produced and parsed.is_waiting
    assert parsed.data == dict(extra, state="waiting", wait_for=wait_for)


@pytest.mark.parametrize("wait_for", ["", "model", "User", None, 1])
def test_waiting_rejects_unknown_target(wait_for):
    with pytest.raises(ParamError):
        ToolResult.waiting("等待", wait_for=wait_for)


@pytest.mark.parametrize("reason", ["", " ", None])
def test_waiting_requires_explanation(reason):
    with pytest.raises(ParamError):
        ToolResult.waiting(reason, wait_for="user")


@pytest.mark.parametrize("data", [{"state": "failed"}, {"wait_for": "processing"}])
def test_waiting_factory_does_not_silently_override_reserved_fields(data):
    with pytest.raises(ParamError):
        ToolResult.waiting("等待", wait_for="user", data=data)


@pytest.mark.parametrize("payload", [
    {"outcome": "ok", "data": {"state": "waiting", "wait_for": "user"}},
    {"outcome": "degraded", "reason": "缺画面", "data": {"state": "waiting", "wait_for": "processing"}},
    {"outcome": "incomplete", "reason": "等待", "data": {"state": "waiting"}},
    {"outcome": "incomplete", "reason": "等待", "data": {"state": "waiting", "wait_for": "unknown"}},
    {"outcome": "incomplete", "reason": "失败", "data": {"wait_for": "user"}},
    {"outcome": "incomplete", "reason": "失败", "data": {"state": "failed", "wait_for": "processing"}},
])
def test_from_dict_rejects_ambiguous_waiting(payload):
    with pytest.raises(DataError):
        ToolResult.from_dict(payload)


@pytest.mark.parametrize("produced", [
    ToolResult.ok({"material_id": 7}),
    ToolResult.incomplete("等待网络重试失败", {"state": "failed"}),
    ToolResult.incomplete("当前笔记中未找到", {"state": "not_found"}),
    ToolResult.degraded("缺画面", {"material_id": 7}),
])
def test_non_waiting_results_do_not_infer_waiting_from_reason(produced):
    assert not produced.is_waiting
    assert not ToolResult.from_dict(json.loads(json.dumps(produced.to_dict()))).is_waiting


@pytest.mark.parametrize("outcome,reason,data", [
    ("incomplete", "等待", {}),
    (ToolOutcome.INCOMPLETE, 123, {}),
    (ToolOutcome.INCOMPLETE, "等待", []),
    (ToolOutcome.OK, None, {"state": "waiting", "wait_for": "user"}),
    (ToolOutcome.DEGRADED, "降级", {"state": "waiting", "wait_for": "processing"}),
])
def test_constructor_rejects_invalid_result_structure(outcome, reason, data):
    with pytest.raises(ParamError):
        ToolResult(outcome, reason, data)


@pytest.mark.parametrize("name,arguments,wait_for", [
    ("ask_user", {"question": "是否开始？"}, "user"),
    ("describe_video", {"material_id": 7}, "processing"),
])
def test_registry_passes_waiting_stubs_without_losing_task_data(name, arguments, wait_for):
    registry = ToolRegistry(TOOL_SPECS)
    produced = ToolResult.waiting("等待", wait_for=wait_for, data={"task_id": "task-1", "material_id": 7})
    registry.bind(name, lambda **kwargs: produced)
    result = registry.invoke(name, arguments)
    assert result is produced
    assert ToolResult.from_dict(json.loads(json.dumps(result.to_dict()))).data["wait_for"] == wait_for


@pytest.mark.parametrize("case", ["unregistered", "unbound", "missing", "exception", "bad_return", "invalid_wait"])
def test_registry_failures_are_not_waiting(case):
    registry = ToolRegistry(TOOL_SPECS)
    name, args = "describe_video", {"material_id": 7}
    if case == "unregistered":
        name = "unknown"
    elif case == "missing":
        args = {}
    elif case == "exception":
        def handler(**kwargs):
            raise NetworkError("等待服务响应超时")
        registry.bind(name, handler)
    elif case == "bad_return":
        registry.bind(name, lambda **kwargs: {"outcome": "incomplete", "data": {"state": "waiting"}})
    elif case == "invalid_wait":
        produced = ToolResult.waiting("等待", wait_for="processing")
        produced.data.pop("wait_for")
        registry.bind(name, lambda **kwargs: produced)
    result = registry.invoke(name, args)
    assert result.outcome is ToolOutcome.INCOMPLETE and result.reason
    assert not result.is_waiting and "state" not in result.data and "wait_for" not in result.data
    assert not ToolResult.from_dict(json.loads(json.dumps(result.to_dict()))).is_waiting


def test_registry_rejects_waiting_disguised_as_completed():
    registry = default_registry()
    produced = ToolResult.ok()
    produced.data.update(state="waiting", wait_for="user")
    registry.bind("ask_user", lambda question: produced)
    result = registry.invoke("ask_user", {"question": "确认吗"})
    assert result.outcome is ToolOutcome.INCOMPLETE and not result.is_waiting
    assert "返回结构不合法" in result.reason


@pytest.mark.parametrize("name", [None, [], {}, 7])
def test_invoke_malformed_tool_name_is_failure_not_waiting(name):
    result = default_registry().invoke(name)
    assert result.outcome is ToolOutcome.INCOMPLETE and not result.is_waiting
    assert "工具名字必须是字符串" in result.reason
