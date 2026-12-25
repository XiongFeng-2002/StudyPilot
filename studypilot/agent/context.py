"""Deterministic context rendering; no material, model or Skill loading."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..config import ContextConfig, load_context_config
from ..errors import DataError, ParamError
from ..tools.contract import ToolOutcome, ToolResult
from .registry import ToolRegistry


_PRIVATE_FIELDS = frozenset({
    "raw_video", "video", "video_path", "local_path", "audio", "frames", "frame_images",
    "images", "image_path", "image_url", "full_transcript", "transcript", "transcript_segments",
    "transcript_text", "raw_transcript", "implementation", "handler", "source_code",
    "api_key", "apikey", "credentials", "access_token", "authorization_token", "raw_response",
})
_LOCATION_FIELDS = ("material_id", "start_ms", "end_ms", "page", "note_id", "pages")


@dataclass(frozen=True)
class TaskContext:
    """Runtime-owned snapshot, not authorization supplied by the model."""

    task_id: str
    goal: str
    material_ids: tuple[int, ...] = ()
    pending_question: str | None = None
    authorization_scope: tuple[Mapping[str, Any], ...] = ()
    evidence: tuple[Mapping[str, Any], ...] = ()
    ui_selection: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        for name in ("task_id", "goal"):
            _text(getattr(self, name), name)
        if self.pending_question is not None:
            _text(self.pending_question, "pending_question")
        selection = self.ui_selection
        if selection is not None:
            if (not isinstance(selection, Mapping) or set(selection) != {"material_id", "title", "kind"}
                    or type(selection["material_id"]) is not int or selection["material_id"] <= 0
                    or selection["kind"] not in ("video", "pdf")
                    or selection["title"] is not None and not isinstance(selection["title"], str)):
                raise ParamError("ui_selection 必须是界面选中材料的公开身份", step="context.render")
            object.__setattr__(self, "ui_selection", dict(selection))
        object.__setattr__(self, "material_ids", tuple(self.material_ids))
        if any(type(mid) is not int or mid <= 0 for mid in self.material_ids):
            raise ParamError("material_ids 必须是正整数", step="context.render")
        if any(_location(value) is None for value in self.evidence):
            raise ParamError("任务证据必须有材料与合法时间/页码定位", step="context.render")
        object.__setattr__(self, "evidence", tuple(_location(value) for value in self.evidence))
        scopes = []
        for scope in self.authorization_scope:
            if not isinstance(scope, Mapping):
                raise ParamError("授权范围必须是结构化映射", step="context.render")
            mid, operations = scope.get("material_id"), scope.get("operations")
            if type(mid) is not int or mid not in self.material_ids or not isinstance(operations, (list, tuple)):
                raise ParamError("授权范围须对应已选材料与操作列表", step="context.render")
            for operation in operations:
                _text(operation, "operation")
            scopes.append({"material_id": mid, "operations": tuple(operations)})
            if "generation" in scope:
                if type(scope["generation"]) is not int or scope["generation"] < 0:
                    raise ParamError("授权代次须为非负整数", step="context.render")
                scopes[-1]["generation"] = scope["generation"]
        object.__setattr__(self, "authorization_scope", tuple(scopes))


@dataclass(frozen=True)
class ToolObservation:
    turn: int
    tool_name: str
    result: ToolResult
    arguments: Mapping[str, Any] = field(default_factory=dict)
    reused_from_turn: int | None = None

    def __post_init__(self) -> None:
        if type(self.turn) is not int or self.turn < 0:
            raise ParamError("历史轮次必须是非负整数", step="context.render")
        _text(self.tool_name, "tool_name")
        if not isinstance(self.result, ToolResult) or not isinstance(self.arguments, Mapping):
            raise ParamError("历史必须包含 ToolResult 与参数映射", step="context.render")
        if self.reused_from_turn is not None and (
                type(self.reused_from_turn) is not int or not 0 < self.reused_from_turn < self.turn):
            raise ParamError("复用来源必须是此前的实际轮次", step="context.render")


def render_context(
    user_message: str,
    registry: ToolRegistry,
    *,
    conversation: Sequence[Mapping[str, str]] = (),
    skills: Sequence[Mapping[str, str]] | None = None,
    history: Sequence[ToolObservation] = (),
    task: TaskContext | None = None,
    config: ContextConfig | None = None,
) -> str:
    """Render four resident sections, using only explicit snapshots and tool observations.

    Windowed note reads and retrieved evidence retains bodies; other results are previews.
    Task fields and evidence locations are not clipped. Skills start as metadata only.
    """
    _text(user_message, "user_message")
    config = config if config is not None else load_context_config()
    history = sorted(history, key=lambda observation: observation.turn)
    evidence = list(task.evidence) if task else []
    for observation in history:
        ToolResult.from_dict(observation.result.to_dict())
        evidence.extend(_observed_locations(observation))
    locations = []
    for value in evidence:
        location = _location(value)
        if location is not None and location not in locations:
            locations.append(location)
    task_data = None
    if task is not None:
        scopes = [{"material_id": scope["material_id"], "operations": list(scope["operations"])}
                  for scope in task.authorization_scope]
        task_data = {"task_id": task.task_id, "goal": task.goal, "material_ids": list(task.material_ids),
                     "pending_question": task.pending_question, "authorization_scope": scopes}
    previous = []
    for message in _recent(conversation, config.history_turns):
        if message.get("role") not in ("user", "assistant"):
            raise ParamError("上文只接受 user/assistant 消息", step="context.render")
        _text(message.get("content"), "content")
        previous.append({"role": message["role"], **preview_text(message["content"], config.result_max_chars)})
    metadata = []
    for skill in registry.skill_metadata if skills is None else skills:
        entry = {key: skill.get(key) for key in ("name", "description")}
        for key, value in entry.items():
            _text(value, key)
        metadata.append(entry)
    # Validation feedback does not replace the tool content being corrected.
    latest_tool = next((o for o in reversed(history) if o.tool_name not in ("reply_validation", "model_output")), None)
    selected = list(_recent(history, config.history_turns))
    latest_source = next((o for o in reversed(history) if o.tool_name == "read_source"
                          and o.result.outcome is not ToolOutcome.INCOMPLETE), None)
    if (config.history_turns and config.result_max_chars and latest_source is not None
            and latest_source not in selected):
        selected = sorted([latest_source, *selected], key=lambda o: o.turn)
    note_reads = {}
    for observation in selected:
        key = _note_scope(observation)
        if key is not None:
            note_reads[key] = observation
    selected = [o for o in selected if _note_scope(o) is None or note_reads[_note_scope(o)] is o]
    observations = []
    for observation in selected:
        result = observation.result
        data = public_data(result.data)
        note_read = (observation.tool_name == "get_note" and "final_note_ready" in data
                     and isinstance(data.get("notes"), list) and all(isinstance(n, Mapping) for n in data["notes"]))
        catalog_read = (observation.tool_name == "list_materials" and isinstance(data.get("materials"), list)
                        and all(isinstance(m, Mapping) for m in data["materials"]))
        if note_read:
            data = _note_view(data, observation.arguments)
        elif catalog_read:
            data = _material_list_view(data)
        source_read = (observation is latest_source and data.get("source_scope") == "physical_pages"
                       and isinstance(data.get("pages"), list) and config.result_max_chars > 0)
        search_read = (observation.tool_name == "search_notes" and result.outcome is not ToolOutcome.INCOMPLETE
                       and data.get("found") is True and isinstance(data.get("evidence"), list))
        if source_read:
            data = _source_view(data, config.result_max_chars)
        text = _json(data)
        complete_view = source_read or note_read or search_read or catalog_read and observation is latest_tool
        limit = len(text) if complete_view and config.result_max_chars else config.result_max_chars
        observations.append({"turn": observation.turn, "tool": observation.tool_name,
                             "arguments": preview_text(_json(public_data(observation.arguments)), config.result_max_chars),
                             "outcome": result.outcome.value,
                             "reason": preview_text(result.reason, config.result_max_chars) if result.reason is not None else None,
                             "data": preview_text(text, limit),
                             "waiting": {key: result.data[key] for key in ("state", "wait_for")} if result.is_waiting else None})
        if observation.reused_from_turn is not None:
            observations[-1]["execution"] = {"reused_from_turn": observation.reused_from_turn,
                "new_information": False, "message": f"本次复用了第{observation.reused_from_turn}轮结果，未重新执行工具，没有取得新证据。"}
    loaded = {}
    for observation in history:
        if observation.tool_name == "load_skill" and observation.result.is_ok:
            entry = {key: observation.result.data.get(key) for key in ("name", "version", "content")}
            for key, value in entry.items():
                _text(value, key)
            loaded[entry["name"]] = entry
    user_context = {"message": user_message, "conversation": previous, "task": task_data,
                    "ui_selection": task.ui_selection if task else None, "evidence": locations}
    status = retrieval_status(history)
    if status:
        user_context["latest_retrieval_status"] = status
    if history and history[-1].tool_name in ("model_output", "reply_validation"):
        user_context["correction_rule"] = (
            "本轮纠正动作格式或引用，不代表此前草稿的事实已获认可。错误输出不是证据，"
            "allowed_citations 只说明定位合法；论断仍须由可见工具正文支持。"
            "保留 latest_retrieval_status 中的检索失败、降级与覆盖限制；"
            "后续原文可支持新的局部结论，但不能自动证明整个问题已回答。")
    sections = [
        ("用户上下文", _json(user_context)),
        ("工具清单", registry.describe_all()),
        ("Skill 元数据", _json(metadata)),
        ("工具历史", _json(observations)),
    ]
    if loaded:
        sections.insert(-1, ("已加载 Skill", _json(list(loaded.values()))))
    # The pending correction must survive even when normal history previews are disabled.
    if history and history[-1].tool_name == "model_output" and "validation_error" in history[-1].result.data:
        sections.append(("动作校验反馈", _json({"turn": history[-1].turn, **public_data(history[-1].result.data)})))
    return "\n\n".join(f"[{title}]\n{content}" for title, content in sections)


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ParamError(f"{name} 必须是非空文本", step="context.render")


def _recent(values: Sequence, limit: int) -> Sequence:
    return values[-limit:] if limit else ()


def preview_text(text: str, limit: int) -> dict:
    return {"text": text[:limit], "truncated": len(text) > limit}


def _note_scope(observation: ToolObservation) -> tuple | None:
    mid, section = observation.arguments.get("material_id"), observation.arguments.get("section")
    if (observation.tool_name == "get_note" and type(mid) is int and mid > 0
            and (section is None or isinstance(section, str))
            and "final_note_ready" in observation.result.data
            and isinstance(observation.result.data.get("notes"), list)):
        return mid, section
    return None


def retrieval_status(history: Sequence[ToolObservation]) -> dict | None:
    """Keep objective retrieval status independently of the ordinary history window."""
    observation = next((o for o in reversed(history) if o.tool_name == "search_notes"), None)
    if observation is None:
        return None
    data = observation.result.data
    status = {"turn": observation.turn, "outcome": observation.result.outcome.value,
              "state": data.get("state"), "retrieval_path": data.get("retrieval_path"),
              "degraded": observation.result.outcome is ToolOutcome.DEGRADED or bool(data.get("fallbacks"))}
    status["vector_unavailable"] = any(
        item.get("step") == "retrieval.vector" for item in data.get("fallbacks", []) if isinstance(item, Mapping))
    status["scope"] = {k: public_data(observation.arguments[k]) for k in ("material_id", "question")
                       if k in observation.arguments}
    status["scope"] = {k: v[:2000] if isinstance(v, str) else v for k, v in status["scope"].items()}
    status["meaning"] = "最近一次笔记检索的执行状态，不判断问题是否已答全；主Agent结合用户目标与实际证据决定是否补查或作答。"
    return status


def _source_view(data: Mapping, limit: int) -> dict:
    """One bounded preview per physical page; omit the duplicated aggregate body."""
    pages = data["pages"]
    per_page = min(12000, limit * 4) // max(1, len(pages))
    return {**{k: data[k] for k in ("material_id", "page_count", "requested_range") if k in data},
            "source_scope": "physical_pages",
            "pages": [{"page": page["page"], "total_chars": len(page["text"]),
                       **preview_text(page["text"], per_page)} for page in pages],
            "reading_rule": "每页独立标明 truncated；被截断时只核实已显示的内容，可按需单独读取该页。"}


def _note_view(data: Mapping, arguments: Mapping) -> dict:
    """Present final notes, not persistence rows; exact locations stay in evidence."""
    fields = ("material_id", "title", "kind", "final_note_ready", "retrieval_paths",
              "bm25_index_complete", "vector_index_complete")
    view = {k: data[k] for k in fields if k in data}
    parsed = data.get("pdf_parse") or {}
    paper = parsed.get("paper_notes") or {}
    for key in ("coverage", "coverage_complete", "coverage_scope", "missing_pages", "missing_segments"):
        if key in data or key in paper:
            view[key] = data[key] if key in data else paper[key]
    if parsed:
        view["pdf_parse"] = {k: parsed[k] for k in (
            "stage_complete", "page_count", "figures_total", "missing_figures", "degraded", "warning") if k in parsed}
        view["paper_notes"] = {k: paper[k] for k in ("batches_total", "batches_complete") if k in paper}
    sections = {}
    for note in data["notes"]:
        section = note.get("section", "")
        group = sections.setdefault(section, {"section": section, "items": []})
        group["items"].append({k: note[k] for k in ("note_id", "text", "label", "citation_error") if k in note})
    view.update(returned_note_count=len(data["notes"]), returned_section_count=len(sections), sections=list(sections.values()))
    if arguments.get("section") is not None:
        view["section_filter"] = arguments["section"]
    return view


def _material_list_view(data: Mapping) -> dict:
    """Keep a usable directory, not per-page processing manifests."""
    rows = []
    for material in data["materials"]:
        row = {k: material[k] for k in ("id", "title", "kind", "status", "duration_ms", "last_active_at",
            "final_note_ready", "retrieval_paths", "bm25_index_complete", "vector_index_complete") if k in material}
        for key, fields in (
            ("video_stages", ("transcript_complete", "plan_ready", "segments_total", "visual_complete",
                              "visual_segments_complete", "summaries_complete")),
            ("pdf_parse", ("backend", "stage_complete", "page_count", "figures_total", "degraded", "warning")),
        ):
            state = material.get(key)
            if key in material and state is None:
                row[key] = None
            elif isinstance(state, Mapping):
                row[key] = {k: state[k] for k in fields if k in state}
                paper = state.get("paper_notes") if key == "pdf_parse" else None
                if isinstance(paper, Mapping):
                    row[key]["paper_notes"] = {k: paper[k] for k in (
                        "batches_total", "batches_complete", "coverage_complete") if k in paper}
        rows.append(row)
    return {"materials": rows, **({"has_more": data["has_more"]} if "has_more" in data else {})}


def _json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise DataError("上下文数据不是合法 JSON", step="context.render") from exc


def public_data(value: Any) -> Any:
    """Keep public JSON data; exclude pipeline internals without stringifying objects."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise DataError("工具数据的字段名必须是文本", step="context.render")
        return {key: public_data(item) for key, item in value.items() if key.lower() not in _PRIVATE_FIELDS}
    if isinstance(value, (list, tuple)):
        return [public_data(item) for item in value]
    if isinstance(value, str) and value.lower().startswith(("data:image/", "data:video/", "data:audio/")):
        raise DataError("媒体内容不能进入模型上下文", step="context.render")
    if value is None or type(value) in (str, bool, int, float):
        return value
    raise DataError("工具数据只能包含公开 JSON 值，不能包含文件或实现对象", step="context.render")


def _location(value: Any) -> dict | None:
    if not isinstance(value, Mapping):
        return None
    location = {key: value[key] for key in _LOCATION_FIELDS if value.get(key) is not None}
    if type(location.get("material_id")) is not int or location["material_id"] <= 0:
        return None
    if any(type(v) is not int or v < 0 for k, v in location.items() if k != "pages"):
        return None
    start, end, page = location.get("start_ms"), location.get("end_ms"), location.get("page")
    if page is not None:
        if "pages" in location:
            from ..storage.repository import valid_note_pages
            if not valid_note_pages(location["pages"], page):
                return None
        return location if page > 0 and start is None and end is None else None
    if "pages" in location:
        return None
    return location if start is not None and (end is None or end > start) else None


def _observed_locations(observation: ToolObservation) -> list[Mapping]:
    data = observation.result.data
    if observation.result.outcome is ToolOutcome.INCOMPLETE:
        return []
    if observation.tool_name == "search_notes":
        citations = data.get("evidence", [])
        return citations if isinstance(citations, list) else []
    if observation.tool_name == "get_note" and data.get("final_note_ready"):
        return [note for note in data.get("notes", []) if note.get("label")]
    if observation.tool_name == "read_source":
        if data.get("transcript_available") is False:
            return []
        if data.get("source_scope") == "physical_pages":
            return [{"material_id": data["material_id"], "page": page["page"]}
                    for page in data["pages"] if page["text"].strip()]
        return [{key: data.get(key, observation.arguments.get(key)) for key in _LOCATION_FIELDS}]
    return []
