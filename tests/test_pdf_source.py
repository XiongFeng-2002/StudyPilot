"""Cached physical-page reads, including cross-page paragraphs and stdio MCP."""

from dataclasses import asdict
import hashlib
import json

import pytest

from studypilot.agent.registry import default_registry
from studypilot.agent.context import ToolObservation
from studypilot.kb.search import validate_reply
from studypilot.errors import DataError, ParamError
from studypilot.mcp.client import MCPClient
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.mineru import _save, cached_body_reader
from studypilot.pipeline.pdf.source import read_cached_pages
from studypilot.storage import repository as repo
from studypilot.tools.knowledge import KnowledgeTools
from studypilot.tools.readers import ReadTools
from test_pdf_mineru import env, zipped


def block(text):
    return {"lines": [{"spans": [{"type": "text", "content": text}]}]}


@pytest.fixture
def parsed(env):
    _save(env.directory / "blocks.json", {"version": 1, "blocks": [
        asdict(PdfBlock("Page one tail AND page two continuation merged", "text", 1))]})
    layout = {"pdf_info": [
        {"page_idx": 0, "preproc_blocks": [block("Page one tail")]},
        {"page_idx": 1, "preproc_blocks": [block("Page two continuation"), {"blocks": [
            block("Figure caption"), {"lines": [{"spans": [{"type": "table", "html": "<table>Original</table>"}]}]}]}]},
        {"page_idx": 2, "preproc_blocks": []}]}
    env.directory.joinpath("result.zip").write_bytes(zipped(extra={"layout.json": json.dumps(layout)}))
    env.layout = layout
    return env


def reader(env):
    return ReadTools(env.conn, pdf_body_reader=cached_body_reader(env.db))


def test_single_page_uses_unmerged_physical_text(parsed):
    result = reader(parsed).read_source(parsed.mid, page=1)
    assert result.is_ok and result.data["text"] == "Page one tail"
    assert "two" not in result.data["text"] and result.data["page_count"] == 3
    assert result.data["requested_range"] == {"page": 1, "page_end": 1}
    assert result.data["pages"] == [{"page": 1, "text": "Page one tail"}]


def test_range_is_inclusive_and_keeps_page_boundaries(parsed):
    result = reader(parsed).read_source(parsed.mid, page=1, page_end=2)
    assert result.is_ok and [p["page"] for p in result.data["pages"]] == [1, 2]
    assert result.data["page_end"] == 2 and result.data["source_scope"] == "physical_pages"
    assert "Figure caption" in result.data["pages"][1]["text"]
    assert "<table>Original</table>" in result.data["text"]
    assert result.data["truncated"] is False


@pytest.mark.parametrize("args", [
    {"page": 0}, {"page": -1}, {"page": True}, {"page": "1"}, {"page": 1.5},
    {"page": 4}, {"page": 1, "page_end": 4}, {"page": 2, "page_end": 1},
    {"page_end": 2}, {"page": 1, "page_end": False}, {"page": 1, "page_end": "2"},
    {"page": 1, "start_ms": 0}, {"page": 1, "end_ms": 10}])
def test_bad_pdf_locations_fail_explicitly(parsed, args):
    with pytest.raises(ParamError):
        reader(parsed).read_source(parsed.mid, **args)


def test_empty_page_is_not_filled_with_notes_or_visuals(parsed):
    repo.add_note(parsed.conn, material_id=parsed.mid, section="Summary", text="NOT original", page=3)
    result = reader(parsed).read_source(parsed.mid, page=3)
    assert not result.is_ok and result.data["pages"] == [{"page": 3, "text": ""}]
    assert "NOT original" not in json.dumps(result.to_dict())
    mixed = reader(parsed).read_source(parsed.mid, page=2, page_end=3)
    assert mixed.is_ok and mixed.data["pages"][-1]["text"] == ""


def test_unprocessed_document_does_not_read_original_or_notes(env):
    repo.add_note(env.conn, material_id=env.mid, section="Summary", text="NOT source", page=1)
    result = reader(env).read_source(env.mid, page=1)
    assert not result.is_ok and "逐页正文缓存" in result.reason
    assert not env.directory.exists() and not env.calls


@pytest.mark.parametrize("missing", ["archive", "layout"])
def test_old_cache_without_page_layout_remains_preview_only(parsed, missing):
    archive = parsed.directory / "result.zip"
    if missing == "archive":
        archive.unlink()
    else:
        archive.write_bytes(zipped())
    assert "merged" in reader(parsed).read_source(parsed.mid).data["text"]
    assert not reader(parsed).read_source(parsed.mid, page=1).is_ok
    assert not parsed.calls


@pytest.mark.parametrize("bad", [b"not zip", {"pdf_info": []}, {"pdf_info": [
    {"page_idx": 1, "preproc_blocks": []}]}, {"pdf_info": [
    {"page_idx": 0, "preproc_blocks": [{"lines": [{"spans": [{"content": 5}]}]}]}]}])
def test_corrupt_layout_is_not_silently_replaced(parsed, bad):
    parsed.directory.joinpath("result.zip").write_bytes(bad if isinstance(bad, bytes) else zipped(extra={"layout.json": json.dumps(bad)}))
    with pytest.raises(DataError, match="逐页原文缓存无效"):
        reader(parsed).read_source(parsed.mid, page=1)
    assert not parsed.calls


def test_fallback_uses_saved_page_blocks_and_retains_warning(env):
    _save(env.directory / "blocks.json", {"version": 1, "backend": "pdfplumber", "blocks": [
        asdict(PdfBlock("Saved first", "text", 1)), asdict(PdfBlock("Saved second", "text", 2))]})
    result = reader(env).read_source(env.mid, page=2)
    assert result.outcome.value == "degraded" and "阅读顺序可能偏差" in result.reason
    assert result.data["text"] == "Saved second" and result.data["page_count"] == 2
    assert not env.calls


def test_reopen_needs_neither_source_nor_credentials_and_does_not_write_cache(parsed):
    paths = [parsed.directory / "blocks.json", parsed.directory / "result.zip"]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    parsed.source.unlink()
    assert read_cached_pages(parsed.db, parsed.mid)[0] == "Page one tail"
    assert reader(parsed).read_source(parsed.mid, page=2).is_ok
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths] == before
    assert not parsed.calls
    material = repo.get_material(parsed.conn, parsed.mid)
    assert material["status"] == "ready" and material["notes_merged_at"] is None and material["indexed_at"] is None


def test_video_rejects_page_end_without_changing_time_interval_support(parsed):
    mid = repo.create_material(parsed.conn, kind="video", status="ready", duration_ms=1000)
    repo.add_transcript_segment(parsed.conn, material_id=mid, start_ms=0, end_ms=1000, text="Native transcript")
    result = reader(parsed).read_source(mid, start_ms=0, end_ms=1000)
    assert result.is_ok and result.data["requested_range"] == {"start_ms": 0, "end_ms": 1000}
    assert result.to_dict().keys() == reader(parsed).read_source(parsed.mid, page=1).to_dict().keys()
    with pytest.raises(ParamError):
        reader(parsed).read_source(mid, start_ms=0, end_ms=1000, page_end=1)


def test_real_stdio_and_agent_binding_forward_page_range(parsed):
    client = MCPClient(parsed.db, domains=("materials",))
    tools = KnowledgeTools(parsed.conn, client=client)
    registry = default_registry(parsed.conn, knowledge_tools=tools)
    try:
        assert registry.invoke("load_tools", {"group": "knowledge"}).is_ok
        result = registry.invoke("read_source", {"material_id": parsed.mid, "page": 1, "page_end": 2})
        assert result.is_ok and [p["page"] for p in result.data["pages"]] == [1, 2]
        invalid = client.request("materials", "read_source", {"material_id": parsed.mid, "page": 5})
        assert not invalid.is_ok and "共有 3 个物理页" in invalid.reason
        with pytest.raises(DataError, match=r"MCP materials\.read_source 调用失败；不自动重放请求"):
            client.request("materials", "read_source", {"material_id": parsed.mid, "page": True})
    finally:
        tools.close()
    assert not parsed.calls


def test_range_citations_allow_each_returned_text_page_not_unread_or_empty_pages(parsed):
    result = reader(parsed).read_source(parsed.mid, page=1, page_end=3)
    history = (ToolObservation(1, "read_source", result),)
    assert validate_reply(parsed.conn, f"原文 [材料{parsed.mid}/第2页]", history) is None
    assert validate_reply(parsed.conn, f"原文 [材料{parsed.mid}/第1页]", history) is None
    for page in (3, 4):
        assert validate_reply(parsed.conn, f"原文 [材料{parsed.mid}/第{page}页]", history) is not None
    assert validate_reply(parsed.conn, "不带引用", history) is not None
    assert validate_reply(parsed.conn, f"原文 [材料{parsed.mid}/第2页]", ()) is not None


@pytest.mark.parametrize("change", ["text", "missing"])
def test_pdf_source_citation_detects_changed_or_missing_original(parsed, change):
    result = reader(parsed).read_source(parsed.mid, page=2)
    history = (ToolObservation(1, "read_source", result),)
    if change == "missing":
        parsed.directory.joinpath("result.zip").unlink()
    else:
        parsed.layout["pdf_info"][1]["preproc_blocks"] = [block("Changed original")]
        parsed.directory.joinpath("result.zip").write_bytes(zipped(extra={"layout.json": json.dumps(parsed.layout)}))
    checked = validate_reply(parsed.conn, f"原文 [材料{parsed.mid}/第2页]", history)
    assert checked is not None and "重新读取" in checked.reason
