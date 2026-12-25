"""Local tests: synthetic model/provider responses, real caches/SQLite/indexes/MCP."""

import asyncio
from dataclasses import asdict
import json

import pytest
import requests

from studypilot.agent.context import TaskContext
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.agent.runtime import AgentRuntime, RuntimeStatus
from studypilot.errors import DataError, NetworkError
from studypilot.kb.bm25 import Bm25Index
from studypilot.mcp.client import MCPClient, VideoMCPClient
from studypilot.mcp.notes import create_server
from studypilot.pipeline.pdf import notes as paper
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.document import DocumentStage
from studypilot.pipeline.pdf.layout import blocks_digest
from studypilot.pipeline.pdf.mineru import _save
from studypilot.pipeline.pdf.notes import PaperNotesStage, read_note_state
from studypilot.skills.loader import SkillLoader
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.storage.ownership import material_ownership
from studypilot.tools.contract import ToolResult
from studypilot.tools.readers import ReadTools
from studypilot.tools.video import VideoTools
from test_pdf_document import LLM, make_pdf, text
from test_pdf_mineru import env, zipped, response, task, CONFIG as PARSER_CONFIG
from test_runtime import Model as AgentModel, tool, reply

REAL_HTTP_REQUEST = requests.Session.request


def output(*indices):
    return json.dumps([{"section": "实验方法", "items": [
        {"text": f"原文来源{index}的蒸馏实验方法", "source_indices": [index]} for index in indices]}], ensure_ascii=False)


class Model:
    def __init__(self, *values):
        self.values, self.calls = iter(values), []

    def invoke(self, messages, **options):
        self.calls.append((messages, options))
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value


@pytest.fixture
def ready(env):
    _save(env.directory / "blocks.json", {"version": 1, "blocks": [
        asdict(PdfBlock(f"Native distillation method page {p}", "text", p)) for p in range(1, 5)]})
    pages = [{"page_idx": i, "preproc_blocks": [{"lines": [{"spans": [
        {"type": "text", "content": f"Native distillation method page {i + 1}" + " native" * 400}]}]}]} for i in range(4)]
    env.directory.joinpath("result.zip").write_bytes(zipped(extra={"layout.json": json.dumps({"pdf_info": pages})}))
    _save(env.directory / "document.json", {"version": 1, "blocks_sha256": blocks_digest(env.db, env.mid), "page_count": 4, "figures": []})
    return env


def stage(env, model=None, indexer=None):
    return PaperNotesStage(env.db, llm_config=LLM, model=model or Model(output(0, 2), output(0), output(0, 1, 2)), indexer=indexer)


def local_index(db, mid):
    """Real BM25 with an explicitly simulated vector completion flag; separate test uses real Chroma."""
    conn = connect(db)
    try:
        Bm25Index(conn).rebuild(mid)
        conn.execute("UPDATE materials SET indexed_at=1 WHERE id=?", (mid,))
        conn.commit()
        return ToolResult.ok({"material_id": mid})
    finally:
        conn.close()


def test_generation_commits_page_notes_versions_and_bm25(ready):
    result = stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid)
    assert result.is_ok and result.data["stage_complete"] and result.data["coverage_complete"]
    rows = repo.list_notes(ready.conn, ready.mid)
    assert [n["page"] for n in rows] == [1, 3, 4] and all(n["start_ms"] is None for n in rows)
    assert all(n["prompt_version"] == "paper-merge-v4" and n["skill_name"] is None for n in rows)
    assert repo.get_material(ready.conn, ready.mid)["status"] == "done"
    assert Bm25Index(ready.conn).query("蒸馏", material_id=ready.mid)[0]["page"] in (1, 3, 4)
    assert ReadTools(ready.conn).list_materials().data["materials"][0]["pdf_parse"]["paper_notes"]["batches_complete"] == 2
    assert not ready.calls


def test_resume_only_missing_batch_keeps_intermediate_body_private(ready):
    model = Model(output(0), KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert len(model.calls) == 2 and read_note_state(ready.db, ready.mid)["missing_pages"] == [4]
    note = ReadTools(ready.conn).get_note(ready.mid)
    assert not note.is_ok and note.data["notes"] == []
    resumed = Model(output(0), output(0, 1))
    result = stage(ready, resumed, local_index).execute("generate_paper_notes", ready.mid)
    assert result.is_ok and len(resumed.calls) == 2
    assert [n["page"] for n in repo.list_notes(ready.conn, ready.mid)] == [1, 4]


@pytest.mark.parametrize("bad", ["bad json", '[{"section":" ","items":[{"text":"x","source_indices":[0]}]}]',
    output(9), '[{"section":"x","items":[{"text":"x","source_indices":[true]}]}]',
    '[{"section":"x","items":[{"text":"[本节未完成]","source_indices":[0]}]}]',
    '[{"section":"x","items":[{"text":"x","source_indices":[0],"page":9}]}]'])
def test_invalid_output_uses_two_attempts_feedback_and_idempotent_page_markers(ready, bad):
    model = Model(bad, bad)
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert result.outcome.value == "incomplete" and len(model.calls) == 2
    assert "上次产出未通过校验" in model.calls[1][0][0]["content"]
    rows = repo.list_notes(ready.conn, ready.mid)
    assert [n["page"] for n in rows] == [1, 2, 3] and all(n["text"] == "[本节未完成]" for n in rows)
    assert repo.get_material(ready.conn, ready.mid)["notes_merged_at"] is None
    assert not stage(ready, Model(bad, bad)).execute("generate_paper_notes", ready.mid).is_ok
    assert len(repo.list_notes(ready.conn, ready.mid)) == 3
    assert stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid).is_ok
    assert all(n["text"] != "[本节未完成]" for n in repo.list_notes(ready.conn, ready.mid))


def test_format_feedback_can_correct_on_second_attempt(ready):
    model = Model(output(99), output(0), output(0), output(0, 1))
    assert stage(ready, model, local_index).execute("generate_paper_notes", ready.mid).is_ok
    assert len(model.calls) == 4 and "source_indices" in model.calls[1][0][0]["content"]


def test_merge_failure_preserves_all_drafts_and_marks_only_actual_source_pages(ready):
    model = Model(output(0), output(0), output(99), output(99))
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert not result.is_ok and len(model.calls) == 4
    assert read_note_state(ready.db, ready.mid)["coverage_complete"]
    assert [n["page"] for n in repo.list_notes(ready.conn, ready.mid)] == [1, 4]
    resumed = Model(output(0, 1))
    assert stage(ready, resumed, local_index).execute("generate_paper_notes", ready.mid).is_ok
    assert len(resumed.calls) == 1


def test_paper_answer_uses_page_coverage_not_a_video_segment_plan(ready):
    from retrieval_reference import LegacyRetriever
    from studypilot.kb.search import SearchTool
    assert stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid).is_ok
    result = SearchTool(ready.conn, retriever=LegacyRetriever(ready.conn)).search("蒸馏实验", material_id=ready.mid)
    assert result.is_ok and result.data["coverage_unknown_material_ids"] == []
    assert result.data["evidence"][0]["page"] in (1, 3, 4) and not result.data["missing_segments"]


def test_final_sql_failure_does_not_regenerate_successful_merge(ready):
    ready.conn.executescript("CREATE TRIGGER reject_paper BEFORE INSERT ON notes WHEN NEW.text!='[本节未完成]' BEGIN SELECT RAISE(ABORT,'simulated SQL failure'); END;")
    model = Model(output(0), output(0), output(0, 1))
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert not result.is_ok and len(model.calls) == 3
    assert repo.get_material(ready.conn, ready.mid)["notes_merged_at"] is None
    assert repo.list_notes(ready.conn, ready.mid) == []
    ready.conn.execute("DROP TRIGGER reject_paper")
    ready.conn.commit()
    resumed = Model()
    assert stage(ready, resumed, local_index).execute("generate_paper_notes", ready.mid).is_ok
    assert not resumed.calls


def test_only_index_missing_retries_no_generation_and_reuses_note_ids(ready, monkeypatch):
    def failed(*args):
        raise OSError("simulated index unavailable")
    result = stage(ready, indexer=failed).execute("generate_paper_notes", ready.mid)
    assert result.outcome.value == "degraded" and result.data["final_note_ready"] and result.data["stage_complete"]
    assert not result.data["vector_index_complete"]
    before = repo.list_notes(ready.conn, ready.mid)
    monkeypatch.setattr(paper, "load_llm_config", lambda: pytest.fail("no model config needed for completed notes"))
    ready.source.unlink()
    result = PaperNotesStage(ready.db, indexer=local_index).execute("generate_paper_notes", ready.mid)
    assert result.is_ok and result.data["reused"]
    assert repo.list_notes(ready.conn, ready.mid) == before


@pytest.mark.parametrize("missing", ["document.json", "result.zip"])
def test_missing_required_products_does_not_generate_or_guess_pages(ready, missing):
    ready.directory.joinpath(missing).unlink()
    model = Model()
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert not result.is_ok and not model.calls and not repo.list_notes(ready.conn, ready.mid)


def test_pending_figures_require_parse_but_explicit_missing_figures_can_continue(ready):
    path = ready.directory / "document.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["figures"] = [{"page": 1, "bbox": None, "block_index": None, "model": None, "description": None}]
    _save(path, document)
    model = Model()
    assert not stage(ready, model).execute("generate_paper_notes", ready.mid).is_ok and not model.calls
    document["figures"][0]["description"] = "[缺画面]"
    _save(path, document)
    result = stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid)
    assert result.outcome.value == "degraded" and result.data["stage_complete"] and "图表" in result.reason


def test_prompt_keeps_body_and_visual_separate_and_uses_independent_version(ready):
    document = json.loads(ready.directory.joinpath("document.json").read_text(encoding="utf-8"))
    document["figures"] = [{"page": 1, "bbox": None, "block_index": None, "model": "vision", "description": "Conflicting visual hint"}]
    _save(ready.directory / "document.json", document)
    model = Model(output(0), output(0), output(0, 1))
    assert stage(ready, model, local_index).execute("generate_paper_notes", ready.mid).is_ok
    prompt = model.calls[0][0][0]["content"]
    assert all(s in prompt for s in ("冲突以原文为准", "辅助", '"body"', '"auxiliary_figures"', "Conflicting visual hint"))
    assert "load_tools" not in prompt and "ask_user" not in prompt


def test_reference_only_batch_can_be_empty_without_fabricating_notes_for_each_page(ready):
    model = Model(output(0), "[]", output(0))
    result = stage(ready, model, local_index).execute("generate_paper_notes", ready.mid)
    assert result.is_ok and result.data["coverage_complete"] and result.data["note_count"] == 1
    assert read_note_state(ready.db, ready.mid)["missing_pages"] == []
    assert repo.list_notes(ready.conn, ready.mid)[0]["page"] == 1


def test_no_usable_research_content_does_not_publish_empty_note(ready):
    model = Model("[]", "[]")
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert not result.is_ok and "没有可合并" in result.reason and len(model.calls) == 2
    assert repo.get_material(ready.conn, ready.mid)["notes_merged_at"] is None


def test_stale_cache_is_not_applied_to_changed_input(ready):
    with pytest.raises(KeyboardInterrupt):
        stage(ready, Model(output(0), KeyboardInterrupt())).execute("generate_paper_notes", ready.mid)
    document = json.loads(ready.directory.joinpath("document.json").read_text(encoding="utf-8"))
    document["figures"] = [{"page": 1, "bbox": None, "block_index": None, "model": None, "description": "Changed visual"}]
    _save(ready.directory / "document.json", document)
    model = Model()
    result = stage(ready, model).execute("generate_paper_notes", ready.mid)
    assert not result.is_ok and "原始输入变化" in result.reason and not model.calls


def test_same_material_ownership_prevents_duplicate_generation(ready):
    model = Model()
    with material_ownership(ready.db, ready.mid):
        assert not stage(ready, model).execute("generate_paper_notes", ready.mid).is_ok
    assert not model.calls


def test_formal_paper_skill_discovery_is_metadata_only_and_not_question_answering():
    method = SkillLoader().get("paper-notes")
    assert all(s in method["description"] for s in ("将PDF论文整理", "何时使用", "何时不使用"))
    assert all(s in method["content"] for s in ('load_tools(group="paper-notes")', "ask_user", "wait_for=processing", "missing_pages", "不执行问答"))
    assert "search_notes" not in method["content"] and "output_contract" not in method
    context = build_agent_input("整理论文", default_registry()).messages[1]["content"]
    assert "paper-notes" in context and method["content"] not in context and "generate_paper_notes" not in context


def test_notes_mcp_schema_exposes_only_material_id_and_routes_new_stage(ready):
    tools = asyncio.run(create_server(ready.db).list_tools())
    schema = next(t for t in tools if t.name == "generate_paper_notes").input_schema
    assert set(schema["properties"]) == {"material_id"} and schema["required"] == ["material_id"]
    assert stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid).is_ok
    client = MCPClient(ready.db, domains=("notes",))
    meta = {"studypilot": {"task_id": "paper-fixture", "material_id": ready.mid, "operations": ["generate_paper_notes"]}}
    try:
        denied = client.request("notes", "generate_paper_notes", {"material_id": ready.mid}, short=False)
        assert denied.data["confirmation_required"]
        result = client.request("notes", "generate_paper_notes", {"material_id": ready.mid}, meta=meta, short=False)
        assert result.is_ok and result.data["reused"] and result.data["stage_complete"]
        invalid = client.request("notes", "generate_paper_notes", {"material_id": ready.mid, "path": "untrusted"}, meta=meta, short=False)
        assert not invalid.is_ok
    finally:
        client.close()


def test_background_wait_resume_uses_real_notes_mcp_and_selected_paper_skill(ready):
    assert stage(ready, indexer=local_index).execute("generate_paper_notes", ready.mid).is_ok
    tools = VideoTools(ready.db, client=VideoMCPClient(ready.db))
    context = TaskContext("paper-background", "整理并交付论文笔记", (ready.mid,),
                          authorization_scope=({"material_id": ready.mid, "operations": ("generate_paper_notes",)},))
    registry = default_registry(ready.conn, video_tools=tools)
    model = AgentModel({"type": "tool", "name": "load_skill", "arguments": {"name": "paper-notes"}}, tool("load_tools", group="paper-notes"),
                       tool("generate_paper_notes", material_id=ready.mid), reply("已交付带物理页定位的笔记"))
    runtime = AgentRuntime(context, registry, LLM, model=model)
    try:
        state = runtime.run(max_steps=3)
        assert state.status is RuntimeStatus.WAITING
        assert tools.wait(context.task_id, "generate_paper_notes", ready.mid, 45)
        assert tools.resume(runtime) and not tools.resume(runtime)
        assert runtime.step().status is RuntimeStatus.DONE
    finally:
        tools.close()


@pytest.mark.parametrize("backend", ["mineru", "pdfplumber"])
def test_local_pdf_parse_to_final_notes_and_search_both_backends(env, monkeypatch, backend):
    from studypilot.pipeline.pdf.mineru import MinerUClient
    from studypilot.pipeline.pdf.parser import PdfParser
    env.source.write_bytes(make_pdf(text("Distillation experiment setup"), text("Distillation experiment results")))
    if backend == "mineru":
        content = [{"type": "text", "text": f"Distillation experiment page {i + 1}", "page_idx": i} for i in range(2)]
        layout = {"pdf_info": [{"page_idx": i, "preproc_blocks": [{"lines": [{"spans": [
            {"type": "text", "content": item["text"]}]}]}]} for i, item in enumerate(content)]}
        env.queued.extend([response({"batch_id": "batch", "file_urls": ["https://upload.invalid/file"]}), response(), task(),
                           response(content=zipped(content, extra={"layout.json": json.dumps(layout)}))])
    else:
        def fail(*args):
            raise NetworkError("simulated primary provider failure")
        monkeypatch.setattr(MinerUClient, "_parse_owned", fail)
    parsed = DocumentStage(env.db, parser=PdfParser(MinerUClient(PARSER_CONFIG))).execute("parse_document", env.mid)
    assert parsed.data["stage_complete"] and parsed.data["pdf_parse"]["backend"] == backend
    result = stage(env, Model(output(0, 1), output(0, 1)), local_index).execute("generate_paper_notes", env.mid)
    assert result.data["stage_complete"] and [n["page"] for n in repo.list_notes(env.conn, env.mid)] == [1, 2]
    assert Bm25Index(env.conn).query("蒸馏", material_id=env.mid)
    if backend == "pdfplumber":
        assert result.outcome.value == "degraded" and "阅读顺序可能偏差" in result.reason


def test_paper_notes_enter_real_chroma_and_keep_pdf_locations(ready, chroma_server, monkeypatch):
    from studypilot.kb.vector import VectorIndex
    from test_vector import KB, Client, vector
    def local_only(session, method, url, **kwargs):
        assert url.startswith(f"http://127.0.0.1:{chroma_server.port}/")
        return REAL_HTTP_REQUEST(session, method, url, **kwargs)
    monkeypatch.setattr(requests.Session, "request", local_only)
    def index(db, mid):
        conn = connect(db)
        try:
            Bm25Index(conn).rebuild(mid)
            result = VectorIndex(conn, config=KB, settings=chroma_server, client=Client()).rebuild(mid)
            return ToolResult.ok(result)
        finally:
            conn.close()
    assert stage(ready, indexer=index).execute("generate_paper_notes", ready.mid).is_ok
    vectors = VectorIndex(ready.conn, config=KB, settings=chroma_server, client=Client())
    for note in repo.list_notes(ready.conn, ready.mid):
        hit = vectors.query(vector(note["text"]), material_id=ready.mid, limit=1)[0]
        assert hit["page"] == note["page"] and hit["start_ms"] is None
