"""Content boundaries and multi-page provenance: synthetic generation, real local stores."""

from dataclasses import asdict
import json

import pytest

from studypilot.agent.context import TaskContext, ToolObservation, render_context
from studypilot.agent.registry import default_registry
from studypilot.config import ContextConfig
from studypilot.errors import DataError, ParamError
from studypilot.kb.search import SearchTool, citation_label, validate_reply
from studypilot.kb.bm25 import Bm25Index
from studypilot.kb.entries import final_entries
from studypilot.mcp.client import MCPClient
from studypilot.pipeline.pdf import content
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.layout import blocks_digest
from studypilot.pipeline.pdf.mineru import _save
from studypilot.pipeline.pdf.notes import read_note_state
from studypilot.pipeline.pdf.source import read_cached_page_blocks, read_cached_pages
from studypilot.skills.paper import checked_paper_output
from studypilot.storage import repository as repo
from studypilot.storage.db import connect, init_schema
from studypilot.tools.readers import ReadTools
from test_pdf_mineru import env, zipped
from test_paper_notes import Model, stage, local_index, output, REAL_HTTP_REQUEST
from test_pdf_document import LLM
from retrieval_reference import LegacyRetriever


def native(text, kind="text"):
    return {"type": kind, "lines": [{"spans": [{"content": text}]}]}


def install(env, pages):
    _save(env.directory / "blocks.json", {"version": 1, "blocks": [
        asdict(PdfBlock("Possibly merged native block", "text", 1))]})
    layout = {"pdf_info": [{"page_idx": i, "preproc_blocks": page} for i, page in enumerate(pages)]}
    env.directory.joinpath("result.zip").write_bytes(zipped(extra={"layout.json": json.dumps(layout)}))
    _save(env.directory / "document.json", {"version": 1, "blocks_sha256": blocks_digest(env.db, env.mid),
                                           "page_count": len(pages), "figures": []})
    return env


def multi(*indices, section="研究方法", text="该实验在指定条件下使用蒸馏方法并记录了结果。"):
    return json.dumps([{"section": section, "items": [{"text": text, "source_indices": list(indices)}]}], ensure_ascii=False)


@pytest.fixture
def paper(env):
    return install(env, [[native("Introduction ending"), native("Method", "title"), native("Distillation conditions")],
                         [native("Distillation corresponding result"), native("Limitations", "title"), native("Single host only")],
                         [], [native("Another experiment, different conditions")]])


def test_physical_blocks_keep_same_page_headings_and_cross_page_continuation(paper):
    pages = read_cached_page_blocks(paper.db, paper.mid)
    assert [b["type"] for b in pages[0]] == ["text", "heading", "text"]
    assert "Possibly merged" not in json.dumps(pages)
    sources, batches = content.content_batches(pages)
    assert sources[2]["heading"] == sources[3]["heading"] == "Method"
    assert sources[4]["heading"] == sources[5]["heading"] == "Limitations"
    assert sources[3]["page"] == sources[4]["page"] == 2
    assert len(batches) == 1 and batches[0]["pages"] == [1, 2, 4]
    assert read_cached_pages(paper.db, paper.mid)[2] == ""


def test_long_chapter_splits_by_paragraph_not_page_and_retains_small_context(monkeypatch):
    monkeypatch.setattr(content, "TARGET_CHARS", 50)
    monkeypatch.setattr(content, "MAX_CHARS", 70)
    monkeypatch.setattr(content, "CONTEXT_CHARS", 35)
    sources, batches = content.content_batches([[{"type": "heading", "text": "Method"},
        *[{"type": "text", "text": str(i) * 30} for i in range(5)]]])
    assert len(batches) == 3
    assert [n for b in batches for n in b["source_ids"]] == list(range(len(sources)))
    assert batches[1]["context_ids"] == [batches[0]["source_ids"][-1]]
    assert all(s["heading"] == "Method" for s in sources)
    assert all(sum(len(sources[n]["body"]) for n in b["source_ids"]) <= 70 for b in batches)


def test_oversized_paragraph_keeps_all_text_and_page_provenance(monkeypatch):
    monkeypatch.setattr(content, "MAX_CHARS", 40)
    text = "First sentence. Second sentence! " + "长句" * 35 + "。最后一句。"
    sources, batches = content.content_batches([[{"type": "text", "text": text}]])
    assert "".join(s["body"] for s in sources) == text
    assert all(len(s["body"]) <= 40 and s["page"] == 1 for s in sources)
    assert len(batches) > 1


def test_generated_note_can_span_pages_but_not_inherit_whole_chapter_sources(paper):
    model = Model(multi(2, 3), multi(0))
    assert stage(paper, model, local_index).execute("generate_paper_notes", paper.mid).is_ok
    note = repo.list_notes(paper.conn, paper.mid)[0]
    assert note["page"] == 1 and repo.note_pages(note) == [1, 2]
    cache = json.loads(paper.directory.joinpath("notes.json").read_text("utf-8"))
    assert cache["version"] == 2 and cache["merged"][0]["source_ids"] == [2, 3]
    assert cache["merged"][0]["pages"] == [1, 2] and 4 not in cache["merged"][0]["pages"]
    assert ReadTools(paper.conn).get_note(paper.mid).data["notes"][0]["pages"] == [1, 2]
    assert read_note_state(paper.db, paper.mid)["coverage_complete"]
    prompt = model.calls[0][0][0]["content"]
    assert '"heading": "Method"' in prompt and "不为换页拆碎" in prompt


def test_merge_can_combine_selected_drafts_and_keeps_only_their_pages(paper):
    model = Model(output(2, 3, 6), multi(0, 1))
    assert stage(paper, model, local_index).execute("generate_paper_notes", paper.mid).is_ok
    assert repo.note_pages(repo.list_notes(paper.conn, paper.mid)[0]) == [1, 2]


def test_multi_page_note_sql_failure_reuses_successful_merge(paper):
    paper.conn.executescript("CREATE TRIGGER reject_note BEFORE INSERT ON notes BEGIN SELECT RAISE(ABORT,'fixture'); END;")
    model = Model(multi(2, 3), multi(0))
    assert not stage(paper, model).execute("generate_paper_notes", paper.mid).is_ok
    assert len(model.calls) == 2 and not repo.list_notes(paper.conn, paper.mid)
    paper.conn.execute("DROP TRIGGER reject_note")
    paper.conn.commit()
    resumed = Model()
    assert stage(paper, resumed, local_index).execute("generate_paper_notes", paper.mid).is_ok
    assert not resumed.calls and repo.note_pages(repo.list_notes(paper.conn, paper.mid)[0]) == [1, 2]


def test_same_page_coverage_waits_for_every_content_batch(env, monkeypatch):
    monkeypatch.setattr(content, "TARGET_CHARS", 50)
    monkeypatch.setattr(content, "MAX_CHARS", 70)
    install(env, [[native("a" * 30), native("b" * 30), native("c" * 30)]])
    with pytest.raises(KeyboardInterrupt):
        stage(env, Model(output(0), KeyboardInterrupt())).execute("generate_paper_notes", env.mid)
    assert read_note_state(env.db, env.mid)["missing_pages"] == [1]
    assert ReadTools(env.conn).get_note(env.mid).data["notes"] == []
    assert stage(env, Model(output(1), multi(0, 1)), local_index).execute("generate_paper_notes", env.mid).is_ok
    assert read_note_state(env.db, env.mid)["missing_pages"] == []


@pytest.mark.parametrize("indices", [[], [0, 0], [True], [-1], [5], ["0"]])
def test_source_list_validation_returns_feedback_and_accepts_corrected_output(indices):
    attempts, failures = [], []
    def generate(errors):
        attempts.append(errors)
        return json.loads(multi(*indices if len(attempts) == 1 else [0]))
    result = checked_paper_output("draft", generate, failures.append, 2)
    assert result.passed and len(attempts) == 2 and attempts[1] and not failures


def test_sparse_source_pages_are_stored_and_read_without_invented_middle_pages(paper):
    repo.replace_notes(paper.conn, paper.mid, [("方法", "蒸馏条件和结果", [1, 4])], location="page", mark_merged=True)
    note = repo.list_notes(paper.conn, paper.mid)[0]
    assert repo.note_pages(note) == [1, 4]
    result = ReadTools(paper.conn).read_source(paper.mid, pages=[4, 1])
    assert result.is_ok and [p["page"] for p in result.data["pages"]] == [1, 4]
    assert "Distillation corresponding result" not in result.data["text"]
    assert "page_end" not in result.data


@pytest.mark.parametrize("pages", [[], [True], [0], [-1], ["1"], [1, 1], [1, 5]])
def test_invalid_source_page_lists_rejected(paper, pages):
    with pytest.raises(ParamError):
        ReadTools(paper.conn).read_source(paper.mid, pages=pages)


def test_source_lists_are_exclusive_with_ranges_and_video(paper):
    with pytest.raises(ParamError):
        ReadTools(paper.conn).read_source(paper.mid, page=1, pages=[1])
    mid = repo.create_material(paper.conn, kind="video", duration_ms=1000)
    with pytest.raises(ParamError):
        ReadTools(paper.conn).read_source(mid, start_ms=0, end_ms=1000, pages=[1])


def test_multi_source_citation_survives_context_clipping_and_detects_changed_pages(paper):
    repo.replace_notes(paper.conn, paper.mid, [("实验", "蒸馏实验", [1, 4])], location="page", mark_merged=True)
    Bm25Index(paper.conn).rebuild(paper.mid)
    result = SearchTool(paper.conn, retriever=LegacyRetriever(paper.conn)).search("蒸馏", paper.mid)
    citation = result.data["evidence"][0]
    assert citation["label"] == f"[材料{paper.mid}/条目{citation['note_id']}/第1、4页]"
    history = [ToolObservation(1, "search_notes", result)]
    assert validate_reply(paper.conn, result.data["evidence"][0]["text"] + result.data["evidence"][0]["label"], history) is None
    rendered = render_context("核对", default_registry(), history=history, config=ContextConfig(0, 0))
    assert '"pages": [1, 4]' in rendered
    task = TaskContext("preserve", "核对", evidence=({"material_id": paper.mid, "page": 1, "pages": [1, 4]},))
    assert task.evidence[0]["pages"] == [1, 4]
    paper.conn.execute("UPDATE notes SET pages_json='[1,2]' WHERE id=?", (citation["note_id"],))
    paper.conn.commit()
    assert validate_reply(paper.conn, result.data["evidence"][0]["text"] + result.data["evidence"][0]["label"], history).outcome.value == "incomplete"


@pytest.mark.parametrize("pages", [[True], [2, 1], [1, 1], [], [0]])
def test_invalid_multi_page_citations_rejected(pages):
    with pytest.raises(DataError):
        citation_label({"material_id": 1, "page": 1, "pages": pages})


def test_source_change_invalidates_indexes_even_if_text_and_anchor_are_unchanged(paper):
    repo.replace_notes(paper.conn, paper.mid, [("方法", "蒸馏实验", [1, 4])], location="page", mark_merged=True)
    Bm25Index(paper.conn).rebuild(paper.mid)
    before = final_entries(paper.conn, paper.mid)[0]
    paper.conn.execute("UPDATE notes SET pages_json='[1,2]' WHERE material_id=?", (paper.mid,))
    paper.conn.commit()
    assert final_entries(paper.conn, paper.mid)[0] != before and not Bm25Index(paper.conn).is_ready(paper.mid)


def test_legacy_single_page_cache_and_note_reuse_without_model_or_rewriting(env):
    from studypilot.pipeline.pdf.notes import _input_digest
    install(env, [[native("Old single page research")]])
    entries = [{"section": "旧笔记", "text": "旧版生成的研究内容", "page": 1}]
    _save(env.directory / "notes.json", {"version": 1, "input_digest": _input_digest(env.directory), "page_count": 1,
        "batches": [{"pages": [1], "entries": entries, "prompt_version": "paper-draft-v1"}],
        "merged": entries, "merge_prompt_version": "paper-merge-v1"})
    before = env.directory.joinpath("notes.json").read_bytes()
    model = Model()
    assert stage(env, model, local_index).execute("generate_paper_notes", env.mid).is_ok
    assert not model.calls and env.directory.joinpath("notes.json").read_bytes() == before
    note = repo.list_notes(env.conn, env.mid)[0]
    assert note["prompt_version"] == "paper-merge-v1" and note["pages_json"] is None
    assert "pages_json" not in final_entries(env.conn, env.mid)[1][0]


def test_real_stdio_reads_sparse_page_list_and_rejects_non_integer_pages(paper):
    client = MCPClient(paper.db, domains=("materials",))
    try:
        result = client.request("materials", "read_source", {"material_id": paper.mid, "pages": [1, 4]})
        assert result.is_ok and [p["page"] for p in result.data["pages"]] == [1, 4]
        with pytest.raises(DataError):
            client.request("materials", "read_source", {"material_id": paper.mid, "pages": [True]})
    finally:
        client.close()


def test_same_page_notes_can_have_different_sections_and_keep_condition_result_together(paper):
    draft = json.loads(multi(2, 3)) + json.loads(multi(5, section="研究限制", text="本次实验仅验证单机环境。"))
    model = Model(json.dumps(draft), json.dumps([
        {"section": "研究方法", "items": [{"text": "在指定条件下蒸馏并获得实验结果。", "source_indices": [0]}]},
        {"section": "研究限制", "items": [{"text": "本次实验仅验证单机环境。", "source_indices": [1]}]}]))
    assert stage(paper, model, local_index).execute("generate_paper_notes", paper.mid).is_ok
    notes = ReadTools(paper.conn).get_note(paper.mid).data["notes"]
    assert [(n["section"], n["pages"]) for n in notes] == [("研究方法", [1, 2]), ("研究限制", [2])]


@pytest.mark.parametrize("change", ["source", "pages", "batch"])
def test_cache_rejects_changed_provenance_without_regeneration(paper, change):
    assert stage(paper, Model(multi(2, 3), multi(0)), local_index).execute("generate_paper_notes", paper.mid).is_ok
    path = paper.directory / "notes.json"
    cache = json.loads(path.read_text("utf-8"))
    if change == "source":
        cache["merged"][0]["source_ids"] = [99]
    elif change == "pages":
        cache["merged"][0]["pages"] = [1, 4]
    else:
        cache["batches"][0]["source_ids"] = [0]
    _save(path, cache)
    with pytest.raises(DataError, match="缓存无效"):
        read_note_state(paper.db, paper.mid)


def test_legacy_incomplete_batches_resume_with_existing_boundaries_and_new_contract(env):
    from studypilot.pipeline.pdf.notes import _input_digest
    install(env, [[native("Research page one")], [native("Research page two")],
                  [native("Research page three")], [native("Research page four")]])
    first = [{"section": "旧草稿", "text": "旧批次实验条件", "page": 1}]
    _save(env.directory / "notes.json", {"version": 1, "input_digest": _input_digest(env.directory), "page_count": 4,
        "batches": [{"pages": [1, 2, 3], "entries": first, "prompt_version": "paper-draft-v1"},
                    {"pages": [4], "entries": None, "prompt_version": None}],
        "merged": None, "merge_prompt_version": None})
    model = Model(output(0), multi(0, 1))
    assert stage(env, model, local_index).execute("generate_paper_notes", env.mid).is_ok
    assert len(model.calls) == 2 and repo.note_pages(repo.list_notes(env.conn, env.mid)[0]) == [1, 4]
    cache = json.loads(env.directory.joinpath("notes.json").read_text("utf-8"))
    assert cache["version"] == 1 and cache["batches"][0]["entries"] == first


def test_page_sources_change_during_retrieval_is_not_published(paper):
    repo.replace_notes(paper.conn, paper.mid, [("实验", "蒸馏实验", [1, 4])], location="page", mark_merged=True)
    class MutatingRetriever(LegacyRetriever):
        def query(self, question, *, material_id=None):
            result = super().query(question, material_id=material_id)
            row = result.data['matches'][0]
            other = connect(paper.db)
            try:
                other.execute("UPDATE notes SET pages_json='[1,2]' WHERE id=?", (row['id'],))
                other.commit()
            finally:
                other.close()
            return result
    result = SearchTool(paper.conn, retriever=MutatingRetriever(paper.conn)).search("蒸馏", paper.mid)
    assert result.data['state'] == 'source_changed' and 'evidence' not in result.data



@pytest.mark.parametrize("pages", [[], [2, 1], [1, 1], [True], [0]])
def test_invalid_stored_pages_roll_back_notes_and_completion_together(paper, pages):
    with pytest.raises(ParamError):
        repo.replace_notes(paper.conn, paper.mid, [("实验", "蒸馏实验", pages)], location="page", mark_merged=True)
    assert not repo.list_notes(paper.conn, paper.mid)
    assert repo.get_material(paper.conn, paper.mid)["notes_merged_at"] is None


def test_real_chroma_returns_full_source_pages_and_rebuild_is_idempotent(paper, chroma_server, monkeypatch):
    import requests
    from studypilot.kb.vector import VectorIndex
    from test_vector import KB, Client, vector
    def local_only(session, method, url, **kwargs):
        assert url.startswith(f"http://127.0.0.1:{chroma_server.port}/")
        return REAL_HTTP_REQUEST(session, method, url, **kwargs)
    monkeypatch.setattr(requests.Session, "request", local_only)
    repo.replace_notes(paper.conn, paper.mid, [("实验", "蒸馏实验", [1, 4])], location="page", mark_merged=True)
    index = VectorIndex(paper.conn, config=KB, settings=chroma_server, client=Client())
    assert index.rebuild(paper.mid)["vector_index_complete"]
    note = repo.list_notes(paper.conn, paper.mid)[0]
    assert repo.note_pages(index.query(vector(note["text"]), material_id=paper.mid, limit=1)[0]) == [1, 4]
    assert index.rebuild(paper.mid)["reused"]
