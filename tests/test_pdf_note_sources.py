"""Exact source selection and plain-text UI; real SQLite, synthetic generation only."""

import json

import pytest

from studypilot.pipeline.pdf.citations import read_note_sources
from studypilot.storage import repository as repo
from studypilot.ui.materials import note_snapshot
from studypilot.ui.source import readable_text
from test_pdf_mineru import env
from test_paper_content import paper, multi
from test_paper_notes import Model, local_index, stage
from test_ui_materials import app, button


def publish(paper, *indices):
    assert stage(paper, Model(multi(*indices), multi(0)), local_index).execute(
        "generate_paper_notes", paper.mid).is_ok
    return repo.list_notes(paper.conn, paper.mid)[0]["id"]


def test_exact_selected_sources_span_pages_without_other_page_content(paper):
    nid = publish(paper, 2, 3)
    before = list(paper.conn.iterdump())
    for _ in range(2):
        result, selected, source = note_snapshot(paper.db, paper.mid, nid)
        assert source.data["source_scope"] == "note_sources"
        assert [b["page"] for b in source.data["blocks"]] == [1, 2]
        assert [b["text"] for b in source.data["blocks"]] == [
            "Distillation conditions", "Distillation corresponding result"]
        assert "Single host only" not in str(source.data["blocks"])
        assert "Possibly merged" not in str(source.data["blocks"])
        assert selected["pages"] == [1, 2] and result.data["final_note_ready"]
    assert list(paper.conn.iterdump()) == before
    assert not paper.calls


def test_single_page_note_does_not_display_whole_page_as_its_sources(paper):
    nid = publish(paper, 5)
    _, _, source = note_snapshot(paper.db, paper.mid, nid)
    assert source.data["blocks"] == [{"source_id": 5, "page": 2, "type": "text", "text": "Single host only"}]


@pytest.mark.parametrize("change", ["missing", "changed_text", "ambiguous"])
def test_old_or_unmatched_checkpoint_explicitly_degrades_without_guessing(paper, change):
    nid = publish(paper, 2, 3)
    path = paper.directory / "notes.json"
    if change == "missing":
        path.unlink()
    else:
        cache = json.loads(path.read_text("utf-8"))
        if change == "changed_text":
            cache["merged"][0]["text"] = "Different published text"
        else:
            cache["merged"].append(dict(cache["merged"][0]))
        path.write_text(json.dumps(cache), "utf-8")
    _, _, source = note_snapshot(paper.db, paper.mid, nid)
    assert source.outcome.value == "degraded"
    assert "段落映射" in source.reason and source.data["source_scope"] == "physical_pages"
    assert "blocks" not in source.data


def test_source_recovery_checks_material_identity(paper):
    nid = publish(paper, 2)
    _, note, _ = note_snapshot(paper.db, paper.mid, nid)
    assert read_note_sources(paper.db, paper.mid, {**note, "material_id": paper.mid + 1}) is None


def test_text_reflows_chinese_english_and_citations_without_changing_raw_source():
    raw = "中文段\n落<sup>[1]</sup>。\n\nArtificial intelli‐\ngence and self-\nlearning."
    assert readable_text(raw) == "中文段落[1]。\n\nArtificial intelligence and self-learning."
    assert "<sup>" in raw and "\n" in raw
    assert readable_text("a\nb", preserve_lines=True) == "a\nb"
    assert readable_text("<script>alert(1)</script>") == "<script>alert(1)</script>"


def test_ui_selected_sources_and_explicit_context_navigation_keep_citation(paper):
    nid = publish(paper, 2, 3)
    before = list(paper.conn.iterdump())
    at = app(paper.db)
    next(b for b in at.button if b.key == f"source-{paper.mid}-{nid}").click().run()
    assert not at.exception
    # The collapsed context contains a full page; the main source panel contains only selected blocks.
    assert any(t.value == "Distillation conditions" for t in at.text)
    assert any(t.value == "Distillation corresponding result" for t in at.text)
    context = next(e for e in at.expander if "相邻页" in e.label)
    assert any("Introduction ending" in t.value for t in context.text)
    assert at.code[0].value == "第1、2页"
    button(at, "下一页").click().run()
    assert not at.exception and at.code[0].value == "第1、2页"
    assert next(s for s in at.selectbox if s.label == "原文页").value == 2
    button(at, "下一页").click().run()
    context = next(e for e in at.expander if "相邻页" in e.label)
    assert any("没有已解析正文" in t.value for t in context.text)
    assert at.code[0].value == "第1、2页"  # Browsing page 3 does not invent a new citation.
    next(s for s in at.selectbox if s.label == "原文页").set_value(4).run()
    assert button(at, "下一页").disabled
    assert any("Another experiment" in t.value for t in next(e for e in at.expander if "相邻页" in e.label).text)
    assert list(paper.conn.iterdump()) == before
    assert not paper.calls
