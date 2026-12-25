"""Tests: synthetic PDFs, real local rendering, no paid services."""

from dataclasses import asdict
import json
from types import SimpleNamespace
import zlib

from PIL import Image, ImageStat
import pytest

from studypilot.config import LlmConfig
from studypilot.errors import DataError, NetworkError
from studypilot.pipeline.pdf import document, layout
from studypilot.pipeline.pdf.blocks import PdfBlock
from studypilot.pipeline.pdf.document import DocumentStage
from studypilot.pipeline.pdf.layout import inspect_pdf, read_document, render_figure
from studypilot.pipeline.pdf.mineru import MinerUClient, _save, read_cached_blocks
from studypilot.pipeline.pdf.parser import PdfParser
from studypilot.storage import repository as repo
from studypilot.storage.ownership import material_ownership
from studypilot.tools.readers import ReadTools
from test_pdf_mineru import CONFIG as PARSER_CONFIG, env


LLM = LlmConfig("https://unused.invalid", "never-return-this-key", "text-fixture", "vision-fixture")
GRAPHIC = "0 0 1 RG 4 w 80 200 m 300 600 l S 1 0 0 rg 100 150 100 70 re f"
IMAGE = "q 160 0 0 120 80 300 cm /Im1 Do Q"
SCAN = "q 612 0 0 792 0 0 cm /Im1 Do Q"


def make_pdf(*streams):
    """Minimal test document with shared font and a four-pixel raster XObject."""
    pixels = zlib.compress(bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"",
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               (f"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 "
                f"/Filter /FlateDecode /Length {len(pixels)} >>\nstream\n").encode() + pixels + b"\nendstream"]
    kids = []
    for content in streams:
        page_id, stream_id = len(objects) + 1, len(objects) + 2
        kids.append(f"{page_id} 0 R")
        objects.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
                        f"<< /Font << /F1 3 0 R >> /XObject << /Im1 4 0 R >> >> /Contents {stream_id} 0 R >>").encode())
        stream = content.encode()
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
    output, offsets = bytearray(b"%PDF-1.4\n"), [0]
    for index, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output.extend(f"{index} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    output.extend(b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:]))
    output.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return bytes(output)


def text(value="A neutral teaching paper", y=720):
    return f"BT /F1 12 Tf 72 {y} Td ({value}) Tj ET"


class Model:
    def __init__(self, *values):
        self.values = iter(values)
        self.calls = []

    def invoke(self, messages, *, model):
        self.calls.append((messages, model))
        value = next(self.values)
        if isinstance(value, BaseException):
            raise value
        return value


def seed_blocks(env, *blocks):
    _save(env.directory / "blocks.json", {"version": 1, "blocks": [asdict(b) for b in blocks]})


def stage(env, model=None):
    return DocumentStage(env.db, parser=PdfParser(MinerUClient(PARSER_CONFIG)), llm_config=LLM, model=model)


def test_normal_document_no_figures_does_not_need_model_or_generate_notes(env, monkeypatch):
    env.source.write_bytes(make_pdf(text()))
    seed_blocks(env, PdfBlock("Original body", "text", 1))
    monkeypatch.setattr(document, "load_llm_config", lambda: pytest.fail("text-only cache needs no model config"))
    result = DocumentStage(env.db).execute("parse_document", env.mid)
    assert result.is_ok and result.data["stage_complete"] and result.data["figures"] == []
    assert result.data["blocks"][0]["text"] == "Original body"
    material = repo.get_material(env.conn, env.mid)
    assert material["status"] == "processing" and material["notes_merged_at"] is None and material["indexed_at"] is None
    assert repo.list_notes(env.conn, env.mid) == [] and not env.calls
    state = ReadTools(env.conn).list_materials().data["materials"][0]["pdf_parse"]
    assert state["stage_complete"] and state["page_count"] == 1 and state["figures_total"] == 0


def test_primary_mapping_figure_is_rendered_described_and_cached_separately(env, monkeypatch):
    env.source.write_bytes(make_pdf(text(), text("Figure caption") + GRAPHIC))
    model = Model("Visible diagram with a rising blue line")
    result = stage(env, model).execute("parse_document", env.mid)
    assert result.is_ok and len(result.data["figures"]) == len(model.calls) == 1
    figure = result.data["figures"][0]
    assert figure["page"] == 2 and figure["scope"] == "page" and figure["block_index"] == 5
    assert figure["description"] == "Visible diagram with a rising blue line"
    assert read_cached_blocks(env.db, env.mid)[5].text == "Figure caption"
    messages, model_name = model.calls[0]
    assert model_name == LLM.vlm_model and "论文图表" in messages[0]["content"][0]["text"]
    assert messages[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert LLM.api_key not in json.dumps(result.to_dict()) and len(env.calls) == 4
    env.source.unlink()
    monkeypatch.setattr(document, "load_llm_config", lambda: pytest.fail("completed cache needs no credentials"))
    monkeypatch.setattr(document, "inspect_pdf", lambda *_: pytest.fail("do not repeat source inspection"))
    reused = DocumentStage(env.db).execute("parse_document", env.mid)
    assert reused.to_dict() == result.to_dict() and len(model.calls) == 1 and len(env.calls) == 4


def test_crop_has_correct_size_and_nonblank_pixels(env):
    env.source.write_bytes(make_pdf(text() + IMAGE))
    inspected = inspect_pdf(env.source)
    assert len(inspected["image_regions"]) == 1
    path = env.source.parent / "render.png"
    render_figure(env.source, inspected["image_regions"][0], path)
    with Image.open(path) as image:
        assert abs(image.width - 320) <= 2 and abs(image.height - 240) <= 2
        assert max(ImageStat.Stat(image.convert("RGB")).stddev) > 10


@pytest.mark.parametrize("streams", [(SCAN,), (text(), SCAN), (SCAN + text("Page 1", y=770),)])
def test_scan_and_mixed_scan_are_rejected_before_any_cloud_or_vlm(env, streams):
    env.source.write_bytes(make_pdf(*streams))
    result = stage(env, Model()).execute("parse_document", env.mid)
    assert result.outcome.value == "incomplete" and "疑似扫描页/纯位图页" in result.reason
    assert not result.data["stage_complete"] and not env.calls
    assert not (env.directory / "blocks.json").exists()
    assert repo.get_material(env.conn, env.mid)["status"] == "failed"


def test_pure_vector_figure_page_is_not_mistaken_for_scan(env):
    env.source.write_bytes(make_pdf(text(), GRAPHIC))
    seed_blocks(env, PdfBlock("Body", "text", 1))
    model = Model("Vector diagram description")
    result = stage(env, model).execute("parse_document", env.mid)
    assert result.is_ok and result.data["page_count"] == 2
    assert result.data["figures"][0]["page"] == 2 and result.data["figures"][0]["scope"] == "page"


def test_pdfplumber_fallback_keeps_warning_and_discovers_embedded_image(env):
    env.source.write_bytes(make_pdf(text() + IMAGE))
    model = Model("Embedded color diagram")
    primary = SimpleNamespace(parse=lambda *args: (_ for _ in ()).throw(NetworkError("offline")))
    result = DocumentStage(env.db, parser=PdfParser(primary), llm_config=LLM, model=model).execute("parse_document", env.mid)
    assert result.outcome.value == "degraded" and "阅读顺序可能偏差" in result.reason
    assert len(result.data["figures"]) == 1 and result.data["figures"][0]["scope"] == "region"
    assert result.data["blocks"][0]["type"] == "text" and len(model.calls) == 1


def test_crash_resumes_only_missing_figure_and_does_not_reparse(env):
    env.source.write_bytes(make_pdf(text() + IMAGE, text() + IMAGE))
    seed_blocks(env, PdfBlock("One", "figure", 1, (100, 100, 500, 700)), PdfBlock("Two", "figure", 2))
    first = Model("First saved", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        stage(env, first).execute("parse_document", env.mid)
    cached = read_document(env.db, env.mid)
    assert cached["figures"][0]["description"] == "First saved" and cached["figures"][1]["description"] is None
    second = Model("Second saved")
    result = stage(env, second).execute("parse_document", env.mid)
    assert result.is_ok and len(second.calls) == 1 and not env.calls
    assert [f["description"] for f in result.data["figures"]] == ["First saved", "Second saved"]


def test_vlm_failure_is_visible_durable_degradation_not_invented_text(env, monkeypatch):
    env.source.write_bytes(make_pdf(text() + IMAGE))
    seed_blocks(env, PdfBlock("Body", "text", 1), PdfBlock("Original caption", "figure", 1))
    monkeypatch.setattr("studypilot.net.retry.time.sleep", lambda *_: None)
    model = Model(NetworkError("secret must not be returned"), NetworkError("secret must not be returned"))
    result = stage(env, model).execute("parse_document", env.mid)
    assert result.outcome.value == "degraded" and result.data["missing_figures"] == [0]
    assert result.data["figures"][0]["description"] == "[缺画面]" and len(model.calls) == 2
    assert "secret" not in json.dumps(result.to_dict())
    assert read_cached_blocks(env.db, env.mid)[1].text == "Original caption"
    state = ReadTools(env.conn).list_materials().data["materials"][0]["pdf_parse"]
    assert state["degraded"] and state["missing_figures"] == [0]
    assert DocumentStage(env.db).execute("parse_document", env.mid).outcome.value == "degraded"


def test_failed_render_returns_structured_error_without_calling_vlm(env):
    env.source.write_bytes(make_pdf(text()))
    seed_blocks(env, PdfBlock("Unlocated figure", "figure", None))
    model = Model()
    result = stage(env, model).execute("parse_document", env.mid)
    assert result.outcome.value == "incomplete" and not result.data["stage_complete"] and not model.calls
    assert repo.get_material(env.conn, env.mid)["status"] == "failed"


def test_old_text_cache_does_not_bypass_new_scan_check(env):
    env.source.write_bytes(make_pdf(SCAN))
    seed_blocks(env, PdfBlock("Old provider OCR is not a native text layer", "text", 1))
    result = stage(env, Model()).execute("parse_document", env.mid)
    assert "疑似扫描页" in result.reason and result.outcome.value == "incomplete"


def test_replaced_body_does_not_reuse_stale_figure_descriptions(env):
    env.source.write_bytes(make_pdf(text() + GRAPHIC))
    seed_blocks(env, PdfBlock("Figure", "figure", 1))
    assert stage(env, Model("Saved")).execute("parse_document", env.mid).is_ok
    seed_blocks(env, PdfBlock("Changed body", "text", 1))
    result = stage(env, Model()).execute("parse_document", env.mid)
    assert result.outcome.value == "incomplete" and "不匹配" in result.reason


@pytest.mark.parametrize("stage_name,mid", [("generate_paper_notes", 1), ("parse_document", True), ("parse_document", 0)])
def test_invalid_stage_arguments_do_not_start_work(env, stage_name, mid):
    assert stage(env).execute(stage_name, mid).outcome.value == "incomplete" and not env.calls


def test_deleted_or_wrong_kind_is_not_processed(env):
    for kind, status in (("video", "ready"), ("pdf", "deleted"), ("pdf", "received")):
        env.conn.execute("UPDATE materials SET kind=?,status=? WHERE id=?", (kind, status, env.mid))
        env.conn.commit()
        assert stage(env).execute("parse_document", env.mid).outcome.value == "incomplete"
    assert not env.calls


def test_another_owner_is_not_marked_failed(env):
    with material_ownership(env.db, env.mid):
        result = stage(env).execute("parse_document", env.mid)
    assert result.outcome.value == "incomplete" and "已有阶段" in result.reason
    assert repo.get_material(env.conn, env.mid)["status"] == "ready" and not env.calls
