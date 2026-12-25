"""Checkpointed paper drafts, atomic final publication and existing derived indexes."""

import hashlib
import json
from pathlib import Path

from ...config import load_llm_config
from ...errors import DataError, NetworkError, ParamError, error_summary
from ...llm import LLMClient
from ...net.budget import BudgetExceeded, remaining_seconds
from ...net.retry import call_with_retry
from ...skills.paper import checked_paper_output, paper_generation
from ...skills.video import parse_output, retry_prompt
from ...storage import repository as repo
from ...storage.db import connect, init_schema
from ...storage.ownership import material_ownership
from ...tools.contract import ToolResult
from ...tools.readers import ReadTools
from .layout import read_document
from .mineru import _directory, _json, _save
from .source import read_cached_page_blocks
from .content import content_batches


def _input_digest(directory):
    digest = hashlib.sha256()
    for name in ("blocks.json", "document.json", "result.zip"):
        path = directory / name
        digest.update(name.encode())
        if path.is_file():
            with path.open("rb") as handle:
                digest.update(hashlib.file_digest(handle, "sha256").digest())
    return digest.hexdigest()


def _read_cache(db_path, mid):
    directory = _directory(db_path, mid)
    path = directory / "notes.json"
    if not path.is_file():
        return None
    cache = _json(path)
    try:
        count = cache["page_count"]
        if cache["version"] not in (1, 2) or type(count) is not int or count < 1 or cache["input_digest"] != _input_digest(directory):
            raise ValueError("stale inputs")
        if cache["version"] == 1:
            expected = [{"pages": list(range(i, min(i + 3, count + 1)))} for i in range(1, count + 1, 3)]
        else:
            pages = read_cached_page_blocks(db_path, mid)
            if pages is None or len(pages) != count:
                raise ValueError("missing physical sources")
            sources, expected = content_batches(pages)
        if [{k: b[k] for k in e} for b, e in zip(cache["batches"], expected)] != expected or len(cache["batches"]) != len(expected):
            raise ValueError("invalid batches")
        if cache["merged"] is not None and (not cache["merged"] or any(b["entries"] is None for b in cache["batches"])
                                             or not isinstance(cache["merge_prompt_version"], str) or not cache["merge_prompt_version"].strip()):
            raise ValueError("invalid merge checkpoint")
        if any(b["entries"] is not None and (not isinstance(b["prompt_version"], str) or not b["prompt_version"].strip()) for b in cache["batches"]):
            raise ValueError("invalid draft provenance")
        for entry, pages in [(b["entries"], b["pages"] if cache["version"] == 1 else range(1, count + 1))
                             for b in cache["batches"]] + [(cache["merged"], range(1, count + 1))]:
            if entry is not None and (not isinstance(entry, list) or any(
                not isinstance(e, dict) or type(e.get("page")) is not int or e["page"] not in pages
                or not repo.valid_note_pages(e.get("pages", [e["page"]]), e["page"])
                or any(p not in pages for p in e.get("pages", [e["page"]]))
                or any(not isinstance(e.get(k), str) or not e[k].strip() for k in ("section", "text")) for e in entry)):
                raise ValueError("invalid entries")
        if cache["version"] == 2:
            allowed = {s["source_id"]: s["page"] for s in sources}
            for entries, ids in [(b["entries"], b["source_ids"] + b["context_ids"]) for b in cache["batches"]] + [
                    (cache["merged"], [n for b in cache["batches"] for e in b["entries"] or [] for n in e["source_ids"]])]:
                for entry in entries or []:
                    selected = entry["source_ids"]
                    if (not selected or any(type(n) is not int or n not in ids for n in selected)
                            or entry["pages"] != sorted({allowed[n] for n in selected})):
                        raise ValueError("invalid source mapping")
        return cache
    except (KeyError, TypeError, ValueError) as exc:
        raise DataError("论文笔记缓存无效或原始输入变化，保留产物，请核对后主动重做", step="paper.cache") from exc


def read_note_state(db_path, mid):
    cache = _read_cache(db_path, mid)
    if cache is None:
        return None
    coverage = [{"page": p, "complete": all(b["entries"] is not None for b in cache["batches"] if p in b["pages"])}
                for p in range(1, cache["page_count"] + 1)]
    return {"batches_total": len(cache["batches"]), "batches_complete": sum(b["entries"] is not None for b in cache["batches"]),
            "coverage": coverage, "missing_pages": [p["page"] for p in coverage if not p["complete"]],
            "coverage_complete": all(p["complete"] for p in coverage),
            "coverage_scope": "已处理的物理页输入，不代表每页都产生笔记或所有事实均已收录"}


class PaperNotesStage:
    def __init__(self, db_path, *, llm_config=None, model=None, indexer=None):
        if str(db_path) == ":memory:":
            raise ParamError("论文笔记阶段需要文件数据库")
        self.db_path = Path(db_path).resolve()
        self.llm_config, self.model, self.indexer = llm_config, model, indexer

    def execute(self, stage, material_id, on_progress=lambda *args: None):
        if stage != "generate_paper_notes" or type(material_id) is not int or material_id < 1:
            return ToolResult.incomplete("阶段名称或材料 ID 非法")
        conn, started = None, False
        try:
            with material_ownership(self.db_path, material_id):
                try:
                    conn = connect(self.db_path)
                    init_schema(conn)
                    material = repo.get_material(conn, material_id)
                    if not material or material["kind"] != "pdf" or material["status"] not in ("ready", "processing", "failed", "done"):
                        raise ParamError("材料不存在、不是PDF或尚未接收完成")
                    document = read_document(self.db_path, material_id)
                    if document is None or any(f["description"] is None for f in document["figures"]):
                        raise DataError("解析/图表阶段尚未完成，请先执行parse_document；明确缺图的降级结果可继续")
                    pages = read_cached_page_blocks(self.db_path, material_id)
                    if pages is None or len(pages) != document["page_count"]:
                        raise DataError("缺少可靠逐页原文，不能生成空页码或猜测合并块归属")
                    cache = _read_cache(self.db_path, material_id)
                    repo.update_material_status(conn, material_id, "processing")
                    started = True
                    result = self._run(conn, material, document, pages, cache, on_progress)
                    repo.update_material_status(conn, material_id, "done" if result.data["stage_complete"] else "failed")
                    return result
                except Exception:
                    if conn is not None and started:
                        conn.rollback()
                        repo.update_material_status(conn, material_id, "failed")
                    raise
                finally:
                    if conn is not None:
                        conn.close()
        except Exception as exc:
            return ToolResult.incomplete(error_summary(exc, step="paper.generate"),
                                         {"material_id": material_id, "stage": stage, "stage_complete": False})

    def _generate(self, conn, mid, stage, sources, failure_pages):
        config = self.llm_config if self.llm_config is not None else load_llm_config()
        client = self.model if self.model is not None else LLMClient(config, timeout=180.0 if stage == "merge" else 60.0)
        declaration = paper_generation(stage)
        prompt = declaration["prompt"] + "\n\n输入来源：\n" + json.dumps(
            [{"source_index": i, **s} for i, s in enumerate(sources)], ensure_ascii=False)
        options = {"model": config.text_model}
        if stage == "draft" and config.summary_enable_thinking is not None:
            options["extra_body"] = {"enable_thinking": config.summary_enable_thinking}

        def generate(errors):
            raw = call_with_retry(lambda: client.invoke([{"role": "user", "content": retry_prompt(prompt, errors)}], **options),
                                  attempts=2, base_delay=1.0, step="paper." + stage, service="模型服务")
            return parse_output(raw)

        def failed(result):
            repo.record_note_failure(conn, mid, [("论文笔记", p) for p in failure_pages], expected_segments=[],
                                     prompt_version=result.prompt_version, location="page")

        try:
            result = checked_paper_output(stage, generate, failed, len(sources))
        except NetworkError:
            repo.record_note_failure(conn, mid, [("论文笔记", p) for p in failure_pages], expected_segments=[],
                                     prompt_version=declaration["prompt_version"], location="page")
            raise
        if not result.passed:
            raise DataError("论文笔记生成两次未通过校验，异常标记已保存", step="paper." + stage)
        entries = []
        for section in result.value:
            for entry in section["items"]:
                selected = [sources[i] for i in entry["source_indices"]]
                pages = sorted({p for s in selected for p in s.get("pages", [s["page"]])})
                ids = sorted({n for s in selected for n in s.get("source_ids", [s.get("source_id")]) if n is not None})
                entries.append({"section": section["section"].strip(), "text": entry["text"].strip(),
                                "page": pages[0], "pages": pages, "source_ids": ids})
        return entries, result.prompt_version

    def _run(self, conn, material, document, pages, cache, progress):
        mid = material["id"]
        path = _directory(self.db_path, mid) / "notes.json"
        ready = ReadTools(conn)._capabilities(material)["final_note_ready"]
        if ready and (cache is None or cache["merged"] is None):
            raise DataError("已有笔记但缺少可核实的论文生成覆盖，保留旧笔记，不自动重做")
        sources, batches = content_batches(pages)
        if cache is None:
            cache = {"version": 2, "input_digest": _input_digest(path.parent), "page_count": len(pages),
                     "batches": [{**b, "entries": None, "prompt_version": None} for b in batches],
                     "merged": None, "merge_prompt_version": None}
            _save(path, cache)
        for index, batch in enumerate(cache["batches"]):
            if batch["entries"] is not None:
                continue
            remaining_seconds()
            ids = batch.get("source_ids", [s["source_id"] for s in sources if s["page"] in batch["pages"]])
            context_ids = batch.get("context_ids", [])
            inputs = [{**sources[n], "context": n in context_ids, "auxiliary_figures": [
                {"description": f["description"], "scope": "region" if f["bbox"] is not None else "page"}
                for f in document["figures"] if f["page"] == sources[n]["page"]]} for n in context_ids + ids]
            seen_pages = set()
            for source in inputs:
                if source["page"] in seen_pages:
                    source["auxiliary_figures"] = []
                seen_pages.add(source["page"])
            entries, version = self._generate(conn, mid, "draft", inputs, batch["pages"])
            batch.update(entries=entries, prompt_version=version)
            _save(path, cache)
            progress("paper_draft", index + 1, len(cache["batches"]))
        if not ready:
            if cache["merged"] is None:
                drafts = [e for b in cache["batches"] for e in b["entries"]]
                if not drafts:
                    raise DataError("已处理各页但没有可合并的研究内容，不生成空笔记")
                entries, version = self._generate(conn, mid, "merge", drafts,
                                                  sorted({p for e in drafts for p in e.get("pages", [e["page"]])}))
                cache.update(merged=entries, merge_prompt_version=version)
                _save(path, cache)  # A later SQL write failure must not repeat successful model generation.
                progress("paper_merge", 1, 1)
            repo.replace_notes(conn, mid, [(e["section"], e["text"], e.get("pages", [e["page"]])) for e in cache["merged"]],
                               mark_merged=True, location="page", prompt_version=cache["merge_prompt_version"])
        note = ReadTools(conn).get_note(mid)
        reasons = [note.reason] if note.reason else []
        if not (note.data["vector_index_complete"] and note.data["bm25_index_complete"]):
            progress("index", 0, 1)
            try:
                indexed = self.indexer(self.db_path, mid) if self.indexer is not None else ToolResult.degraded("索引入口尚未接入")
                if not indexed.is_ok:
                    reasons.append(indexed.reason)
            except BudgetExceeded:
                raise
            except Exception as exc:
                reasons.append(error_summary(exc, step="index.material"))
        note = ReadTools(conn).get_note(mid)
        data = {k: v for k, v in note.data.items() if k != "notes"}
        data.update(stage="generate_paper_notes", stage_complete=note.data["final_note_ready"] and note.data["coverage_complete"] is True,
                    reused=ready, note_count=len(note.data["notes"]))
        return ToolResult.degraded("；".join(reasons), data) if reasons else ToolResult.ok(data)
