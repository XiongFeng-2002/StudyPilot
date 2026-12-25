"""Frozen retrieval reference for generation regressions.

This test-only adapter does not exercise index readiness or model retrieval.
The production path is covered separately by the hybrid search tests.
"""

import re

from studypilot.tools.contract import ToolResult

BODY = "TRIM(n.text)<>'' AND n.text NOT IN ('[本节未完成]','[画面缺失]')"


def _terms(question):
    stops = {"what", "is", "the", "a", "an", "of", "and", "to", "how", "why", "in", "does", "please", "explain", "about"}
    values = [s for s in re.findall(r"[a-z0-9_]+", question.lower()) if s not in stops]
    for run in re.findall(r"[\u4e00-\u9fff]+", question):
        for word in re.split("请问|解释|介绍|一下|什么|为什么|如何|怎么|有哪些|有什么|的|是|在|中|这个|这份|材料|视频|笔记", run):
            if len(word) >= 2:
                values.append(word)
                values.extend(word[i:i + 2] for i in range(len(word) - 1))
    return list(dict.fromkeys(values))[:24]


class LegacyRetriever:
    def __init__(self, conn):
        self.conn = conn

    def prepare(self, rebuild_material, *, material_id=None):
        return []

    def query(self, question, *, material_id=None):
        materials = [dict(r) for r in self.conn.execute(
            f"SELECT m.*,EXISTS(SELECT 1 FROM notes n WHERE n.material_id=m.id AND {BODY}) AS has_notes "
            "FROM materials m WHERE m.status!='deleted' AND (? IS NULL OR m.id=?) ORDER BY m.id",
            (material_id, material_id))]
        available = [m for m in materials if m["notes_merged_at"] is not None and m["has_notes"]]
        data = {"retrieval_path": "sqlite", "fallbacks": [], "searched_material_ids": [m["id"] for m in available],
                "unavailable_material_ids": [m["id"] for m in materials if m not in available],
                "index_pending_material_ids": [m["id"] for m in available if m["indexed_at"] is None]}
        if not available:
            data["state"] = "unprocessed" if materials else "material_unavailable"
            return ToolResult.incomplete("没有已合并的可检索笔记", data)
        terms = _terms(question)
        if not terms:
            return ToolResult.ok({**data, "found": False, "matches": []})
        haystack = "lower(coalesce(m.title,'')||' '||n.section||' '||n.text)"
        score = "+".join(f"CASE WHEN instr({haystack},?)>0 THEN {3 if len(term) > 2 else 1} ELSE 0 END" for term in terms)
        rows = [dict(r) for r in self.conn.execute(
            f"WITH ranked AS (SELECT n.*,m.title,m.kind,m.duration_ms,m.notes_merged_at,({score}) AS score "
            f"FROM notes n JOIN materials m ON m.id=n.material_id WHERE m.status!='deleted' "
            f"AND m.notes_merged_at IS NOT NULL AND {BODY} AND (? IS NULL OR m.id=?)) "
            "SELECT * FROM ranked WHERE score>0 ORDER BY score DESC,id LIMIT 8", (*terms, material_id, material_id))]
        return ToolResult.ok({**data, "found": bool(rows), "matches": rows})
