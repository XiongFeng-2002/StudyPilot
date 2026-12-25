"""Prompt wiring and unchanged contracts, not a real-model attribution evaluation."""

import json

import pytest

from studypilot.agent.context import ToolObservation
from studypilot.agent.prompt import build_agent_input
from studypilot.agent.registry import default_registry
from studypilot.kb.search import SearchTool
from studypilot.skills.paper import checked_paper_output, paper_generation
from studypilot.storage import repository as repo
from studypilot.tools.contract import ToolResult
from test_search import conn, seed
from test_pdf_mineru import env
from test_paper_content import paper, multi
from test_paper_notes import Model, local_index, stage


@pytest.mark.parametrize("stage_name", ["draft", "merge"])
def test_neutral_attribution_example_and_unlabelled_ordinary_items_keep_existing_contract(stage_name):
    declaration = paper_generation(stage_name)
    prompt = declaration["prompt"]
    line = next(s for s in prompt.splitlines() if s.startswith("可输出["))
    example = json.loads(line.removeprefix("可输出").split("；不能", 1)[0])
    for output in (example, [{"section": "方法", "items": [{"text": "练习分为三个阶段。", "source_indices": [0]}]}]):
        result = checked_paper_output(stage_name, lambda errors: output,
                                      lambda result: pytest.fail("Existing JSON schema must still accept these items"), 2)
        assert result.passed and result.value == output
    assert all(s not in prompt for s in ("Hidden Topics", "Author X", "Alpha Term", "Beta Term"))
    assert "不逐条重复声明归属" in prompt and "未写“前人研究”也不等于本文原创" in prompt


@pytest.mark.parametrize("question,prior", [("这项研究的实验结果是什么？", False), ("讲座介绍了哪些既有研究？", True)])
def test_both_source_roles_reach_main_agent_without_inner_generation_or_section_filter(conn, question, prior):
    mid, previous = seed(conn, "论文引用的既有研究发现间隔练习改善记忆。")
    conn.execute("UPDATE notes SET section='相关研究' WHERE id=?", (previous,))
    conn.commit()
    current = repo.add_note(conn, material_id=mid, section="实验结果", text="实验发现间隔练习缩短练习时间。", start_ms=2000)
    class FrozenCandidates:
        def prepare(self, rebuild, *, material_id):
            return []

        def query(self, query, *, material_id):
            assert query == question and material_id == mid
            rows = [dict(r) for r in conn.execute("SELECT n.*,m.title,m.kind,m.duration_ms,m.notes_merged_at,m.status "
                "FROM notes n JOIN materials m ON m.id=n.material_id WHERE n.material_id=? ORDER BY n.id", (mid,))]
            return ToolResult.ok({"matches": rows, "found": True, "retrieval_path": "frozen_fixture",
                "fallbacks": [], "searched_material_ids": [mid], "unavailable_material_ids": [], "index_pending_material_ids": []})

    result = SearchTool(conn, retriever=FrozenCandidates()).search(question, mid)
    assert result.is_ok and 'answer' not in result.data
    assert [e['section'] for e in result.data['evidence']] == ['相关研究', '实验结果']
    assert [e['note_id'] for e in result.data['evidence']] == [previous, current]
    agent = build_agent_input(question, default_registry(), history=[ToolObservation(1, 'search_notes', result)])
    assert agent.prompt_version == 'agent-system-v17'
    assert '不把前人发现或背景知识改写为本文贡献' in agent.messages[0]['content']
    assert '没有明确归属词不等于本文原创' in agent.messages[0]['content']
    sent = json.loads(agent.messages[1]['content'].split('[工具历史]\n', 1)[1])[0]['data']['text']
    assert all(e['text'] in sent for e in result.data['evidence'])


def test_existing_prompt_versions_reuse_saved_notes_without_regeneration(paper):
    assert stage(paper, Model(multi(2, 3), multi(0)), local_index).execute("generate_paper_notes", paper.mid).is_ok
    path = paper.directory / "notes.json"
    cache = json.loads(path.read_text("utf-8"))
    for batch in cache["batches"]:
        batch["prompt_version"] = "paper-draft-v2"
    cache["merge_prompt_version"] = "paper-merge-v3"
    path.write_text(json.dumps(cache, ensure_ascii=False), "utf-8")
    paper.conn.execute("UPDATE notes SET prompt_version='paper-merge-v3' WHERE material_id=?", (paper.mid,))
    paper.conn.commit()
    before, notes = path.read_bytes(), repo.list_notes(paper.conn, paper.mid)
    generator = Model()
    result = stage(paper, generator, local_index).execute("generate_paper_notes", paper.mid)
    assert result.is_ok and result.data["reused"] and not generator.calls
    assert path.read_bytes() == before and repo.list_notes(paper.conn, paper.mid) == notes
