"""Subprocess-only local fixture: real stage MCP endpoints, SQLite and internal units, fake paid/media calls."""

import argparse
import json
from pathlib import Path
import threading

from studypilot.config import AsrConfig, LlmConfig
from studypilot.mcp.materials import create_server as materials_server
from studypilot.mcp.notes import create_server as notes_server
from studypilot.pipeline import stages, notes
from studypilot.pipeline.video import asr, segment
from studypilot.storage import repository as repo
from studypilot.storage.db import connect
from studypilot.tools.contract import ToolResult


parser = argparse.ArgumentParser()
parser.add_argument("--db", required=True)
parser.add_argument("--domain", required=True)
options = parser.parse_args()
root = Path(options.db).parent
lock = threading.Lock()


def event(name):
    with lock, (root / "fixture-events.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(name) + "\n")


def audio(source, target):
    event("audio")
    target.write_bytes(b"local audio fixture")


def transcribe(path, **kwargs):
    event("asr")
    return asr.AsrResult("local", [asr.AsrSegment(0, 1200000, "saved transcript")], 1200000, 0)


def split(rows, config):
    event("segment")
    return [(0, 0, "first"), (1, 1, "second")]


def frames(source, conn, mid, start, end, out_dir, *, segment_index):
    event("frames")
    image = root / f"fixture-{mid}-{segment_index}.png"
    image.write_bytes(b"fake image, VLM is stubbed")
    repo.store_segment_frames(conn, mid, segment_index, [[(start, str(image), "00")]])


def describe(conn, mid, config, *, segment_index):
    event("vlm")
    for group in repo.list_frame_groups(conn, mid, segment_index=segment_index):
        repo.update_frame_group(conn, group["id"], description="local fixture description", model="stub")


def summarize(*args, **kwargs):
    event("summary")
    return notes.SegmentSummary("topic", "full summary", ["local fact"])


class Client:
    def invoke(self, *args, **kwargs):
        event("merge")
        return '[{"section":"final","items":[{"text":"local final fact","seg_index":0}]}]'


def index(db, mid):
    from studypilot.kb.bm25 import Bm25Index
    event("index")
    conn = connect(db)
    try:
        Bm25Index(conn).rebuild(mid)
        with conn:
            conn.execute("UPDATE materials SET indexed_at=123 WHERE id=?", (mid,))
    finally:
        conn.close()
    return ToolResult.ok()


stages.extract_audio = audio
asr.detect_silence = lambda path: []
asr.extract_audio_clip = lambda *args: None
asr.transcribe = transcribe
segment._segment_with_retry = split
stages.extract_frames_for_segment = frames
stages.describe_frame_groups = describe
stages.summarize_segment = summarize
notes.LLMClient = lambda *args, **kwargs: Client()
service = stages.VideoStages(options.db, llm_config=LlmConfig("http://unused.invalid", "stub", "text", "vlm"),
                             asr_config=AsrConfig("http://unused.invalid", "stub", "asr", "verbose_json"), indexer=index)
factory = materials_server if options.domain == "materials" else notes_server
factory(options.db, runner=service.execute).run(transport="stdio")
