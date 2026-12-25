"""Reading-order input batches, independent of note sections and retrieval chunks."""

import re

TARGET_CHARS = 8000
MAX_CHARS = 12000
CONTEXT_CHARS = 1200


def _pieces(text):
    if len(text) <= MAX_CHARS:
        return [text]
    # Only oversized parser blocks need sentence/line splitting; ordinary paragraphs stay intact.
    parts = re.split(r"(?<=[。！？])|(?<=[.!?])(?=\s)|(?<=\n\n)", text)
    result, current = [], ""
    for part in parts:
        if len(current) + len(part) > MAX_CHARS and current:
            result.append(current)
            current = ""
        while len(part) > MAX_CHARS:
            result.append(part[:MAX_CHARS])
            part = part[MAX_CHARS:]
        current += part
    if current:
        result.append(current)
    return result


def content_batches(pages):
    sources, batches, current = [], [], []
    heading, size = "", 0
    for page, blocks in enumerate(pages, 1):
        for block in blocks:
            if not block["text"].strip():
                continue
            for body in _pieces(block["text"]):
                if current and (size + len(body) > MAX_CHARS or size >= TARGET_CHARS
                                or block["type"] == "heading" and size >= TARGET_CHARS // 2):
                    batches.append({"source_ids": current})
                    current, size = [], 0
                if block["type"] == "heading":
                    heading = body
                index = len(sources)
                sources.append({"source_id": index, "page": page, "type": block["type"], "heading": heading, "body": body})
                current.append(index)
                size += len(body)
    if current:
        batches.append({"source_ids": current})
    for i, batch in enumerate(batches):
        previous = batches[i - 1]["source_ids"][-1:] if i else []
        batch["context_ids"] = [n for n in previous if len(sources[n]["body"]) <= CONTEXT_CHARS]
        batch["pages"] = sorted({sources[n]["page"] for n in batch["source_ids"]})
    return sources, batches
