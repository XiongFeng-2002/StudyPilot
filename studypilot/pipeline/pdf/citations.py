"""Recover an exact published note's selected sources from its checked checkpoint."""

from .content import content_batches
from .source import read_cached_page_blocks


def read_note_sources(db_path, material_id, note):
    # Import here: generation also uses the read tools while publishing its notes.
    from .notes import _read_cache

    cache = _read_cache(db_path, material_id)
    if cache is None or cache["version"] != 2 or cache["merged"] is None:
        return None
    if note["material_id"] != material_id:
        return None
    pages = note.get("pages", [note["page"]])
    matches = [entry for entry in cache["merged"]
               if (entry["section"], entry["text"], entry["pages"]) == (note["section"], note["text"], pages)]
    if len(matches) != 1:
        return None  # Do not guess by note order, keywords or fuzzy similarity.
    physical = read_cached_page_blocks(db_path, material_id)
    sources, _ = content_batches(physical)
    return [{"source_id": n, "page": sources[n]["page"], "type": sources[n]["type"],
             "text": sources[n]["body"]} for n in matches[0]["source_ids"]]
