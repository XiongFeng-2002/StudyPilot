"""Reuse precomputed local video fixtures without invoking ffmpeg."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "var" / "video-fixture" / "fixture-manifest.json"


def _sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class VideoFixture:
    def __init__(self, manifest: str | Path = DEFAULT_MANIFEST):
        manifest = Path(manifest).resolve()
        self.root = manifest.parent
        self.data = json.loads(manifest.read_text(encoding="utf-8"))
        self.database = self.root / self.data["database"]
        self._frames = {}
        self._verify(self.database, self.data["database_sha256"])
        for material in self.data["materials"]:
            video = Path(material["video"]).resolve()
            self._verify(video, material["source_sha256"])
            for segment in material["segments"]:
                paths = []
                for image in segment["candidates"]:
                    path = self.root / image["path"]
                    self._verify(path, image["sha256"])
                    paths.append(path)
                key = (video, segment["start_ms"], segment["end_ms"], segment["interval_s"])
                self._frames[key] = paths

    @staticmethod
    def _verify(path: Path, expected: str) -> None:
        if _sha(path) != expected:
            raise ValueError(f"Fixture changed: {path}")

    def extract_frames(self, video, out_dir, start_ms, end_ms, interval_s=4):
        # Test injection only: return immutable fixture paths, not production cache output.
        key = (Path(video).resolve(), start_ms, end_ms, interval_s)
        if key not in self._frames:
            raise ValueError("No accepted fixture for this video, interval and sampling rate")
        return list(self._frames[key])

    def copy_database(self, target: str | Path, *, clear_descriptions: bool = False) -> Path:
        target = Path(target).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb"):
            pass
        source = sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)
        copy = sqlite3.connect(target)
        try:
            source.backup(copy)
            if clear_descriptions:
                copy.execute("UPDATE frame_groups SET description=NULL, model=NULL")
                copy.commit()
        finally:
            copy.close()
            source.close()
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--copy-db", type=Path)
    parser.add_argument("--clear-descriptions", action="store_true")
    args = parser.parse_args()
    if args.clear_descriptions and args.copy_db is None:
        parser.error("--clear-descriptions requires --copy-db")
    fixture = VideoFixture(args.manifest)
    if args.copy_db is not None:
        print(fixture.copy_database(args.copy_db, clear_descriptions=args.clear_descriptions))
    print(json.dumps({key: fixture.data[key] for key in (
        "candidate_frames", "accepted_frames", "accepted_groups",
    )}))


if __name__ == "__main__":
    main()
