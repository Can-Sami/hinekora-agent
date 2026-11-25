"""Reading a Recorder session (format: hinekora-client docs/recorder.md, schema 2)."""

import gzip
import json
from collections.abc import Iterator
from pathlib import Path

SCHEMA = 2


def load_meta(session: Path) -> dict:
    return json.loads((session / "meta.json").read_text(encoding="utf-8"))


def read_ticks(session: Path) -> Iterator[dict]:
    """Every tick of every segment in order. A segment cut off by a crash ends early, silently."""
    for segment in sorted(session.glob("ticks-*.jsonl.gz")):
        try:
            with gzip.open(segment, "rt", encoding="utf-8") as lines:  # Windows would guess cp1252
                for line in lines:
                    yield json.loads(line)
        except (EOFError, json.JSONDecodeError):
            continue  # truncated last block: every line before it was intact


def find_sessions(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.glob("*/meta.json") if load_meta(p.parent).get("schema") == SCHEMA)
