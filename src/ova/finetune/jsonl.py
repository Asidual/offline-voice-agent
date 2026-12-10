"""Crash-safe JSONL for the long fine-tune runs: one fsync'd line per record, repaired on resume.

A power loss can leave the last line cut (or, on NTFS, a run of NUL bytes); the next append would then glue a
valid record onto the broken one. `load_and_repair` drops every line that does not parse, and every record the
caller does not want to keep (a dialogue or verdict that failed on an error, so that it runs again), and
rewrites the file atomically only when something was dropped.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record as a line and flush it to disk before returning."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_and_repair(path: Path, keep: Callable[[dict], bool] | None = None) -> tuple[list[dict], int]:
    """(records kept, lines dropped). Drops unparsable lines and records for which `keep` is false."""
    if not path.exists():
        return [], 0
    raw = path.read_bytes()
    records, dropped = [], 0
    for line in raw.split(b"\n"):
        text = line.replace(b"\x00", b"").strip()
        if not text:
            dropped += line != text  # a line of NUL bytes counts; a plain empty line does not
            continue
        try:
            record = json.loads(text.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            dropped += 1
            continue
        if not isinstance(record, dict) or (keep is not None and not keep(record)):
            dropped += 1
            continue
        records.append(record)
    if dropped or (raw and not raw.endswith(b"\n")):
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        log.warning("%s: dropped %d line(s) on resume (cut, unreadable or failed)", path, dropped)
    return records, dropped
