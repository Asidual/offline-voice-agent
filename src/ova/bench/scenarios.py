"""Benchmark scenarios: short scripted conversations, one user line per turn.

YAML: ``scenarios: [{id: str, turns: [{user: str}, ...]}, ...]``. Expected outcomes per turn are
added in M2 (frozen test suite).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Scenario:
    id: str
    turns: list[str]


def load_scenarios(path: Path) -> list[Scenario]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = raw.get("scenarios") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty 'scenarios' list")
    out: list[Scenario] = []
    for n, item in enumerate(items):
        sid = item.get("id") if isinstance(item, dict) else None
        turns = item.get("turns") if isinstance(item, dict) else None
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"{path}: scenario {n} has no 'id'")
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{path}: scenario {sid!r} has no turns")
        texts = [t.get("user") if isinstance(t, dict) else None for t in turns]
        if not all(isinstance(t, str) and t.strip() for t in texts):
            raise ValueError(f"{path}: scenario {sid!r}: every turn needs a non-empty 'user' text")
        out.append(Scenario(sid, texts))
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: scenario ids must be unique: {ids}")
    return out
