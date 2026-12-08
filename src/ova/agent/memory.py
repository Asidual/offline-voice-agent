"""Conversation memory (recent turns + remembered facts) under an explicit token budget."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Self

from ova.config import MemoryCfg

_SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    session_id  TEXT    NOT NULL,
    idx         INTEGER NOT NULL,
    user        TEXT    NOT NULL,
    assistant   TEXT    NOT NULL,
    interrupted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (session_id, idx)
);
CREATE TABLE IF NOT EXISTS facts (
    session_id TEXT    NOT NULL,
    idx        INTEGER NOT NULL,
    text       TEXT    NOT NULL,
    PRIMARY KEY (session_id, idx)
);
"""


@dataclass
class MemoryContext:
    """What goes into the prompt; the token counts are those actually included."""

    facts_text: str = ""
    history: list[dict] = field(default_factory=list)
    history_tokens: int = 0
    facts_tokens: int = 0


class Memory:
    """Per-session turns and facts in SQLite; `context()` trims both to their token budgets
    (the history in blocks, see `_history`; facts newest first)."""

    def __init__(
        self,
        db_path: str | Path,
        session_id: str,
        cfg: MemoryCfg,
        count_tokens: Callable[[str], int],
    ) -> None:
        self._session_id = session_id
        self._cfg = cfg
        self._count = count_tokens
        self._start = 0  # index of the oldest turn the history may still include (see _history)
        target = str(db_path)
        if target != ":memory:":
            Path(target).parent.mkdir(parents=True, exist_ok=True)
        self._db: sqlite3.Connection | None = sqlite3.connect(target)
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def add_turn(self, user: str, assistant_json: str, interrupted: bool = False) -> int:
        """Store one finished turn; returns its per-session index (0-based)."""
        db = self._conn()
        idx = self._next_idx(db, "turns")
        db.execute(
            "INSERT INTO turns (session_id, idx, user, assistant, interrupted) VALUES (?,?,?,?,?)",
            (self._session_id, idx, user, assistant_json, int(interrupted)),
        )
        db.commit()
        return idx

    def mark_last_interrupted(self) -> bool:
        """Mark the newest stored turn as interrupted (e.g. its audio was cut while still playing).

        Returns False when the session has no stored turn."""
        db = self._conn()
        cur = db.execute(
            "UPDATE turns SET interrupted = 1 WHERE session_id = ? AND idx = "
            "(SELECT MAX(idx) FROM turns WHERE session_id = ?)",
            (self._session_id, self._session_id),
        )
        db.commit()
        return cur.rowcount > 0

    def add_fact(self, text: str) -> None:
        """Remember a fact; an exact duplicate (within the session) is ignored."""
        db = self._conn()
        seen = db.execute(
            "SELECT 1 FROM facts WHERE session_id = ? AND text = ?", (self._session_id, text)
        ).fetchone()
        if seen:
            return
        db.execute(
            "INSERT INTO facts (session_id, idx, text) VALUES (?,?,?)",
            (self._session_id, self._next_idx(db, "facts"), text),
        )
        db.commit()

    def context(self) -> MemoryContext:
        if not self._cfg.enabled:
            return MemoryContext()
        history, history_tokens = self._history()
        facts_text, facts_tokens = self._facts()
        return MemoryContext(facts_text, history, history_tokens, facts_tokens)

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _conn(self) -> sqlite3.Connection:
        if self._db is None:
            raise RuntimeError("Memory is closed")
        return self._db

    def _next_idx(self, db: sqlite3.Connection, table: str) -> int:
        row = db.execute(
            f"SELECT MAX(idx) FROM {table} WHERE session_id = ?",  # table is a fixed literal
            (self._session_id,),
        ).fetchone()
        return 0 if row[0] is None else row[0] + 1

    def _history(self) -> tuple[list[dict], int]:
        """Turns from the session's start index, oldest first, evicted in blocks.

        While the turns fit `history_budget_tokens` the start stays put, so the history part of
        the prompt only grows at its end and llama-server reuses its cached prefix. When they
        pass the budget, the start moves forward past the oldest turns until the turns before
        the newest one take at most half the budget (and the whole history fits the budget; a
        newest turn larger than the budget leaves the history empty). The start never moves back.
        """
        rows = self._conn().execute(
            "SELECT idx, user, assistant FROM turns WHERE session_id = ? AND idx >= ? ORDER BY idx",
            (self._session_id, self._start),
        ).fetchall()
        costs = [self._count(user) + self._count(assistant) for _, user, assistant in rows]
        budget = self._cfg.history_budget_tokens
        used = sum(costs)
        first = 0
        if used > budget:
            older = used - costs[-1]
            while first < len(rows) - 1 and older > budget / 2:
                older -= costs[first]
                first += 1
            used = older + costs[-1]
            while first < len(rows) and used > budget:  # only when the newest turn is large
                used -= costs[first]
                first += 1
            self._start = rows[first][0] if first < len(rows) else rows[-1][0] + 1
        history: list[dict] = []
        for _, user, assistant in rows[first:]:
            history.append({"role": "user", "content": user})
            history.append({"role": "assistant", "content": assistant})
        return history, used

    def _facts(self) -> tuple[str, int]:
        rows = self._conn().execute(
            "SELECT text FROM facts WHERE session_id = ? ORDER BY idx DESC", (self._session_id,)
        )
        budget = self._cfg.facts_budget_tokens
        lines: list[str] = []
        used = 0
        for (text,) in rows:  # newest first; stop at the first fact that does not fit
            cost = self._count(text)
            if used + cost > budget:
                break
            used += cost
            lines.append(f"- {text}")
        return "\n".join(lines), used
