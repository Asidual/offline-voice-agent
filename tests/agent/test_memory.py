import sqlite3
import warnings
from pathlib import Path

import pytest

from ova.agent.memory import Memory, MemoryContext
from ova.config import MemoryCfg


def words(s: str) -> int:
    return len(s.split())


def make_cfg(history: int = 100, facts: int = 100, enabled: bool = True) -> MemoryCfg:
    return MemoryCfg(
        enabled=enabled,
        db_path=":memory:",
        history_budget_tokens=history,
        facts_budget_tokens=facts,
    )


@pytest.fixture
def open_memory():
    opened: list[Memory] = []

    def factory(cfg=None, db_path=":memory:", session_id="s"):
        m = Memory(db_path, session_id, cfg or make_cfg(), words)
        opened.append(m)
        return m

    yield factory
    for m in opened:
        m.close()


def test_history_trimmed_oldest_first_within_budget(open_memory):
    m = open_memory(make_cfg(history=10, facts=5))
    m.add_turn("one two three", "a b")
    m.add_turn("four five", "c d e")
    m.add_turn("six", "f g h i")
    ctx = m.context()
    assert [x["content"] for x in ctx.history] == ["four five", "c d e", "six", "f g h i"]
    assert [x["role"] for x in ctx.history] == ["user", "assistant", "user", "assistant"]
    assert ctx.history_tokens == 10


def test_facts_budget_dedupe_and_disabled(open_memory):
    cfg = make_cfg(history=100, facts=4)
    m = open_memory(cfg)
    m.add_fact("likes 21 degrees")
    m.add_fact("likes 21 degrees")
    m.add_fact("home is Elm Road")
    ctx = m.context()
    assert ctx.facts_text == "- home is Elm Road"
    assert ctx.facts_tokens == 4
    off = open_memory(cfg.model_copy(update={"enabled": False}))
    off.add_turn("x", "y")
    off.add_fact("z")
    assert off.context() == MemoryContext("", [], 0, 0)


def test_empty_memory_gives_empty_context(open_memory):
    assert open_memory().context() == MemoryContext("", [], 0, 0)


def test_add_turn_returns_increasing_indices(open_memory):
    m = open_memory()
    assert [m.add_turn("a", "b"), m.add_turn("c", "d"), m.add_turn("e", "f")] == [0, 1, 2]


def test_turn_that_alone_exceeds_budget_gives_empty_history(open_memory):
    m = open_memory(make_cfg(history=3))
    m.add_turn("a", "b")  # 2 tokens: fits on its own, but is older
    m.add_turn("one two", "three four")  # 4 tokens > 3
    ctx = m.context()
    assert ctx.history == [] and ctx.history_tokens == 0


def test_turns_are_whole_or_nothing(open_memory):
    m = open_memory(make_cfg(history=5))
    m.add_turn("old", "old")  # 2
    m.add_turn("one two", "three four")  # 4
    ctx = m.context()
    assert [x["content"] for x in ctx.history] == ["one two", "three four"]
    assert ctx.history_tokens == 4


def test_fact_that_alone_exceeds_budget_gives_empty_facts(open_memory):
    m = open_memory(make_cfg(facts=2))
    m.add_fact("short")
    m.add_fact("this one is way too long")
    ctx = m.context()
    assert ctx.facts_text == "" and ctx.facts_tokens == 0


def test_facts_newest_first_joined_as_bullets(open_memory):
    m = open_memory(make_cfg(facts=100))
    m.add_fact("alpha")
    m.add_fact("beta gamma")
    ctx = m.context()
    assert ctx.facts_text == "- beta gamma\n- alpha"
    assert ctx.facts_tokens == 3


def test_interrupted_flag_is_stored(open_memory):
    m = open_memory()
    m.add_turn("hello", "hi", interrupted=True)
    m.add_turn("again", "yes")
    rows = m._db.execute("SELECT idx, interrupted FROM turns ORDER BY idx").fetchall()
    assert rows == [(0, 1), (1, 0)]


def test_sessions_do_not_see_each_other(tmp_path, open_memory):
    db = tmp_path / "mem.sqlite"
    a = open_memory(db_path=db, session_id="a")
    b = open_memory(db_path=db, session_id="b")
    a.add_turn("from a", "reply a")
    a.add_fact("fact a")
    b.add_turn("from b", "reply b")
    assert [x["content"] for x in a.context().history] == ["from a", "reply a"]
    assert [x["content"] for x in b.context().history] == ["from b", "reply b"]
    assert a.context().facts_text == "- fact a"
    assert b.context().facts_text == ""
    assert b.add_turn("again", "ok") == 1  # per-session indices


def test_same_fact_in_two_sessions_is_kept_in_both(tmp_path, open_memory):
    db = tmp_path / "mem.sqlite"
    a = open_memory(db_path=db, session_id="a")
    b = open_memory(db_path=db, session_id="b")
    a.add_fact("likes jazz")
    b.add_fact("likes jazz")
    assert a.context().facts_text == b.context().facts_text == "- likes jazz"


def test_data_persists_across_reopen(tmp_path):
    db = tmp_path / "sub" / "mem.sqlite"  # parent directory does not exist yet
    first = Memory(db, "s", make_cfg(), words)
    first.add_turn("hello there", "hi")
    first.add_fact("likes jazz")
    first.close()
    second = Memory(db, "s", make_cfg(), words)
    try:
        ctx = second.context()
        assert [x["content"] for x in ctx.history] == ["hello there", "hi"]
        assert ctx.facts_text == "- likes jazz"
        assert second.add_turn("more", "ok") == 1
        second.add_fact("likes jazz")  # still a duplicate after reopening
        assert second.context().facts_text == "- likes jazz"
    finally:
        second.close()


def test_db_path_argument_wins_over_cfg_db_path(tmp_path):
    db = tmp_path / "chosen.sqlite"
    m = Memory(db, "s", make_cfg(), words)  # cfg.db_path is ":memory:"
    m.add_fact("x")
    m.close()
    assert db.exists()
    con = sqlite3.connect(db)
    try:
        assert con.execute("SELECT text FROM facts").fetchall() == [("x",)]
    finally:
        con.close()


def test_accepts_str_and_path_db_path(tmp_path):
    for p in (tmp_path / "a.sqlite", str(tmp_path / "b.sqlite")):
        Memory(p, "s", make_cfg(), words).close()
        assert Path(p).exists()


def test_close_is_idempotent_and_releases_file(tmp_path):
    db = tmp_path / "mem.sqlite"
    m = Memory(db, "s", make_cfg(), words)
    m.add_turn("a", "b")
    m.close()
    m.close()
    db.unlink()  # fails on Windows if the connection is still open


def test_context_manager_closes(tmp_path):
    db = tmp_path / "mem.sqlite"
    with Memory(db, "s", make_cfg(), words) as m:
        m.add_fact("x")
    db.unlink()


def test_no_resource_warning(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        with Memory(tmp_path / "m.sqlite", "s", make_cfg(), words) as m:
            m.add_turn("a", "b")
            m.context()


def test_mark_last_interrupted_updates_newest_turn(open_memory):
    m = open_memory()
    assert m.mark_last_interrupted() is False
    m.add_turn("a", "one")
    m.add_turn("b", "two")
    assert m.mark_last_interrupted() is True
    rows = m._db.execute("SELECT idx, interrupted FROM turns ORDER BY idx").fetchall()
    assert rows == [(0, 0), (1, 1)]
    assert m.context().history[-1] == {"role": "assistant", "content": "two"}  # still in the history


def test_mark_last_interrupted_only_touches_own_session(tmp_path, open_memory):
    db = tmp_path / "m.sqlite"
    a, b = open_memory(db_path=db, session_id="a"), open_memory(db_path=db, session_id="b")
    a.add_turn("x", "y")
    assert b.mark_last_interrupted() is False
    assert a._db.execute("SELECT interrupted FROM turns").fetchall() == [(0,)]
