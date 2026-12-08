# Larger Contact Book Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A 12-entry phone book for the simulated car, and an unknown-contact line that names what was asked and lists the first four contacts plus a count of the rest.

**Architecture:** `CONTACTS` in `src/ova/agent/vehicle.py` stays the single book (demo, benchmark, fine-tune writer). `_resolve_contact` keeps its rules and also ignores a leading "the"/"my". `Confirm.who_to_call` takes the name the model passed and prefixes a new `unknown_contact` line from `configs/fences.yaml` when that name is usable.

**Tech Stack:** Python 3.12, pytest, ruff (check only).

**Spec:** `docs/superpowers/specs/2026-12-08-contact-book-design.md`

## Global Constraints

- The book, in this order: `Alex Moreno`, `Sam Okafor`, `Priya Natarajan`, `Home`, `Office`, `Emma Clarke`, `Daniel Brooks`, `Lucy Bennett`, `Oliver Grant`, `Hannah Price`, `Nina Foster`, `Luca Bianchi`.
- Never in the book (as a first name or surname, any case): Jordan, Pike, Robin, Ellis, Doctor, Marisa, Quint, Dmitri, Hale, Tobias, Wren, Ines, Calloway, Marco.
- Every first name and surname in the book is unique across entries.
- Line copy, exactly: `unknown_contact: "I don't have {name} in your contacts."`; `who_to_call` stays `"Who should I call? I can call {contacts}."`; the list reads `Alex, Sam, Priya, Home and 8 others` (12 entries), `Alex, Sam, Priya or Home` (4 entries), `… and 1 other` (5 entries).
- The two lines join with one space: `"I don't have Marco in your contacts. Who should I call? I can call Alex, Sam, Priya, Home and 8 others."`
- Never edit `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml` or `testsets/`. `ruff check`, never `ruff format`. Commits: Conventional Commits with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; no push.
- Repository content in English.

## Review Focus

1. The model passes a pronoun or a vague word ("him", "her", "them", "someone"): the name sentence is left out (a ruling beyond the spec: "I don't have him in your contacts" sounds broken). Pinned in Task 2.
2. A name containing braces (`"{contacts}"`, `"{0}"`): it is spoken literally and never formats; the name is passed as a format value, never concatenated into a template. Pinned in Task 2.
3. A blank, whitespace-only or very long name (over 40 characters): the name sentence is left out. Pinned in Task 2.
4. "the office", "my home", "The Office": resolve to `Office`/`Home`; "the" alone or "my" alone stays unknown. Pinned in Task 1.
5. A frozen-scenario follow-up ("Call Robin." then "Sam Okafor.") still resolves the second turn as before: `asked_who` behaviour is unchanged. Covered by the existing test suite; the reviewer checks `turn.py` keeps it.

---

### Task 1: The 12-entry book and lookup

**Files:**
- Modify: `src/ova/agent/vehicle.py` (`CONTACTS` at line 68, `_resolve_contact` at line 164)
- Test: `tests/agent/test_vehicle.py`

**Interfaces:**
- Produces: `CONTACTS: list[str]` (12 entries, the order above); `_resolve_contact(name: str) -> str | None` unchanged signature.

- [ ] **Step 1: Write the failing tests** in `tests/agent/test_vehicle.py`

```python
EXCLUDED = {"jordan", "pike", "robin", "ellis", "doctor", "marisa", "quint", "dmitri", "hale",
            "tobias", "wren", "ines", "calloway", "marco"}

def test_contact_book_has_twelve_entries_and_keeps_the_first_four():
    assert len(CONTACTS) == 12
    assert CONTACTS[:4] == ["Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home"]

def test_contact_book_leaves_out_the_names_frozen_scenarios_expect_unknown():
    words = {w.casefold() for c in CONTACTS for w in c.split()}
    assert not words & EXCLUDED

def test_contact_book_first_names_and_surnames_are_unique():
    tokens = [w.casefold() for c in CONTACTS for w in {c.split()[0], c.split()[-1]}]
    assert len(tokens) == len(set(tokens))

def test_call_contact_new_entries_by_first_name_surname_and_full_name():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "Emma"}).data == {"active_call": "Emma Clarke"}
    assert execute(s, "call_contact", {"name": "bianchi"}).data == {"active_call": "Luca Bianchi"}
    assert execute(s, "call_contact", {"name": "Hannah Price"}).data == {"active_call": "Hannah Price"}

def test_call_contact_ignores_a_leading_the_or_my():
    s = VehicleState()
    assert execute(s, "call_contact", {"name": "the office"}).data == {"active_call": "Office"}
    assert execute(s, "call_contact", {"name": "My Home"}).data == {"active_call": "Home"}
    assert execute(s, "call_contact", {"name": "the"}).error == "unknown_contact"
    assert execute(s, "call_contact", {"name": "my"}).error == "unknown_contact"
```

(Import `CONTACTS` from `ova.agent.vehicle` if the file does not yet.)

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/agent/test_vehicle.py -q`
Expected: the five new tests FAIL (book has 4 entries; "the office" unknown); the existing ones pass.

- [ ] **Step 3: Implement** the 12-entry `CONTACTS` and, in `_resolve_contact`, drop one leading `"the "` or `"my "` from the casefolded, stripped name before matching (only when something follows it). Update the docstring.

- [ ] **Step 4: Run the tests**

Run: `uv run pytest tests/agent/test_vehicle.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/ova/agent/vehicle.py tests/agent/test_vehicle.py
git commit -m "feat(agent): a 12-entry contact book"
```

(The suite-wide `WHO_TO_CALL` tests now expect the old list and fail until Task 2; run `uv run pytest -q` and confirm the only failures are the `who_to_call` ones in `tests/agent/test_confirm.py` and `tests/pipeline/test_turn.py`.)

### Task 2: The unknown-contact line

**Files:**
- Modify: `src/ova/agent/confirm.py` (`_contact_list`, `_LINE_KEYS`, the placeholder check in `from_yaml`, `who_to_call`)
- Modify: `configs/fences.yaml` (add the `unknown_contact` line next to `who_to_call`)
- Modify: `src/ova/pipeline/turn.py:471` (pass the model's name)
- Modify: `docs/STATUS.md`; `docs/interview-prep.md` (local, git-ignored: chronology row, Italian)
- Test: `tests/agent/test_confirm.py`, `tests/pipeline/test_turn.py`

**Interfaces:**
- Consumes: `CONTACTS` (Task 1).
- Produces: `Confirm.who_to_call(name: object = None) -> str`; `_contact_list(contacts: Sequence[str] = CONTACTS) -> str`; line key `unknown_contact` with placeholder `{name}`.

- [ ] **Step 1: Write the failing tests**

In `tests/agent/test_confirm.py`:

```python
LIST = "Alex, Sam, Priya, Home and 8 others"

def test_who_to_call_without_a_name_lists_the_first_four_and_a_count():
    assert confirm.who_to_call() == f"Who should I call? I can call {LIST}."

def test_who_to_call_names_what_was_asked():
    assert confirm.who_to_call("Marco") == (
        f"I don't have Marco in your contacts. Who should I call? I can call {LIST}.")

@pytest.mark.parametrize("name", [None, "", "   ", "him", "Her", "them", "someone", "x" * 41, 7])
def test_who_to_call_leaves_out_unusable_names(name):
    assert confirm.who_to_call(name) == f"Who should I call? I can call {LIST}."

def test_who_to_call_speaks_braces_literally():
    assert confirm.who_to_call("{contacts}").startswith("I don't have {contacts} in your contacts.")

def test_contact_list_shapes():
    assert _contact_list(["Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home"]) == "Alex, Sam, Priya or Home"
    assert _contact_list(["A B", "C D", "E F", "Home", "Office"]) == "A, C, E, Home and 1 other"

def test_from_yaml_rejects_unknown_unknown_contact_placeholder(tmp_path):
    def bad(c):
        c["lines"]["unknown_contact"] = "I don't have {who} in your contacts."
    with pytest.raises(ValueError, match="unknown_contact"):
        Confirm.from_yaml(_write(tmp_path, bad))
```

(Import `_contact_list` from `ova.agent.confirm`; the new `who_to_call` tests take the existing `confirm` fixture as a parameter; in `test_question_and_done_lines` change the line-43 assertion to the new list.)

In `tests/pipeline/test_turn.py`: set `WHO_TO_CALL = "Who should I call? I can call Alex, Sam, Priya, Home and 8 others."` (the "him" tests keep it), and in `test_unknown_contact_names_the_contacts_and_traces_the_rejected_call` expect `r.spoken == ["I don't have Marco in your contacts. " + WHO_TO_CALL]`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/agent/test_confirm.py tests/pipeline/test_turn.py -q`
Expected: the new and updated tests FAIL (old list, no name sentence, no `unknown_contact` key).

- [ ] **Step 3: Implement**

- `_contact_list`: first four entries by first name; with more than four, `"A, B, C, D and N others"` (`"1 other"` for one); with four or fewer, today's `"…, … or …"`.
- `_LINE_KEYS` gains `"unknown_contact"`; the load-time check formats it with `{"name": "Marco"}`.
- `who_to_call(name=None)`: the name is usable when it is a `str` that, stripped, is non-empty, at most 40 characters and not in `{"him", "her", "them", "someone", "somebody", "anyone", "anybody"}` (casefolded). Usable → `lines["unknown_contact"].format(name=stripped) + " " + who`; otherwise `who` alone.
- `configs/fences.yaml`: `unknown_contact: "I don't have {name} in your contacts."`
- `turn.py:471`: `d.confirm.who_to_call(call.arguments.get("name"))` (guard: `call.arguments` may not be a dict; pass `None` then).

- [ ] **Step 4: Run the tests and the suite**

Run: `uv run pytest -q` then `uv run ruff check src tests`
Expected: all pass (812 + the new ones, 14 skipped); ruff clean.

- [ ] **Step 5: Docs and commit**

`docs/STATUS.md`: under the live-demo work, one line: 12-entry contact book (names, the excluded names and why), unknown names named in the line with the first four contacts and a count; fences sha changes. `docs/interview-prep.md` (ignored): a chronology row in Italian.

```bash
git add src/ova/agent/confirm.py configs/fences.yaml src/ova/pipeline/turn.py tests/agent/test_confirm.py tests/pipeline/test_turn.py docs/STATUS.md
git commit -m "feat(agent): name the unknown contact and list the first four"
```
