# Navigation Held for a Yes — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In the live demo every `navigate_to` waits for the driver's yes, like climate and calls; benchmarks unchanged.

**Architecture:** `navigate_to` gets the three confirmation lines every gated function has, but is added to the gated set only by a demo config flag (`confirm_navigation`), never in `configs/fences.yaml`. The existing hold / yes / no / dropped machinery in `ova.pipeline.turn` does the rest. The cockpit learns to show a held navigation on the Trip tile.

**Tech Stack:** Python 3.12 (uv, pytest, pydantic), plain JS cockpit tested through node from pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-navigation-confirmation-design.md`

## Global Constraints

- Lines, verbatim: `confirm_navigate` "I'll navigate to {destination}. Shall I go ahead?"; `done_navigate` "Navigating to {destination}."; `dropped_navigate` "I haven't changed the destination."
- Cockpit copy, verbatim: Trip tile "→ {destination} · waiting for yes"; notice "Destination not changed: no yes heard."
- Config key `confirm_navigation: bool = False`; `true` only in `configs/default.yaml` and `configs/demo-base.yaml`. Bench and fine-tune configs unchanged.
- `ova bench` error text: "benchmark configs need confirm_navigation: false".
- Never edit `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml`, `testsets/`. `confirm.gated` in `configs/fences.yaml` stays `[set_temperature, set_fan, call_contact]`.
- Lint with `uv run ruff check src tests` only (never `ruff format`). Conventional Commits, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Commit allowed, never push.
- Update `docs/STATUS.md` and `docs/interview-prep.md` (chronology row + a Q&A) in the last task.

## Review Focus

1. A filler reply to a held navigation: "Yeah, you." normalises to "yeah", a listed yes, so it runs the held call — expected; "That means it now" is not a yes, so the navigation is dropped and the dropped line said. (Task 1 tests both.)
2. A correction while a navigation is held ("No, to Salò." is not a whole-utterance no): the held call is dropped and the model's new `navigate_to` Salò is held in its place; the dropped line is not said because a new question was asked. (Task 1.)
3. A yes after the live trip has advanced: the navigation starts from the current position (`trip_km_done` 0, destination set). (Task 1.)
4. A bench config with `confirm_navigation: true` must be refused before any scenario runs. (Task 1.)
5. A model sentence "I haven't changed the destination." on a turn that dropped nothing is suppressed like the other dropped lines. (Task 1.)

---

### Task 1: Hold `navigate_to` when the config asks

**Files:**
- Modify: `configs/fences.yaml` (`confirm.lines`: the three navigate lines, after the call lines)
- Modify: `src/ova/agent/confirm.py` (`_STEMS`, `_SAMPLE_ARGS`, `_LINE_KEYS`, `Confirm.from_yaml`)
- Modify: `src/ova/config.py` (`AppConfig.confirm_navigation`)
- Modify: `src/ova/runtime.py` (`load_confirm`, used in `Runtime.__init__`)
- Modify: `src/ova/bench/runner.py` (refuse the flag, next to the `trip_live` check)
- Modify: `configs/default.yaml`, `configs/demo-base.yaml` (`confirm_navigation: true`, with a one-line comment: demo only, benchmarks refuse it)
- Test: `tests/agent/test_confirm.py`, `tests/pipeline/test_turn.py`, `tests/test_config.py`, `tests/bench/test_runner.py`

**Interfaces:**
- Produces: `Confirm.from_yaml(path: Path, extra_gated: Iterable[str] = ()) -> Confirm` — `extra_gated` names are checked like `confirm.gated` (unknown function / no lines → `ValueError`) and added to `gated`.
- Produces: `ova.runtime.load_confirm(cfg: AppConfig) -> Confirm` — `Confirm.from_yaml(cfg.fences_path, ("navigate_to",) if cfg.confirm_navigation else ())`.
- Produces: `AppConfig.confirm_navigation: bool = False`.
- Produces (events, unchanged shape): `pending_call` / `answer` / `tool_call` with `name: "navigate_to"`, `arguments: {"destination": str}` — Task 2 relies on these.

- [ ] **Step 1: Write the failing tests**

`tests/agent/test_confirm.py`:
```python
NAV = ToolCall("navigate_to", {"destination": "Riva del Garda"})

def test_navigate_lines(confirm):
    assert confirm.question(NAV) == "I'll navigate to Riva del Garda. Shall I go ahead?"
    assert confirm.done(NAV) == "Navigating to Riva del Garda."
    assert confirm.dropped(NAV) == "I haven't changed the destination."
    assert confirm.is_dropped_line("I haven't changed the destination.")

def test_repo_fences_file_does_not_gate_navigation(confirm):
    assert "navigate_to" not in confirm.gated

def test_extra_gated_adds_navigation():
    c = Confirm.from_yaml(FENCES_PATH, extra_gated=("navigate_to",))
    assert c.gated == {"set_temperature", "set_fan", "call_contact", "navigate_to"}

def test_extra_gated_rejects_function_without_lines():
    with pytest.raises(ValueError, match="set_volume"):
        Confirm.from_yaml(FENCES_PATH, extra_gated=("set_volume",))

def test_from_yaml_rejects_missing_navigate_line(tmp_path):
    with pytest.raises(ValueError, match="dropped_navigate"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["lines"].pop("dropped_navigate")))
```

`tests/pipeline/test_turn.py` (deps with `confirm=Confirm.from_yaml(FENCES_PATH, extra_gated=("navigate_to",))`; `NAV_Q = "I'll navigate to Twitch. Shall I go ahead?"`):
- `test_navigation_is_held_when_gated`: model calls `navigate_to` {"destination": "Twitch"} → `r.spoken == [NAV_Q]`, `deps.pending == ToolCall("navigate_to", {"destination": "Twitch"})`, `deps.vehicle.destination` unchanged.
- `test_navigation_runs_at_once_when_not_gated`: default `make_deps` → `deps.vehicle.destination == "Twitch"`, `deps.pending is None`.
- `test_yes_runs_held_navigation_from_current_position`: hold, then "Yes." → spoken `["Navigating to Twitch."]`, `deps.vehicle.destination == "Twitch"`, `deps.vehicle.trip_km_done == 0`, one LLM call in total.
- `test_filler_yes_runs_held_navigation`: hold, then "Yeah, you." → destination set (Review Focus 1).
- `test_unrelated_reply_drops_held_navigation`: hold, then "That means it now" with model reply `J(say="Okay.")` → spoken ends with "I haven't changed the destination.", destination unchanged, trace `confirmation == "dropped"`.
- `test_correction_holds_the_new_destination`: hold Twitch, then "No, to Salò." with model `navigate_to` Salò → `deps.pending.arguments == {"destination": "Salò"}`, "I haven't changed the destination." not spoken (Review Focus 2).
- `test_no_cancels_held_navigation`: hold, then "No." → spoken `["OK, I'll leave it."]`, destination unchanged.

`tests/test_config.py`:
- extend `test_demo_trip_defaults` (or a new test over the same two files): `cfg.confirm_navigation is True`; and `load_config(Path("configs/finetune/ft-v1.yaml")).confirm_navigation is False`.

`tests/bench/test_runner.py`:
- `test_bench_refuses_confirm_navigation`: same pattern as `test_bench_refuses_a_live_trip_config`, appending `confirm_navigation: true` to the config text; `pytest.raises(ValueError, match="confirm_navigation: false")`.

A test of `load_confirm` (new, e.g. in `tests/bench/test_runner.py`, which already imports `ova.runtime`): `"navigate_to" in load_confirm(load_config(Path("configs/default.yaml"))).gated` and not for `configs/finetune/ft-v1.yaml`.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest -q tests/agent/test_confirm.py tests/pipeline/test_turn.py tests/test_config.py tests/bench/test_runner.py`
Expected: the new tests FAIL (missing lines, unknown `extra_gated`, missing config key); the rest PASS.

- [ ] **Step 3: Implement**

`confirm.py`: `_STEMS["navigate_to"] = "navigate"`, `_SAMPLE_ARGS["navigate"] = {"destination": "Riva del Garda"}`, the three keys in `_LINE_KEYS`; `from_yaml` gains `extra_gated` and runs the same two checks over `gated | extra_gated`. Lines in `configs/fences.yaml` as in Global Constraints. `config.py`: the field with a comment (live demo only; benchmarks refuse it). `runtime.py`: `load_confirm`, and `self.confirm = load_confirm(cfg)`. `runner.py`: the refusal right after the `trip_live` check. The two demo configs: `confirm_navigation: true`.

- [ ] **Step 4: Run the whole suite and lint**

Run: `uv run pytest -q` then `uv run ruff check src tests`
Expected: all pass (795+ passed, 14 skipped); "All checks passed!". Also `uv run ova validate-scenarios scenarios/suite-en.yaml --fences configs/fences.yaml` reports no problems (the frozen suite is still valid with the shared fences file).

- [ ] **Step 5: Commit**

```bash
git add configs/fences.yaml configs/default.yaml configs/demo-base.yaml src/ova/agent/confirm.py src/ova/config.py src/ova/runtime.py src/ova/bench/runner.py tests/agent/test_confirm.py tests/pipeline/test_turn.py tests/test_config.py tests/bench/test_runner.py
git commit -m "feat(agent): hold navigation for a yes in the live demo"
```

### Task 2: Cockpit, docs and live check

**Files:**
- Modify: `src/ova/server/static/cockpit/state.js` (`heldNavLine`, `DROPPED_NOTICE.navigate_to`, export `heldNavLine`)
- Modify: `src/ova/server/static/cockpit/panels.js` (Trip tile held line and held style)
- Modify: `src/ova/server/static/index.html` (a `<div class="hold num" id="v-nav-hold"></div>` in `#t-nav`, like `#v-hold` in `#t-climate`)
- Modify: `docs/STATUS.md`, `docs/interview-prep.md`
- Test: `tests/server/test_cockpit_js.py`

**Interfaces:**
- Consumes: the `pending_call` / `answer` events of Task 1 with `name: "navigate_to"`.
- Produces: `OvaCockpitState.heldNavLine(call) -> string` — "→ {destination} · waiting for yes" for a held `navigate_to` with a string destination, "" otherwise.

- [ ] **Step 1: Write the failing tests** (`tests/server/test_cockpit_js.py`, helpers `call_js`, `run_state`, `held`, `dropped_turn` already there)

```python
def held_nav_line(call):
    return call_js("state.js", "return M.heldNavLine(args);", call)

def test_held_nav_line():
    assert held_nav_line({"name": "navigate_to", "arguments": {"destination": "Salò"}}) == "→ Salò · waiting for yes"
    assert held_nav_line({"name": "set_temperature", "arguments": {"celsius": 21}}) == ""
    assert held_nav_line(None) == ""

def test_dropped_navigation_notice():
    nav = {"name": "navigate_to", "arguments": {"destination": "Twitch"}}
    assert run_state([*held(nav), *dropped_turn(nav)])["notice"]["text"] == "Destination not changed: no yes heard."
```
Also extend `test_held_tile_line`: `held_tile_line({"name": "navigate_to", ...}) == ""` (the Climate tile stays empty).

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest -q tests/server/test_cockpit_js.py`
Expected: the new tests FAIL (`heldNavLine` is not a function; notice undefined).

- [ ] **Step 3: Implement** `heldNavLine` next to `heldTileLine`; the notice entry; in `panels.js`, next to the Climate tile's held line: `const navHold = st.turn.gate === "held" ? heldNavLine(st.turn.action) : ""`, `text("v-nav-hold", navHold)`, `$("t-nav").classList.toggle("held", !!navHold)`.

- [ ] **Step 4: Run the suite, lint, and the end-to-end check with the real models**

Run: `uv run pytest -q`, `uv run ruff check src tests`, then `uv run python scripts/e2e_ws_check.py`
Expected: all pass; e2e "ALL CHECKS PASSED". Then the author checks live: "Navigate to Twitch" → question and the dashed Trip tile; "No." → "OK, I'll leave it."; "Navigate to Salò" → "Yes." → the trip restarts towards Salò.

- [ ] **Step 5: Docs and commit**

`docs/STATUS.md`: one entry (what changed, the flag, the bench refusal, the frozen suites untouched). `docs/interview-prep.md`: chronology row and a Q&A ("Perché la navigazione chiede conferma solo nella demo?": misheard destinations and copied calls; why not in the bench: frozen suites and comparable numbers; why always and not only off the route).

```bash
git add src/ova/server/static/cockpit/state.js src/ova/server/static/cockpit/panels.js src/ova/server/static/index.html tests/server/test_cockpit_js.py docs/STATUS.md docs/interview-prep.md docs/superpowers/specs/2026-12-08-navigation-confirmation-design.md docs/superpowers/plans/2026-12-08-navigation-confirmation.md
git commit -m "feat(cockpit): show a held navigation on the trip tile"
```
