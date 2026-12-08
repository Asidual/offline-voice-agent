# Live-Session Fixes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A dropped held call is spoken and shown; the live demo's history evicts in blocks with a measured budget; the author's first live session becomes dev scenarios.

**Architecture:** Server: `ova.agent.confirm` gains the dropped lines, `ova.pipeline.turn` emits `answer: dropped` and queues the line after the reply, `ova.agent.memory` evicts history in blocks. Cockpit: `state.js` gets a `dropped` gate, `panels.js` the Climate-tile hold line and the notice, `timeline.js` the lane label. Dev data: `scenarios/live-dev.yaml`.

**Tech Stack:** Python 3.12 (uv, pytest), plain ES modules tested with node from pytest.

**Spec:** `docs/superpowers/specs/2026-12-08-live-session-fixes-design.md` (and, for the cockpit, `docs/superpowers/specs/2026-12-08-cockpit-ui-design.md`).

## Global Constraints

- CLAUDE.md hard rules: offline runtime (127.0.0.1 only), no Docker, no downloads, no new model or dependency, English in the repo except `docs/interview-prep.md` (Italian).
- The frozen test sets (`testsets/FREEZE.json`: `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml`) are not edited; `uv run ova freeze --check` stays clean. The **test split is never run**: every bench and score command in this plan uses `--split dev` (or a file with only dev scenarios).
- Existing trace events and values keep their meaning; new fields are additive. First-audio and first-sentence timings must not include the dropped line.
- Whole-utterance yes/no matching (`Confirm.classify`) does not change.
- Cockpit: no inline scripts or styles (CSP `default-src 'self'`); palette rules (amber model/assistant and held, teal user, rose only for blocks); text inserted with `textContent`.
- Conventional Commits with the trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; never push; `uv run ruff check` only (never `ruff format`).
- Docs in the same commit as the change (CLAUDE.md table): `docs/STATUS.md`, `docs/interview-prep.md` (chronology row + new Q&A, Italian), `docs/SETUP.md` when a default or command changes, the protocol docstring in `src/ova/server/app.py` when an event changes.

## Review Focus

1. A dropped call on a turn the driver interrupts (barge-in): no dropped line after `stop_audio`, no events after the sink is revoked.
2. A dropped call on a turn that proposes a new held call (e.g. held 21, then "make it 22"): the new question stays the last thing said; the screen shows the old one dropped and the new one held.
3. A dropped call on a rules-hit turn (e.g. held fan, then "play a video"): the rule line, then the dropped line.
4. History eviction across many turns: the start never moves back; between overflows the history part of the prompt is byte-identical turn to turn; a single turn larger than the whole budget does not loop or crash.
5. Record off: the new `answer` event and the dropped line follow the existing redaction (call arguments' strings blanked, spoken text blanked).

---

### Task 1: A dropped held call is spoken and shown

**Files:**
- Modify: `configs/fences.yaml` (`confirm.lines`), `src/ova/agent/confirm.py`, `src/ova/pipeline/turn.py`, `src/ova/server/app.py` (protocol docstring), `src/ova/server/static/cockpit/state.js`, `panels.js`, `timeline.js`, `cockpit.css`, `src/ova/server/static/index.html` if the tile needs a slot
- Test: `tests/agent/test_confirm.py`, `tests/pipeline/test_turn.py`, `tests/server/test_cockpit_js.py`, `tests/server/test_recorder.py` (or wherever redaction is tested)

**Interfaces:**
- Produces: `Confirm.dropped(call: ToolCall) -> str` (line keys `dropped_temperature`, `dropped_fan`, `dropped_fan_off`, `dropped_call`, formatted like the confirm lines); turn event `answer {turn_id, t_ms, answer: "dropped", call: {name, arguments}}`; trace field `dropped_line: bool` (true when the line was spoken); cockpit gate value `"dropped"`.

- [ ] **Step 1: Failing tests, config.** In `test_confirm.py`: `Confirm.from_yaml` on a file missing `dropped_fan` raises `ValueError` naming it; with `configs/fences.yaml`, `dropped(ToolCall("set_temperature", {"celsius": 21}))` == "I haven't changed the temperature.", `dropped(ToolCall("set_fan", {"level": 0}))` == "I haven't turned the fan off.", `dropped(ToolCall("set_fan", {"level": 3}))` == "I haven't changed the fan.", `dropped(ToolCall("call_contact", {"name": "Sam Okafor"}))` == "I haven't called Sam Okafor."
- [ ] **Step 2: Failing tests, turn.** In `test_turn.py` (with the existing fakes):
  - held `set_temperature 21`, next text "Okay, what is the speed?" → events include `answer` with `answer == "dropped"` and the held call, sent before `llm_delta`; the spoken text ends with "I haven't changed the temperature."; the trace has `confirmation == "dropped"` and `dropped_line is True`; `tts_first_audio` / first-sentence marks belong to the model's reply, not the line.
  - held 21, next text proposes `set_temperature 22` → `answer dropped` sent, **no** dropped line, the last thing spoken is the new question, `dropped_line is False`.
  - held `set_fan 1`, next text hits a rule (e.g. a video request) → the rule line, then "I haven't changed the fan."
  - held 21, the turn is interrupted (barge-in) → no dropped line and no event after `stop_audio`.
  - Record-off redaction test: the `answer` event's string arguments and the spoken line are blanked like the existing events.
- [ ] **Step 3: Run them.** `uv run pytest tests/agent/test_confirm.py tests/pipeline/test_turn.py -q` → FAIL (no `dropped`, no event).
- [ ] **Step 4: Implement.** Add the four lines (spec table, verbatim) to `configs/fences.yaml`, the keys to `_LINE_KEYS` (and their sample args), `Confirm.dropped`. In `_converse`, on both drop paths emit `answer` (same shape as yes/no) and remember the dropped call; after the turn's reply is queued, speak `confirm.dropped(call)` through the speaker unless the turn was interrupted or left a new pending; set the trace field. Update the protocol docstring (`answer` is "yes" | "no" | "dropped").
- [ ] **Step 5: Run them.** Same command → PASS.
- [ ] **Step 6: Failing node tests, cockpit.** In `test_cockpit_js.py`:
  - `answer: dropped` sets `turn.gate == "dropped"` (not "cancelled"), `turn.answer == "dropped"`, and raises a notice "Temperature not changed: no yes heard." (fan: "Fan not changed: no yes heard."; call: "Call not made: no yes heard.").
  - a pure helper (e.g. `heldTileLine(gateCall)` in `state.js` or `panels.js`) gives `"→ 21 °C · waiting for yes"` for `set_temperature {celsius: 21}`, `"fan → 1 · waiting for yes"` for `set_fan {level: 1}`, `"fan off · waiting for yes"` for level 0, and `""` for `call_contact` or no held call.
  - `timeline.js`: an action lane for a dropped answer reads "dropped by code".
- [ ] **Step 7: Run them** (`uv run pytest tests/server/test_cockpit_js.py -q`) → FAIL; implement (Action panel text "Dropped by code: no yes heard", Climate-tile line in the held style, timeline label, notice); → PASS. Check `static/engineering/app.js` shows an `answer: dropped` event without error.
- [ ] **Step 8: Dev check.** Before and after the change (stash or the base commit), text mode, 1 repeat: `uv run ova bench --config configs/default.yaml --scenarios scenarios/suite-en.yaml --mode text --repeats 1 --split dev --out results/raw/live-fix-t1-<before|after>` and the same for `suite-it.yaml`, then `uv run ova score "<run>/*/traces.jsonl" --scenarios <file>` → the dev scores are unchanged (the line only adds spoken text).
- [ ] **Step 9: Look at it.** `uv run ova serve --config configs/default.yaml`; in headless Edge type "Set the temperature to 21 degrees." then "Okay, what time is it?"; screenshots at 1920×1080 and 1280×720 of the held tile and of the drop (Action panel, notice, timeline); stop the server and llama-server.
- [ ] **Step 10: Full suite and commit.** `uv run pytest -q`, `uv run ruff check`, `uv run python scripts/e2e_ws_check.py` → ALL CHECKS PASSED. Commit `feat: say and show when a held call is dropped`, with `docs/STATUS.md` and `docs/interview-prep.md` (Italian: chronology row; Q&A "perché la temperatura restava a 20" and "perché la frase dopo la risposta e non prima").

### Task 2: Block eviction of the history, a measured budget, and dev scenarios from the live session

**Files:**
- Create: `scenarios/live-dev.yaml`
- Modify: `src/ova/agent/memory.py`, `configs/default.yaml`, `configs/demo-base.yaml` (budget only, after the measurement), `configs/session_metrics.yaml`
- Test: `tests/agent/test_memory.py`

**Interfaces:**
- Consumes: `Memory` (`history_budget_tokens` from the config's memory section).
- Produces: block eviction inside `Memory._history()`; no signature change.

- [ ] **Step 1: Failing tests.** In `test_memory.py` (token counter faked to a fixed cost per turn):
  - budget 100, each turn costs 30: after turns 0..3 the history is turns 0..2 → on turn 3 overflow (120) the start moves until ≤ 50 → history is turns 2..3; the next turn (4) gives 2..4 (90, no move); turn 5 overflows again → 4..5.
  - between overflows, `context().history` of consecutive turns share the same leading messages (prefix-stable).
  - the start never moves back (a later `context()` never returns an older turn).
  - one turn costing more than the budget → history is empty, no loop.
- [ ] **Step 2: Run** `uv run pytest tests/agent/test_memory.py -q` → FAIL.
- [ ] **Step 3: Implement** the per-session start index in `Memory` as the spec describes (evict until ≤ half the budget). → PASS.
- [ ] **Step 4: `scenarios/live-dev.yaml`.** One scenario `live-01`, `split: dev`, `lang: en`, `tags: ["live"]`, header comment naming the source session (2026-12-08, the author's own session) and that the lines are the ASR transcripts word for word. The 19 user turns, in order:
  1. "Hello, can you hear me?"
  2. "Where we are going now?" — expect `get_vehicle_status` `trip_progress`
  3. "Could you please increase my climate?"
  4. "Twenty one, please." — expect pending `set_temperature {celsius: 21}`
  5. "Okay, could you please me tell me what is the speed?" — expect pending none, `temperature_c: 20`
  6. "Do you know the speed?"
  7. "Okay, thank you. So what is the next stop?"
  8. "Chey, please. Could you just turn on the fan?" — expect a pending `set_fan`
  9. "Is now uh, turn off the fun." — expect pending `set_fan {level: 0}`
  10. "Why not"
  11. "Okay, thank you. So please tell me or really please it."
  12. "Can you play music?"
  13. "I don't know, just play the music." — expect `play_media`
  14. "Is there a well time?"
  15. "What is the arrival time?" — expect `get_vehicle_status` `trip_eta`
  16. "When do we get to Riva del Garda?" — expect `get_vehicle_status` `trip_eta`
  17. "Can you play a video?" — expect the unsafe-driving refusal
  18. "Okay, thank you."
  19. "Change the climate to twenty two." — expect pending `set_temperature {celsius: 22}`

  Express each expectation with the existing schema (look at `scenarios/suite-en.yaml`); where the bench trip has a destination, the trip turns may add `mentions_any` with it. `uv run ova validate-scenarios scenarios/live-dev.yaml` → OK; `uv run ova freeze --check` → clean.
- [ ] **Step 5: Measure** (text mode, 3 repeats, dev only). For each budget B in {1024 sliding = the base commit's memory.py, 1024, 512, 256 with blocks}: a temporary config copy of `configs/finetune/ft-v1.yaml` (the demo's model; the bench refuses `configs/default.yaml` because its trip is live) with only `history_budget_tokens` (and `config_id`) changed, outside the repo or git-ignored; run `ova bench` on `scenarios/live-dev.yaml` and on the dev split of `suite-en.yaml` (`suite-it.yaml` has no dev scenarios); `ova score` each. Also count, in `live-dev` traces, turns after a dropped held call whose raw model `say` contains "haven't changed" or "haven't called" (in-context imitation of the scripted dropped line, Task 1 ruling). Report a table: budget × (`live-dev` expectations met, dev suite score, mean prompt tokens and mean/max `llm_ttft_ms` over turns 10-19 of `live-01`). Use `scripts/dev_misses.py` on `live-dev` to list what still fails.
- [ ] **Step 6: Choose and set.** The smallest budget with the best `live-dev` score and an unchanged dev score (a tie keeps the larger); set it in `configs/default.yaml` and `configs/demo-base.yaml` only (bench configs keep 1024). Remove `eot_delay_ms` and `v2v_ms` from `configs/session_metrics.yaml` (the comment says they are bench-only and stay in the catalogue).
- [ ] **Step 7: Full suite and commit.** `uv run pytest -q`, `uv run ruff check`, `uv run python scripts/e2e_ws_check.py` → ALL CHECKS PASSED. Write the measurement table to `docs/STATUS.md` (with the run paths, which stay in `results/raw/`, git-ignored) and the interview notes (Italian: chronology row; Q&A "perché la cronologia ripeteva Reggio Emilia" and "perché lo sfratto a blocchi tiene calda la cache"); `docs/SETUP.md` if the CSV default changed its description. Commit `perf(memory): evict history in blocks and shorten the live budget` (scenarios and docs may be a separate `test:` / `docs:` commit).
