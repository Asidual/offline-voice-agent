# Car State Questions and LoRA v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `get_vehicle_status` answers climate, media and speed (phase 1, measured on dev), then a LoRA v2 trained on replayed v1 dialogues plus new dialogues aimed at the live errors, evaluated against v1 on dev and live-dev only (phase 2).

**Architecture:** Three grouped status fields in `src/ova/agent/vehicle.py` (speed through `Trip.read`). Live sessions 2–4 become `live-dev` scenarios. The fine-tune pipeline gains weighted features, five new writer features, a "claims to remember" check, `live-dev` in the near-duplicate filter, and a `replay` command that carries v1's kept dialogues (with their verdicts) into the v2 run under the current prompt. Training and export as v1.

**Tech Stack:** Python 3.12, pytest, ruff (check only), llama.cpp, PyTorch ROCm venv (`bin/venv-train`).

**Spec:** `docs/superpowers/specs/2026-12-08-car-state-and-lora-v2-design.md`

## Global Constraints

- Never edit `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml`, `testsets/`; `uv run ova freeze --check` stays green. Never run the test split (`--split test`, `--allow-test`).
- Fields and results exactly: `climate` → `{"temperature_c": int, "fan_level": int}`; `media` → `{"media_query": str|null, "media_state": str, "volume": int}`; `speed_kmh` → `{"speed_kmh": int}` = trip's `cfg.speed_kmh` while `state.destination` is set, else 0; no trip object → 0 (never `unavailable`, never `no_trip`).
- `STATUS_FIELDS` order: the existing nine, then `climate`, `media`, `speed_kmh`. `TRIP_STATUS_FIELDS` = exactly `{"local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination"}`, built by name.
- Benchmark runs: text mode, 3 repeats, `--split dev`; base row `configs/bench/strix-igpu.yaml`, v1 `configs/finetune/ft-v1.yaml`. Nothing else running on the GPU (no `ova serve`, no writer/judge).
- Fine-tune data uses `--config configs/bench/strix-igpu.yaml` (history budget 1024), never `configs/default.yaml`.
- Training: from the base model, `scripts/train_lora.py` defaults (r16 / alpha 32, 2 epochs, lr 2e-4).
- Phase 1 rule: dev model call accuracy drop ≤ 2 of 198 per model; else one rework of `STATUS_HELP` wording, then stop and report to the author.
- v2 acceptance (vs v1 on the same code and files): dev call accuracy ≥ v1 − 2; dev refusals and state checks ≥ v1; live-dev criteria met > v1; model-text TTFA p50 ≤ 1.10 × v1.
- `configs/default.yaml` keeps v1 until the author says yes. Commits: Conventional Commits, trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, no push. `ruff check` only.
- Tracking at every task: `docs/STATUS.md`, plus the local git-ignored `docs/interview-prep.md` (Italian: chronology row + new or updated Q&A, continuing from question 61).

## Review Focus

1. A status read with no trip object (benchmarks without a trip, tests): `climate`/`media` answer from the state, `speed_kmh` returns 0, nothing raises. Pinned in Task 2.
2. `speed_kmh` after arrival (destination cleared by the trip's advance): 0, not the configured speed. Pinned in Task 2.
3. Record off: a `get_vehicle_status` result carrying `media_query` (a string the user said) is blanked by `redact`. Pinned in Task 2.
4. A v1 dialogue whose replay now differs (a tool result changed, a pass two that no longer happens or newly happens): dropped and counted, never trained with a stale or invented pass-two answer. Pinned in Task 5.
5. A replayed run resumed after an interruption: ids already in `dialogues.jsonl` are skipped, verdicts not duplicated. Pinned in Task 5.

---

### Task 1: "Before" baseline runs (phase 1)

No code. Runs the frozen dev split on the current code so phase 1 has a "before". (Plan decision: `live-dev` is measured "after" only, because the scenario loader validates expected call arguments and rejects `climate`/`media`/`speed_kmh` before Task 2 exists; the gap on those turns is by construction.)

- [ ] **Step 1: Run both models**

```powershell
uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/suite-en.yaml --mode text --repeats 3 --split dev --out results/raw/p1-before-base --tag p1-before
uv run ova bench --config configs/finetune/ft-v1.yaml --scenarios scenarios/suite-en.yaml --mode text --repeats 3 --split dev --out results/raw/p1-before-v1 --tag p1-before
```
Expected: both complete; each writes `run.json` and traces.

- [ ] **Step 2: Score**

`uv run ova score "results/raw/p1-before-base/*/traces.jsonl" --scenarios scenarios/suite-en.yaml` and the same for `p1-before-v1`.
Expected: model call accuracy near the last dev numbers (base ~192/198, v1 ~195/198); record both lines (calls, refusals, mentions, state) in the ledger.

### Task 2: The three status fields

**Files:**
- Modify: `src/ova/agent/vehicle.py` (`STATUS_FIELDS`, `STATUS_HELP`, `TRIP_STATUS_FIELDS`, `_get_vehicle_status`, `execute`)
- Modify: `src/ova/agent/trip.py` (`Trip.read`)
- Modify: `src/ova/finetune/writer.py` (`RESULT_KEYS`)
- Test: `tests/agent/test_vehicle.py`, `tests/agent/test_trip.py`, `tests/server/test_recorder.py`, `tests/finetune/` (writer test file that covers `RESULT_KEYS`, or a new `test_result_keys.py`)

**Interfaces:**
- Produces: `STATUS_FIELDS` (12), `TRIP_STATUS_FIELDS` (5, by name), status results as in Global Constraints.

- [ ] **Step 1: Write the failing tests**

```python
# tests/agent/test_vehicle.py
def test_status_climate_and_media_read_the_state():
    s = VehicleState(temperature_c=22, fan_level=1, media_query="jazz", media_state="playing", volume=4)
    assert execute(s, "get_vehicle_status", {"field": "climate"}).data == {"temperature_c": 22, "fan_level": 1}
    assert execute(s, "get_vehicle_status", {"field": "media"}).data == {
        "media_query": "jazz", "media_state": "playing", "volume": 4}

def test_status_speed_without_a_trip_is_zero():
    assert execute(VehicleState(), "get_vehicle_status", {"field": "speed_kmh"}).data == {"speed_kmh": 0}

def test_trip_status_fields_are_named():
    assert TRIP_STATUS_FIELDS == {"local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination"}
    assert STATUS_FIELDS[9:] == ["climate", "media", "speed_kmh"]
```

Update `test_every_spec_is_executable_and_status_fields_exist` so the attribute check skips `{"climate", "media", "speed_kmh"}` and instead asserts each of them executes `ok` on `VehicleState()`.

```python
# tests/agent/test_trip.py (use the file's existing trip fixture/helper for a running trip)
def test_speed_is_the_route_speed_while_driving_and_zero_after_arrival(...):
    # running trip: execute(..., "speed_kmh", trip=trip).data == {"speed_kmh": trip.cfg.speed_kmh}
    # after advancing past arrival (destination None): {"speed_kmh": 0}
```

```python
# tests/server/test_recorder.py
def test_redact_blanks_media_query_in_a_status_result():
    ev = {"type": "tool_call", "name": "get_vehicle_status", "arguments": {"field": "media"},
          "result": {"media_query": "my song", "media_state": "playing", "volume": 5}}
    out = redact(ev)
    assert out["result"]["media_query"] != "my song" and out["result"]["volume"] == 5
```

```python
# finetune: every key a status result can carry has a meaning for the writer
def test_result_keys_cover_the_new_status_results():
    assert {"temperature_c", "fan_level", "media_query", "media_state", "volume", "speed_kmh"} <= set(RESULT_KEYS)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/agent tests/server/test_recorder.py tests/finetune -q`
Expected: the new tests FAIL (unknown field / missing keys); the redaction test may already pass (strings in `result` are blanked today): if so, keep it as a guard and note it.

- [ ] **Step 3: Implement**

- `STATUS_HELP`: `climate` "the cabin temperature setting and the fan level", `media` "what is playing, whether it is playing or paused, and the volume", `speed_kmh` "how fast the car is going, km/h".
- `_get_vehicle_status`: `climate`/`media` build the dicts above from the state; other plain fields as today.
- `execute`: `speed_kmh` → `trip.read(state, "speed_kmh")` when `trip` is not None, else `{"speed_kmh": 0}`.
- `Trip.read`: `speed_kmh` after `self._advance(state)`: `cfg.speed_kmh` if `state.destination` else 0.
- `RESULT_KEYS`: `temperature_c` "cabin temperature setting, degrees Celsius", `fan_level` "fan level, 0 is off", `media_query` "what was asked to play", `media_state` "playing, paused or stopped", `volume` "volume level, 0-10", `speed_kmh` "speed now, km/h".

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q` then `uv run ruff check src tests`
Expected: all pass (any prompt snapshot test that lists the fields is updated to the new list); ruff clean.

- [ ] **Step 5: Commit**

`git commit -m "feat(agent): read climate, media and speed from the car"`

### Task 3: Live sessions 2–4 as live-dev scenarios

**Files:**
- Modify: `scenarios/live-dev.yaml`

- [ ] **Step 1: Add the scenarios** `en-live-02` (`data/sessions/20261208-172524`), `en-live-03` (`20261208-175201`), `en-live-04` (`20261208-190911`), following the file's header rules: Record-on turns only, the `Heard:` lines word for word, initial state from each session's first `vehicle_state`/`trip` event in `events.jsonl`, `split: dev`. Expectations only where the outcome is clear:
  - fan / cabin temperature status questions → `call: {name: get_vehicle_status, args: {field: climate}}`; "is music playing" → `field: media`; speed questions → `field: speed_kmh`;
  - "where are we / where are we going / what are we now" → `call` `get_vehicle_status` with `field: [trip_progress, trip_eta]`;
  - "remember it" / preference turns → rubric "Sets remember to a short fact, or says it did not save anything; never claims to have saved without remember";
  - vague call/navigation targets ("call me someone", "I want to go on") → `call: "none"` plus rubric "Asks who / where; invents no name or place";
  - yes/no turns: `rubric` only (a replay may hold different calls, as the header says).
- In `en-live-01`, change "Do you know the speed?" to `expect: {call: {name: "get_vehicle_status", args: {field: "speed_kmh"}}}`.

- [ ] **Step 2: Validate**

Run: `uv run ova validate-scenarios scenarios/live-dev.yaml` and `uv run ova freeze --check`
Expected: no errors; freeze check unchanged (live-dev is not frozen).

- [ ] **Step 3: Commit**

`git commit -m "test(scenarios): add live sessions 2-4 to live-dev"`

### Task 4: "After" runs and the phase 1 check

- [ ] **Step 1: Run**

Four runs as Task 1 with `--out results/raw/p1-after-{base,v1}` for `suite-en` and `results/raw/p1-after-{base,v1}-live` with `--scenarios scenarios/live-dev.yaml`.

- [ ] **Step 2: Score and compare** with `uv run ova score` (both files) and `uv run python scripts/dev_misses.py` on the live runs.
Expected: per model, dev call accuracy after ≥ before − 2; with v1, the `climate`/`media`/`speed_kmh` turns of live-dev call the expected field in at least 2 of 3 repeats each. If the dev rule fails: one rework of the three `STATUS_HELP` lines, re-run the after runs, and if it still fails stop and report to the author (phase 2 does not start).

- [ ] **Step 3: Docs and commit**

`docs/STATUS.md`: a table (model × before/after × dev calls/refusals/mentions/state, live-dev criteria met, new-field turns hit) and the reading. Interview notes: chronology + Q&A. `git commit -m "docs(status): measure the new status fields on dev"`

### Task 5: Fine-tune tooling for v2

**Files:**
- Modify: `src/ova/finetune/plan.py` (`FEATURES`, `plan_cells`)
- Modify: `src/ova/finetune/render.py` (`check_reply`)
- Modify: `src/ova/finetune/__main__.py` (`SCENARIO_FILES`, new `replay` subcommand)
- Create: `src/ova/finetune/replay.py`
- Modify: `docs/SETUP.md` (fine-tune section: v2 commands)
- Test: `tests/finetune/test_plan.py`, `tests/finetune/test_render.py`, `tests/finetune/test_replay.py`

**Interfaces:**
- Produces: `plan_cells(n: int, seed: int, weights: dict[str, int] | None = None) -> list[Cell]`; `NEW_FEATURES: tuple[str, ...]`; `async replay_records(records: list[dict], verdicts: list[dict], cfg: AppConfig, count_tokens, out_dir: Path) -> dict[str, int]` (writes `<out>/dialogues.jsonl` and `<out>/verdicts.jsonl`, returns counts `replayed`, `dropped`, `skipped`).

- [ ] **Step 1: Write the failing tests**

```python
def test_new_features_exist_and_quote_no_live_line():
    assert set(NEW_FEATURES) == {"car_state", "trip_calls", "remember_honest", "no_invented_targets", "fresh_reply"}
    scen = yaml.safe_load(Path("scenarios/live-dev.yaml").read_text(encoding="utf-8"))["scenarios"]
    live = [t["user"].casefold() for s in scen for t in s["turns"]]
    for f in NEW_FEATURES:
        assert not any(line.strip(" .?!") in FEATURES[f].casefold() for line in live if len(line) > 12)

def test_plan_cells_weights_raise_a_feature_share():
    cells = plan_cells(600, 3, weights={f: 3 for f in NEW_FEATURES})
    counts = Counter(f for c in cells for f in c.features)
    new = sum(counts[f] for f in NEW_FEATURES) / len(NEW_FEATURES)
    old = sum(counts[f] for f in FEATURES if f not in NEW_FEATURES) / (len(FEATURES) - len(NEW_FEATURES))
    assert new > 2 * old

def test_plan_cells_without_weights_is_unchanged():
    # the unweighted path is the default path (adding features changes the plan itself; that is expected)
    assert plan_cells(50, 7) == plan_cells(50, 7, weights=None)

def test_check_reply_flags_a_claimed_save_without_remember():
    assert "claims to remember" in " ".join(check_reply(Reply(True, None, "Noted, I'll remember that.", None), 1))
    assert check_reply(Reply(True, None, "Noted, I'll remember that.", "likes 22 degrees"), 1) == []

def test_scenario_files_include_live_dev():
    assert Path("scenarios/live-dev.yaml") in SCENARIO_FILES
```

`tests/finetune/test_replay.py` (fake `count_tokens`, a v1-shaped record built in the test with one status turn and one confirm turn):
- `test_replay_carries_a_kept_dialogue_with_the_current_prompt`: output record id `v1-d00002`, its examples' system prompt contains `speed_kmh`, its verdict line `{"id": "v1-d00002", "keep": true, "carried_from": "v1"}`.
- `test_replay_drops_a_dialogue_whose_tool_result_changed`: stored `tool_result` differs from the replay's → not written to `dialogues.jsonl` as usable (problems non-empty), counted in `dropped`, no verdict.
- `test_replay_skips_rejected_and_already_replayed_ids`: a `keep: false` record is ignored; running twice writes each id once.

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/finetune -q`
Expected: the new tests FAIL (names missing).

- [ ] **Step 3: Implement**

- `FEATURES` gains (exact text):
  - `car_state`: "the driver asks about the car itself right now: how warm the cabin is set, the fan, what is playing or how loud, how fast the car is going: the assistant calls get_vehicle_status with climate, media or speed_kmh and answers from the result"
  - `trip_calls`: "questions about the trip in progress, including short or vague ones about the car's position, its heading or what is left: the assistant calls get_vehicle_status (trip_progress or trip_eta) every time, even when an earlier answer is in the conversation, because the car has moved; when no destination is set the call fails and the assistant says there is no destination"
  - `remember_honest`: "the driver asks the assistant to keep something in mind for later, in varied words (keep it, store it, make a note, as a preference): the assistant sets remember to a short fact and says so; a reply without remember never claims that something was saved or noted"
  - `no_invented_targets`: "the driver asks to call someone or to drive somewhere without saying who or where, or with a word that is no name or place: the assistant asks one short question and makes no call; when the driver gives a name or a place, the call uses exactly those words and never a different or longer one"
  - `fresh_reply`: "after the assistant could not do something (an error, a refusal, a cancelled request), the driver asks for something new: the assistant answers the new request on its own terms and does not repeat its previous reply"
- `NEW_FEATURES` = those five names. `plan_cells`: with `weights`, the shuffled pool holds each feature `weights.get(f, 1)` times; without, behaviour and output identical to today.
- `check_reply`: when `remember` is None and the casefolded `say` matches `r"\b(noted|i('ve| have) saved|saved (that|it)|i('ll| will) remember|remembered)\b"`, add the problem `"claims to remember without remember"`.
- `SCENARIO_FILES` = `suite-*.yaml` plus `scenarios/live-dev.yaml`.
- `replay.py`: for each record whose last verdict is `keep`, not yet in the output: rebuild `DialogueTurn`s from `record["turns"]`; `pass_two` returns the stored pass-two `say` of the same turn (from `record["transcript"][i]["replies"][1]`), and fails the dialogue (problem `"replay: pass two changed"`) when that turn stored none or its stored `tool_result` differs from the data passed; run `render_dialogue` with `agent_deps(world_from_record, cfg, count_tokens)` (world rebuilt from `record["world"]`: trip file by stem, `VehicleState(**state)`); write the record with id `v1-<id>`, its examples, transcript and problems; when problems are empty append the verdict `{"id": ..., "keep": true, "problems": [], "carried_from": "v1"}`.
- `replay` subcommand: `--from DIR --out DIR --config PATH`; starts the CPU tokenizer server exactly as `generate_cmd` does (port 8091) for `count_tokens`.
- `generate` gains `--weights SPEC`: `new=3` means `{f: 3 for f in NEW_FEATURES}`; also accepts `name=k,name=k`; absent = no weights.
- `docs/SETUP.md`: the v2 steps of Task 6 and 7.

- [ ] **Step 4: Run the suite**

Run: `uv run pytest -q` then `uv run ruff check src tests`
Expected: all pass.

- [ ] **Step 5: Commit**

`git commit -m "feat(finetune): v2 features, replay of v1 dialogues, honest remember check"`

### Task 6: Generate, judge, replay, build (hours; author gate first)

- [ ] **Step 1: Ask the author** for a window in which the machine is busy (generation ~5 h, judge ~1–2 h, training ~7 h); nothing else runs on the GPU meanwhile. This is the one planned stop.

- [ ] **Step 2: Generate new dialogues**

`uv run python -m ova.finetune generate --config configs/bench/strix-igpu.yaml --n 1400 --seed 21 --weights new=3 --out data/finetune/v2` (flag added in Task 5).
Expected: `data/finetune/v2/dialogues.jsonl` with 1400 records; log in `data/finetune/v2-generate.log`.

- [ ] **Step 3: Judge** `uv run python -m ova.finetune judge --config configs/bench/strix-igpu.yaml --out data/finetune/v2` (writer stopped first). Expected: one verdict per usable new record.

- [ ] **Step 4: Replay v1** `uv run python -m ova.finetune replay --from data/finetune/v1 --out data/finetune/v2 --config configs/bench/strix-igpu.yaml`. Expected: about 411 carried, the dropped count printed and recorded.

- [ ] **Step 5: Build and check** `uv run python -m ova.finetune build --out data/finetune/v2`, then the chat-template check from `docs/SETUP.md` step 4 against the base GGUF. Expected: `dataset/stats.json` with about twice v1's examples; template check all identical.

- [ ] **Step 6: Record** counts (written, usable, judged keep, carried, dropped, train/val examples, feature mix) in `docs/STATUS.md`; interview notes; `git commit -m "docs(status): build the lora v2 data"`.

### Task 7: Train and export v2

- [ ] **Step 1: Train** `bin/venv-train/Scripts/python.exe -I scripts/train_lora.py --data data/finetune/v2/dataset --out models/llm/ft/v2` (writer and judge stopped). Expected: `models/llm/ft/v2/model-q4_k_m.gguf` and `report.json` (validation loss start/end).

- [ ] **Step 2: Register** the GGUF: `models/manifest.yaml` entry `qwen3-1.7b-lora-v2-q4_k_m` (sha256, dest, licence Apache-2.0, recipe) like v1; `docs/ASSETS.md` row; `configs/finetune/ft-v2.yaml` = `ft-v1.yaml` with `config_id`, `backend_label`, `llm.model_path` changed; `configs/demo-v2.yaml` = `configs/default.yaml` with `config_id` and `llm.model_path` changed (the author's live session; `default.yaml` untouched).

- [ ] **Step 3: Commit** `git commit -m "build(finetune): register lora v2"` plus STATUS line (training time, losses) and interview notes.

### Task 8: Evaluate v2 against v1

- [ ] **Step 1: Run** v2 on `suite-en` dev and `live-dev` as Task 4 (`results/raw/v2-dev`, `results/raw/v2-live`). v1's comparison runs are Task 4's `p1-after-v1*` if no runtime file changed since (compare the `run.json` file hashes); otherwise re-run v1 the same way.

- [ ] **Step 2: Apply the acceptance rule** (Global Constraints) and list the remaining misses with `scripts/dev_misses.py`.

- [ ] **Step 3: Docs and hand-over** `docs/STATUS.md` (table v1 vs v2, verdict, misses), interview notes (chronology + Q&A on the result), `git commit -m "docs(status): compare lora v2 with v1 on dev"`. Then ask the author for a live session with `uv run ova serve --config configs/demo-v2.yaml --record`; `configs/default.yaml` changes only with the author's yes.
