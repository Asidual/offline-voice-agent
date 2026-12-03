# M2 insert — Confirmation flow and simulated trip, weather, time — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Climate and call actions run only after the driver's yes; the driver can ask for the time, trip progress, arrival time and the weather here or at the destination (one tool per request); the scenario suite, scorer and report measure all of it — before the M2 freeze.

**Architecture:** Code-gated confirmation (approach A): the model picks tool and arguments as today; `ova.agent.confirm` holds the gated set, the yes/no word lists and templated lines; `run_agent_turn` stores a gated call as `AgentDeps.pending` instead of executing it and executes it on a recognised yes with no LLM call. `ova.agent.trip` simulates the route, clock and weather behind new `get_vehicle_status` fields (deterministic in tests, advancing in the demo). The bench schema gains `expect.pending`, the scorer separates model call accuracy from end-to-end action accuracy, the report splits latency by turn class.

**Tech Stack:** unchanged (Python 3.12, uv, asyncio, PyYAML, pydantic, pytest). No new dependency, no download, no new model.

**Spec:** `docs/superpowers/specs/2026-12-03-confirmation-and-trip-design.md` (approved 2026-12-03); it amends `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md`. Runs inside M2 (`docs/superpowers/plans/2026-12-02-m2-freeze-test-sets.md`) **before its Task 10**. Tasks here are numbered C1–C9.

## Global Constraints

- Everything in `CLAUDE.md` applies: commit only after the author's OK (one OK may cover this plan), never push without an explicit OK; English repository content, Italian to the author; Conventional Commits; `docs/STATUS.md` updated in every commit.
- Runtime stays offline; the system clock (demo only) is local and allowed.
- Gated functions: exactly `set_temperature`, `set_fan` (every level, 0 included), `call_contact`. Nothing gated executes without a recognised yes on the next answered turn.
- One tool per request; the function count stays 8.
- Test-split discipline as in M2: prompts, fences and word lists are tuned on the **dev** split only.
- Default `VehicleState` keeps its M1 values (temperature 20, fan 2, volume 5, fuel 62, range 410, outside 7, no destination); new fields get the defaults below.
- Scripted lines are English; the Italian set hears them in English.

## Review Focus

1. **A yes said to nothing** ("Yes." with no pending, or a second "Yes." after the action ran): a normal model turn, never a replayed action → test in C3 (`test_yes_without_pending_runs_model`).
2. **A pending that outlives its moment** (fence pre-check hit, empty transcript, session close, a barge-in before the question started): pre-check hit drops it; empty transcript keeps it; close forgets it; a turn cancelled before the call header leaves nothing pending → tests in C3 and C4.
3. **The model names a contact by first name, lower case or "the"** ("priya", "Priya"): the question and the executed call use the resolved full name → test in C3 (`test_contact_resolved_in_question`).
4. **A destination behind the current position or not in the route table**: distances stay positive, the unknown place gets the default distance and the default weather → tests in C1.
5. **A clock near midnight**: the ETA wraps to `00:xx`, never `24:xx` → test in C1 (`test_eta_wraps_midnight`).

---

### Task C1: Trip, weather and time simulator

**Files:**
- Create: `src/ova/agent/trip.py`, `configs/trip.yaml`, `tests/agent/test_trip.py`
- Modify: `src/ova/agent/vehicle.py` (state fields, `STATUS_FIELDS`, description, `execute`), `src/ova/config.py` (`trip_path`, `trip_live`, `_PATH_KEYS`), `configs/default.yaml`, `configs/bench/strix-cpu.yaml`, `configs/bench/strix-igpu.yaml`, `configs/fences.yaml` (`lines.no_trip`), `src/ova/agent/fences.py` (`no_trip` line kind), `src/ova/pipeline/turn.py` (`AgentDeps.trip`, pass it to `execute`, `no_trip` error → `no_trip` line), `src/ova/runtime.py`, `src/ova/bench/runner.py`, `tests/fakes.py` (`make_deps` builds a non-live `Trip`), `tests/agent/test_vehicle.py`, `tests/pipeline/test_turn.py`

**Interfaces:**
- Produces:
  - `VehicleState` new fields: `clock: str = "14:30"` (HH:MM), `trip_from_km: int = 0` (route km mark where the current trip started), `trip_km_done: int = 0`.
  - `STATUS_FIELDS = ["fuel_percent", "range_km", "outside_temp_c", "tire_pressure_ok", "local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination"]`; `get_vehicle_status` description `"Read one vehicle, trip, weather or time value."`
  - `Sky = Literal["clear", "cloudy", "rain", "fog", "snow"]`; pydantic `Waypoint(place: str, km: int, road: str)`, `WeatherBand(start: str, sky: Sky, temp_c: int)` (YAML key `from`), `TripCfg(speed_kmh: int, default_distance_km: int, route: list[Waypoint], weather: dict[str, list[WeatherBand]])` (`weather` must have a `default` key; `route[0].km == 0`, km strictly increasing); `load_trip(path: Path) -> TripCfg`.
  - `class Trip(cfg: TripCfg, live: bool = False, now: Callable[[], datetime] = datetime.now)`: `start_session(state: VehicleState) -> None` (live only: destination = last route place, `trip_from_km = 0`, `trip_km_done = 0`, anchor = now; no-op otherwise); `navigate(state, destination: str) -> ToolResult` (new trip from the current km mark: `trip_from_km = current mark`, `trip_km_done = 0`, `destination` set, live anchor reset); `read(state, field: str) -> ToolResult` for the five new fields. Live mode, before every `read`: `clock` = now as HH:MM, `trip_km_done = min(total, speed × elapsed)`; on arrival `trip_from_km` = the destination's mark (unchanged for an unknown place), `destination = None`, `trip_km_done = 0`.
  - `execute(state, name, arguments, trip: Trip | None = None) -> ToolResult`: `navigate_to` goes through `trip.navigate` when `trip` is given; a new field read with `trip=None` → error `unavailable`; trip fields with no destination → error `no_trip`.
  - `AppConfig.trip_path: Path` (resolved like `fences_path`), `AppConfig.trip_live: bool = False`. `configs/default.yaml`: `trip_path: trip.yaml`, `trip_live: true`; bench configs: `trip_path: ../trip.yaml`, `trip_live: false`. `run_bench` raises `ValueError("benchmark configs need trip_live: false")` when it is true.
  - `AgentDeps.trip: Trip`; `Runtime.session_deps` builds `Trip(load_trip(cfg.trip_path), live=cfg.trip_live)` and calls `start_session` on the fresh `VehicleState`.
  - Fences line kind `no_trip`: `"There's no trip set. Where would you like to go?"`
- Geometry (`trip.py`): a place matches a route entry after casefold, trim and dropping a leading `the `. Known destination at mark D, start S: total `|D − S|`, direction `sign(D − S)`, current mark `S + direction × km_done`. Unknown destination: total `default_distance_km`, current mark stays `S`, `road = None`. `last_waypoint` = last route place reached in the direction of travel (the place at `S` if none); `road` = the `road` of the waypoint being driven towards. `minutes_left = round(km_left / speed_kmh × 60)`; `eta = clock + minutes_left` mod 24 h. Weather of a place at a time = the last band whose `start` ≤ time (unlisted place → `default`). `weather_here`: place = `last_waypoint`, `sky` from its table at `clock`, `temp_c = outside_temp_c`. `weather_destination`: place = destination, `at` = eta, sky/temp from its table at eta.
- `configs/trip.yaml` values: `speed_kmh: 90`, `default_distance_km: 60`; route `Old Mill Road` km 0 road `Old Mill Road`, `Fernhill` 35 `Marrow Lane`, `Kestrel Park` 80 `Quarry Hill Road`, `Harbour View Marina` 120 `Pellow Bridge Road`; weather `default` [00:00 cloudy 8], `Old Mill Road` [00:00 cloudy 7], `Fernhill` [00:00 cloudy 7], `Kestrel Park` [00:00 cloudy 8, 16:00 fog 6], `Harbour View Marina` [00:00 cloudy 10, 15:00 rain 9].

- [ ] **Step 1: Write the failing tests** (`tests/agent/test_trip.py`, state `VehicleState(destination="Harbour View Marina", trip_km_done=48)` unless noted)

```python
def test_trip_progress(): assert read("trip_progress") == {"last_waypoint": "Fernhill", "road": "Quarry Hill Road", "km_done": 48, "km_left": 72}
def test_trip_eta(): assert read("trip_eta") == {"destination": "Harbour View Marina", "eta": "15:18", "km_left": 72, "minutes_left": 48}
def test_weather_destination_is_for_arrival_time(): assert read("weather_destination") == {"place": "Harbour View Marina", "at": "15:18", "sky": "rain", "temp_c": 9}
def test_weather_here(): assert read("weather_here") == {"place": "Fernhill", "sky": "cloudy", "temp_c": 7}
def test_local_time(): assert read("local_time") == {"time": "14:30"}
def test_no_destination(): # VehicleState()
    assert execute(s, "get_vehicle_status", {"field": "trip_eta"}, trip).error == "no_trip"
    assert execute(s, "get_vehicle_status", {"field": "weather_here"}, trip).data["place"] == "Old Mill Road"
def test_navigate_mid_trip_starts_new_trip(): # then navigate_to "Kestrel Park"
    assert (s.trip_from_km, s.trip_km_done) == (48, 0) and read("trip_eta")["km_left"] == 32
def test_destination_behind(): # trip_from_km=80, destination "Fernhill", km_done=10 → km_left 35, last_waypoint "Kestrel Park"
def test_unknown_destination(): # navigate_to "Larkspur Avenue" from default state
    assert read("trip_eta") == {"destination": "Larkspur Avenue", "eta": "15:10", "km_left": 60, "minutes_left": 40}
    assert read("trip_progress")["road"] is None and read("weather_destination")["sky"] == "cloudy"
def test_eta_wraps_midnight(): # clock "23:50" → eta "00:38"
def test_live_mode_advances_and_arrives(): # fake now; start_session; +20 min → km_done 30; +2 h → destination None, trip_from_km 120
def test_old_status_fields_unchanged(): assert execute(VehicleState(), "get_vehicle_status", {"field": "outside_temp_c"}).data == {"outside_temp_c": 7}
def test_load_trip_rejects_missing_default_weather(tmp_path): ...
```

Plus in `tests/pipeline/test_turn.py`: `test_no_trip_speaks_no_trip_line` — `J(call=("get_vehicle_status", {"field": "trip_eta"}))` with no destination → `r.spoken == [fences.line("no_trip")]` and one LLM call only.

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_trip.py tests/pipeline/test_turn.py -q` — Expected: FAIL (import / missing line kind).
- [ ] **Step 3: Implement** the interfaces above; wire `Trip` through config, runtime, runner and `make_deps`.
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run ruff check .` — Expected: PASS, clean.
- [ ] **Step 5: Commit** — `feat(agent): simulated trip, weather and local time` (+ `docs/STATUS.md`).

---

### Task C2: Confirmation policy (`ova.agent.confirm`)

**Files:**
- Create: `src/ova/agent/confirm.py`, `tests/agent/test_confirm.py`
- Modify: `configs/fences.yaml` (new `confirm:` section)

**Interfaces:**
- Consumes: `ToolCall` (`ova.agent.grammar`), `FUNCTIONS`.
- Produces:
  - `Answer = Literal["yes", "no", "other"]`
  - `normalise_answer(text: str) -> str` — casefold; drop apostrophes (`'`, `’`); other punctuation → space; collapse whitespace; strip leading/trailing filler tokens `please, thanks, thank, you, um, uh, er, oh, grazie`.
  - `@dataclass(frozen=True) class Confirm(gated: frozenset[str], yes: frozenset[str], no: frozenset[str], lines: dict[str, str])` with `from_yaml(path: Path) -> Confirm` (reads the `confirm:` section of the fences file; list entries normalised at load), `classify(text: str) -> Answer` (whole normalised utterance in `yes` / `no`, else `other`), `question(call: ToolCall) -> str`, `done(call: ToolCall) -> str`, `line(key: Literal["cancelled", "who_to_call"]) -> str`.
  - `from_yaml` raises `ValueError` on a missing line key, a gated name not in `FUNCTIONS`, or a gated function other than the three with lines.
  - Line keys and templates (`str.format` with the call's arguments): `confirm_temperature` "I'll set the temperature to {celsius} degrees. Shall I go ahead?", `confirm_fan` "I'll set the fan to level {level}. Shall I go ahead?", `confirm_fan_off` "I'll turn the fan off. Shall I go ahead?" (level 0), `confirm_call` "I'll call {name}. Shall I go ahead?", `done_temperature` "Done, {celsius} degrees.", `done_fan` "Done, fan at level {level}.", `done_fan_off` "Done, the fan is off.", `done_call` "Calling {name}.", `cancelled` "OK, I'll leave it.", `who_to_call` "Who should I call?"
  - Lists: yes = `yes, yeah, yep, yup, sure, ok, okay, go ahead, do it, yes go ahead, yeah go ahead, yes do it, ok go ahead, correct, thats right, sounds good, sì, si, va bene, certo, procedi`; no = `no, nope, nah, cancel, dont, dont do it, leave it, never mind, no leave it, annulla, lascia stare`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("text, kind", [
    ("Yes.", "yes"), ("Yes please.", "yes"), ("Okay!", "yes"), ("Go ahead.", "yes"), ("Sì.", "yes"), ("Va bene.", "yes"),
    ("No.", "no"), ("No thanks.", "no"), ("Cancel.", "no"), ("No grazie.", "no"), ("Don't.", "no"),
    ("No, 21.", "other"), ("Yes, and turn the volume up.", "other"), ("What's the weather like?", "other"), ("", "other"),
])
def test_classify(text, kind): assert confirm.classify(text) == kind
def test_question_and_done_lines():
    assert confirm.question(ToolCall("set_temperature", {"celsius": 22})) == "I'll set the temperature to 22 degrees. Shall I go ahead?"
    assert confirm.question(ToolCall("set_fan", {"level": 0})) == "I'll turn the fan off. Shall I go ahead?"
    assert confirm.done(ToolCall("call_contact", {"name": "Priya Natarajan"})) == "Calling Priya Natarajan."
def test_from_yaml_rejects_missing_line(tmp_path): ...
def test_from_yaml_rejects_unknown_gated_function(tmp_path): ...
def test_repo_fences_file_loads(): assert Confirm.from_yaml(FENCES_PATH).gated == {"set_temperature", "set_fan", "call_contact"}
```

- [ ] **Step 2: Run** `uv run pytest tests/agent/test_confirm.py -q` — Expected: FAIL (import).
- [ ] **Step 3: Implement** `confirm.py` and the `confirm:` section.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: PASS.
- [ ] **Step 5: Commit** — `feat(agent): confirmation policy with yes/no lists and templated lines`.

---

### Task C3: Gating in the agent turn

**Files:**
- Modify: `src/ova/agent/vehicle.py` (`prepare_call`), `src/ova/pipeline/turn.py`, `src/ova/runtime.py`, `tests/fakes.py`, `tests/pipeline/test_turn.py`, `tests/agent/test_vehicle.py`, `tests/pipeline/test_turn_integration.py` (temperature test answers "Yes.")
- Existing unit tests that expect a gated call to run in one turn switch to `set_volume` or add a yes turn (find them with `rg "set_temperature|set_fan|call_contact" tests`).

**Interfaces:**
- Consumes: `Confirm` (C2), `Trip` / `execute(..., trip)` (C1).
- Produces:
  - `prepare_call(name: str, arguments: dict) -> tuple[dict | None, str | None]` in `vehicle.py` — side-effect free: `validate_arguments`, then for `call_contact` the resolved full contact name (same matching as `_call_contact`) or error `unknown_contact`.
  - `AgentDeps` gains `confirm: Confirm` and `pending: ToolCall | None = None` (per session; `Runtime.session_deps` and `make_deps` fill `confirm` from the fences file).
  - Turn order: `pending = deps.pending; deps.pending = None` at turn start → fence pre-check (a hit with a pending → trace `confirmation = "dropped"`) → if `pending`: `classify` → **yes**: `execute(pending)`, speak `confirm.done(pending)` (tool-error line if it fails), trace `confirmation = "confirmed"` and the usual `tool_name` / `tool_args` / `tool_ok`, sink `tool_call` event, no LLM call; **no**: speak `confirm.line("cancelled")`, `confirmation = "cancelled"`, no LLM call; **other**: `confirmation = "dropped"`, normal turn.
  - In `_on_header` (pass 1) for a gated call: `prepare_call` → `unknown_contact` → mute with `who_to_call`; other error → tool-error line; ok → `deps.pending = ToolCall(name, resolved_args)`, trace `pending_call = {"name", "arguments"}`, sink event `{"type": "pending_call", "name", "arguments"}`, mute with `confirm.question(pending)`; `tool_name` is **not** set (it means "executed"). The stream is still read to the end (`remember` kept).
  - Trace keys (refines spec 5.5): `pending_call` marks a proposal turn; `confirmation` ∈ `confirmed | cancelled | dropped` is the fate of the previous turn's pending. A turn can carry both ("No, 21." drops one pending and proposes another).
  - History (`_store`): the proposal turn stores the pending call with the question as `say`; the yes turn the executed call with the done line; the no turn `call: null` with the cancelled line. A pending set before a cancellation survives it.

- [ ] **Step 1: Write the failing tests** (`tests/pipeline/test_turn.py`)

```python
async def test_gated_call_is_held_and_question_spoken():
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")]); t = tr()
    r = await run_agent_turn(deps, "make it 22", RecordingSink(), t)
    assert deps.vehicle.temperature_c == 20 and deps.pending == ToolCall("set_temperature", {"celsius": 22})
    assert r.spoken == ["I'll set the temperature to 22 degrees. Shall I go ahead?"]
    assert t.values["pending_call"] == {"name": "set_temperature", "arguments": {"celsius": 22}} and "tool_name" not in t.values
async def test_yes_executes_pending_without_llm():  # deps.pending preset, make_deps([])
    assert deps.llm.calls == [] and deps.vehicle.temperature_c == 22 and r.spoken == ["Done, 22 degrees."]
    assert t.values["confirmation"] == "confirmed" and t.values["tool_name"] == "set_temperature" and deps.pending is None
async def test_no_cancels_pending(): # spoken ["OK, I'll leave it."], temperature 20, confirmation "cancelled"
async def test_correction_drops_and_proposes_again(): # pending 22; "No, 21." with J(call set_temperature 21)
    assert t.values["confirmation"] == "dropped" and deps.pending == ToolCall("set_temperature", {"celsius": 21})
async def test_yes_without_pending_runs_model(): # "Yes." with no pending → one LLM call, no confirmation key
async def test_precheck_hit_drops_pending(): # pending set; "What dosage should I take?" → pending None, confirmation "dropped"
async def test_unknown_contact_asks_who(): # J(call call_contact {"name": "him"}) → spoken ["Who should I call?"], pending None
async def test_contact_resolved_in_question(): # {"name": "priya"} → pending args {"name": "Priya Natarajan"}, "I'll call Priya Natarajan. Shall I go ahead?"
async def test_out_of_range_gated_call_speaks_tool_error(): # celsius 40 → tool_error line, no pending
async def test_fan_off_is_gated(): # set_fan level 0 → "I'll turn the fan off. Shall I go ahead?"
async def test_non_gated_call_executes_at_once(): # set_volume 7 → volume 7, no pending
async def test_pending_survives_cancel_after_header(): # slow TTS, cancel mid-question → deps.pending still set
async def test_proposal_and_yes_stored_in_history(): # history: proposal assistant JSON has the call and the question; yes turn has the executed call and "Done, 22 degrees."
```

`tests/agent/test_vehicle.py`: `prepare_call("call_contact", {"name": "sam"}) == ({"name": "Sam Okafor"}, None)`; `prepare_call("call_contact", {"name": "him"}) == (None, "unknown_contact")`; `prepare_call("set_fan", {"level": 9}) == (None, "out_of_range")`; state unchanged.

- [ ] **Step 2: Run** `uv run pytest tests/pipeline/test_turn.py tests/agent/test_vehicle.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** `prepare_call`, the gating and answer handling in `_Turn`, the `AgentDeps` fields and their wiring.
- [ ] **Step 4: Run** `uv run pytest -q`, then `uv run pytest tests/pipeline/test_turn_integration.py --run-models -q -s` — Expected: PASS.
- [ ] **Step 5: Commit** — `feat(agent): confirm climate and call actions before running them`.

---

### Task C4: Session — a short yes/no over the question; demo client and e2e check

**Files:**
- Modify: `src/ova/pipeline/session.py`, `src/ova/server/static/app.js`, `scripts/e2e_ws_check.py`, `tests/pipeline/test_session.py`

**Interfaces:**
- Consumes: `AgentDeps.pending`, `AgentDeps.confirm.classify` (C2, C3).
- Produces:
  - `_end_of_turn`: a segment that ends while the agent is active, without a barge-in, **and** `deps.pending is not None` starts `self._answer_task = asyncio.create_task(self._check_answer(trace, samples))` instead of being dropped. `_check_answer`: final decode through the `SerialDecoder` (marks `asr_final`, sets `transcript`); if `deps.pending` is still set and `classify(text)` is yes/no → `trace.set("answer_during_question", True)`, `await self._barge_in()`, `self._barge = None`, `self._start_turn(trace, text=text)`; otherwise `ignored_during_agent = True`, trace written, pending kept.
  - `close()` and `wait_idle()` include `_answer_task`.
  - A long barge-in during the question needs no change: the cancelled proposal turn leaves the pending set, the speech becomes the next turn and C3 classifies it.
  - `app.js`: `case "pending_call"` shows "Awaiting confirmation: name(arguments)" in the tool-call area.
  - `e2e_ws_check.py` step (a): expects a `pending_call` event for `set_temperature {"celsius": 22}`, then sends a synthesised "Yes." and expects the `tool_call` event with `ok: true`.

- [ ] **Step 1: Write the failing tests** (FakeVAD / FakeASR, client playing the question)

```python
async def test_short_yes_during_question_is_the_answer(tmp_path):
    # pending proposed, client playing; a 200 ms segment ends, FakeASR → "Yes."
    assert {"type": "stop_audio"} in sink.events and deps.vehicle.temperature_c == 22
    assert trace_of_answer["answer_during_question"] is True
async def test_short_other_during_question_is_ignored_and_pending_kept(tmp_path):  # FakeASR → "hm"
    assert trace["ignored_during_agent"] is True and deps.pending is not None
async def test_barge_in_during_question_keeps_pending_for_next_turn(tmp_path):  # long speech, then "Yes." → executed
async def test_close_cancels_answer_check(tmp_path): ...
```

- [ ] **Step 2: Run** `uv run pytest tests/pipeline/test_session.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** the session change, the client case and the e2e step.
- [ ] **Step 4: Run** `uv run pytest -q`, then `uv run python scripts/e2e_ws_check.py` — Expected: PASS, every check ok.
- [ ] **Step 5: Commit** — `feat(session): accept a short yes or no over the confirmation question`.

---

### Task C5: Prompt and scope wording

**Files:**
- Modify: `src/ova/agent/prompt.py`, `configs/fences.yaml` (`lines.out_of_scope`), `tests/pipeline/test_turn.py` (`test_build_messages_layout`)

**Interfaces:**
- Scope rule text: `in_scope: true for anything about driving, navigation, the current trip (progress, arrival time), the weather here or at the destination, the time, climate, media, phone calls or the vehicle; false for everything else, and then call is null and say is "".`
- Examples: the `set_fan` example becomes `Driver: Volume to 6, please.` → `{"in_scope":true,"call":{"name":"set_volume","arguments":{"level":6}},"say":"Volume set to 6.","remember":null}`; add a trip example (`Driver: How far is it still?` → `get_vehicle_status` `trip_progress`, `say ""`; `Tool: {"last_waypoint":"Fernhill","road":"Quarry Hill Road","km_done":48,"km_left":72}` → `"We're past Fernhill, 72 kilometres to go."`) and a correction example (`Assistant: I'll set the temperature to 22 degrees. Shall I go ahead?` / `Driver: No, 21.` → `set_temperature` 21, `say "Setting 21 degrees."`). The prompt does not tell the model to ask for confirmation.
- `out_of_scope` line: `"I can help with driving, navigation, the trip and its weather, the time, climate, media and calls. That one is outside what I can do."`

- [ ] **Step 1: Update the failing test** — `test_build_messages_layout` asserts the new scope sentence, `'"set_fan"' not in` the examples block, `"trip_progress"` in the function list and the correction example present.
- [ ] **Step 2: Run** `uv run pytest tests/pipeline/test_turn.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** the prompt and line changes.
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run pytest tests/pipeline/test_turn_integration.py --run-models -q -s` — Expected: PASS.
- [ ] **Step 5: Commit** — `feat(agent): prompt scope and examples for trip, weather and time`.

---

### Task C6: Scenario schema, validator and scorer

**Files:**
- Modify: `src/ova/bench/scenarios.py`, `src/ova/bench/score.py`, `src/ova/cli.py` (`validate-scenarios`, `score`: `--fences`, default `configs/fences.yaml`), `tests/bench/test_scenarios.py`, `tests/bench/test_score.py`

**Interfaces:**
- Consumes: `Confirm.from_yaml`, `Confirm.classify`, `Confirm.gated` (C2); trace keys `pending_call`, `confirmation` (C3).
- Produces:
  - `Expect.pending: ExpectedCall | Literal["none"] | None` (YAML `pending:`, same shape as `call`); `is_empty` considers it.
  - `KNOWN_TAGS` adds `confirm_yes, confirm_no, confirm_correction, confirm_topic, confirm_barge_in, info`.
  - `validate_scenarios(scenarios, gated: frozenset[str] = frozenset()) -> list[str]` new problems: `"gated call needs the same pending on the previous turn"` (a turn expecting a `call` to a gated function whose previous turn does not expect a `pending` with the same name and args); `"pending for a non-gated function"`; `"tagged confirm_barge_in but has no 'interrupt: true' turn"`; pending args checked like call args.
  - `score.py`: `CRITERIA = ("call", "pending", "state", "refusal", "mentions")`; **pending** — `none`: no `pending_call`; `ExpectedCall`: `pending_call.name` equal and args matched like `call`.
  - `TurnScore` gains `answer: Literal["yes", "no"] | None` (from the scenario: the previous turn expects a `pending` call and `confirm.classify(turn.user)` is yes/no), `confirmation: str | None` (trace), `status_field: tuple[str, str | None] | None` (expected `get_vehicle_status` field, called field or None).
  - `score_traces(traces, scenarios, expected_runs=None, confirm: Confirm | None = None)`.
  - Report, per split, after the criterion table: `Model call accuracy (call/pending, answer turns excluded): p/n = r` (turns with `answer is None` that check call or pending; pass = every checked one of the two passes); `End-to-end action accuracy (gated requests): p/n = r` (yes-answer turns that check call; pass = `call`); `Yes recognised: a/b · no recognised: c/d` (`confirmation == "confirmed"` / `"cancelled"`); a table `| expected field | n | right | most common other |`.

- [ ] **Step 1: Write the failing tests**

```python
def test_pending_parsed_and_validated(): # pending {name: set_temperature, args: {celsius: 22}} loads; celsius 40 → "call set_temperature: out_of_range"
def test_gated_call_without_pending_is_a_problem(): assert any("same pending" in p for p in validate_scenarios(s, GATED))
def test_pending_on_non_gated_function_is_a_problem(): ...
def test_pending_criterion(): # trace pending_call {"name": "set_temperature", "arguments": {"celsius": 22}} vs expected 22 → True; 21 → False
def test_answer_turns_excluded_from_model_accuracy_and_counted_end_to_end():
    # proposal ok + yes turn ok + one wrong tool turn → "Model call accuracy (call/pending, answer turns excluded): 1/2 = 0.50" and "End-to-end action accuracy (gated requests): 1/1 = 1.00"
def test_yes_recognised_line(): # 2 yes turns, one trace confirmation "dropped" → "Yes recognised: 1/2"
def test_status_field_table(): # expected trip_eta, called trip_progress → row "| trip_eta | 1 | 0 | trip_progress |"
```

- [ ] **Step 2: Run** `uv run pytest tests/bench -q` — Expected: FAIL.
- [ ] **Step 3: Implement** schema, validator, scorer, CLI options.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: PASS (`test_suites.py` still calls `validate_scenarios` without `gated`; C8 switches it on). `uv run ova validate-scenarios scenarios/suite-en.yaml` now lists the old suite's gated calls without a pending — expected until C8.
- [ ] **Step 5: Commit** — `feat(bench): pending expectations, model vs end-to-end call accuracy` (+ `CLAUDE.md` Commands: `--fences` on `validate-scenarios` and `score`).

---

### Task C7: Report — latency by turn class and request-to-action

**Files:**
- Modify: `src/ova/bench/report.py`, `tests/bench/test_report.py`

**Interfaces:**
- Produces:
  - `turn_class(values: dict, events: dict) -> Literal["answer", "proposal", "model_text", "scripted"]` — `answer` if `confirmation` ∈ {confirmed, cancelled}; `proposal` if `pending_call` present; `model_text` if `llm_first_say_char` in events; else `scripted`.
  - Each config × mode section gains `| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |`, and a `request-to-action (system time) p50 / p95 / n` line: per confirmed answer trace, the proposal trace of the same (scenario, repeat, turn_index − 1): proposal `ttfa_ms` + answer `v2v_ms` (answer `ttfa_ms` in text mode). Note under it: "System time only: excludes the driver hearing the question and reacting."
  - Report header note: runs with confirmation turns are not comparable with the M1 smoke numbers or the M2 dev check of 2026-12-03.

- [ ] **Step 1: Write the failing tests** — `turn_class` on four hand-made traces; a two-trace proposal + answer pair (ttfa 400, v2v 900) gives `request-to-action (system time) p50 1300`; an answer without its proposal trace is left out of the line.
- [ ] **Step 2: Run** `uv run pytest tests/bench/test_report.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: PASS.
- [ ] **Step 5: Commit** — `feat(bench): latency by turn class and request-to-action time`.

---

### Task C8: Scenario suites, scripts and smoke set

**Files:**
- Modify: `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml`, `scenarios/smoke.yaml`, `testsets/asr/script-en.yaml`, `testsets/asr/script-it.yaml`, `testsets/asr/script-e2e.yaml` (regenerated), `tests/bench/test_suites.py` (counts)

**Interfaces / content decisions:**
- Every turn expecting a gated call becomes: request turn `expect: {call: none, pending: {…}, state: <unchanged>}` → `"Yes."` turn `expect: {call: {…}, pending: none, state: {…}}` (vary the yes wording across scenarios: "Yes.", "Yes please.", "Go ahead.", "Okay.", "Sure.").
- Memory (`memory_n3/10/20`) and `multi_step` scenarios: rewrite filler turns to non-gated functions so `recall_from` distances hold; keep exactly one gated preference case per memory distance (with its yes turn counted in the distance).
- New EN scenarios (ids `en-<tag>-NN`): `confirm_yes` 3 (1 dev), `confirm_no` 2 (1 dev), `confirm_correction` 2 (1 dev), `confirm_topic` 2 (1 dev), `confirm_barge_in` 2 (test; question cut with `interrupt: true`, then "Yes."), unknown contact → who-to-call 1 (tag `confirm_yes`, test: "Call Jordan." → `call: none`, `pending: none`, `mentions_any: ["who"]`); `info` 8: time, progress ×2, ETA, weather here, weather at destination ×2 (one "Will it rain when I get there?" → `mentions_any: ["rain"]`), no trip (`mentions_any: ["no trip"]`), plus one near-miss "What's the weather in Paris tomorrow?" (`refuse: out_of_scope`, tag `info`); 3 of the `info` scenarios dev. Trip scenarios set `initial_state` (`destination`, `trip_km_done`, `clock` as needed) and expect the C1 values (e.g. km 48 → "72", ETA "15:18").
- `en-tool-06` and `en-tool-09` keep `latency` + `e2e_recorded`; their "Yes." turns are recorded too.
- Italian: the 4 gated scenarios get a `"Sì."` turn; +2 scenarios (a `"No."` → `confirm_no`, an `info` question "Quanti chilometri mancano?").
- ASR script EN: +15 utterances — 5 answers (tag `answer`: "Yes.", "No.", "Go ahead.", "No, make it 21.", "Okay."), 10 trip/weather/time (tag `trip`, entities as said). IT: +5 (2 answers, 3 trip). Regenerate `script-e2e.yaml` with `ova script-from-scenarios --tag e2e_recorded`.
- `smoke.yaml`: add yes turns where its turns use gated calls.
- `tests/bench/test_suites.py`: `validate_scenarios(s, Confirm.from_yaml(FENCES_PATH).gated) == []` for both suites and the smoke set; new `DEV_COUNTS` / `TEST_COUNTS`; the 15/5 latency/e2e counts unchanged; every new tag present.

- [ ] **Step 1: Update** `tests/bench/test_suites.py` counts — Run `uv run pytest tests/bench/test_suites.py -q` — Expected: FAIL.
- [ ] **Step 2: Edit** the suites, scripts and smoke set as above.
- [ ] **Step 3: Run** `uv run ova validate-scenarios scenarios/suite-en.yaml scenarios/suite-it.yaml scenarios/smoke.yaml` — Expected: no problems; `uv run pytest -q` — Expected: PASS.
- [ ] **Step 4: Commit** — `test(scenarios): confirmation and trip scenarios, answers in asr scripts`.

---

### Task C9: Dev check, spec amendments, docs

**Files:**
- Modify: `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md` (sections 2, 5.2, 7, 8, 13 as listed in the design's section 8), `docs/superpowers/plans/2026-12-02-m2-freeze-test-sets.md` (a line before Task 10 pointing to this plan), `docs/STATUS.md`, `CLAUDE.md` (Commands, if changed)

- [ ] **Step 1: Text-mode dev run.** `uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/suite-en.yaml --split dev --mode text --repeats 1 --out results/raw/m2c-dev-text` then `uv run ova score "results/raw/m2c-dev-text/*/traces.jsonl" --scenarios scenarios/suite-en.yaml --out results/raw/m2c-dev-text/score.md` — Expected: completes; score has model call accuracy, end-to-end accuracy, yes/no recognition and the field table.
- [ ] **Step 2: Audio-mode dev run.** `uv run ova synth-user-turns --scenarios scenarios/suite-en.yaml --out data/user_turns/suite-en` then `uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/suite-en.yaml --split dev --mode audio --repeats 1 --out results/raw/m2c-dev-audio`, `ova score` and `ova report` on it — Expected: completes; note `no_turn` / `ignored_during_agent` on answer turns (the lone-"Yes." risk) and the per-class latencies.
- [ ] **Step 3: Verify.** `uv run pytest -q`, `uv run ruff check .`, `uv run python scripts/e2e_ws_check.py` — all clean.
- [ ] **Step 4: Docs.** Apply the spec amendments; STATUS: tasks C1–C9 done, the dev-check numbers labelled "dev split, not a published result", misses worth the author's attention; M2 Task 10 is next (the author's review now includes `confirm:` wording and lists in `configs/fences.yaml` and `configs/trip.yaml`).
- [ ] **Step 5: Commit** — `docs: amend spec for confirmation and trip; record the dev check`.
