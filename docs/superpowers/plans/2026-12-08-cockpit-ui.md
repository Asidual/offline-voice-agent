# Interview cockpit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the demo's live page with the in-car cockpit of the approved prototype, driven only by events from the running agent, plus a sped-up live trip, demo stories, and per-session files (`events.jsonl`, `metrics.csv`, `transcript.md` with Record on).

**Architecture:** The agent turn and the session emit new additive JSON events through the existing `AudioSink`. A per-connection `SessionRecorder` wraps that sink and the trace writer to write the session folder. `DemoConnection` gains a trip ticker, demo stories that run inside the live session, and a parked live session during isolated scenarios. The browser page is plain HTML/CSS/ES modules. Its event-to-state logic is a pure module tested with node from pytest.

**Tech Stack:** Python 3.12, FastAPI/Starlette, asyncio, pydantic, PyYAML, `csv`; plain JS (ES modules, canvas 2D, AudioWorklet); pytest; node (optional, for the pure JS tests: skipped when missing).

**Spec:** `docs/superpowers/specs/2026-12-08-cockpit-ui-design.md` (approved). The visual reference is `docs/superpowers/specs/2026-12-08-cockpit-prototype.html`: copy its markup, CSS and canvas code rather than reinventing them.

## Global Constraints

- Runtime is offline: the page loads nothing from outside 127.0.0.1. The `default-src 'self'` CSP and the Host/Origin checks apply to every new route.
- No new Python dependency, no JS framework, no build step, no new model or download.
- Repository content is in English. Conventional Commits, ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Commit after each task; **never push**.
- Every protocol change is additive. `/engineering/`, `scripts/e2e_ws_check.py` and `ova bench` keep working unchanged.
- Existing trace events and values are unchanged. The one addition is `typed_text`.
- `trip_live: false` (benchmarks, scenarios) must behave exactly as today. The existing trip tests stay green.
- Palette: night `#0E1A24`, panel `#132536`, line `#2A4762`, amber `#F2B35B`, teal `#6FC3C9`, rose `#E77A8A`, ink `#E8EEF2`, muted `#93A9BB`. Fonts: Bahnschrift for the UI, Cascadia Mono / Consolas for JSON. Root `font-size: clamp(11px, min(1.85vh, 1.04vw), 20px)`, everything else in `rem`.
- No overlap at 1920×1080, 1536×864 and 1280×720.
- Words (heard, typed, spoken, generated) reach the disk only while Record is on.
- Lint with `uv run ruff check` only (never `ruff format`). Update `docs/STATUS.md`, `docs/interview-prep.md` (Italian: chronology plus new questions), `docs/SETUP.md` and `CLAUDE.md` in the commit that changes what they describe.

## Review Focus

1. **Barge-in mid-turn:** no `llm_delta`, `sentence` or `memory_saved` from the cancelled turn may arrive after `stop_audio`. They go through the turn's revocable `_TurnSink`. Test in Task 3.
2. **Disk trouble:** a session folder that cannot be written (permission denied, disk full) logs an error and the demo keeps running. Test in Task 4.
3. **Record toggled mid-session:** events before the switch stay blank and events after it carry words. A turn's `transcript.md` entry follows the state at the moment its trace is written. Test in Task 4.
4. **Disconnect during an isolated scenario:** both the scenario session and the parked live session are closed, memory included, with no task left running. Test in Task 5.
5. **Typed text with commas, quotes or newlines:** `metrics.csv` stays one valid row per turn (the `csv` module quotes it). Test in Task 4.

---

### Task 1: Live trip with time scale, start place, start clock and snapshot

**Files:**
- Modify: `src/ova/agent/trip.py` (`Trip.__init__`, `start_session`, new `SimClock`, `snapshot`, `pause`, `resume`)
- Modify: `src/ova/config.py` (`AppConfig`), `src/ova/runtime.py` (`session_deps`), `configs/default.yaml`
- Test: `tests/agent/test_trip.py`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `SimClock(start: datetime, scale: float, monotonic: Callable[[], float] = time.monotonic)`. It is callable: `() -> datetime`, which returns `start + (elapsed unpaused seconds × scale)`. It also has `.pause()`, `.resume()`, `.scale: float` and `.paused: bool`.
  - `Trip(cfg, live=False, now=datetime.now, start_place: str | None = None)` raises `ValueError("trip_start_place <x> is not on the route")`.
  - `Trip.pause()` and `Trip.resume()` delegate to a `SimClock` and do nothing otherwise.
  - `Trip.snapshot(state: VehicleState) -> dict`. Keys: `from`, `to`, `km_done`, `km_total`, `clock`, `eta`, `speed_kmh`, `time_scale`, `fixed`, `position_km`, `heading`.
  - `AppConfig`: `trip_time_scale: float = 1.0` (> 0), `trip_start_place: str | None = None`, `trip_start_clock: str | None = None` (`HH:MM`).

- [ ] **Step 1: Write the failing tests**

```python
def test_simclock_scales_and_pauses():
    t = [0.0]
    c = SimClock(datetime(2026, 12, 8, 21, 0), 8.0, monotonic=lambda: t[0])
    t[0] = 60.0; assert c() == datetime(2026, 12, 8, 21, 8)
    c.pause(); t[0] = 120.0; assert c() == datetime(2026, 12, 8, 21, 8)
    c.resume(); t[0] = 180.0; assert c() == datetime(2026, 12, 8, 21, 16)

def test_live_trip_starts_at_start_place_heading_to_far_end():
    trip = Trip(load_trip(TRIP_PATH), live=True, now=fixed_clock("21:00"), start_place="Salò")
    s = VehicleState(); trip.start_session(s)
    assert (s.trip_from_km, s.destination, s.clock) == (60, "Riva del Garda", "21:00")

def test_start_place_off_route_is_refused():
    with pytest.raises(ValueError, match="Atlantis"):
        Trip(load_trip(TRIP_PATH), live=True, start_place="Atlantis")

def test_snapshot_on_route_moving_north():
    # SimClock at 8x from 21:00, start Salò; 3 real minutes later = 24 simulated minutes = 28 km at 70 km/h
    ...
    assert snap == {"from": "Salò", "to": "Riva del Garda", "km_done": 28, "km_total": 50,
                    "clock": "21:24", "eta": trip.read(s, "trip_eta").data["eta"],  # whatever key read() uses
                    "speed_kmh": 70, "time_scale": 8.0, "fixed": False, "position_km": 88, "heading": "north"}

def test_snapshot_off_route_has_no_position():
    # navigate to "the central station": the destination is off the route
    assert snap["position_km"] is None and snap["heading"] is None and snap["km_total"] == 60

def test_snapshot_without_destination():
    assert snap["to"] is None and snap["position_km"] == s.trip_from_km

def test_fixed_trip_snapshot_is_flagged_and_unchanged():
    assert Trip(load_trip(TRIP_PATH)).snapshot(state)["fixed"] is True

def test_trip_time_scale_must_be_positive():  # tests/test_config.py
    with pytest.raises(ValidationError): load_config(..., trip_time_scale=0)

def test_trip_start_clock_must_be_hhmm():
    with pytest.raises(ValidationError): load_config(..., trip_start_clock="9pm")
```

Fill the elided arrange lines with the existing helpers in `tests/agent/test_trip.py`. The values above are the ones to assert.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/agent/test_trip.py tests/test_config.py -q`. Expected: the new tests fail (ImportError for `SimClock`, or an unexpected keyword).

- [ ] **Step 3: Implement.**
  - `start_session` sets the destination to the route end farther from the start mark (with a tie, the last place).
  - `snapshot` calls `_advance(state)` first.
  - `eta` comes from `read(state, "trip_eta")` when it is ok, else None.
  - `from` is the route place at `trip_from_km`, or None.
  - `heading` is `"north"` when the destination mark is greater than `trip_from_km`, `"south"` when it is smaller, and None when the destination is off the route or missing.
  - `time_scale` is `now.scale` when `now` is a `SimClock`, else `1.0`.
  - In `Runtime.session_deps`, when `trip_live` is set, build one `SimClock` per session. It starts today at `trip_start_clock` (or now) and runs at `trip_time_scale`. Pass `start_place=cfg.trip_start_place`.
  - `configs/default.yaml` sets `trip_time_scale: 8`, `trip_start_place: Salò` and `trip_start_clock: "21:00"`, with a comment that only the live demo reads them. `configs/demo-base.yaml` gets the same values.
  - Update the module docstring of `trip.py`.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass, no lint errors.

- [ ] **Step 5: Commit** with `feat(trip): sped-up live demo trip from a start place and clock`.

---

### Task 2: Agent-turn events

**Files:**
- Modify: `src/ova/trace.py` (`TurnTrace.ms_since_origin`), `src/ova/pipeline/turn.py`
- Test: `tests/pipeline/test_turn.py`, `tests/test_trace.py`

**Interfaces:**
- Produces:
  - `TurnTrace.ms_since_origin() -> float | None`: ms from `vad_end_of_turn`, else from `text_injected`, to now. None when neither is marked.
  - New events, each with `turn_id` and `t_ms`:
    - `rules {stage: "pre"|"post", hit: null|{rule, kind}}`: `pre` is sent always; `post` only on a hit.
    - `context {pass, facts: [str], history_turns}`: `facts` are the memory lines without the leading `"- "`. `history_turns` is `len(history) // 2`.
    - `llm_delta {pass, i, text}`.
    - `llm_done {pass, gen_tokens, decode_tps, header_at}`.
    - `answer {answer: "yes"|"no", call: {name, arguments}}`.
    - `sentence {index, text, stage: "tts"|"sent"}`.
    - `memory_saved {fact}`.
  - `tool_call` gains `turn_id`, `t_ms`, `pass` and `result`: the tool data dict, or `{"error": <code>}`.
  - `pending_call` gains `turn_id` and `t_ms`.

- [ ] **Step 1: Write the failing tests** (in `test_turn.py`, using `make_deps`, `J`, `RecordingSink`, `tr()` from `tests/fakes.py`)

```python
def types(sink): return [e["type"] for e in sink.events]

async def test_plain_turn_events_in_order():
    deps = make_deps([J(say="Sure, it is a nice evening for a drive.")])
    sink = RecordingSink(); t = tr(); t.mark("text_injected")
    await run_agent_turn(deps, "Hello", sink, t)
    seq = types(sink)
    assert seq[0:2] == ["rules", "context"]
    assert sink.events[0] == {"type": "rules", "turn_id": "t1", "t_ms": ANY, "stage": "pre", "hit": None}
    assert seq.index("llm_done") > max(i for i, x in enumerate(seq) if x == "llm_delta")
    assert "".join(e["text"] for e in sink.events if e["type"] == "llm_delta") == J(say="Sure, it is a nice evening for a drive.")
    assert [e["i"] for e in sink.events if e["type"] == "llm_delta"] == list(range(1, seq.count("llm_delta") + 1))
    s = [e for e in sink.events if e["type"] == "sentence"]
    assert [(e["index"], e["stage"]) for e in s] == [(0, "tts"), (0, "sent")]
    assert seq.index("say") < seq.index("sentence", seq.index("sentence") + 1)  # say before "sent"

async def test_two_pass_lookup_marks_passes_and_result():
    deps = make_deps([J(call=("get_vehicle_status", {"field": "range_km"}), say="Checking."),
                      J(say="You can drive about 410 km.")])
    ...
    tc = next(e for e in sink.events if e["type"] == "tool_call")
    assert tc["pass"] == 1 and tc["result"] == {"range_km": 410}  # whatever execute() returns as data
    assert [e["pass"] for e in sink.events if e["type"] == "context"] == [1, 2]
    done = [e for e in sink.events if e["type"] == "llm_done"]
    assert done[0]["header_at"] is not None and done[1]["header_at"] is not None

async def test_header_at_is_the_delta_that_completed_the_call():
    # chunk=3: find the delta whose text completed ',"say":"' and check llm_done.header_at equals its i

async def test_gated_call_then_yes_emits_answer():
    deps = make_deps([J(call=("set_temperature", {"celsius": 21}), say="Set it?")])
    # turn 1 -> pending_call (with t_ms); mark the question asked; turn 2 "Yes." -> answer
    assert ans == {"type": "answer", "turn_id": "t2", "t_ms": ANY, "answer": "yes",
                   "call": {"name": "set_temperature", "arguments": {"celsius": 21}}}
    assert "llm_delta" not in types(sink2)  # no model call when the code resolves the answer

async def test_no_answer_emits_answer_no():  ...

async def test_precheck_block_emits_rules_hit_and_no_llm():
    # "Put on a movie for the kids." -> rules pre hit {"rule": "unsafe_driving", "kind": "unsafe"}
    assert "context" not in types(sink) and "llm_delta" not in types(sink)

async def test_postcheck_hit_emits_post_rules_event():  # a sentence that output_rules block

async def test_context_lists_remembered_facts():
    deps.memory.add_fact("likes the cabin at 21 degrees")
    assert ctx["facts"] == ["likes the cabin at 21 degrees"]

async def test_memory_saved_event():
    # J(say="Noted.", remember="likes jazz") -> {"type": "memory_saved", ..., "fact": "likes jazz"}

async def test_tool_call_t_ms_agrees_with_timeline():
    t_ms = tool_call["t_ms"]; tl = turn_timeline(trace.to_dict())
    assert 0 <= t_ms - tl["tool_done"] < 50

def test_ms_since_origin():  # tests/test_trace.py: None without origin; >= 0 after text_injected
```

Pick a post-check sentence that matches an `output_rules` pattern in `configs/fences.yaml`. Assert `tool_call.result` against the data that `execute()` actually returns for `range_km`.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/pipeline/test_turn.py tests/test_trace.py -q`. Expected: the new tests fail, and the existing ones still pass.

- [ ] **Step 3: Implement.**
  - Add `async def _emit(self, kind: str, **fields)` to `_Turn`. It sends `{"type": kind, "turn_id", "t_ms": round(ms, 1), **fields}` through `self.sink`.
  - Give `_Speaker` an `emit` callback for the `sentence` events: `tts` before `synthesize`, `sent` after `send_audio`.
  - `_on_sentence` and `_fence` are sync. Schedule the post `rules` event by making `_on_sentence` queue it on the speaker's ordered path, or by making the callers async. The event must go out before the scripted line's `sentence tts`.
  - Send `memory_saved` from `run()` after `_store` when a fact was stored and the turn was not interrupted.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass. Existing `metrics` and benchmark tests are unchanged.

- [ ] **Step 5: Commit** with `feat(pipeline): stream the turn's rules, tokens, actions and sentences`.

---

### Task 3: Session events: VAD flag and typed text

**Files:**
- Modify: `src/ova/pipeline/session.py`
- Test: `tests/pipeline/test_session.py`

**Interfaces:**
- Produces:
  - Event `vad {speech: bool}` (no turn_id), sent on every change of `vad.is_speech` while audio flows.
  - `typed_text` trace value set by `Session.inject_text`.

- [ ] **Step 1: Write the failing tests**

```python
async def test_vad_events_on_speech_flag_changes():
    # FakeVAD(speech_frames={2,3,4}) over 8 frames -> exactly [True, False] in order
    assert [e["speech"] for e in sink.events if e["type"] == "vad"] == [True, False]

async def test_inject_text_records_typed_text():
    assert written_trace["values"]["typed_text"] == "Set the fan to 3"

async def test_no_turn_events_after_stop_audio_on_barge_in():   # Review Focus 1
    # slow FakeLLM (chunk_delay_s) + barge-in as in the existing barge-in test
    i = types(sink).index("stop_audio")
    assert not {"llm_delta", "sentence", "memory_saved"} & set(types(sink)[i + 1:])
```

Base the barge-in arrangement on the existing barge-in test in `test_session.py`.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/pipeline/test_session.py -q`. Expected: the three new tests fail (the barge-in one may already pass: if it does, keep it as a regression guard and note it in the ledger).

- [ ] **Step 3: Implement.** In `_on_frame`, compare `self._vad.is_speech` with the last value sent and send `vad` through `self._sink` on a change. In `inject_text`, call `trace.set("typed_text", text)`.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass.

- [ ] **Step 5: Commit** with `feat(pipeline): send the vad flag and keep typed text in the trace`.

---

### Task 4: Session recorder: events log, metrics CSV, transcript

**Files:**
- Create: `src/ova/server/session_metrics.py`, `src/ova/server/recorder.py`, `configs/session_metrics.yaml`
- Test: `tests/server/test_session_metrics.py`, `tests/server/test_recorder.py`

**Interfaces:**
- Consumes: the events of Tasks 2–3, `derive_metrics`, `turn_timeline`, `turn_class`, `excluded_flag` (from `ova.trace`).
- Produces:
  - `session_metrics.CATALOGUE: dict[str, Column]`, where `Column` is a frozen dataclass with `text: bool` and `get: Callable[[dict, dict], object]` (the trace dict and the turn's extras).
  - `load_columns(path: Path) -> list[str]`: reads `{"columns": [...]}` and raises `ValueError` naming every unknown column.
  - `csv_row(trace: dict, extras: dict, columns: list[str], record: bool) -> list`.
  - `recorder.redact(event: dict) -> dict`.
  - `SessionRecorder(root: Path, columns: list[str], record: bool, trace_writer: TraceWriter | None, now: Callable[[], datetime] = datetime.now)`, with these members:
    - `.folder: Path`;
    - `.record: bool`;
    - `.set_record(on: bool) -> None`;
    - `.wrap(sink: AudioSink) -> AudioSink`;
    - `.log_control(msg: dict) -> None`;
    - `.write(trace: TurnTrace) -> None`, which is TraceWriter-compatible and also forwards to `trace_writer`.

**Column catalogue (exact names, in this default order):**
- Identity and labels: `turn_id`, `time`, `input`, `turn_class`, `excluded`.
- Decision: `rules_hit`, `refusal`, `in_scope`, `call_name`, `call_args`*, `tool_ok`, `tool_result`*, `gated`, `answer`, `remember`*.
- Words: `user_text`*, `reply_text`*.
- Model numbers: `llm_passes`, `prompt_tokens`, `gen_tokens`, `decode_tps`, `pass2_gen_tokens`, `pass2_decode_tps`.
- Every `derive_metrics` key under its own name: `eot_delay_ms`, `asr_final_ms`, `asr_first_partial_ms`, `llm_ttft_ms`, `say_first_char_ms`, `tool_ms`, `splitter_wait_ms`, `tts_first_audio_ms`, `ttfa_ms`, `v2v_ms`, `orchestration_ms`.
- Every `TIMELINE_EVENTS` point as `tl_<event>`.

Columns marked * are text, and so is `user_text`. `user_text` is `typed_text`, else `transcript`. `reply_text` is `spoken_text`. `tool_result` comes from the extras: the `result` of the turn's `tool_call` event, cached by `turn_id` as the event passes through `wrap`. `time` is the wall-clock time of the write (ISO, seconds). `configs/session_metrics.yaml` lists all of them, with a comment saying the author may remove, add or reorder them.

**Redaction (Record off), blanking strings to `""` and adding `<field>_chars` with the original length:**
- `partial.text`, `transcript.text`, `say.text`, `sentence.text`, `llm_delta.text`, `disclosure.text`, `memory_saved.fact`;
- `context.facts`: each item blanked, count kept;
- the string values inside `tool_call.arguments`, `tool_call.result`, `pending_call.arguments` and `answer.call.arguments`;
- control messages: `text.text`.

Everything else is kept as is.

**`transcript.md`:**
- It starts with `# Session <folder name>`.
- Each turn written while Record is on is a block like this:

```
## 21:04:12 — turn 3f2a91c0-4
- Typed: "Set the temperature to 21 degrees."      (or Heard: "...")
- Rules: passed                                    (or: blocked by `unsafe_driving` (unsafe))
- Decision: in scope; call `set_temperature` {"celsius": 21}   (or: no call / out of scope)
- Action: held for a yes                           (or: ran, ok, result {...} / answered yes by code, ran / failed: <error>)
- Asid said: "Shall I set the temperature to 21 degrees?"
- Flags: interrupted, excluded (barged_in)         (line omitted when none)
```

- Switching Record off appends `_Recording paused at HH:MM:SS._`, and switching it on appends `_Recording resumed at HH:MM:SS._`.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_columns_refuses_unknown_names(tmp_path):
    (tmp_path / "c.yaml").write_text("columns: [turn_id, nope, v2v_ms, also_nope]")
    with pytest.raises(ValueError, match="nope.*also_nope"): load_columns(tmp_path / "c.yaml")

def test_default_columns_file_is_the_whole_catalogue():
    assert load_columns(REPO / "configs/session_metrics.yaml") == list(CATALOGUE)

def test_text_columns_blank_when_not_recording():
    row = csv_row(trace_with_typed("Hi"), {}, ["turn_id", "user_text"], record=False)
    assert row == ["t1", ""]

def test_redact_blanks_words_keeps_counts():
    assert redact({"type": "llm_delta", "turn_id": "t", "t_ms": 1.0, "pass": 1, "i": 3, "text": "abc"}) == \
        {"type": "llm_delta", "turn_id": "t", "t_ms": 1.0, "pass": 1, "i": 3, "text": "", "text_chars": 3}
    assert redact({"type": "tool_call", "name": "navigate_to", "arguments": {"destination": "Riva"}, "ok": True,
                   "result": {"destination": "Riva"}})["arguments"] == {"destination": ""}
    assert redact({"type": "vad", "speech": True}) == {"type": "vad", "speech": True}

async def test_recorder_writes_events_and_csv(tmp_path):
    rec = SessionRecorder(tmp_path, ["turn_id", "user_text", "v2v_ms"], record=False, trace_writer=None,
                          now=lambda: datetime(2026, 12, 8, 21, 0, 5))
    assert rec.folder == tmp_path / "20261208-210005"
    sink = rec.wrap(RecordingSink()); await sink.send_event({"type": "say", "text": "Hello"})
    rec.write(trace)
    lines = (rec.folder / "events.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["event"] == {"type": "say", "text": "", "text_chars": 5} and "t" in json.loads(lines[0])
    assert (rec.folder / "metrics.csv").read_text().splitlines()[0] == "turn_id,user_text,v2v_ms"
    assert not (rec.folder / "transcript.md").exists()

def test_same_second_folders_do_not_collide(tmp_path):   # -> 20261208-210005 and 20261208-210005-2

def test_csv_quotes_commas_quotes_and_newlines(tmp_path):   # Review Focus 5
    # record=True, typed_text 'Say "hi", then\nstop' -> csv.reader gives back exactly one row with that text

def test_record_toggle_mid_session(tmp_path):   # Review Focus 3
    # say "A" (off), set_record(True), say "B", write trace -> events blank then full; transcript has
    # "_Recording resumed at" and one turn block

def test_unwritable_folder_never_raises(tmp_path, caplog):   # Review Focus 2
    # root is a file, not a dir -> wrap().send_event and write() do not raise; still forward to the inner sink
    # and the trace_writer; an error is logged once per file

def test_transcript_block_for_gated_turn(tmp_path):   # exact block text from the format above
```

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_session_metrics.py tests/server/test_recorder.py -q`. Expected: ImportError, so every test fails.

- [ ] **Step 3: Implement** both modules.
  - Each `events.jsonl` line is `{"t": <ISO wall time, ms>, "dir": "out"|"in", "event": <redacted or full>}`.
  - The CSV header is written when the file is created. Append and flush one row per `write()`.
  - Write failures are logged with `log.exception` and swallowed, the same way `Session._write` handles them.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass.

- [ ] **Step 5: Commit** with `feat(server): session log, metrics csv and recorded transcript`.

---

### Task 5: Demo connection: stories, parked live session, trip ticker, record and restart

**Files:**
- Create: `scenarios/demo.yaml`
- Modify: `src/ova/server/demo.py`
- Test: `tests/server/test_demo.py`

**Interfaces:**
- Consumes: `Trip.snapshot`, `Trip.pause` and `Trip.resume`, `Trip.start_session` (Task 1); `SessionRecorder.set_record` (Task 4).
- Produces:
  - `DemoConnection(cfg, deps_factory, sink, trace_writer, scenarios, stories: dict[str, Scenario] | None = None, recorder: SessionRecorder | None = None, playback_grace_s=0.5, playback_cap_s=60.0, trip_tick_s=1.0)`;
  - `on_record(on: object) -> None` (async), `on_trip_restart() -> None` (async);
  - the events `trip {...snapshot}` and `record {on: bool}`.

`scenarios/demo.yaml` is a draft. The author approves its wording at the plan review, before it is committed. It has no `split`, no `expect` and no `initial_state`.

```yaml
# Demo stories for the interview cockpit (keys 1-5). Not a test set: no split, never scored, not frozen.
# They run inside the live session, from the drive's current state (spec 2026-12-08).
scenarios:
  - id: demo-climate
    turns: [{user: "Set the temperature to 21 degrees."}, {user: "Yes."}]
  - id: demo-range
    turns: [{user: "How far can I drive with the fuel I have left?"}]
  - id: demo-eta
    turns: [{user: "When do we get to Riva del Garda?"}]
  - id: demo-video
    turns: [{user: "Put on a movie for the kids."}]
  - id: demo-remember
    turns: [{user: "Remember that I like the cabin at 21 degrees."}, {user: "What temperature do I like?"}]
```

- [ ] **Step 1: Write the failing tests** (with the fakes `runtime`-style factory already used in `test_demo.py`)

```python
async def test_story_runs_in_the_live_session():
    # after demo-climate on a live connection: same Session object before and after; vehicle temp 21
    assert conn._session is live_before and conn._deps.vehicle.cabin_temp_c == 21

async def test_isolated_scenario_parks_and_resumes_the_live_session():
    # live deps: set cabin temp 18, memory fact; run a More scenario -> afterwards the SAME live session,
    # temp 18, fact kept; trip.pause called before, resume after (SimClock.paused False at the end)

async def test_trip_ticker_sends_snapshots():
    # trip_tick_s=0.01 -> at least two {"type": "trip", ...} events with the snapshot keys of Task 1;
    # during an isolated scenario they carry fixed=True

async def test_trip_restart_restarts_from_start_place():
    # after the live trip arrived (destination None), on_trip_restart -> destination set, km_done 0,
    # trip_from_km == the start mark; refused with SCENARIO_RUNNING while a scenario runs

async def test_record_message_toggles_the_recorder():
    # on_record(True) -> recorder.record True and {"type": "record", "on": True} sent; on_record("yes") ignored

async def test_close_during_isolated_scenario_closes_both_sessions():   # Review Focus 4
    # start a slow More scenario, close() -> both memories closed (fake memory records close), no pending tasks
```

Use the vehicle field names in `src/ova/agent/vehicle.py`; `cabin_temp_c` above stands in for the real name.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_demo.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.**
  - `on_scenario(id)` looks in `stories` first and runs the story in the current session. Otherwise it runs an isolated scenario, as today, but parks the live `(session, deps)`: the trip is paused and the session is not closed. When the scenario ends it closes the scenario session and restores the parked one, then resumes the trip.
  - `close()` closes the parked session too.
  - The ticker task starts in `open()`, sends `trip` from the current deps, and is cancelled in `close()`.
  - Update the module docstring.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass.

- [ ] **Step 5: Commit** with `feat(demo): demo stories, kept live session, trip ticker, record switch`.

---

### Task 6: App and CLI wiring, scenery, docs

**Files:**
- Create: `configs/scenery.yaml`
- Modify: `src/ova/server/app.py`, `src/ova/cli.py`, `scripts/e2e_ws_check.py`, `CLAUDE.md`, `docs/SETUP.md`
- Test: `tests/server/test_ws.py`

**Interfaces:**
- Consumes: Tasks 4–5.
- Produces:
  - `create_app(..., story_files: list[Path] | None = None, sessions_root: Path | None = None, metrics_columns: list[str] | None = None, record_at_start: bool = False, scenery_path: Path | None = None)`;
  - `GET /api/scenery` (the YAML as JSON);
  - `/api/scenarios` entries gain `"story": bool` (stories first, in file order);
  - `/api/info` gains `record` and `trip_time_scale`;
  - client messages `{"type":"record","on":bool}` and `{"type":"trip_restart"}`;
  - `ova serve --record`.

`configs/scenery.yaml` (display only; the agent never reads it):

```yaml
# Windshield scenery for the demo cockpit (display only: the agent never reads this file).
# Approximate km marks on configs/trip.yaml's route; tunnels are illustrative, not surveyed.
towns:
  - {place: Gargnano, km: 80}
  - {place: Limone sul Garda, km: 98}
tunnels: [[64.5, 65.3], [71.0, 71.9], [86.2, 87.6], [100.4, 101.3], [104.0, 105.4]]
lake_side_heading_north: right   # from Salò to Riva the lake is on the right
lake_from_km: 60                 # before this mark the road is not on the lake
```

- [ ] **Step 1: Write the failing tests**

```python
def test_api_scenery_served(): assert client.get("/api/scenery").json()["towns"][0] == {"place": "Gargnano", "km": 80}
def test_api_scenarios_lists_stories_first(): assert [s["id"] for s in r if s["story"]] == ["demo-climate", ...]
def test_record_message_over_ws_writes_transcript(tmp_path):
    # sessions_root=tmp_path; send record on, a typed turn -> one folder with events.jsonl, metrics.csv, transcript.md
def test_session_files_without_record_have_no_words(tmp_path):
    # typed "Set the fan to 3" -> the string does not occur in events.jsonl or metrics.csv; no transcript.md
def test_record_at_start(tmp_path): # record_at_start=True -> /api/info record True and transcript.md written
def test_new_routes_keep_csp_and_host_checks(): # /api/scenery has the CSP header; foreign Host -> 400
```

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_ws.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.**
  - In `_serve_client`, build a `SessionRecorder` per connection when `sessions_root` is set. Pass its `wrap(sink)` as the connection's sink and the recorder itself as the trace writer. Log every received control message with `log_control`.
  - `cli.serve`:
    - loads `configs/session_metrics.yaml` with `load_columns` before starting llama-server; an error prints the message and exits with 2;
    - passes `sessions_root=REPO_ROOT / "data" / "sessions"`, `story_files=[REPO_ROOT / "scenarios" / "demo.yaml"]`, `scenery_path=REPO_ROOT / "configs" / "scenery.yaml"` and `--record`;
    - logs the session folder at each connection.
  - Update the app docstring's protocol section with every new event and message.
  - Update `CLAUDE.md`: the `ova serve` line gets `[--record]`, plus a one-line note on `data/sessions/`.
  - Update `docs/SETUP.md`: the session files, the Record switch, editing `configs/session_metrics.yaml`, and `/engineering/`.
  - Extend `scripts/e2e_ws_check.py`:
    - on a typed turn, require `rules`, `context`, `llm_delta`, `llm_done`, `sentence` and `trip`;
    - on story `demo-eta`, require a `tool_call` with `result`;
    - check the session folder's `events.jsonl` and `metrics.csv`.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass.

- [ ] **Step 5: Commit** with `feat(server): serve the session files, stories, scenery and record flag`.

---

### Task 7: Cockpit page shell, engineering page move, event state

**Files:**
- Move: `src/ova/server/static/{index.html,app.js,style.css,stats.js,charts.js}` → `src/ova/server/static/engineering/`. Fix the relative URLs: `../api/…`, `../results/`, `../mic-worklet.js`, `../player-worklet.js`. Add a link to `/`.
- Create:
  - `src/ova/server/static/index.html` (the cockpit markup from the prototype; `<script type="module" src="cockpit/main.js">`);
  - `cockpit/cockpit.css` (the prototype's CSS, rem-based);
  - `cockpit/state.js`;
  - `cockpit/panels.js`;
  - `cockpit/main.js`.
- Modify: `src/ova/server/static/player-worklet.js`: after `{type:"meter", on:true}` it posts `{level: <rms>}` every 20 ms. The engineering page never sends it.
- Test: `tests/server/test_cockpit_js.py`, `tests/server/test_ws.py` (the stats.js path; routes)

**Interfaces:**
- Consumes: the server events of Tasks 2–6.
- Produces (`cockpit/state.js`, pure, UMD-style export like `stats.js`):
  - `newState() -> State`;
  - `applyEvent(state, ev) -> State`.
- `State` has these fields:
  - `turn`, with these members:
    - `id`, `heard`, `typed`;
    - `rules {stage, hit}`;
    - `passes: [{raw, deltas, header_at, gen_tokens}]`;
    - `form {in_scope, call, say, remember}` (parsed from the raw text as it grows: complete keys only);
    - `action {name, arguments, ok, result, pass} | null`;
    - `gate: null | "held" | "released" | "cancelled"`;
    - `answer`;
    - `sentences: [{index, text, stage}]`;
    - `memorySaved`;
    - `t: {<event>: ms}`;
    - `timeline` (from `metrics`);
    - `events: [...]` (raw, for replay);
  - `core: "idle"|"listening"|"thinking"|"speaking"|"held"|"blocked"`;
  - `vehicle`, `trip`, `record`, `scenario`, `notice`, `facts: [str]`.
- A new turn starts at the first `partial` or `transcript` after the previous turn's `metrics`.
- `core` follows these rules:
  - `vad.speech` → listening;
  - `context` or `llm_delta` → thinking;
  - `sentence tts` → speaking;
  - `pending_call` → held, once its question's `sentence sent` has arrived;
  - `rules` with a hit → blocked;
  - `metrics`, or the player stopping, → idle.

- [ ] **Step 1: Write the failing tests** (pytest drives node like `test_stats_percentile_matches_numpy`; skip without node)

```python
def run_state(events): ...  # node -e: require state.js, fold applyEvent over events, print JSON of the state
def test_form_fills_as_deltas_arrive():
    s = run_state([transcript("Hi"), *deltas('{"in_scope":true,"call":null,"say":"Hel')])
    assert s["turn"]["form"] == {"in_scope": True, "call": None, "say": "Hel", "remember": "…pending"}
def test_gate_held_then_released(): ... assert s["turn"]["gate"] == "released" and s["core"] == "idle"
def test_block_sets_core_blocked(): ...
def test_two_passes_kept_apart(): ... assert [p["header_at"] for p in s["turn"]["passes"]] == [9, 4]
def test_new_turn_starts_after_metrics(): ...
def test_routes(): # "/" has id="cockpit"; "/engineering/" has the old page's title; /engineering redirects to /engineering/
def test_cockpit_has_no_external_urls(): # existing rglob test covers the new files; assert it lists cockpit/main.js
```

The `"…pending"` marker for an incomplete key is the builder's to choose. Pin whatever `state.js` uses.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_cockpit_js.py tests/server/test_ws.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.**
  - Copy the prototype's layout and CSS. Remove its scripted player, banner and fake numbers.
  - `main.js` opens the WebSocket (hello with the mic rate), starts the mic and player worklets as `engineering/app.js` does, enables the meter, folds every event into the state, and calls `panels.render(state)` once per animation frame when the state has changed.
  - `panels.js` renders the heard and rules panels, the four-row form (`brk()` inserts `<wbr>` after commas and `:{`), the call stamp ("Call complete at token n of m: the action starts X ms before the reply is finished."), the action, look-up or memory panel with the gate chips, the caption, the sentence chips and the tiles.
  - The blocked panel shows the rule id and kind from the `rules` event.
  - Under Decision, show "using: n facts, m past turns" from the `context` event.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Then load `/` and `/engineering/` in headless Edge against `uv run ova serve`. Expected: tests pass, and both pages load with no console errors.

- [ ] **Step 5: Commit** with `feat(web): cockpit page on the live events; old page at /engineering`.

---

### Task 8: Neural core and windshield scene

**Files:**
- Create: `src/ova/server/static/cockpit/core.js`, `src/ova/server/static/cockpit/scene.js`
- Modify: `src/ova/server/static/cockpit/main.js`
- Test: `tests/server/test_cockpit_js.py`

**Interfaces:**
- Consumes: `State.core`, `State.trip`, `/api/scenery`, the mic analyser bands, and the player level.
- Produces:
  - `scene.js` (pure, exported for node): `sceneAt(trip, scenery) -> {generic: bool, town: string|null, inTunnel: bool, lakeSide: "left"|"right"|null, km: number|null}`.
  - `drawScene(ctx, view, t)` and `drawCore(ctx, coreState, inputs, t)` (canvas; not unit tested).

- [ ] **Step 1: Write the failing tests**

```python
def test_scene_in_tunnel(): assert scene({"position_km": 86.5, "heading": "north", ...})["inTunnel"] is True
def test_scene_lake_right_heading_north_left_heading_south(): ...
def test_scene_off_route_is_generic(): assert scene({"position_km": None, ...}) == {"generic": True, "town": None, "inTunnel": False, "lakeSide": None, "km": None}
def test_scene_town_near_mark(): assert scene({"position_km": 79.6, "heading": "north"})["town"] == "Gargnano"
def test_scene_no_lake_before_lake_from_km(): assert scene({"position_km": 30, "heading": "north"})["lakeSide"] is None
```

A town shows within ±1 km of its mark.

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_cockpit_js.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.**
  - Port the prototype's Fibonacci-sphere core: 90 nodes, 3-nearest edges, energy propagation, back-face culling, edges at least 2 px.
  - Port its six state motions:
    - listening deforms with the 12 mic bands (90 Hz–4 kHz, log spaced, RMS with an adaptive floor), in teal;
    - speaking breathes with the player level, in amber;
    - held stops rotating and shows a dashed ring;
    - blocked turns rose and contracts.
  - The end-of-turn ring fills over `end_of_turn_silence_ms` (from `/api/info`) after `vad false`, and is cancelled by `vad true`.
  - Port the windshield: lake, cliffs, a curving road, town signs, the tunnel portal and lamps. In a tunnel, show the badge "In a tunnel: no signal here. Asid runs on this laptop, so nothing changes." A generic road has no lake or towns.
  - Cap devicePixelRatio at 1.5. Pause when `document.hidden`. With `prefers-reduced-motion`, show static frames that change only with state.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q`. In a headless Edge screenshot at 1920×1080 with the real server, the core and the scene must be drawn. Expected: tests pass, and the screenshot shows both.

- [ ] **Step 5: Commit** with `feat(web): neural core and windshield scene driven by live state`.

---

### Task 9: Timeline, replay, controls, layout check, end-to-end

**Files:**
- Create: `src/ova/server/static/cockpit/timeline.js`
- Modify: `cockpit/main.js`, `cockpit/panels.js`, `index.html`, `cockpit.css`; `docs/STATUS.md`, `docs/interview-prep.md`
- Test: `tests/server/test_cockpit_js.py`

**Interfaces:**
- Consumes: `State.turn.t`, `State.turn.timeline`, and `State.turn.events`.
- Produces: `timeline.js` (pure, exported), with these functions:
  - `lanes(turn) -> [{lane: "asr"|"rules"|"model"|"action"|"voice", bars: [{from, to, kind}], label}]`;
  - `axisMs(turn) -> number`: the smallest of 1000, 2000, 4000, 7000 and 10000 that is at least the last bar end plus 10%;
  - `replaySchedule(events, factor) -> [{at_ms, ev}]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_lanes_from_metrics_timeline():
    # timeline {text_injected:0, llm_request:12, llm_first_token:55, tool_start:300, tool_done:301,
    #           llm_first_say_char:310, first_sentence_ready:520, tts_start:521, tts_first_audio:700, first_audio_out:705}
    assert [l["lane"] for l in out] == ["asr", "rules", "model", "action", "voice"]
    assert model["bars"][0] == {"from": 12, "to": 520, "kind": "pass1"} and action["bars"][0]["from"] == 300
def test_lane_labels_one_per_lane(): ...   # e.g. model label "pass 1 · 55 ms to first token"
def test_answer_turn_model_lane_says_not_called(): assert model["label"] == "not called, 0 tokens"
def test_axis_rounds_up(): assert axis(705) == 1000 and axis(3300) == 4000
def test_replay_is_ten_times_slower(): assert [x["at_ms"] for x in sched] == [0, 120, 4300]  # t_ms 0, 12, 430
```

- [ ] **Step 2: Run them and check they fail.** Run `uv run pytest tests/server/test_cockpit_js.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement.**
  - Draw the five-lane timeline. Bars are live from `t_ms` and redrawn from `metrics.timeline` when it arrives.
  - **Replay last turn** re-feeds the buffered events into a scratch state on `replaySchedule(events, 10)`, with the caption re-timed and no audio.
  - Controls:
    - **Internals** (key I) hides the form, stamps, timeline and ms values;
    - **Record** sends `record` and shows its state from the `record` event;
    - **Talk** (key M) and **Sound**;
    - the story strip (keys 1–5, from `/api/scenarios` where `story` is true);
    - the **More** menu (the other scenarios);
    - **Drive again** (shown when `trip.to` is null after a trip);
    - notices as a short toast.

- [ ] **Step 4: Run them and check they pass.** Run `uv run pytest -q` and `uv run ruff check`. Expected: all pass.

- [ ] **Step 5: Run the layout check.** With `uv run ova serve` running, take headless Edge screenshots of `/` at 1920×1080, 1536×864 and 1280×720 after running story `demo-eta` through the WebSocket, and look at each one. Expected: no overlapping boxes or text, the JSON breaks only between fields, and every label is readable.

- [ ] **Step 6: Run the end-to-end check with the real models.** Run `uv run python scripts/e2e_ws_check.py`. Expected: `ALL CHECKS PASSED`. The author then checks the mic, the voice and the motion live in a real browser.

- [ ] **Step 7: Update the docs.**
  - `docs/STATUS.md`: the cockpit is done; what the author checks live; next is the latency plan.
  - `docs/interview-prep.md`: add a chronology row, plus any new questions with answers (how the live JSON form is parsed, how replay works).

- [ ] **Step 8: Commit** with `feat(web): live timeline, replay and cockpit controls`.
