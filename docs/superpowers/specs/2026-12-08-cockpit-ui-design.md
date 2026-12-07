# Interview cockpit: the in-car UI on the real pipeline, session log and recording — design

_Status: approved by the author (2026-12-08), including the demo stories file. Reviewed by a builder check: its questions are settled below,
four as the agent's calls (listed at the end) and one put to the author (the demo stories). The look was approved by the author on the throwaway prototype
`docs/superpowers/specs/2026-12-08-cockpit-prototype.html` (scripted, not connected to the model; design review by a
second model folded in). This document turns it into the real page, wired to the running agent._

## Intent

In a video-call interview, the author wants the recruiter and the engineer to *see* how the offline voice agent works
while they talk to it: a night drive along Lake Garda, an assistant on the car's screen that listens, thinks, acts and
speaks, and next to it what really happens inside a turn: what the speech recognition heard, the fixed safety rules,
the model's grammar-constrained JSON as it is written, the tool call that fires before the sentence ends, the
confirmation that only code can release, the sentences going to the voice, and the real milliseconds of each stage.
The author also wants to verify the whole loop end to end with the real models, and to keep a record of every session:
always a machine log and a CSV of metrics (columns the author can change), and, when a **Record** switch is on, a
readable transcript of questions, actions and answers.

Success: the author opens `ova serve`, drives, speaks or types, and every panel shows what the running agent did, in
order, with real numbers; the session folder afterwards holds the log, the CSV and (if recorded) the transcript.

## Goals

1. Replace the live page at `/` with the cockpit of the prototype, driven only by events from the running session.
2. Show, per turn: heard text, rules check, model output (four-row form, live tokens, pass 1 and pass 2), action,
   look-up or memory result, confirmation gate, spoken sentences, and a five-lane timeline in real ms.
3. The core reacts to real signals: the microphone (listening), the model's tokens (thinking), the agent's audio
   (speaking), a held confirmation, a blocked request.
4. The car moves: the demo's live trip, sped up by a configured factor, drives the trip line, clock, km, arrival time
   and the windshield scene (towns, tunnels) — the same state the agent reads when asked.
5. Every session writes `events.jsonl` and `metrics.csv` (configurable columns); with **Record** on, also
   `transcript.md` (text only).
6. Keep today's live page reachable at `/engineering` and `/results/` unchanged.

## Non-goals

- Audio recording (author's decision, 2026-12-08: text only).
- Changing what the agent does: prompt, grammar, fences, confirmation words, models, memory budgets, splitter.
- Running two clients at once, or switching model/backend while running (still chosen with `--config`).
- A JavaScript build step, framework or test runner.
- Making the scenery geographically exact: towns and tunnels are approximate and labelled as such.

## Anti-goals

- Anything on screen that the running session did not produce (no scripted numbers, no invented rule conditions).
  The prototype's "no video while moving, speed 70 km/h > 0" is not what the fence does: the page shows the real rule
  id and kind from `configs/fences.yaml`.
- Pretending the agent searches anything outside the car: its look-ups are the vehicle state, the trip and its memory.
- Loading anything from outside 127.0.0.1; the `default-src 'self'` CSP and the Host/Origin checks stay.
- Breaking existing clients: every protocol change is additive, so `/engineering`, `scripts/e2e_ws_check.py` and the
  benchmark keep working unchanged.
- A heavy page: the integrated GPU is shared with the LLM, so rendering must not slow the model down.

## Constraints

- Hard rules in `CLAUDE.md` (offline runtime, English repository content, no new downloads, no Docker).
- Plain HTML/CSS/JS in `src/ova/server/static/`, no new Python dependency.
- Fonts: system fonts only (Bahnschrift for the interface, Cascadia Mono / Consolas for JSON), approved palette:
  night `#0E1A24`, panel `#132536`, line `#2A4762`, amber `#F2B35B` (the assistant / model), teal `#6FC3C9` (the
  user's voice), rose `#E77A8A` (blocks), ink `#E8EEF2`, muted `#93A9BB`.
- Legible over a compressed video call at 1920×1080, and nothing overlaps at 1536×864 and 1280×720.
- The frozen test sets and the benchmark's behaviour stay as they are; `trip_live: false` (benchmarks, scenarios)
  is unaffected by anything below.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| **A. Extend the demo**: new page at `/`, additive events from the existing session, a session recorder beside the trace writer | one server, one session code path; needs new events in `pipeline/turn.py` and `pipeline/session.py` | **chosen** (one sensible way) |
| B. A separate front-end app with its own server, reading traces | duplicates session handling, a second process, and traces arrive only after the turn: no live tokens | rejected |
| C. Keep the scripted prototype and only wire a few signals | cannot "verify the whole loop", and the numbers would not be real | rejected |

## Design

### Pages

- `/` — the cockpit (layout of the prototype, v2). `/engineering` — today's live page, unchanged except for a link to
  `/`. `/results/` — unchanged. The cockpit links to both.
- Areas: top bar (persona, "runs on this laptop, no network", trip line with places, simulated clock, **Talk**
  (microphone), **Sound**, **Record**, **Internals**); left column = input (What I heard · Speech recognition, Safety
  rules or Your answer · Code); centre = neural core, state chip, caption of the user's words (teal) and of the
  reply word by word (amber), sentence chips; right column = output (Decision · Model 1.7B with the four-row form,
  the pass-1 line and the "call complete at token n of m" stamp; Action / Looked up / Memory · Code with the
  held/released gate); bottom = five-lane timeline, tiles (Climate, Speed, To Riva del Garda with arrival time,
  Range, Remembered), scenario strip and a text box for typed turns.
- Scenario strip: keys 1–5 run the five demo stories of a new file `scenarios/demo.yaml` (no `split`, like
  `smoke.yaml`: never scored, not frozen): climate with a yes, range, arrival time, video while driving, remember a
  preference. They start from the live drive's current state (on the lake road), not from a fixed trip. A **More**
  menu keeps today's list (`/api/scenarios`: dev and smoke scenarios). The stories' wording is drafted by the agent
  and approved by the author before it is committed.
- **Internals** off hides the JSON form, stamps, timeline and ms values (a clean view for the recruiter).
- **Replay last turn**: re-renders the last turn from its buffered events with every delay ×10 (client-side; the
  caption is re-timed, audio is not replayed).
- Sizes scale from one root size: `font-size: clamp(11px, min(1.85vh, 1.04vw), 20px)`, everything else in `rem`;
  columns centre only when there is room (`justify-content: safe center`); the JSON form breaks only between fields.
- Rendering: canvas 2D, devicePixelRatio capped at 1.5, about 90 core nodes with back-face culling, no
  `backdrop-filter`, animation paused while the tab is hidden, `prefers-reduced-motion` respected.

### What drives each element (server → client, all additive)

Every new per-turn event carries `turn_id` and `t_ms`: ms from the turn's origin, the same origin as
`ova.trace.turn_timeline` (VAD end of turn, else the typed text), so the live bars and the final `metrics.timeline`
agree. When `metrics` arrives, the page redraws the turn's bars from `metrics.timeline` (the trace is the reference).

| Event | When | Fields | Drives |
|---|---|---|---|
| `vad` (new) | the VAD's speech flag changes while microphone audio flows | `speech: bool` | listening state; on `false`, the end-of-turn ring fills over `end_of_turn_silence_ms` (from `/api/info`), cancelled by `true` |
| `partial`, `transcript` (existing) | as today | | heard panel, teal caption |
| `rules` (new) | after the fences pre-check, and after each post-check that hits | `stage: "pre"\|"post"`, `hit: null \| {rule, kind}` | rules panel, Rules lane; a hit turns the core rose and marks Model/Action as skipped |
| `context` (new) | at each LLM request | `pass`, `facts: [str]`, `history_turns: int` | "using: n facts, m past turns" under Decision |
| `llm_delta` (new) | each streamed chunk | `pass`, `i` (1-based chunk index in the pass), `text` | the four-row form, token pulses in the core, Model lane |
| `llm_done` (new) | end of each pass | `pass`, `gen_tokens`, `decode_tps`, `header_at` (the `i` at which `in_scope` and `call` were complete, or null) | Model lane label; the stamp's "token n of m" |
| `tool_call` (existing, extended) | a call ran | adds `t_ms`, `pass`, `result` (tool data or error code) | Action / Looked up panel, Action lane, tile highlight |
| `pending_call` (existing, extended) | a gated call is held | adds `t_ms` | held gate (dashed), core stops with a dashed ring |
| `answer` (new) | the code resolves a held call | `answer: "yes"\|"no"`, `call: {name, arguments}` | "Your answer · Code", gate released or cancelled, Model lane "not called, 0 tokens" |
| `sentence` (new) | a sentence goes to the TTS, and when its audio is sent | `index`, `text`, `stage: "tts"\|"sent"` | sentence chips, Voice lane segments |
| `say` (existing) | the spoken text | | amber caption |
| `memory_saved` (new) | `remember` stored a fact | `fact` | Memory panel, Remembered tile |
| `metrics`, `vehicle_state` (existing) | end of turn | | final bars, tiles |
| `trip` (new) | every second while connected, and after each turn | the live trip: `from`, `to`, `km_done`, `km_total`, `clock`, `eta`, `speed_kmh`, `time_scale`, `fixed: bool` | trip line, clock, km and arrival tiles, windshield motion |

Client → server, new: `{"type":"record","on":bool}`. The speaking amplitude comes from the client's player worklet,
which posts its output level every 20 ms; the voice deformation comes from a client-side analyser on the same
microphone stream that is sent to the server.

### Trip and scenery

- `trip_time_scale` (config, default 1.0; `configs/default.yaml` sets 8): in live mode the trip's position **and its
  clock** advance at that factor from the session's start, so what the car shows and what `trip_eta` answers agree.
- `trip_start_place` (config, default the route's first place; `configs/default.yaml` sets `Salò`): where the live
  trip starts, so the demo opens on the lake road.
- `trip_start_clock` (config, default the system time; `configs/default.yaml` sets `21:00`): the simulated clock at
  the start, so the night scene, the clock and the weather answers (Salò fog from 16:00, Riva rain from 15:00 in
  `configs/trip.yaml`) agree whatever the hour of the interview. Benchmarks and scenarios (`trip_live: false`) never
  read these keys. `configs/default.yaml` sets `trip_time_scale: 8` (Salò to Riva in about 5.4 minutes).
- `configs/scenery.yaml` (display only, never read by the agent): intermediate towns with approximate km marks
  (Gargnano 80, Limone sul Garda 98), tunnels as approximate km ranges on the Gardesana, and the lake side per stretch.
  Served at `/api/scenery`. In a tunnel the page shows: "In a tunnel: no signal here. Asid runs on this laptop, so
  nothing changes."
- On arrival the live trip ends (as today); the page offers **Drive again**, which sends
  `{"type":"trip_restart"}` and the server restarts the live trip from `trip_start_place`.
- Off the route (`navigate_to` a place that is not on it, such as "the central station"): the windshield shows a
  generic road with no towns, tunnels or lake, and the trip line reads "to <destination>, n km" without the route's
  places. Heading south on the route mirrors the lake to the left.
- Scenarios from the **More** menu run as today, in a fresh session with their fixed trip (`trip.fixed = true`: the
  car holds still). The live session is kept aside, its trip paused, and resumed afterwards with its vehicle, memory,
  trip position and clock as they were (today the connection builds a new session after a scenario; that changes).
  The demo stories of `scenarios/demo.yaml` run inside the live session instead, so their effects stay visible.

### Session log (always) and recording (on demand)

- One folder per WebSocket connection: `data/sessions/<YYYYMMDD-HHMMSS>/` (git-ignored, never deleted automatically).
- `events.jsonl`: every JSON event sent to the client and every control message received (`text`, `scenario`,
  `record`, `trip_restart`), each with a server timestamp; audio frames are not stored. **Words are stored only while
  Record is on**: with Record off, the recorder blanks every field that carries what someone said or what the agent
  said (`partial`/`transcript`/`say`/`sentence` text, `llm_delta` text, `context` facts, `memory_saved` fact, string
  tool arguments and results), keeping timings, counts, names of calls and rules, and lengths. An interviewer whose
  voice reaches the microphone is then never written to disk unless the author turned Record on. Turn traces keep going to
  `data/traces/serve-<timestamp>.jsonl` as today.
- `metrics.csv`: one row per finished turn, appended and flushed at each turn end. Columns come from
  `configs/session_metrics.yaml`: an ordered list of column names chosen from a documented catalogue (identifiers,
  user text, input kind, turn class, rules hit, in_scope, call name and arguments, tool ok and result, gated and
  answer, reply text, passes, prompt and generated tokens, decode tokens/s, every `derive_metrics` latency, the
  `turn_timeline` points, excluded flag). Text columns are empty while Record is off. The author edits the list to add, remove or reorder columns; an unknown
  name stops `ova serve` at start with a message naming it.
- **Record** (button, or `ova serve --record` to start with it on): while on, `transcript.md` in the same folder gains,
  per turn: time, what was heard or typed, the rules result, the decision (in_scope, call), the action and its result
  (or held, and the answer by code), what Asid said (including scripted lines), and flags (interrupted, excluded).
  Turning it off appends a line saying so; turning it on again resumes. The state is visible on screen and logged.

### Server pieces

- `pipeline/turn.py` and `pipeline/session.py` emit the new events through the existing sink. Existing trace events and
  values are unchanged (the report's numbers stay comparable); typed turns add one value, `typed_text`, so the session
  files have the typed words (voice turns already carry `transcript`).
- `server/recorder.py` (new): wraps the client sink, writes `events.jsonl`, `metrics.csv` and `transcript.md`; a write
  failure is logged and never ends the session (as for traces).
- `server/app.py`: routes `/`, `/engineering`, `/api/scenery`; the `trip` ticker; the `record` and `trip_restart`
  messages; `--record` in `ova serve`.

## Testing

- Unit tests (with `tests/fakes.py`): each new event, in order, for a plain turn, a two-pass look-up, a gated call
  with yes and with no, a pre-check block, a post-check hit, a barge-in; the concatenated `llm_delta` texts equal the
  raw reply; `t_ms` agrees with `turn_timeline`.
- Recorder: `events.jsonl` lines, `metrics.csv` header and rows follow `configs/session_metrics.yaml`, unknown column
  refused, `transcript.md` written only while Record is on.
- Trip: time scale and start place in live mode; fixed mode unchanged (existing trip tests stay green); `/api/scenery`.
- Routes: `/` serves the cockpit, `/engineering` the old page; CSP and Host/Origin checks on every new route.
- `scripts/e2e_ws_check.py` extended: the new events on a typed turn and on scenario `en-info-01`, and the session
  folder's files.
- The page: headless Edge loads it with the real models and no console errors; screenshots at 1920×1080, 1536×864 and
  1280×720 show no overlap; the author checks the microphone, the voice and the motion live.

## Left to the builder

Event batching (for example coalescing `llm_delta` chunks), the column catalogue's exact names, canvas details,
CSS class names, and how the page buffers events for the replay.

## Calls made by the agent (for the author to check)

1. Event names and fields as in the table above.
2. One session folder per connection; traces stay where they are today.
3. The demo's trip starts at Salò; scenery is a separate display-only file.
4. Today's live page moves to `/engineering` instead of being deleted.
5. Replay is client-side from buffered events.
6. Blocks show the real fence rule id and kind; nothing about speed.
7. Words (heard, typed, spoken, generated) reach the disk only while Record is on; the always-on log and CSV keep
   timings, counts and names.
8. After a **More** scenario the live session resumes as it was (vehicle, memory, trip paused and resumed), instead
   of today's fresh session.
9. The demo's clock starts at 21:00 and runs 8× faster (Salò to Riva in about 5.4 minutes); after arrival the page
   offers **Drive again**.
10. Off-route trips show a generic road; heading south mirrors the lake.
