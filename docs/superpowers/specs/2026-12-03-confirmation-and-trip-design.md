# Confirmation before climate and calls; simulated trip, weather and time — design

_Status: draft for the author's approval (2026-12-03). Amends the main spec
(`2026-12-02-offline-voice-agent-design.md`, section "Amendments to the main spec" below). Must be built and
its scenarios reviewed **before** the M2 freeze (M2 Task 10)._

## 1. Intent and why

The project shows what a small on-device model (Qwen3-1.7B today) can do with tool calling. Two additions:

1. **Confirmation before acting**, to avoid wrong actions. Before changing the climate or placing a call, the
   agent says what it is about to do and asks; it acts only on the driver's yes. The value is catching an action
   with a wrong value or target (a misheard number or contact) before it happens. It would not have changed the
   two M1 mishearings ("Call Pri", "turn the flip up"): both ended as out-of-scope replies, with no action.
2. **More to ask about**, all simulated and offline: the local time, a simulated trip (where we are, km done and
   left, arrival time) and simulated weather (here and at the destination). This gives the model more tools to
   choose between, which is what the demo is meant to show.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. `set_temperature`, `set_fan` (every level, including 0 = off) and `call_contact` never execute without a
  confirming yes from the driver on the next answered turn.
- G2. The driver can ask for the time, trip progress, arrival time, weather here and weather at the destination;
  each request is answered with **one** tool call.
- G3. Deterministic in tests (same answer every run), believable in the demo (the trip advances).
- G4. The scenario suite measures all of it, and is frozen with it.

**Non-goals**
- Several tool calls in one turn (chaining). One request → at most one tool. ("Will it rain when I get there?" is
  answered by one tool that already joins arrival time and forecast.)
- Real weather, real maps, real location: the runtime stays offline.
- General-knowledge answers, a car manual.
- Italian scripted lines (the Italian set runs with the English system as it is; see section 6).

**Anti-goals** (failure even if it works)
- A gated action executed without a yes, or with different arguments from the ones the driver confirmed.
- The model inventing trip or weather values that the tool did not return.
- Confirmation turns that silently inflate or deflate the published latency numbers (they are reported apart).

## 3. Constraints

- CLAUDE.md: runtime connections only to 127.0.0.1 (the system clock is fine); no new models; repository content
  in English; no employer material.
- Spec section 2 allows 6–8 functions; the count stays at 8 (section 5.4).
- The M2 freeze has not happened; the suite and scripts can still change. After the freeze they cannot.
- One tool per request (author's decision, 2026-12-03).

## 4. Approaches (confirmation)

| | How | Trade-off |
|---|---|---|
| **A. Code-gated (chosen)** | The model picks tool and arguments as today. If the function is gated, code holds it as pending instead of executing, and a scripted question is spoken. Yes/no recognised by code from a word list; anything else drops the pending and is a normal new request. | The safeguard cannot be skipped; the yes turn needs no LLM (fast); deterministic tests. Unlisted ways of saying yes must be added to the list. |
| B. Model-driven | Prompt teaches the model to ask, and to re-emit the call from history on yes. | Shows more of the model, but a 1.7B model can skip the question or change the arguments (M1 already saw an empty `say`): the guarantee is lost. |
| C. Hybrid | A, plus an LLM pass classifying unrecognised answers as yes/no/other. | More tolerant, but adds an LLM pass (latency) and complexity. |

**Chosen: A** (author, 2026-12-03). The model still shows its skill where it matters: choosing the right tool
and filling its arguments, now across more information tools.

## 5. Design

### 5.1 Gating

- A **gated set** in config: `set_temperature`, `set_fan`, `call_contact`.
- When pass 1's call header is complete (`turn.py` `_on_header`, where the call executes today) and the function
  is gated, the call is **validated without side effects** (range checks as today, plus contact resolution, see
  5.2) and then **stored as pending instead of executed**. The model's `say` is not spoken (muted as on the
  tool-error path); the scripted confirmation question is spoken instead. The stream is still read to the end so
  `remember` is kept.
- No change to the GBNF grammar or the compact JSON output format.

### 5.2 Validate before asking

- Out-of-range or bad arguments: the tool-error line at once, no pending.
- `call_contact`: the contact is resolved before asking (same matching as `vehicle._call_contact`: full name or
  first name, case-insensitive). Unknown contact → a new scripted line asking who to call (e.g. "Who should I
  call?"), no pending. Known contact → the question names the **resolved** contact ("Call Priya Natarajan?") and
  the pending call carries the resolved name.
- This needs a side-effect-free resolve step in `ova.agent.vehicle` (today `validate_arguments` cannot see
  `unknown_contact`).

### 5.3 The answer turn

- Only when a pending exists, after the fence pre-check, the whole normalised transcript is matched against a
  **yes list** and a **no list** in config (English plus a few Italian forms: "sì", "va bene", "no"). Matching is
  on the whole utterance (with punctuation and filler words such as "please", "yeah" normalised by the builder),
  so "no, 21" and "yes, and turn the volume up" are **not** a yes or a no.
- **Yes** → execute exactly the pending call, speak the scripted done line ("Done, 22 degrees." / "Calling Priya
  Natarajan."). No LLM call.
- **No** → drop the pending, speak the scripted cancelled line ("OK, I'll leave it."). No LLM call.
- **Anything else** (a correction such as "no, 21", a change of topic, "yes and …") → drop the pending and run a
  normal turn. A correction therefore produces a new pending and a new question (author's decision: corrections
  are confirmed again). If that normal turn's model output re-emits a gated call, it is gated again as usual:
  nothing ever executes without a recognised yes.
- An empty or noise-only transcript (`empty_transcript`) does not consume the pending.
- The pending lives for **one answered turn**: whatever the next answered turn is, the pending is gone after it.
  No wall-clock timeout (determinism).

### 5.4 Interruptions during the question

Author's decision: a yes or no said while the question is still playing **counts as the answer**.

- A barge-in during the question (speech long enough to barge in) does not clear the pending; the interrupting
  utterance becomes the answer turn and is classified as in 5.3 (so any other utterance drops it, as before).
- Today speech shorter than `barge_in_min_speech_ms` while the agent is active is dropped
  (`ignored_during_agent`, `session.py`). A short "Yes." over the end of the question must not be lost: while a
  pending exists and the confirmation question is playing, such a segment is transcribed; **if it is a yes or a
  no it is used as the answer turn; otherwise it is ignored as today and the pending is kept** (so a cough, a
  "hm" or an echo of the question cannot cancel it). _(Builder's call, 2026-12-03.)_ The mechanism is the
  builder's; it is covered by session-level tests with the fake VAD/ASR. The benchmark runner does **not**
  overlap answer clips with the question's playback (it feeds the next clip once the agent is idle); the
  `confirm_barge_in` scenarios check that a barge-in during the question keeps the pending.
- Session close or a cancelled proposal turn **before** the pending was set: nothing is pending.

### 5.5 Where the pending lives

Session-scoped, in memory only (held in the per-session agent dependencies), not in `VehicleState` and not in
SQLite: a pending must not survive the session. Cleared on session close.

Traces gain `pending_call` ({name, args}) on the proposal turn and `confirmation` on the answer turn
(`proposed` | `confirmed` | `cancelled` | `dropped`).

### 5.6 History

- The proposal turn is stored with its call and the scripted question as `say`, so the model sees what was
  proposed (and "no, 21" has a referent).
- The yes turn is stored as the user's words plus the executed call and the done line; the no turn with no call
  and the cancelled line.
- Facts (`remember`) are stored at proposal time.
- The memory token budget is unchanged; confirmation turns use part of it (reported, not compensated).

### 5.7 Scripted lines

A new section in `configs/fences.yaml` with **templated** lines (slots filled from the pending call):
`confirm_temperature`, `confirm_fan` (with a separate wording for level 0 = off), `confirm_call`,
`done_temperature`, `done_fan`, `done_call`, `cancelled`, `who_to_call`, `no_trip`. Exact wording is the
author's at review. Lines are English; the Italian set hears them in English. Templated lines are synthesised at
run time, not pre-rendered (amends spec 5.2, see below).

### 5.8 Trip, weather and time

**Tool shape.** New fields of `get_vehicle_status` (function count stays 8; its description is broadened to
"Read one vehicle, trip, weather or time value."): `local_time`, `trip_progress`, `trip_eta`, `weather_here`,
`weather_destination`, next to the existing `fuel_percent`, `range_km`, `outside_temp_c`, `tire_pressure_ok`.
Fallback if the dev split shows the model confusing fields: split them into a ninth function (needs a spec
amendment and the author's yes).

**What each returns** (a small flat dict of raw values, units in the key names, times as `HH:MM`; at most ~4
keys so pass 2 does not recite everything):

| Field | Returns (example) |
|---|---|
| `local_time` | `{time: "14:30"}` |
| `trip_progress` | `{last_waypoint: "Peschiera del Garda", road: "Strada Statale 572", km_done: 48, km_left: 62}` |
| `trip_eta` | `{destination: "Riva del Garda", eta: "15:23", km_left: 62, minutes_left: 53}` |
| `weather_here` | `{place: "Peschiera del Garda", sky: "cloudy", temp_c: 7}` (`temp_c` equals `outside_temp_c`) |
| `weather_destination` | `{place: "Riva del Garda", at: "15:23", sky: "rain", temp_c: 8}` — the forecast **for the arrival time**, so one call answers "Will it rain when I get there?" |

`sky` uses a small fixed vocabulary (`clear`, `cloudy`, `rain`, `fog`, `snow`) so `mentions_any` can score it.

**Route data**, in a config file: a table of known places with distances along one default route, plus a
default distance for an unknown destination set by `navigate_to`; per-place weather by time band. Default demo
route (amended 2026-12-04 at the author's request: an Italian trip instead of invented places): along Lake Garda,
Verona → Peschiera del Garda → Salò → Riva del Garda, 110 km, 70 km/h. Places and roads are real, distances are
rounded approximations and the weather is invented; the places have no English exonym, so the English suite uses
the same names. Place matching and the scorer ignore accents ("Salo" is Salò). Other destinations in the test
sets stay invented.

**No destination.** `trip_progress`, `trip_eta`, `weather_destination` with no destination → error `no_trip` →
scripted `no_trip` line (e.g. "There's no trip set. Where would you like to go?"). `weather_here` and
`local_time` work without a trip.

**Time and advance.**
- Tests and benchmarks: a **fixed simulated clock** (default 14:30). The default state has **no destination**,
  as today (existing scenarios and their `destination: null` expectations still hold); trip scenarios set the
  destination and the position through `initial_state`. The position is stored as a km mark along the route
  (`trip_km_done`); waypoint and road are derived from it. Same answers every run. _(Builder's call.)_
- `navigate_to` starts a new trip: the current place becomes the start, `km_done = 0`, and the distance comes
  from the place table (or the default distance for an unknown place). _(Builder's call.)_
- Demo (`ova serve` only, opt-in in config): the system clock, and the position advances at the fixed speed from
  the moment `navigate_to` sets the destination (or from session start on the default route). Reaching the
  destination ends the trip.

### 5.9 Prompt and fences

- The scope rule in `prompt.py` and the `out_of_scope` line include time, the trip and the weather on the route.
  Weather elsewhere or on other days stays out of scope ("weather in Paris tomorrow" is a near-miss scenario).
- Few-shot examples: the first example uses a gated function (`set_fan`); switch it to a non-gated one, and add
  one trip example and one correction example. The prompt does **not** teach the model to ask for confirmation
  (code does it).

## 6. Test sets and scoring

**Schema** (`ova.bench.scenarios`):
- `expect.pending`: `{name, args}` or `none` — the gated call held after this turn. `call` keeps meaning
  "executed this turn", so a proposal turn has `call: none` and an unchanged `state`.
- Validator rule: a turn expecting an executed gated call must follow a turn expecting the same `pending`.
- New category tags: `confirm_yes`, `confirm_no`, `confirm_correction`, `confirm_topic`, `confirm_barge_in`,
  `info`.

**Scorer** (`ova score`): a `pending` criterion; per-tag table as today; a yes-recall line (yes turns recognised
/ yes turns) and a per-field table for `get_vehicle_status` fields (which field was expected vs called).

Function-call accuracy is reported two ways _(builder's call)_:
- **model call accuracy** (the headline, the model's skill): on every turn where the model chooses, the right
  function and arguments, counting a correct `pending` on a proposal turn as a correct call. LLM-free answer turns
  (recognised yes/no) are **excluded** from this rate, so they cannot inflate it.
- **end-to-end action accuracy**: per gated request, the right action actually executed after the yes (includes
  ASR and yes recognition).

**Suite changes (EN)** — about 26 of 63 scenarios use a gated call:
- Single-request tool scenarios with gated calls become two turns (request → pending; "Yes." → executed).
- Memory and multi-step scenarios are rewritten to use mostly non-gated functions, keeping one gated preference
  case per memory distance, so `recall_from` distances stay simple.
- New: ~12 confirmation scenarios (yes, no, correction, topic change, barge-in during the question, unknown
  contact → who-to-call), ~4 of them dev; ~8 info scenarios (time, progress, ETA, weather here/destination, no
  trip, out-of-scope weather), ~3 of them dev. The suite becomes ~80 scenarios (author's OK, 2026-12-03).
- `scenarios/smoke.yaml` is updated so the smoke run still passes.

**Italian set:** the 4 gated scenarios get an Italian "Sì." turn; +2 scenarios (a no, an info question).

**Recordings:** "Yes." / "No." style turns and trip/weather/time utterances are added to
`testsets/asr/script-en.yaml` (and a few to `script-it.yaml`); `script-e2e.yaml` is regenerated (`en-tool-06`
and `en-tool-09` are gated, so their yes turns are recorded too).

**Latency reporting:** turns are reported in three classes, separately: model text first, scripted proposal
first, and LLM-free confirmation turns (yes/no). Plus a derived "request-to-action" **system** time on confirmed
actions: proposal-turn time to first audio + the yes turn's voice-to-voice time. It excludes the time the driver
spends hearing the question and reacting, and the report says so; the runner does not model a reaction delay.
_(Builder's call.)_ The M1 smoke numbers and the M2 dev check
(call 53/57) are not comparable with runs after this change; the reports say so.

## 7. Risks and how the dev split shows them

| Risk | Signal |
|---|---|
| A lone "Yes." missed by the VAD in audio mode | `no_turn` / `ignored_during_agent` on answer turns |
| Ways of saying yes outside the list | yes-recall; misses become normal turns (safe, but annoying) |
| "No, 21" losing its referent | `pending` accuracy on `confirm_correction` |
| Wrong field among nine `get_vehicle_status` fields | per-field confusion table; fallback is a ninth function |
| Pass 2 inventing or reciting values | `mentions_any`, spoken length |

## 8. Amendments to the main spec (applied with the implementation)

- **Section 2:** status values include simulated time, trip and weather; climate and call actions are confirmed
  by the driver before they run.
- **Section 5.2:** gated calls execute on a later turn after a recognised yes; pending confirmations are
  session-only (not SQLite "pending tasks"); templated scripted lines are synthesised at run time, not
  pre-rendered.
- **Section 7:** ~80 EN scenarios, with the new categories.
- **Section 8:** function-call accuracy for gated calls is per request across two turns; latency reported in the
  three classes plus request-to-action.
- **Section 13 / M5:** fine-tune data must match the stored-history format of proposal and answer turns.

## 9. Order of work

Inserted into M2 before Task 10 (review, recordings, freeze): implementation (gating, answer turn, interruption
handling, trip/weather/time, scripted lines, prompt), then the schema/scorer changes, then the suite and script
updates, then a dev-split check run. The author's review of `scenarios/` and the recordings wait until the suite
is updated; the review of persona, fences wording and the TTS held-out set can go ahead now.

## 10. Left to the builder

- How filler words and punctuation are normalised before yes/no matching; the exact yes/no lists (author
  reviews them with the fences).
- The mechanism that keeps a short answer during the question (5.4).
- File and module names for the route/weather config and the pending holder.
- Road names, place distances and weather tables (real places and roads on the route, amended 2026-12-04).
- Exact trace field names beyond `pending_call` and `confirmation`.
