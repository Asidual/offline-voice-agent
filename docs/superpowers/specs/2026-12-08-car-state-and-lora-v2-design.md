# Car state questions and LoRA v2 (design, 2026-12-08)

## Intent

The author's live sessions (2026-12-08, sessions 2–4) show two kinds of failure.

- **A design gap.** `get_vehicle_status` has no field for the cabin temperature, the fan, what is playing or the speed,
  and the prompt carries no car state. The grammar forces the model to pick a valid field, so it picks the nearest:
  "How is the status of the fan?" read `tire_pressure_ok`; "Is there music playing?" got "I don't know" while music
  played; "Tell me the speed" read `trip_progress`.
- **Model errors** that no code rule fixes: trip questions answered without a call ("Reggio Emilia" mid-trip, "on
  your way to Salò" from a waypoint in the history); "remember it" answered "I have noted …" with no fact saved;
  invented names and places ("Maria Okafor", "Marco Moreno", "Siena" for "I want to go on"); a reply copied from the
  history; "save it in my preferences" not understood.

The author wants both fixed: the gap in code first, then a second fine-tune (LoRA v2) whose data targets the model
errors and the new fields. Everything is tracked in `docs/STATUS.md` and the local interview notes at every step.

## Goals

1. `get_vehicle_status` answers the cabin climate, the media and the speed (phase 1), measured on dev before any
   training, with the GGUF in use and LoRA v1.
2. LoRA v2 trained on the v1 dialogues plus new dialogues aimed at the live errors and the new fields (phase 2).
3. v2 replaces v1 in the demo only if it meets the acceptance rule below and the author agrees after a live session.

## Non-goals

- No car state in the prompt (approach B below).
- No new run of the frozen test split (author's choice A, 2026-12-08). The README keeps v1's test numbers; if v2
  becomes the demo model, the README says so and that the test numbers are v1's.
- No new models, downloads or training hyperparameter search.

## Anti-goals

- v2 better on the live errors but worse on the dev split beyond noise.
- Training examples whose prompt differs from what the runtime sends (every example must carry the current prompt).
- The writer seeing `scenarios/` or `testsets/` (unchanged rule from the v1 design).

## Constraints

- Frozen files untouched: `scenarios/suite-en.yaml`, `scenarios/suite-it.yaml`, `testsets/`, and `ova freeze --check`
  stays green.
- Models: only those already on the spec's confirmed list and on disk: the Qwen3-1.7B base (training), the writer
  (Qwen3.5-35B-A3B Q4_K_M), the judge (Granite 4.0 H Small Q4_K_M). Training locally with ROCm as for v1.
- The runtime stays offline; benchmark configs keep `confirm_navigation: false`.
- The machine is busy for hours during generation and training; the demo cannot run meanwhile.

## Approaches

- **A. New grouped status fields (chosen by the author).** Same shape as fuel or weather questions: a call, then an
  answer (a second model pass, about 150–250 ms more). Small prompt change; works with v1 too; measurable alone.
- B. A one-line car state at the end of every user message ("Car now: 22 °C, fan 1, …"): one pass, faster, but ~25
  tokens per turn, a prompt change on every turn (benchmark numbers move everywhere) and unseen by v1. Possible later
  if those answers' latency matters.

For phase 2 there is one sensible way: reuse the v1 pipeline (`python -m ova.finetune generate|judge|build`,
`scripts/train_lora.py`, GGUF export as for v1) with new writer features. Evaluation: choice A (dev split and live-dev
scenarios only).

## Design

### Phase 1: the new fields

Three fields join `STATUS_FIELDS`:

| field | result | when |
|---|---|---|
| `climate` | `{"temperature_c": 22, "fan_level": 1}` | always |
| `media` | `{"media_query": "music", "media_state": "playing", "volume": 5}` (`media_query` null when nothing was asked) | always |
| `speed_kmh` | `{"speed_kmh": 70}`: the trip's configured speed (70 on the demo route) while a trip is under way, 0 when the trip has arrived or there is no trip object at all | always (never `no_trip`, never `unavailable`) |

- Each field gets a one-line `STATUS_HELP` entry for the prompt, in the style of the existing ones.
- Routing: today a field outside `TRIP_STATUS_FIELDS` is answered from `VehicleState` alone (`vehicle.py`), and trip
  fields go to the trip (which returns `unavailable` when there is no trip object). `climate` and `media` read
  `VehicleState`; `speed_kmh` needs the trip's configured speed, so it gets its own path through the trip, with 0 when
  there is no trip object instead of `unavailable`. `TRIP_STATUS_FIELDS` is defined today as a slice of
  `STATUS_FIELDS` (`[4:]`): build it by name so appending fields cannot change it.
- `tests/agent/test_vehicle.py` (`test_every_spec_is_executable_and_status_fields_exist`) requires every non-trip
  field to be a `VehicleState` attribute: update it to allow the grouped fields and `speed_kmh`.
- The fine-tune writer explains result keys from a hard-coded list (`RESULT_KEYS` in `src/ova/finetune/writer.py`):
  add `temperature_c`, `fan_level`, `media_query`, `media_state`, `volume`, `speed_kmh`.
- The grammar's field enum, the prompt's function list and the fine-tune world all read `FUNCTIONS`/`STATUS_FIELDS`,
  so they follow.
- Record-off redaction: `media_query` is a free string the user said; results of `get_vehicle_status` that carry it
  must be blanked with Record off like other tool results (check `ova.server.recorder.redact`).
- Dev scenarios: `scenarios/live-dev.yaml` (dev, not frozen) gains the author's live sessions 2–4 as scenarios, ASR
  transcripts word for word, turns from sessions with Record on only, expectations only where the right outcome is
  clear, including the fan, media and speed questions (expected field) and the trip questions (expected
  `trip_progress`/`trip_eta` call). Session 1's "Do you know the speed?" changes from "says it cannot read the speed"
  to an expected `speed_kmh` call; every "before" and "after" number is computed on the updated file, so "before"
  shows the gap.
- **Measurement (dev only):** `suite-en` dev split and `live-dev`, text mode, 3 repeats, with the GGUF in use
  (`configs/bench/strix-igpu.yaml`) and v1 (`configs/finetune/ft-v1.yaml`), before and after the change. Accept phase 1
  when dev model call accuracy drops by no more than 2 of 198 for either model and the new-field turns of live-dev
  call the expected field in most repeats with v1. Report the table in `docs/STATUS.md`.
- If phase 1 misses its rule: a dev drop beyond 2 calls gets one rework of the `STATUS_HELP` wording and a re-run;
  if it still drops, stop and bring the numbers to the author. v1 not calling the new fields does not block phase 2
  (that is what v2's data teaches), but it is reported.

### Phase 2: LoRA v2

**Data.**

- Dialogues are generated and replayed with the benchmark's history budget (1024 tokens, as for v1 and as the
  acceptance runs use; a model trained on longer histories also sees the demo's 256-token ones as a shorter case),
  i.e. with a fine-tune config, never `configs/default.yaml`.
- The v1 dialogues (411 kept) are replayed through the current code so their examples carry the current prompt (new
  fields, new lines). Dialogues whose replay no longer passes the deterministic checks are dropped and counted.
- New dialogues, about as many as v1 kept (~400 after filters), from new writer features in
  `src/ova/finetune/plan.py`:
  - **car_state:** questions about the cabin temperature, the fan, what is playing, the volume, the speed →
    `get_vehicle_status` with `climate`, `media` or `speed_kmh`.
  - **trip_always_calls:** "where are we", "where are we going", "how far now" → `trip_progress`/`trip_eta` every
    time, even when the history holds an older answer; after arrival the call returns `no_trip` and the reply says
    there is no destination.
  - **remember_honest:** the reply says something was saved only when `remember` is set; "save it in my
    preferences", "remember it", "note that I like …" set `remember`.
  - **no_invented_names:** a call uses the name or place the driver said, never a new one; a vague target
    ("someone", "go on", "there") gets one short question and no call.
  - **fresh_reply:** after a tool error, a refusal or a cancelled request, the next request gets its own answer,
    not a copy of the previous reply.
  - The existing features stay, with weights shifted towards the new ones (exact mix: builder's call, recorded in
    the run's stats).
- Same judge and checks as v1. Near-duplicate removal covers `scenarios/live-dev.yaml` as well as the suites (today it
  reads only `scenarios/suite-*.yaml`), and the feature texts describe the behaviour without quoting the live lines,
  so a better `live-dev` score is not memorisation.

**Training.** From the base model (not on top of v1), same settings as v1 (LoRA r16 / alpha 32 on every linear
layer, 2 epochs), so the comparison changes only the data. Exported as v1 (with the importance matrix, tied
`lm_head` handled as for v1) into `models/llm/ft/<run>/`, recorded in `docs/ASSETS.md` and `models/manifest.yaml`
like v1. Run overnight.

**Acceptance rule (my call, for the author to confirm).** On `suite-en` dev (text, 3 repeats) and `live-dev`, v1 and
v2 both run on the final code and files (after phase 1 and the new `live-dev` scenarios; v1's older 195/198 is not the
baseline):

- dev model call accuracy at least v1's minus 2, refusals and state checks not lower than v1;
- `live-dev` criteria met strictly higher than v1;
- TTFA p50 for model-text turns within +10 % of v1.

If it passes, a new config (`configs/finetune/ft-v2.yaml`) and a live session by the author; `configs/default.yaml`
switches to v2 only with the author's yes.

### Tracking

At every step: `docs/STATUS.md` (done / next / numbers), the local `docs/interview-prep.md` (chronology row and new or
updated questions), `docs/SETUP.md` if a command changes, `docs/ASSETS.md` for the v2 GGUF.

## Not in scope after the builder check

- Holding navigation for a yes in the training dialogues: the training world and the benchmarks never hold
  `navigate_to`, so it could not be scored on dev; the model's output for a navigation request is the same either way
  (the code asks the question).

## Left to the builder

The exact `STATUS_HELP` wording; the feature weights; how replayed v1 dialogues and new ones are combined in one
build; the live-dev expectations per turn (following the existing file's rules).
