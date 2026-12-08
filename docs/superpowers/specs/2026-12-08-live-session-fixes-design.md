# Live-session fixes — short design

Status: approved by the author (2026-12-08, "Si vai" to items 1 + 2 + the small items of the first live-session analysis).

## Why

The author's first live session with the cockpit (2026-12-08, 19 turns, `data/sessions/20261208-112328/`) showed:

1. **A held call dropped in silence.** "Twenty one, please." → the agent held `set_temperature 21` and asked "Shall I go ahead?"; the next utterance was "Okay, could you please tell me what is the speed?" — not a whole-utterance yes, so the held call was dropped (by design) without a word or a mark on screen. The author believed the temperature had changed; the Climate tile correctly stayed at 20.
2. **The history keeps an early mistake alive.** The model invented a destination ("Reggio Emilia") on turn 2 instead of calling `get_vehicle_status trip_progress`, then repeated it when asked the demo story's own question ("When do we get to Riva del Garda?"); "I cannot turn off the fan" came three times in a row. The history had grown to 18 turns (budget 1024 tokens).
3. **A latent latency cost.** History trimming is a sliding window: once the budget is full, every turn drops the oldest turn, so the prompt prefix changes every turn and llama-server re-processes the whole history (up to ~1000 tokens) — about a second more before the first token in a long session.
4. `eot_delay_ms` and `v2v_ms` are always empty in a live session (they need a known end of speech: bench only).

## Goals

- A dropped held call is never silent: the driver hears it and the screen shows it.
- The live demo's history stops amplifying early mistakes, and a long session keeps the prompt cache warm.
- The session's failures become dev scenarios, so this and later changes (LoRA v2) are measured on them.

## Non-goals

- No change to what counts as a yes (whole-utterance match stays: "Okay, <new request>" is not consent).
- No new vehicle function (the speed field needs a new prompt, so it waits for LoRA v2).
- No fine-tuning, no new model, no change to the frozen test sets; the test split is not run.

## Approaches considered

- **Dropped call:** (A, chosen) say a short line *after* the turn's own reply and mark it on screen; (B) prefix the line before the reply — rejected: it would make the first audio a scripted line and fake the latency numbers; (C) visual only — rejected: in a car the driver does not look at the screen, which is exactly how the author missed it.
- **History:** (A, chosen) evict in blocks: when the history would pass the budget, drop the oldest turns until it is at most half the budget, then keep that start until the next overflow — the prefix stays identical between overflows, so the cache hits; plus a smaller budget for the live demo, chosen by measurement; (B) only a smaller budget — rejected: still a sliding window, still a cache miss every turn once full; (C) clear the history after a refusal — rejected: guesswork about which turn was wrong.

## Design

**Dropped held call (server).** Where `_converse` drops a pending (both paths: a rules hit, and an answer that is neither yes nor no), it emits `answer {answer: "dropped", call}` (with `turn_id`, `t_ms`, like the other turn events) before the model runs. After the turn's own reply is queued, the agent says one line from `confirm.lines` in `configs/fences.yaml`:

| key | line |
|---|---|
| `dropped_temperature` | "I haven't changed the temperature." |
| `dropped_fan` | "I haven't changed the fan." |
| `dropped_fan_off` | "I haven't turned the fan off." |
| `dropped_call` | "I haven't called {name}." |

The line is skipped when the turn left a new pending or asked "Who should I call?" (a question must stay the last thing said; the screen still shows the drop). A barge-in while the turn still runs cancels it before the line is queued; a barge-in during playback cuts the queued line with `stop_audio` (the trace and the stored `say` still hold it). On a turn with no drop, a model sentence that matches a dropped line (copied from the history) is not spoken or stored (`suppressed_dropped_copy`). It is spoken after the reply, so first-audio and first-sentence timings are unchanged; the trace records `dropped_line: true` and `spoken_text` includes it. Bench runs behave the same.

**Dropped held call (cockpit).** While a call is held, the Climate tile shows what is waiting (`→ 21 °C · waiting for yes`, `fan → 1 · waiting for yes`, `fan off · waiting for yes`) in the held style; on `answer: dropped` the Action panel reads "Dropped by code: no yes heard", the timeline's action lane says "dropped by code", and a notice says e.g. "Temperature not changed: no yes heard." The engineering page must not break on the new value.

**History.** `Memory` keeps a per-session start index. History = turns from the start, oldest first; if their tokens exceed `history_budget_tokens`, the start moves forward, dropping the oldest turns, until the total is at most half the budget. The start never moves back. The live configs' budget is chosen by measurement on dev (below) among 1024, 512 and 256; the bench configs keep 1024 (their scenarios never reach it, and published numbers stay comparable).

**Dev scenarios from the session.** `scenarios/live-dev.yaml` (split `dev`, tag `live`, not frozen): the session's 19 user turns as one scenario, word for word as the ASR heard them (including its errors, since that is what the model got), with expectations only where the right outcome is clear (trip progress, held 21, drop after the speed question, fan on and off held, arrival time twice, video refused, held 22).

**Measurement.** Text mode, 3 repeats, dev only: `live-dev.yaml` and the dev split of `suite-en.yaml` / `suite-it.yaml`, with budgets 1024 (sliding, today), 1024 / 512 / 256 (blocks). Report per budget: `live-dev` expectation score, dev suite score (must not drop), prompt tokens and `llm_ttft_ms` per turn on the long scenario. Choose the smallest budget whose `live-dev` score is the best and whose dev score is unchanged; a tie keeps the larger budget.

**Small.** Drop `eot_delay_ms` and `v2v_ms` from the default `configs/session_metrics.yaml` (they stay in the catalogue).

## Left to the builder

The speaker mechanism used to queue the dropped line after the reply; the exact tile markup and styles (within the palette: held = amber dashed); how `live-dev.yaml` expresses each expectation with the existing scenario schema (`ova validate-scenarios` must pass).
