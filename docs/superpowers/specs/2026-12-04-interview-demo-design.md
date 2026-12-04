# Interview demo: live view and results page — design

_Status: approved by the author (2026-12-04). Reviewed by a builder check; its five questions are settled below as the agent's calls (marked "agent's call" in the list at the end)._

## Intent

The author wants to try the agent and see how it behaves: what it answers, which models run, how fast each stage is, and the metrics that matter. Two uses, one tool:

- **Live, in front of an interviewer:** speak (or type) to the agent and watch, turn by turn, where the time goes and what the agent did.
- **For the author's own study:** look at the saved benchmark runs (latency per stage, accuracy per category, CPU against iGPU) to understand the numbers well enough to explain them.

Success: in an interview the author can run a short conversation, point at a per-turn timeline and the session's p50/p95, name every model and the hardware, and open the results page to compare runs. Everything stays on 127.0.0.1.

## Goals

1. Extend the existing localhost demo (`ova serve`), not a second app.
2. Live page: system panel, per-turn stage timeline, session p50/p95, LLM tokens and tokens/s, vehicle and trip state, text input, ready-made scenarios one click away, a glossary of the metrics.
3. Results page (`/results`): the saved runs under `results/raw/` and `results/*/traces/`, their latency tables, their dev-split scores, and two runs side by side.

## Non-goals

- Switching backend or model while running (author's decision, 2026-12-04): the config is chosen at start with `--config`; CPU against iGPU is shown from saved runs on the results page.
- New models, downloads, or network access of any kind.
- Scoring test-split scenarios: the results page shows dev-split scores only, as `ova score` does without `--allow-test`.
- A polished public website; this is a local tool.

## Anti-goals

- Anything that loads from outside 127.0.0.1 (CDN fonts, chart libraries): the `default-src 'self'` CSP stays.
- Numbers on screen that do not come from traces or `run.json` (no invented or smoothed values).
- Changing the frozen test sets or the benchmark's behaviour (adding metadata to `run.json` is not a behaviour change).

## Constraints

- Hard rules in `CLAUDE.md` (offline runtime, no Docker, no employer material, English repository content).
- One client at a time (the single llama-server); the busy close code stays.
- Plain HTML/CSS/JS in `src/ova/server/static/`, no build step, no new Python dependency (psutil is already there).
- The Host-header and Origin checks of `ova.server.app` apply to every new route.

## Approaches considered

1. **Extend the local demo** (chosen by the author): one server, everything offline; charts drawn as inline SVG by hand.
2. Results as a dashboard published to an online artifact service, live demo local: quicker and prettier, but private data leaves the machine and the "offline" story breaks.
3. A Jupyter notebook for results: good for study, poor to show, a second tool to open.

## Design

### Server

- `GET /api/info` grows into the system panel's source: `config_id`, `backend_label`, the models (asset name, file, licence, from `ova.bench.runinfo.model_files`), host (`host_info`: CPU, GPU, RAM, OS), software versions (`software_info`), llama.cpp tag (`llama_info`), key settings (VAD end-of-turn silence, LLM ctx / temperature / max tokens, n_gpu_layers), and the engines' load time. Computed once at start.
- `GET /api/resources`: CPU % and RSS of this process and of llama-server (psutil, by the server's PID or name), polled by the page every 2 s while it is open. GPU use is not readable portably on Windows: shown as "not measured".
- WebSocket, new client messages:
  - `{"type":"text","text":"..."}` → `Session.inject_text` (same path as the benchmark's text mode; length-capped, ignored while a turn runs).
  - `{"type":"scenario","id":"..."}` → start a fresh session state for the scenario (vehicle from its `initial_state`, new memory session) with a **fixed** trip (`Trip(live=False)`, as in the benchmark), so trip answers match the benchmark's; free conversation keeps the config's live trip, and the live trip comes back with the next free turn after the scenario. Its user turns are injected one after the other; the next turn waits until the previous turn is idle (`Session.wait_idle`) **and** the browser has finished playing (`playback: false`), as a driver would. A yes / no answer turn goes the same way. `{"type":"scenario_stop"}` stops after the current turn.
- WebSocket, richer server events:
  - `metrics` adds the turn's stage offsets (event name → ms from the turn's origin, for the timeline), LLM values (`llm_passes`, prompt / generated tokens and prefill / decode tokens/s per pass), `tool_name`, `tool_ok`, the turn class (model text / scripted line, from `ova.bench.report.turn_class`) and `mode` (voice / text).
  - `vehicle_state` after each turn (the `VehicleState` fields, including the trip: destination, km done / left, clock) so the page shows the effect of a call.
- `GET /api/scenarios`: the dev-split scenarios of `scenarios/suite-en.yaml` plus `scenarios/smoke.yaml`, id, tags and first user line. Not offered: test-split scenarios, and scenarios with a turn marked `interrupt: true` (barge-in is shown live by speaking over the agent).
- Results:
  - `GET /api/runs`: every run directory with a `traces.jsonl` and `run.json` at `results/raw/<group>/<run>/` and `results/<report>/traces/<run>/`: id (`<group or report>/<run>`), config, backend label, mode, repeats, date, completed, n turns. A run present both in `results/raw/` and committed under `results/<report>/traces/` is listed once, from the committed copy. Groups and folders whose name ends in `-discarded` are not listed.
  - `GET /api/runs/{id}`: per-stage latency (p50, p95, n) computed with the same code as `ova report` (refactor its table builder to return data, keep the Markdown output identical), the turn-class split, cold start / engine load / peak RSS from `run.json`, and the dev-split score summary (`ova.bench.score.score_traces` against the run's `scenarios_file`, dev turns only): call accuracy, end-to-end action accuracy, refusal precision / recall, yes / no recognition, per-category rates. **A run is scored only if the files it ran with are today's files**: the benchmark starts writing the sha256 of its scenarios file and fences file into `run.json` (`inputs: {scenarios_sha256, fences_sha256}`), and the page scores a run only when both match the current files; otherwise it shows latency only and "not scored: scenarios or fences changed since this run" (every run before this change, since their expectations or yes / no lists have changed: re-scoring C9 against today's suite gives 0.85, not the 0.89 it scored). After the build, a fresh dev text run gives the page a scored run. Run ids are validated against the listed directories (no path from the client reaches the filesystem).

### Live page (`/`)

Top to bottom:

1. **Header**: AI-voice badge (as today), connection status, backend label.
2. **System panel** (collapsible): models with role, file, quantisation, licence; CPU / GPU / RAM; llama.cpp tag; key settings; live CPU % and RSS of the agent and of llama-server.
3. **Conversation**: transcript, partials, tool calls, pending confirmations (as today) plus a text box with Send, and a scenario picker with Run / Stop.
4. **Vehicle and trip**: a compact card with the state after the last turn; changed fields highlighted.
5. **Turn timeline**: one horizontal bar per turn, segments for end-of-turn wait (voice), ASR, glue before the LLM, LLM to first token, tool, second LLM pass, splitter wait, TTS first audio; the total is TTFA (and ≈ voice-to-voice for voice turns, as today). Hover shows the ms of each segment; the turn's tokens and tokens/s under the bar.
6. **Session summary**: p50 / p95 / n of TTFA, ≈ v2v, ASR, LLM TTFT, TTS first audio, decode tokens/s, split by voice and text turns, and by model text against scripted line (the scripted lines skip the LLM, which would otherwise flatter the medians).
7. **Glossary**: one line per metric (what it measures, from which event to which) and per accuracy measure, written for explaining in an interview.

### Results page (`/results`)

- Run list (table: name, date, backend, mode, repeats, turns, completed); pick one or two.
- One run: latency table and a horizontal bar chart of the stage p50s, one bar per stage and one for TTFA, **not stacked** (stage medians do not add up to the TTFA median, and some stages overlap or are skipped by scripted turns); cold start, engine load, peak RSS; score summary with per-category bars. The only stacked view is the live page's per-turn timeline, whose segments are measured offsets within one turn and add up exactly.
- Two runs: the same tables with the two columns side by side and the difference, e.g. CPU against iGPU from M1, or C9 against the Lake Garda check.
- Every number links back to its source run directory name; the dev-split label is shown on every score.

### Charts

Inline SVG built by a small JS helper (bars, stacked bars); colours and marks follow the dataviz skill's palette and rules; readable in light and dark.

## Testing

- Server (pytest, no models): the new routes with a stub `DepsFactory` (as the existing app tests do): `/api/info` fields, `/api/runs` listing from a temporary results tree, `/api/runs/{id}` numbers on a hand-made traces file, rejected unknown run ids, Host/Origin checks on the new routes, text and scenario messages reaching the session (fake session), `metrics` and `vehicle_state` events' fields.
- `ova report` output unchanged after the refactor (existing tests plus a golden comparison on a saved run).
- Real models: `scripts/e2e_ws_check.py` extended to send a text turn and a scenario and check the events; a manual browser check of both pages.

## Left to the builder

Layout and styling details, the exact SVG helper, the resource polling interval within 1–5 s, how the scenario picker groups scenarios.

## Calls made by the agent (for the author to check)

1. Old runs are not scored on the results page (their scenarios / fences changed); latency only. New runs record the input files' sha256 so they can be scored.
2. Scenarios in the live demo use a fixed trip, like the benchmark; free conversation keeps the live trip.
3. Results page: stage medians as separate bars, not stacked.
4. Run list: committed copy wins over its `results/raw/` duplicate; `-discarded` runs hidden.
5. Scenario turns wait for the browser to finish playing; scenarios with simulated interruptions are not in the picker.
