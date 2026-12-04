# Interview demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the localhost demo (`ova serve`) with a live view (system panel, per-turn stage timeline, session p50/p95, tokens/s, vehicle and trip state, text input, dev scenarios on a click, glossary) and a `/results` page over the saved benchmark runs.

**Architecture:** Server side, the existing FastAPI app gains JSON routes (`/api/info` extended, `/api/resources`, `/api/scenarios`, `/api/runs`, `/api/runs/{id}`) and a per-connection controller (`ova.server.demo.DemoConnection`) that owns the current `Session` and runs typed turns and scenarios. `ova.bench.report` and `ova.bench.score` are refactored so their numbers come out as data (Markdown unchanged) and the results page reuses them. Client side, plain HTML/JS/CSS in `src/ova/server/static/`, charts as inline SVG.

**Tech Stack:** Python 3.12, FastAPI/Starlette, psutil, numpy; plain browser JS (no build, no libraries).

**Spec:** `docs/superpowers/specs/2026-12-04-interview-demo-design.md`

## Global Constraints

- Runtime is offline: the only network connections at runtime go to `127.0.0.1`; nothing loads from elsewhere; the `default-src 'self'` CSP and the Host / Origin checks of `ova.server.app` apply to every new route and page.
- No new Python dependency, no JS library, no build step.
- One client at a time (busy close code 1013 stays).
- Do not change the frozen test sets or the benchmark's behaviour; adding `inputs` to `run.json` is metadata only.
- Results page: scores for dev-split (non-test) turns only, and only for runs whose input files match today's; numbers only from traces / `run.json`.
- Backend chosen at start (`--config`); no live switching.
- Repository content in English; Conventional Commits ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; commit only with the author's OK, never push (the author's OK for this plan's commits is given when they approve execution).
- `docs/STATUS.md` updated in the commit that finishes each task.

## Review Focus

1. A scenario started while a voice or typed turn is running, or a second scenario while one runs: the request is refused with a notice, nothing overlaps (Task 6 test `test_scenario_refused_while_busy`).
2. The browser never reports `playback: false` (tab muted, player stuck): the scenario still advances after the 60 s cap instead of hanging (Task 6 test `test_scenario_advances_when_playback_never_ends`).
3. A malformed or hostile run id (`../`, absolute path, unknown) on `/api/runs/{id}`: 404, no filesystem access outside the listed runs (Task 3 test `test_run_detail_rejects_unlisted_ids`).
4. A run directory with a truncated `traces.jsonl` line or a broken `run.json` (an aborted run): listed with what is readable, detail shows latency of the readable lines, no 500 (Task 3 test `test_broken_run_files_do_not_break_the_page`).
5. Microphone denied or absent: the page still connects in text-only mode and typed turns and scenarios work (Task 7 manual check, step "text-only").

---

### Task 1: The benchmark records its input files' sha256

**Files:**
- Modify: `src/ova/bench/runner.py` (`run_bench`, the `info` dict)
- Test: `tests/bench/test_runner.py`

**Interfaces:**
- Produces: `run.json` key `inputs = {"scenarios": {"path": <rel path>, "sha256": <hex>}, "fences": {"path": <rel path>, "sha256": <hex>}}` (paths via `runinfo.rel`, hashes via `runinfo.sha256_file`; fences = `cfg.fences_path`).

- [ ] **Step 1: Write the failing test** `test_run_json_records_input_hashes`: run the existing fake-engine benchmark fixture used by the other `test_runner.py` tests (text mode, 1 repeat); assert `info["inputs"]["scenarios"] == {"path": rel(scenarios_path), "sha256": sha256_file(scenarios_path)}` and the same for fences with `cfg.fences_path`.
- [ ] **Step 2: Run** `uv run pytest tests/bench/test_runner.py::test_run_json_records_input_hashes -q` — Expected: FAIL (`KeyError: 'inputs'`).
- [ ] **Step 3: Implement** — add `"inputs"` to `info` right after `"scenarios_file"`.
- [ ] **Step 4: Run** `uv run pytest tests/bench -q` — Expected: all pass.
- [ ] **Step 5: Commit** — `feat(bench): record the scenarios and fences sha256 in run.json` (+ STATUS line).

---

### Task 2: Report and score numbers as data (Markdown unchanged)

**Files:**
- Modify: `src/ova/bench/report.py`, `src/ova/bench/score.py`
- Create: `tests/bench/golden/report-m1.md`, `tests/bench/golden/score.md`
- Test: `tests/bench/test_report.py`, `tests/bench/test_score.py`

**Interfaces:**
- Produces:
  - `report.latency_stats(traces: list[dict], mode: str) -> dict` with keys `rows: dict[str, {"p50": float|None, "p95": float|None, "n": int}]` (every name of `LATENCY_ROWS`, `VALUE_ROWS`, `P50_ONLY_ROWS`, in that order; `p95` None for `P50_ONLY_ROWS`), `classes: dict[TurnClass, {"ttfa_p50","ttfa_p95","v2v_p50","v2v_p95": float|None, "n": int}]` (only classes present), `turns: int`, `measured: int`, `excluded: dict[str, int]`, `request_to_action: {"p50": float|None, "p95": float|None, "n": int}`, `filler: int`, `fenced: int`, `silent: int`. Warm-up turns excluded, the same rules as `_table` today (filler turns out of `splitter_wait_ms`).
  - `score.score_summary(scores: list[TurnScore]) -> dict[str, dict]` keyed by split (`"dev"`, `"test"`, `"none"`), each: `criteria: {c: {"pass": int, "n": int}}`, `refusals: {"turns","tp","given","expected","wrong_kind": int} | None`, `model_call: {"pass","n"}`, `e2e: {"pass","n"} | None`, `yes: {"pass","n"}`, `no: {"pass","n"}`, `proposal_missing: int`, `status_fields: list[{"field": str, "n": int, "right": int, "most_common_other": str|None}]`, `judge_pending: int`, `tags: {tag: {"call": [pass, n] | None, "state": [pass, n] | None}}`.
  - `_table` and `_split_section` / `_confirmation_lines` render from these; `build_report` / `build_score_report` output byte-identical.

- [ ] **Step 1: Freeze today's output as golden files (before touching the code).** `report-m1.md` = `build_report(sorted(Path("results/2026-12-m1-strix-halo/traces").glob("*/traces.jsonl")))`. `score.md` = `build_score_report` over the union of the scores built in `test_score.py`'s `test_refusal_precision_recall_in_report`, `test_report_tables_per_split_and_tag`, `test_yes_recognised_line` and `test_status_field_table` (move their scenario / trace construction into a module-level helper `golden_scores()` so the golden test and those tests share it).
- [ ] **Step 2: Write the tests**
  - `test_report_matches_golden`: `build_report(...)` on the M1 traces == `report-m1.md`.
  - `test_score_report_matches_golden`: `build_score_report(golden_scores())` == `score.md`.
  - `test_latency_stats_values`: on two hand-made text traces (one model-text turn with `ttfa_ms` 500, one with 700, both `llm_decode_tps` 90/100) → `rows["ttfa_ms"] == {"p50": 600.0, "p95": 690.0, "n": 2}`, `rows["llm_decode_tps"]["p95"] is None`, `classes["model_text"]["n"] == 2`.
  - `test_score_summary_values`: on `golden_scores()` the `dev` entry's `model_call`, `yes`, `refusals` equal the numbers printed in `score.md`.
- [ ] **Step 3: Run** `uv run pytest tests/bench/test_report.py tests/bench/test_score.py -q` — Expected: the two golden tests PASS (code unchanged), the two `*_values` tests FAIL (`AttributeError`).
- [ ] **Step 4: Implement** `latency_stats` and `score_summary`; rewrite `_table`, `_class_lines`, `_split_section`, `_confirmation_lines` to format their numbers.
- [ ] **Step 5: Run** `uv run pytest -q` — Expected: all pass, golden tests unchanged.
- [ ] **Step 6: Commit** — `refactor(bench): report and score numbers as data`.

---

### Task 3: Results API

**Files:**
- Create: `src/ova/server/results.py`
- Modify: `src/ova/server/app.py` (`create_app(..., results_root: Path | None = None, repo_root: Path | None = None)`, routes)
- Test: `tests/server/test_results.py`

**Interfaces:**
- Consumes: `report.latency_stats`, `score.score_summary`, `score.score_traces`, `scenarios.load_scenarios`, `Confirm.from_yaml`, `runinfo.sha256_file` (Tasks 1–2).
- Produces:
  - `list_runs(results_root: Path) -> list[dict]`, newest `started` first; each `{"id": "<group or report>/<run>", "source": "committed" | "raw", "config_id", "backend_label", "mode", "repeats", "started", "completed", "measured_turns": int}`. Found at `results_root/raw/<group>/<run>/` and `results_root/<report>/traces/<run>/` (a directory counts if it holds `traces.jsonl` and `run.json`). Names ending in `-discarded` (group, report folder or `traces-discarded`) are skipped. Same `<run>` name in both places → only the committed one.
  - `run_detail(results_root: Path, repo_root: Path, run_id: str) -> dict | None` (None = not a listed id): `{"run": <list entry>, "latency": latency_stats(...), "resources": {"cold_start_s", "engines_load_s", "peak_rss_mb"}, "score": {"status": "scored", "split_note": "test split excluded", "summary": score_summary(...)["dev" and/or "none"]} | {"status": "not_scored", "reason": str}}`.
  - Not-scored reasons (exact strings): `"run.json has no input hashes (run predates them)"`, `"scenarios or fences changed since this run"`, `"scenarios or fences file not found"`.
  - Scoring: `inputs` paths resolved against `repo_root`; both sha256 equal to the current files → `score_traces(non-test traces, scenarios, expected_runs from run.json scenario_ids that are not test-split × range(repeats), Confirm.from_yaml(fences))`.
  - Routes: `GET /api/runs` → `list_runs`; `GET /api/runs/{group}/{run}` → `run_detail` or 404.
  - Unreadable lines in `traces.jsonl` are skipped (counted in `"skipped_lines"` of the detail); an unreadable `run.json` → the run is not listed.
  - `results_root` default in `cli.serve`: `<repo>/results`; `repo_root`: the repository root.

- [ ] **Step 1: Write the tests** (temporary tree built in `tmp_path`, traces from the `test_report.py` helper):
  - `test_list_runs_finds_raw_and_committed_and_dedups`: same run name under `raw/g1/` and `rep/traces/` → one entry, `source == "committed"`, id `rep/<run>`.
  - `test_list_runs_skips_discarded`: `raw/m1-discarded/<run>` and `rep/traces-discarded/<run>` not listed.
  - `test_run_detail_scores_when_inputs_match` (scenario + fences files written in `tmp_path`, `run.json.inputs` with their hashes) → `score.status == "scored"`; then change the scenarios file → `"not_scored"` with the exact reason; drop `inputs` → the "predates" reason.
  - `test_run_detail_excludes_test_split`: a test-split trace does not reach `score_traces` (dev summary n unchanged by it).
  - `test_run_detail_rejects_unlisted_ids`: `../x`, `raw/../../etc`, unknown id → route 404.
  - `test_broken_run_files_do_not_break_the_page`: a truncated last line → detail 200 with `skipped_lines == 1`; invalid `run.json` → not listed, `/api/runs` 200.
  - `test_results_routes_need_a_local_host`: `Host: evil.example` → 400.
- [ ] **Step 2: Run** `uv run pytest tests/server/test_results.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `results.py` and the two routes (run ids matched only against `list_runs` output; never joined to a path from the request).
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass.
- [ ] **Step 5: Commit** — `feat(server): saved benchmark runs and their scores over json`.

---

### Task 4: Richer turn events (timeline, LLM numbers, vehicle state)

**Files:**
- Modify: `src/ova/trace.py` (add `TIMELINE_EVENTS`, `turn_timeline`), `src/ova/pipeline/session.py` (`_finish`)
- Test: `tests/test_trace.py`, `tests/pipeline/test_session.py`, `tests/server/test_ws.py`

**Interfaces:**
- Produces:
  - `TIMELINE_EVENTS = ("vad_end_of_turn", "text_injected", "asr_final", "llm_request", "llm_first_token", "tool_start", "tool_done", "llm_request_pass2", "llm_first_say_char", "first_sentence_ready", "tts_start", "tts_first_audio", "first_audio_out")`.
  - `turn_timeline(trace: dict) -> dict[str, float]`: ms from the origin (`vad_end_of_turn`, else `text_injected`) for every event of `TIMELINE_EVENTS` present, at or after the origin and not after `first_audio_out` (when present); `{}` without an origin.
  - The `metrics` event gains: `"input": "voice" | "text"` (`text_injected` in events → text), `"timeline": turn_timeline(...)`, `"llm": {k: v for k, v in values.items() if k.startswith("llm_")}` (prompt/gen tokens, prefill/decode tps, pass-2 values, idle gap), `"tool": {"name": values["tool_name"], "ok": values["tool_ok"]} | None`, `"turn_class": report.turn_class(values, events)`.
  - A new event right after it: `{"type": "vehicle_state", "state": dataclasses.asdict(deps.vehicle), "trip": <dict> | None}`; `trip` = `{**trip_progress data, **trip_eta data}` from `deps.trip.read(...)` when `destination` is set and both reads are ok, else None. Sent only for turns that reached the agent (same condition as `metrics`).

- [ ] **Step 1: Write the tests**
  - `test_turn_timeline_from_text_origin`: events `text_injected` 0, `llm_request` 3 ms, `llm_first_token` 600 ms, `first_audio_out` 1100 ms, `user_speech_start` −500 ms → `{"text_injected": 0.0, "llm_request": 3.0, "llm_first_token": 600.0, "first_audio_out": 1100.0}`.
  - `test_turn_timeline_without_origin_is_empty`.
  - `test_metrics_event_has_timeline_llm_tool_and_class` (session test with fakes, a `set_volume` turn by `inject_text`): `input == "text"`, `timeline["first_audio_out"] > 0`, `tool == {"name": "set_volume", "ok": True}`, `turn_class == "model_text"`, and `llm` equals the `llm_*` entries of the written trace's `values`.
  - `test_vehicle_state_event_after_metrics`: after the turn `state["volume"] == 7`; with `initial_state` destination Riva del Garda, km done 48 and a fixed trip, `trip["km_left"] == 62` and `trip["eta"] == "15:23"`.
  - Update `test_audio_turn_over_ws`: kinds `["transcript", "tool_call", "say", "metrics", "vehicle_state"]`.
- [ ] **Step 2: Run** `uv run pytest tests/test_trace.py tests/pipeline/test_session.py tests/server/test_ws.py -q` — Expected: the new tests FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass.
- [ ] **Step 5: Commit** — `feat(session): per-turn timeline, llm numbers and vehicle state events`.

---

### Task 5: System panel data and live resources

**Files:**
- Create: `src/ova/server/sysinfo.py`
- Modify: `src/ova/server/app.py` (`create_app(..., system_info: dict | None = None, llm_pid: int | None = None)`, `/api/info`, `/api/resources`), `src/ova/cli.py` (`serve`: build and pass them; time the engines' load)
- Test: `tests/server/test_sysinfo.py`, `tests/server/test_ws.py`

**Interfaces:**
- Consumes: `runinfo.model_files`, `host_info`, `software_info`, `llama_info`.
- Produces:
  - `build_system_info(cfg: AppConfig, llama_command: list[str] | None, llm_startup_s: float | None, engines_load_s: float | None) -> dict`: `config_id`, `backend_label`, `models: [{"role", "file", "asset", "quant", "licence"}]` (roles: `llm.model_path` "LLM", `asr.model_dir` "ASR", `tts.model_dir` "TTS (agent voice)", `vad.model_path` "VAD"; `llm.server_binary` and `tts_user` left out; `quant` = first match of `(?i)(q\d_k_[a-z]+|q\d_\d|q\d_k|f16|bf16|int8)` in the file or asset name, else None), `host` (from `host_info`), `software` (from `software_info`), `llama_cpp: {"tag", "version_output"}`, `settings: {"end_of_turn_silence_ms", "min_speech_ms", "ctx", "temperature", "max_tokens", "n_gpu_layers", "first_token_budget_ms"}`, `llm_startup_s`, `engines_load_s`, `unavailable` (merged dicts).
  - `/api/info` → the existing two keys plus `"system": system_info` (None in tests).
  - `/api/resources` → `{"agent": {"cpu_percent": float, "rss_mb": float}, "llm": {...} | None, "gpu": "not measured"}`; `cpu_percent` = psutil `Process.cpu_percent(None)` ÷ `psutil.cpu_count()` (share of all logical cores), one decimal; `rss_mb` = `memory_info().rss / 2**20`, one decimal; Process objects kept between calls (the first call returns 0.0); `llm` None when `llm_pid` is None or the process is gone.

- [ ] **Step 1: Write the tests**
  - `test_system_info_models_and_quant` (`configs/default.yaml`, `llama_command=None`): roles in order LLM, VAD, ASR, TTS (agent voice); the LLM's `quant == "q4_k_m"`; `"llama_cpp" in unavailable`.
  - `test_api_info_includes_system`: `create_app(..., system_info={"config_id": "x"})` → `/api/info` has `backend_label`, `end_of_turn_silence_ms` and `system == {"config_id": "x"}`.
  - `test_api_resources_shape`: `llm_pid=os.getpid()` → both blocks with float fields; `gpu == "not measured"`; `llm_pid=None` → `llm is None`.
- [ ] **Step 2: Run** `uv run pytest tests/server -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement**; in `serve`: `llm_startup_s` = `llama.start()`'s return, `engines_load_s` = wall time of `Runtime(cfg)`, `llama_command = llama.command()`, `llm_pid = llama.pid`.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass.
- [ ] **Step 5: Commit** — `feat(server): system panel data and live process resources`.

---

### Task 6: Typed turns and scenarios over the WebSocket

**Files:**
- Create: `src/ova/server/demo.py`
- Modify: `src/ova/server/app.py` (`_serve_client` delegates to `DemoConnection`; `create_app(..., scenario_files: list[Path] | None = None)`; `GET /api/scenarios`; protocol docstring), `src/ova/cli.py` (default scenario files)
- Test: `tests/server/test_demo.py`, `tests/server/test_ws.py`

**Interfaces:**
- Consumes: `Session` (`start`, `push_audio`, `set_client_playing`, `inject_text`, `wait_idle`, `close`), `load_scenarios`, `Trip`, `VehicleState`.
- Produces:
  - `demo_scenarios(files: list[Path]) -> dict[str, Scenario]`: scenarios whose `split != "test"` and with no turn `interrupt: true`, in file order; a duplicate id keeps the first (logged). Default files: `scenarios/suite-en.yaml`, `scenarios/smoke.yaml`.
  - `GET /api/scenarios` → `[{"id", "file", "tags", "turns": int, "first_user": str}]`.
  - `class DemoConnection(cfg, deps_factory, sink, trace_writer, scenarios: dict[str, Scenario], playback_grace_s: float = 0.5, playback_cap_s: float = 60.0)` with `async start()` (live session + disclosure), `async push_audio(samples, rate)` (dropped while a scenario runs), `set_client_playing(playing: bool)`, `async on_text(text: str)`, `async on_scenario(sid: str)`, `on_scenario_stop()`, `async close()`.
  - Client → server messages: `{"type":"text","text":str}` (stripped, 1–500 chars), `{"type":"scenario","id":str}`, `{"type":"scenario_stop"}`; `playback` as today.
  - Server → client events: `{"type":"scenario","id":str,"state":"started"|"turn"|"done"|"stopped","index":int?,"of":int?}`; `{"type":"notice","text":str}` for refused requests, exact texts: `"Busy: wait for the current turn to finish."`, `"A scenario is running: stop it first."`, `"Unknown scenario."`, `"Text must be 1-500 characters."`; typed turns also echo `{"type":"transcript","text":<typed text>}` before the turn, so the conversation shows them.
  - A scenario: close the current session (and its memory), build deps from the factory, then `deps.vehicle = VehicleState()`, apply `initial_state` with `setattr`, `deps.trip = Trip(deps.trip.cfg, live=False)`; new `Session(..., mode="live")` without disclosure; for each turn: `inject_text(turn.user)`, then `wait_idle()`, then wait `playback_grace_s`, then wait until the client is not playing (at most `playback_cap_s`); stop requested → finish the current turn, send `stopped`. Afterwards (done or stopped) close it and start a fresh live session (no disclosure).
  - Busy = a turn is running in the current session (`turn task` not done) or a scenario runs.

- [ ] **Step 1: Write the tests** (fakes from `tests/fakes.py`; a `FakeSink` collecting events; short `playback_grace_s=0`, `playback_cap_s=0.2`):
  - `test_text_turn_runs_and_echoes_transcript`: `on_text("set the volume to 7")` → events `transcript` (the text), `tool_call`, `say`, `metrics` (input text), `vehicle_state`.
  - `test_text_length_is_checked`: `""` and 501 chars → the exact notice; no turn.
  - `test_demo_scenarios_exclude_test_split_and_interrupts`: from `scenarios/suite-en.yaml` no id with split test, none with an `interrupt` turn; `en-info-01` present.
  - `test_scenario_uses_fixed_trip_and_initial_state`: a two-turn scenario with `initial_state {destination: Riva del Garda, trip_km_done: 48}` on a live-trip factory → the session's `deps.trip.live is False` and the first turn's `vehicle_state.trip.km_left == 62`; events `scenario started`, two `turn`, `done`.
  - `test_scenario_waits_for_playback`: `set_client_playing(True)` during turn 0 → turn 1's `inject_text` not called until `set_client_playing(False)`.
  - `test_scenario_advances_when_playback_never_ends`: client stays playing → turn 1 starts after `playback_cap_s`.
  - `test_scenario_refused_while_busy`: second `on_scenario` while one runs → notice "A scenario is running: stop it first."; `on_text` during a scenario → same notice.
  - `test_scenario_stop_after_current_turn`: stop during turn 0 of 3 → `stopped` after turn 0; then a live session is back (`deps.trip.live` as the factory built it).
  - `test_mic_audio_dropped_during_scenario`: pushes during a scenario do not reach the VAD.
  - In `test_ws.py`: `test_text_message_over_ws` and `test_api_scenarios_lists_dev_only`.
- [ ] **Step 2: Run** `uv run pytest tests/server -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** `demo.py`; `_serve_client` keeps the hello / disconnect handling and hands frames and messages to `DemoConnection`.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass (existing WS tests unchanged apart from the `vehicle_state` event of Task 4).
- [ ] **Step 5: Commit** — `feat(server): typed turns and dev scenarios in the demo`.

---

### Task 7: Live page

**Files:**
- Modify: `src/ova/server/static/index.html`, `app.js`, `style.css`
- Create: `src/ova/server/static/charts.js` (SVG helpers shared with Task 8), `src/ova/server/static/stats.js` (percentiles)
- Test: `tests/server/test_ws.py` (`test_no_external_urls_in_static_client` covers every file under `static/`, recursively)

**Interfaces:**
- Consumes: the events and routes of Tasks 4–6.
- Produces: `charts.js` exports on `window.OvaCharts`: `hbar(container, rows: [{label, value, note?}], opts: {unit, max?})` and `timeline(container, segments: [{label, start, end, kind}], opts: {total})`; `stats.js` on `window.OvaStats`: `percentile(values, p)` = numpy's default linear interpolation (`(n-1)*p/100` rank).

Load the `dataviz` skill before writing `charts.js` and the CSS colours.

- [ ] **Step 1: Test first** — extend `test_no_external_urls_in_static_client` to walk `STATIC_DIR` recursively (every `.html/.js/.css`), and add `test_stats_percentile_matches_numpy`: if `node` is on PATH (else `pytest.skip`), load `static/stats.js` in node and compare `percentile(xs, 50)` and `percentile(xs, 95)` with `numpy.percentile` for `[500, 700]`, `[1, 2, 3, 4, 10]` and `[42]` (equal to 1e-9).
- [ ] **Step 2: Build the page** (sections in this order, per the spec): header; collapsible system panel (`/api/info` `system`; resources polled every 2 s from `/api/resources`, "GPU: not measured"); conversation with text box (Enter sends) and scenario picker grouped by primary tag with Run / Stop; vehicle & trip card (changed fields highlighted for one turn); turn timeline (one row per turn: segments between consecutive `timeline` events, labelled by the end event — `asr_final` "ASR", `llm_request` "glue", `llm_first_token` "LLM first token", `tool_start` "LLM (call)", `tool_done` "tool", `llm_request_pass2` "glue", `llm_first_say_char` "LLM (to speech)", `first_sentence_ready` "splitter", `tts_start` "glue", `tts_first_audio` "TTS first audio", `first_audio_out` "to output"; hover shows ms; under the bar: prompt / generated tokens, prefill and decode tok/s; voice turns note "+ end-of-turn silence N ms ≈ voice-to-voice"); session summary table (p50 / p95 / n of `ttfa_ms`, ≈ v2v (voice only), `asr_final_ms`, `llm_ttft_ms`, `tts_first_audio_ms`, `llm_decode_tps`, with toggles voice / text / all and model text / scripted / all); glossary (copy below). If `getUserMedia` fails, connect anyway with `hello` at 16000 Hz and show "Text only: microphone unavailable".
- [ ] **Step 3: Glossary copy (exact):**
  - **TTFA** — time to first audio: from the end of the user's turn (VAD end of turn, or the typed text) to the first agent audio sent. What the user feels as "how fast it answers", minus the end-of-turn wait.
  - **≈ Voice-to-voice** — TTFA plus the silence the VAD waits for before deciding the turn is over (end_of_turn_silence_ms). The benchmark measures it exactly from the true end of speech.
  - **ASR final** — end of turn to the final transcript (Moonshine decodes the whole utterance).
  - **LLM first token (TTFT)** — request sent to llama-server to the first generated token: mostly prompt prefill.
  - **Prefill tok/s** — prompt tokens processed per second; **decode tok/s** — generated tokens per second. Prefill is compute-bound, decode is memory-bandwidth-bound.
  - **Splitter wait** — first character of the spoken text to the first complete sentence handed to TTS.
  - **TTS first audio** — sentence in to first audio out of Piper.
  - **Glue / orchestration** — time in our own code between stages (prompt building, memory, hand-offs), not in a model.
  - **p50 / p95** — median and 95th percentile over the turns shown; p95 is the "bad but normal" case.
  - **Model text vs scripted** — scripted lines (refusals, confirmations, filler) skip the LLM, so they are faster; mixing them in flatters the medians.
  - **Call accuracy** — the share of turns where the model called the expected function with the expected arguments (deterministic, scenario expectations).
  - **End-to-end action accuracy** — for actions that need a yes: the action ran after the proposal and the yes.
  - **Refusal precision / recall** — of the refusals given, how many were expected; of the expected refusals, how many were given.
- [ ] **Step 4: Run** `uv run pytest tests/server -q` — Expected: pass.
- [ ] **Step 5: Manual check** with fakes is not possible for audio; run `uv run ova serve --config configs/default.yaml`, open http://127.0.0.1:8765: speak one turn, type one, run `en-info-01`, stop a 3-turn scenario mid-way; deny the microphone once (text-only). Expected: every section fills, no console errors, network tab shows only 127.0.0.1.
- [ ] **Step 6: Commit** — `feat(demo): live view with timeline, session stats and scenarios`.

---

### Task 8: Results page

**Files:**
- Create: `src/ova/server/static/results/index.html`, `results.js`
- Modify: `src/ova/server/static/style.css`, `index.html` (link to `/results/`)
- Test: `tests/server/test_ws.py` (static scan covers the new files), `tests/server/test_results.py` (`test_results_page_served`)

**Interfaces:**
- Consumes: `/api/runs`, `/api/runs/{id}` (Task 3), `OvaCharts.hbar` (Task 7).

- [ ] **Step 1: Write the test** `test_results_page_served`: `GET /results/` → 200, contains `results.js`, CSP header present.
- [ ] **Step 2: Run** — Expected: FAIL (404).
- [ ] **Step 3: Build the page:** run table (id, date, backend, mode, repeats, measured turns, completed; source badge committed / raw); select one or two runs. One run: latency table (p50 / p95 / n per row of `latency.rows`), class table, `OvaCharts.hbar` of the stage p50s (`asr_final_ms`, `llm_ttft_ms`, `splitter_wait_ms`, `tts_first_audio_ms`, `orchestration_ms`, `ttfa_ms`; separate bars, not stacked; a note "stage medians do not add up to the TTFA median"), resources (cold start, engines load, peak RSS); score block: `scored` → criteria table, model call / end-to-end / yes / no / refusal precision-recall, per-tag bars, label "dev split only (test excluded)"; `not_scored` → the reason. Two runs: the same tables with columns A, B, B − A. Every block shows the run id it came from.
- [ ] **Step 4: Run** `uv run pytest -q` — Expected: all pass. Manual: open `/results/`, compare the M1 CPU and iGPU text runs; their p50 `ttfa_ms` equal `results/2026-12-m1-strix-halo/report.md`.
- [ ] **Step 5: Commit** — `feat(demo): results page over saved benchmark runs`.

---

### Task 9: Real-model check, a scored run, docs

**Files:**
- Modify: `scripts/e2e_ws_check.py`, `docs/STATUS.md`, `CLAUDE.md` (commands: note the demo pages), `docs/SETUP.md` (only if a step changed)

- [ ] **Step 1:** Extend `scripts/e2e_ws_check.py`: after the existing checks send `{"type":"text","text":"What time is it?"}` and expect `transcript`, `say`, `metrics` with `input == "text"` and a non-empty `timeline`, then `vehicle_state`; then `{"type":"scenario","id":"en-info-01"}` and expect `started`, one `turn` per scenario turn, `done`, the reply mentioning "62".
- [ ] **Step 2: Run** `uv run python scripts/e2e_ws_check.py` with the real models — Expected: all checks pass.
- [ ] **Step 3: Fresh scored run:** `uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/suite-en.yaml --split dev --mode text --repeats 3 --out results/raw/demo-dev-text` — Expected: completes; `/results/` shows it as scored and its model call accuracy equals `uv run ova score "results/raw/demo-dev-text/*/traces.jsonl" --scenarios scenarios/suite-en.yaml`.
- [ ] **Step 4: Verify:** `uv run pytest -q`, `uv run ruff check .`, `uv run ova freeze --check` — clean.
- [ ] **Step 5: Docs:** STATUS (demo done, what it shows, the fresh run's numbers labelled dev split, not published), CLAUDE.md commands line for `ova serve` mentions `/` and `/results/`.
- [ ] **Step 6: Commit** — `docs(status): interview demo done, dev run scored on the results page`.
