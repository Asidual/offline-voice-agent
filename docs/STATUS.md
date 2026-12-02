# Project status

_Last updated: 2026-12-02_

## Done

- Employer clearance confirmed by the author (2026-12-02).
- Design spec approved: `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md`.
- Model front-runners confirmed against the employer veto (spec section 4).
- Milestone 1 plan written and approved: `docs/superpowers/plans/2026-12-02-m1-skeleton-and-harness.md`.
- M1 Task 1 done: project scaffold (uv, `src/ova`, pytest/ruff), `ova.config` (typed YAML config), `ova.trace` (turn traces + derived latency metrics), `configs/default.yaml`, `configs/persona.yaml`.
- M1 Task 2 done: `ova.agent.vehicle` — 8 `FUNCTIONS` specs, `VehicleState`, `CONTACTS`, `execute()` simulator (errors `out_of_range`, `unknown_contact`, `unknown_function`, `bad_arguments`; state unchanged on error).
- M1 Task 3 done: `ova.agent.grammar` (`build_gbnf` GBNF output grammar, `parse_output` -> `AgentOutput`/`ToolCall`), `ova.agent.say_stream` (`SayStreamParser`, streaming extraction of the `say` value). Grammar validity against the real llama-server is checked in Task 7.
- M1 Task 4 done: `ova.agent.splitter` (`SentenceSplitter`: streaming sentence/clause/max-length chunking for the TTS; abbreviation- and number-aware; early clause flush only before the first chunk).
- M1 Task 5 done: `ova.agent.fences` (`Fences.from_yaml`, `precheck`/`postcheck` -> `FenceHit`, `line(kind)`; validates rule kinds and required lines at load) + placeholder `configs/fences.yaml` (author-reviewed version in M2).
- M1 Task 6 done: `ova.agent.memory` (`Memory`, `MemoryContext`) - per-session SQLite turns and facts; `context()` trims history (newest turns first, whole turns only, returned oldest-first) and facts (newest first) to their token budgets; `close()` / context manager.
- M1 Task 7 done: `ova.engines.llm` (`LlamaClient` streaming over SSE with `TextDelta`/`LLMDone`, `count_tokens`; `LlamaServer` start/stop with health polling and a log file under `data/logs/`), `scripts/fetch_models.py` + `models/manifest.yaml`; llama.cpp b12924 (Vulkan) and Qwen3-1.7B Q4_K_M downloaded and recorded in `docs/ASSETS.md`. The Task 3 grammar is accepted by the real llama-server and the integration test gets `set_temperature(22)` through it.
- M1 Task 8 done: `ova.audio` (`resample`, `FrameChunker`, `silence`, `SAMPLE_RATE`, `FRAME_SAMPLES`), `ova.engines.vad.SileroVAD` (320-sample frames in; `speech_start` / `end_of_turn` events; `is_speech` is a near per-window flag from a second one-window-hysteresis detector), `ova.engines.asr.MoonshineASR`, `ova.engines.tts.PiperTTS` (all sherpa-onnx, CPU). Silero VAD v5, Moonshine base-en int8, Piper LJSpeech (agent) and Piper LibriTTS-R (user voices, CC BY 4.0) downloaded and recorded in `docs/ASSETS.md`; `tts_user` config key added; `fetch_models.py` gained `strip_top`. sherpa-onnx pinned to 1.13.8 (2.x has no Piper phonemizer, see `docs/SETUP.md`).
- M1 Task 9 done: `ova.agent.prompt.build_messages` (system prompt: persona, functions with types/ranges/enums, facts, output rules, few-shot examples; then history and the user message) and `ova.pipeline.turn.run_agent_turn` (fences pre-check; streamed LLM -> tool call executed as soon as `call` is complete -> `say` -> sentence splitter -> post-check -> TTS consumer task overlapping generation -> audio sink; second LLM pass with a `tool` message for result-returning functions; latency filler; error line on any LLM failure; tool-error line (R2); barge-in cancellation stores the turn as interrupted). Test fakes in `tests/fakes.py`. With the real Qwen3-1.7B, "Set the temperature to 22 degrees." and "How much fuel do I have left?" (two passes, answer mentions 62) pass.
- M1 Task 10 done: `ova.pipeline.session.Session` - audio in (resampled per push to 16 kHz, 20 ms frames, VAD), pending segment per `speech_start` with partial transcripts every `partial_interval_ms`, final decode on `end_of_turn` then `run_agent_turn` as a task; empty/noise transcripts end without an LLM call (`empty_transcript`); barge-in while a turn runs or the client plays (>= `barge_in_min_speech_ms` of `is_speech` frames) cancels the turn and sends `stop_audio`, shorter speech during the agent is dropped (`ignored_during_agent`); spoken AI disclosure at `start()`; `inject_text` for text mode; trace written and `metrics` event sent after each turn. ASR decodes serialised by `ova.pipeline.decoder.SerialDecoder` (R12). `FakeVAD`/`FakeASR` in `tests/fakes.py`.
- M1 Task 11 done: localhost web demo. `ova.server.app.create_app` serves the static browser client (`src/ova/server/static/`: plain HTML/JS/CSS, mic and player AudioWorklets, nothing loaded from elsewhere, `default-src 'self'` CSP) and one `Session` per WebSocket at `/ws` (protocol in the module docstring; one client at a time, a second connection is closed with code 1013). `ova.runtime.Runtime` loads the engines once and builds fresh per-session deps (VAD, memory, vehicle) - Task 12 reuses it. `ova serve` starts llama-server, serves on 127.0.0.1:8765 and stops llama-server on Ctrl+C / Ctrl+Break; demo traces go to `data/traces/`. `Session.close()` cancels a running turn on disconnect; each turn speaks through its own sink, revoked before `stop_audio`, so a cancelled turn sends no audio after it; playback-only barge-in is marked `barge_in_playback` and every barge-in marks `barge_speech_onset` and `barge_in` events (R16). Barge-in counts `is_speech` frames from the speech's onset while the agent is active, bridging dips under 200 ms (R19), instead of waiting for the VAD's `speech_start`. Verified end to end with real models by `scripts/e2e_ws_check.py` (R18; outcomes and numbers in the task report). A human check with a real microphone in Chrome/Edge is still to do at the end of M1.
- M1 Task 12 done: benchmark harness `ova.bench` - `scenarios` (`scenarios/smoke.yaml`: 5 scenarios, 11 turns), `synth_turns` (simulated-user WAVs with the LibriTTS-R voice, speaker cycled per scenario, `speech_end_s` per clip), `runner` (`run_bench`: starts llama-server, warm-up scenario, then repeat-major runs (R21) of fresh `Session`s in text mode (`inject_text`) or audio mode (clip + 1.5 s silence in 20 ms frames on an absolute real-time schedule, thread-paced, with the true speech end); per-turn tags incl. `llm_idle_gap_ms` (R22); `traces.jsonl` + `run.json` with the reproducibility metadata), `resources` (peak RSS per process), `report` (one p50/p95/n table per config x mode, filler and idle-gap disclosure, R14/R22). Bench configs `configs/bench/strix-cpu.yaml` (LLM `-ngl 0 -dev none`: CPU only) and `configs/bench/strix-igpu.yaml`. `LLMCfg.device` (llama-server `-dev`) added; `PiperTTS.synthesize` takes an optional `speaker_id`. Smoke run (iGPU, 1 repeat, text and audio) in the task report; not a published result.
- M1 Task 13 done: first latency numbers on the Strix Halo dev machine, CPU row (LLM `-ngl 0 -dev none`) and iGPU row (LLM on the Radeon 8050S via Vulkan), text-in and audio-in, smoke scenarios x 3 repeats (33 measured turns per table): `results/2026-12-m1-strix-halo/report.md` (hand-written header with limits and a three-line reading) and the four `run-<config_id>-<mode>.json`. Audio-in voice-to-voice p50 / p95: CPU 1441.5 / 2055.0 ms, iGPU 1075.5 / 1335.5 ms, both above the ~800 ms reference (spec section 8), of which ~660 ms is end-of-turn delay. These are smoke scenarios, not the frozen M2 suite.
- **Milestone 1 done**; branch `m1-skeleton` merged into `main` and pushed to `origin/main` (the branch no longer exists).
- M1 final-review fixes:
  - `/ws` refuses a handshake whose Origin is not the demo's own (`http://127.0.0.1:<port>`, `http://localhost:<port>`, `http://<server.host>:<port>`; no Origin, as from scripts, is allowed) and closes with 1008 a client that sends no `hello` within 5 s or a `sample_rate` outside [8000, 192000]; a `TrustedHostMiddleware` answers HTTP 400 to a Host header other than 127.0.0.1/localhost/`server.host`.
  - The localhost HTTP clients (LLM client, llama-server health check, `scripts/e2e_ws_check.py`) ignore system proxies (`trust_env=False`; WebSocket client `proxy=None`).
  - `ova bench` always stops llama-server and writes `run.json` even if stopping the resource sampler or closing the engines fails, and closes a scenario's memory even if its session fails to close.
  - A failing trace write is logged and no longer ends a session.
  - `PiperTTS.synthesize` and `MoonshineASR.transcribe` run one call at a time (shared engines: a revoked synthesis can still be running when the next turn starts, and the per-session `SerialDecoder` lock does not cover other sessions).

## In progress

- M2 (freeze test sets) on branch `m2-test-sets`, executed inline (author's choice): plan `docs/superpowers/plans/2026-12-02-m2-freeze-test-sets.md`, 11 tasks.
  - Task 1 done: a playback-only barge-in marks the stored turn as interrupted (`Memory.mark_last_interrupted()`).
  - Task 2 done: scenario schema with per-turn expectations (`call`, `refuse`, `state`, `mentions_any`, `recall_from`, `rubric`, `interrupt`; scenario `split`, `lang`, `tags`, `initial_state`), `validate_scenarios`, `filter_scenarios`, `vehicle.validate_arguments`; CLI `ova validate-scenarios`.
  - Task 3 done: traces carry `tool_args`, `refusal` (out_of_scope / unsafe), `spoken_text`, `remember`; the runner applies `initial_state`, adds `vehicle_state`, `split`, `scenario_tags`, and cuts `interrupt: true` turns at their first audio with `Session.interrupt()` (`interrupted_by_runner` / `interrupt_missed`); `ova bench --split dev|test --tag TAG`.
  - Task 4 done: `ova.bench.score` / `ova score` — deterministic per-turn criteria (call, resulting state, refusal kind, mentions), refusal precision/recall, per-tag table, judge-pending count; refuses test-split traces without `--allow-test`.
  - Task 5 done (drafts for the author's review): persona `Marlo` (provisional; candidates Marlo / Tamsin / Wren, none found in use for a voice or in-car assistant), description of 50 words; fences extended with financial and explicit-content rules, more unsafe-driving patterns (video, messages, disabling safety systems, racing), legal rule no longer fires on "lawyer".
  - Task 6 done (draft for the author's review): `scenarios/suite-en.yaml`, 63 scenarios (20 dev / 43 test) across tool, multi_step, ambiguous, tool_error, fence_oos, fence_unsafe, near_miss, memory at 3/10/20 turns and barge_in; 15 test scenarios tagged `latency` (audio-in subset), 5 of them `e2e_recorded`.
  - Task 7 done (drafts for the author's review): `ova.bench.testsets` (read-aloud scripts, validator, `ova script-from-scenarios`); `testsets/asr/script-en.yaml` (150 utterances), `testsets/asr/script-it.yaml` (40), `testsets/tts/heldout-en.yaml` (50: 30 general + 20 in-domain), `testsets/asr/script-e2e.yaml` (the 5 `e2e_recorded` turns), `scenarios/suite-it.yaml` (10 scenarios, test split).
  - Task 8 done: `ova record` (`ova.bench.record`): console recorder (Enter start/stop; keep/redo/skip/quit; resumes; atomic writes; flags clipped/too quiet/too short takes), `flat` layout (48 kHz PCM_24) and `user_turns` layout (16 kHz + `speech_end_s`, readable by `ova bench --mode audio`), manifest with sha256; new dependency `sounddevice` 0.5.6.
  - Task 9 done (code): `ova.bench.noise` / `ova make-noisy` (speech-active SNR, random looped noise segment, shared down-scaling instead of clipping, per-file generator from seed + SNR + id), `testsets/asr/noise.yaml` (20/10/5 dB, seed 42); `ova.bench.freeze` / `ova freeze --write|--check [--data]` (sha256 per file, CRLF-normalised for text) and `tests/test_freeze.py` (active once `testsets/FREEZE.json` exists).
  - Waiting for the author: yes/no on downloading the noise recording (DEMAND TCAR, `TCAR_16k.zip`, 130 MB, Zenodo record 1227121; licence CC BY 4.0 in the record's metadata, CC BY-SA 3.0 in its description text).
  - Next: Task 10 (author review, recordings, sign-off, freeze) — needs the author.

## Next

- M2 tasks 2–11.
- Later M3 … M7 (ASR, TTS, LLM, hardware matrix, video/README/write-up), one plan at a time.

## Open items carried out of M1

- The author's check of the demo with a real microphone in Chrome/Edge (http://127.0.0.1:8765): only synthetic speech has been used so far.
- Barge-in latency tuning (see Open questions below).
- Deferred minor review findings recorded during M1 and the final review (kept by the controller), for M2. Not recoverable in later sessions: they were never written to the repo; re-review in M2 if needed.

## Commands that work now

- `uv sync` — install dependencies.
- `uv run pytest -q` — unit tests (config, traces, vehicle simulator, grammar, say-stream parser, splitter, fences, memory, LLM client/server, fetch script, audio utilities, prompt, agent turn, session, web server, benchmark harness).
- `uv run python scripts/fetch_models.py [--only NAME] [--record]` — download and verify assets from `models/manifest.yaml`.
- `uv run pytest tests/engines/test_llm_integration.py --run-models -q` — real llama-server + Qwen3 (needs the fetched assets).
- `uv run pytest tests/engines/test_audio_engines_integration.py --run-models -q` — real Silero VAD, Moonshine ASR and Piper TTS (needs the fetched audio assets).
- `uv run pytest tests/pipeline/test_turn_integration.py --run-models -q -s` — full agent turn with the real llama-server + Qwen3 (TTS faked).
- `uv run ova serve --config configs/default.yaml` — web demo at http://127.0.0.1:8765 (starts llama-server; Ctrl+C stops both). Only local Host headers; `/ws` only from the demo's own origin or with no Origin.
- `uv run python scripts/e2e_ws_check.py` — end-to-end check of the demo with the real models (starts `ova serve`, talks to `/ws` with synthesised user speech, checks loopback-only sockets and a clean shutdown).
- `uv run ova synth-user-turns --scenarios scenarios/smoke.yaml --out data/user_turns/smoke` — simulated-user speech for audio-mode runs.
- `uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/smoke.yaml --mode text|audio --repeats 3 --out results/raw/<run>` — one benchmark run (also `configs/bench/strix-cpu.yaml`); writes `<run>/<config_id>-<mode>-<time>/traces.jsonl` + `run.json`. `--split dev|test` and `--tag TAG` (repeatable) select scenarios.
- `uv run ova report "results/raw/<run>/*/traces.jsonl" --out <report.md>` — markdown latency tables.
- `uv run ova score "<run>/*/traces.jsonl" --scenarios <file> [--out <md>]` — deterministic scores against the scenarios' expectations (dev split; test only with `--allow-test`, for reporting).
- `uv run ova script-from-scenarios --scenarios <file> --tag <tag> --out <yaml>` — read-aloud script of the user turns of the tagged scenarios (ids `<scenario>-t<turn>`).
- `uv run ova record --script <yaml> --out <dir> [--layout flat|user_turns] [--manifest <json>] [--notes <text>]` / `--list-devices` — record a read-aloud script with the microphone (see `docs/SETUP.md`).
- `uv run ova make-noisy [--config testsets/asr/noise.yaml] --in <recordings> --out <dir>` — noisy versions at the configured SNRs (needs the noise asset).
- `uv run ova freeze --check [--data]` — are the frozen test sets unchanged; `--write <files> --date <day>` only after the author's sign-off.
- `uv run ova validate-scenarios <file>...` — check scenario files (functions, argument ranges, state fields, tags, memory distances); exit 1 on problems.
- `uv run python scripts/split_first_line.py "results/2026-12-m1-strix-halo/traces/*/traces.jsonl"` — stage latencies split into turns whose first spoken line is model text vs a scripted line (the split table in the M1 report header).
- `uv run ruff check .` — lint.

## Downloaded assets

llama.cpp b12924 (Vulkan, Windows x64) in `bin/llama.cpp/`, Qwen3-1.7B Q4_K_M in `models/llm/`, Silero VAD in `models/vad/`, Moonshine base-en int8 in `models/asr/moonshine/`, Piper voices in `models/tts/piper/` (agent) and `models/tts/piper-users/` (simulated users) — see `docs/ASSETS.md`.

## Open items for later milestones

- M5: the scenario suite was drafted by Claude Opus 5.5, so the training-data writer must be a different model and must never see `scenarios/` (spec section 7).
- M5: `refuse: unsafe` can only come from the fences pre-/post-check today — the model's `in_scope: false` always gives the out_of_scope line; unsafe requests the regexes miss are scored as wrong-kind refusals. Decide in M5 whether the output format gets an unsafe flag.

## Open questions

- Quality items seen in the M1 runs (not fixed; for the M2 test sets): on the iGPU row Qwen3-1.7B answered "Call Priya." (text-in) with the call and an empty `say` in all 3 repeats, so nothing was spoken (the CPU row spoke a reply); Moonshine heard "Call Priya." as "Call Pri" and "Then just turn the fan up to 4." as "Then just turn the flip up to" in every audio-in repeat, and the model answered both as out of scope. (The Task 12 smoke run had heard "Calpria" and cut "Actually make it a bit warmer." to "... a bit war"; in Task 13 that turn was heard correctly.)
- Before going public: the spec names the author's employer (sections 4 and 3); decide whether to keep or neutralise that wording.
- Barge-in latency (open, to tune in a later milestone and check with a real microphone): on synthetic speech (`scripts/e2e_ws_check.py`, simulated-user voice, "Stop, that's enough, thank you."), stop_audio reached the client 439-593 ms after the speech onset in the last 3 runs (all within the 600 ms bound), against a ~0.5 s target; in earlier runs with the same rule it reached up to ~980 ms from the clip start (2 of 3 over the bound). The server side is immediate (barge_in -> stop_audio 0 ms); the time is the VAD's `is_speech` flag being slow on short words like "Stop" (onset -> first speech frame 158-265 ms, up to ~700 ms when "Stop" is not flagged at all) plus the 300 ms `barge_in_min_speech_ms` count. Defaults stay as they are for now (R20): a lower threshold trades latency for false barge-ins from echo and noise.
