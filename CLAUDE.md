# CLAUDE.md — offline-voice-agent

Guidance for coding agents (and humans) working in this repository. Keep it current: if a rule or command changes, update this file in the same commit.

## What this is

An offline, on-device voice agent: VAD + streaming ASR → small (1–2B) GGUF LLM with grammar-constrained function calling → sentence splitting → streaming TTS with a cloned (consented) voice. Measured per stage on several hardware back-ends. Portfolio project; the demo scenario is an offline in-car assistant.

- Design spec: `docs/superpowers/specs/2026-12-02-offline-voice-agent-design.md`
- Plans (one per milestone): `docs/superpowers/plans/`
- Current state: `docs/STATUS.md`

## Hard rules

- **Repository visibility is the author's call**: the author chose on 2026-12-10 to make it public and changes the visibility themselves. Never change visibility. Never commit private material (the interview notes `docs/interview-prep.md` stay git-ignored).
- **Commit only after the author's OK; never push without an explicit OK.**
- **No employer material.** No code, data, prompts, model names, metrics or product details from the author's employer. Every model (including auxiliary ones) must be on the author-confirmed list in the spec, section 4; anything new needs the author's yes/no first.
- **Voices:** only the author's own consented voice or voices whose licence allows it.
- **Runtime is offline:** the only network connections at runtime go to `127.0.0.1`.
- **No Docker on the author's machine:** never start Docker Desktop or containers locally; everything runs natively (uv + native binaries). Container files are allowed only for rented Linux GPUs.
- **Downloads** go only through `scripts/fetch_models.py` + `models/manifest.yaml`, after asking the author (file names, sources, sizes).
- Repository content is in **English**. The author is addressed in Italian.

## Keep the docs current (portability)

The project must be reproducible on another PC from the docs alone. In the same commit as the change:

| When you… | Update |
|---|---|
| download or add a model, binary, dataset or tool | `docs/ASSETS.md` (name, source URL, version/tag, sha256, licence, size, where it lives) and `models/manifest.yaml` |
| add a setup step, dependency, driver or environment requirement | `docs/SETUP.md` |
| finish a task or milestone, or change direction | `docs/STATUS.md` (done / in progress / next / open questions) |
| change a convention or command | this file |

## Commits — Conventional Commits

`<type>(<optional scope>): <imperative summary>` — summary ≤ 72 chars, English, lower case after the colon.

| Type | Use for |
|---|---|
| `feat` | new functionality |
| `fix` | bug fix |
| `refactor` | code change with no behaviour change |
| `perf` | performance improvement |
| `test` | adding or fixing tests only |
| `docs` | documentation only (including `docs(results)` for measurement write-ups) |
| `build` | dependencies, packaging, `pyproject.toml`, fetch scripts/manifest |
| `chore` | maintenance that fits nothing above |

Body (optional): why, not what. Breaking changes: `!` after the type and a `BREAKING CHANGE:` footer.

## Commands

Toolchain: Windows 11, uv, Python 3.12 (see `docs/SETUP.md`).

```powershell
uv sync                              # install dependencies
uv run pytest -q                     # unit tests (no models needed)
uv run pytest --run-models -q        # integration tests (models + llama-server required)
uv run python scripts/fetch_models.py --only <name> --record   # fetch an asset (ask the author first)
uv run ova serve --config configs/default.yaml [--record]    # demo: cockpit at http://127.0.0.1:8765/, engineering view at /engineering/, saved runs at /results/; session files in data/sessions/ (git-ignored; words only with Record on)
uv run python scripts/e2e_ws_check.py                          # end-to-end check of the demo (real models)
uv run ova synth-user-turns --scenarios <file> --out data/user_turns/<name>   # user speech for audio mode
uv run ova bench --config <cfg> --scenarios <file> --mode text|audio --repeats N --out results/raw/<run> [--split dev] [--tag T]
uv run ova report "results/raw/<run>/*/traces.jsonl" --out <report.md>     # quotes: ova expands the glob
uv run ova validate-scenarios scenarios/<file>.yaml [--fences F] [--trip T]   # check scenario expectations (gated calls, yes/no answers, trip values)
uv run ova make-noisy --in data/recordings/asr-en --out data/asr_noisy/en       # cabin noise at 20/10/5 dB (testsets/asr/noise.yaml)
uv run ova freeze --check [--data]                                           # frozen test sets unchanged? (--write: author sign-off only)
uv run ova record --script <script.yaml> --out data/recordings/<set> --manifest <json> --notes "<room, mic>"   # author recordings
uv run ova script-from-scenarios --scenarios <file> --tag <tag> --out <script.yaml>   # read-aloud script of tagged scenarios' turns
uv run ova score "results/raw/<run>/*/traces.jsonl" --scenarios <file> [--out <md>] [--fences F]   # deterministic scores (dev only; --allow-test to report test)
uv run python scripts/split_first_line.py "<glob of traces.jsonl>"         # stage latencies, model-text vs scripted-line turns
uv run python scripts/dev_misses.py "results/raw/<run>/*/traces.jsonl"      # failed dev-split turns: expected vs got (never prints test)
uv run python -m ova.finetune generate|judge|build --out data/finetune/<run> [--n N --seed S]   # fine-tune data (docs/SETUP.md)
bin/venv-train/Scripts/python.exe -I scripts/train_lora.py --data data/finetune/<run>/dataset --out models/llm/ft/<run>   # LoRA + GGUF export (checkpoint every 25 steps; rerun resumes)
powershell -ExecutionPolicy Bypass -File scripts/finetune_run.ps1 -Phase data|train [-Run v2]   # whole fine-tune round, resumable after a crash (docs/SETUP.md)
uv run python scripts/rebuild_agent_voice.py --session data/sessions/<id> --config <cfg> --video-start <ISO> --offset S --duration S --out agent.wav   # agent voice for a screen recording that missed it (docs/SETUP.md)
```

All of these work since milestone 1 (`docs/STATUS.md` lists them with what they need). The demo answers only requests with a local Host header (127.0.0.1/localhost) and accepts `/ws` only from its own origin or from clients that send no Origin (scripts); see `docs/SETUP.md`.

Published runs: `results/raw/` stays git-ignored, but a run whose numbers are published commits its run directory (`traces.jsonl` + `run.json`) under `results/<report>/traces/<run>/` next to the report, so `uv run ova report "results/<report>/traces/*/traces.jsonl"` reproduces the tables from the repo.

## Layout (target after milestone 1)

`src/ova/` — `config.py`, `trace.py`, `audio.py`; `agent/` (vehicle simulator, grammar, say-stream parser, splitter, fences, memory, prompt); `engines/` (llm, vad, asr, tts); `pipeline/` (turn, session); `server/` (FastAPI + static web client); `bench/` (scenarios, synth, runner, resources, report). `configs/`, `scenarios/`, `scripts/`, `models/` (ignored except `manifest.yaml`), `bin/` (ignored), `results/`.
