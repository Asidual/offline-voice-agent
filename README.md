
https://github.com/user-attachments/assets/ce402303-0839-4eae-a1b9-86aec3f5e775
# offline-voice-agent

An in-car voice assistant that runs entirely on one laptop: no cloud, no network at runtime (the only
connections go to `127.0.0.1`). You speak, it listens, decides, acts on a simulated car and answers in a
synthetic voice, and every stage of that loop is measured.

> **A prototype, to show what is possible.** This is a demonstration of what a voice agent can already do offline
> with small models, not a finished product. Everything runs on one laptop, with no network, and the language model
> has only 1.7 billion parameters (4-bit), so it can make mistakes: mishear a word, answer without checking the car,
> refuse a harmless request. There is plenty of room to improve it further; the [known limits](#known-limits) list
> what is measured so far.

## Demo

https://github.com/user-attachments/assets/9f293874-35d0-4008-bcc2-93cab40dc7ad



A 1:32 live session on the author's laptop: voice in, the fine-tuned model (LoRA v1), cut only between turns, every
turn in real time. The screen capture missed the agent's audio, so its voice is re-synthesised from the session log
with the same voice, text and timing (`scripts/rebuild_agent_voice.py`); the video says so.

## What it does

- **Hears you:** voice-activity detection and streaming speech recognition, with barge-in (talk over the agent and
  it stops).
- **Decides with a small local model:** a 1.7B LLM (Qwen3-1.7B, 4-bit GGUF on llama.cpp) whose output is forced by
  a grammar into one JSON object: in scope or not, which function to call, what to say, what to remember. The
  spoken part streams out while the model is still writing.
- **Acts on a simulated car:** climate, fan, media, volume, phone calls, navigation and status questions on a live
  trip along Lake Garda (position, arrival time, weather, local time, speed, the climate settings, what is playing).
- **Asks before it acts:** climate changes, calls and, in the demo, navigation are held until you say yes. The yes
  is recognised by code, not by the model, so a confirmation costs about 100 ms and never re-runs the model.
- **Keeps to its job:** rules checked before and after the model refuse unsafe or off-topic requests with fixed
  lines ("I can't do that while you're driving.").
- **Remembers:** recent turns and stated preferences ("Remember that I like 22 degrees") under explicit token
  budgets, evicted in blocks so llama-server keeps reusing its prompt cache.
- **Speaks:** sentences go to the text-to-speech engine one by one, so the first words play before the answer is
  complete.

## How it works

```mermaid
flowchart LR
    mic([Microphone]) --> vad[VAD<br/>Silero v5]
    vad --> asr[ASR<br/>Moonshine base]
    asr --> pre{Rules<br/>pre-check}
    pre -- refused --> line[Fixed line]
    pre --> llm[LLM<br/>Qwen3-1.7B Q4 + LoRA<br/>grammar-constrained JSON]
    mem[(Memory<br/>turns + facts)] --> llm
    llm -- call --> gate{Held for<br/>a yes?}
    gate -- yes / not held --> car[Simulated car<br/>and trip]
    car -- result --> llm
    llm -- say --> post{Rules<br/>post-check}
    post --> split[Sentence<br/>splitter]
    line --> tts
    split --> tts[TTS<br/>Piper]
    tts --> spk([Speaker])
```

The browser page at `http://127.0.0.1:8765/` is the demo cockpit. It shows the car, the trip, the model's JSON as
it is written, the rule checks, held and confirmed calls, and a five-lane timeline of every turn (rules, ASR, model,
action, voice) with the latency of each stage. `/engineering/` is a plainer live view, and `/results/` shows saved
benchmark runs.

## Measured

All numbers come from this repository's own harness (`ova bench`, `ova report`, `ova score`) on one machine: AMD
Strix Halo, Radeon 8050S iGPU (Vulkan), Windows 11. ASR, VAD and TTS run on the CPU.

**Where the LLM runs** (M1, smoke scenarios, 33 measured turns per row, audio in; full report with method and
caveats in [`results/2026-12-m1-strix-halo/report.md`](results/2026-12-m1-strix-halo/report.md)):

| LLM on | time to first token p50 | decode | first agent audio after end of turn, p50 | voice to voice, p50 / p95 |
|---|---:|---:|---:|---:|
| CPU | 123 ms | 55 tok/s | 781 ms | 1442 / 2055 ms |
| iGPU | 43 ms | 132 tok/s | 423 ms | 1076 / 1336 ms |

Voice to voice includes about 660 ms of end-of-turn detection (500 ms of silence plus VAD hangover). Neither row
meets the ~800 ms reference budget; the report says where the time goes.

**Fine-tuning the 1.7B model** (LoRA on dialogues written by a larger local model, checked by code and by a local
judge; scored once on frozen test scenarios that were never used for tuning; text in, 3 repeats; details in
[`docs/superpowers/specs/2026-12-05-next-48h-decisions.md`](docs/superpowers/specs/2026-12-05-next-48h-decisions.md),
section 5):

| test split | base model | LoRA v1 |
|---|---:|---:|
| English: right function call | 382/423 (0.90) | **400/423 (0.95)** |
| English: refusals, precision / recall | 0.75 / 0.67 | 0.78 / 0.78 |
| Italian: right function call | 42/51 (0.82) | **48/51 (0.94)** |
| first agent audio p50 / p95 (model text) | 390 / 722 ms | 401 / 731 ms |

The test scenarios were frozen before any model choice and are checked by hash (`ova freeze --check`). Prompt and
training changes were judged only on the separate dev split.

**LoRA v2** (2026-12-10: data that teaches reading the car's state and the trip instead of guessing, honest
"remember" replies, no invented call targets) was judged only on dev, so that the test numbers above stay a single
clean measurement. Against v1, text in, 3 repeats: the dev split is unchanged (195/198 right calls for both) and on
scenarios taken from the author's live sessions v2 makes 106 right calls of 123 against 90, with first-audio latency
within 10 %. It is registered as `configs/demo-v2.yaml`; the default demo still runs v1.

## Models

All run locally; none is stored in this repository. Each keeps its own licence (sources, versions and sha256 in
[`docs/ASSETS.md`](docs/ASSETS.md)).

| Stage | Model | Licence |
|---|---|---|
| LLM | Qwen3-1.7B, Q4_K_M GGUF (plus a locally trained LoRA) | Apache-2.0 |
| ASR | Moonshine base, English, int8 (sherpa-onnx) | MIT |
| VAD | Silero VAD v5 (sherpa-onnx) | MIT |
| TTS | Piper `en_US-ljspeech-medium` | MIT |

## Run it

Windows 11, [uv](https://docs.astral.sh/uv/), Python 3.12. Full steps in [`docs/SETUP.md`](docs/SETUP.md).

```powershell
uv sync
uv run pytest -q                                          # unit tests, no models needed
# the demo's assets only (about 1.5 GB, sha256-checked); the manifest also lists the fine-tune assets
foreach ($a in "llama-cpp-vulkan-win", "qwen3-1.7b-q4_k_m", "silero-vad", "moonshine-base-en", "piper-agent-voice") {
  uv run python scripts/fetch_models.py --only $a
}
uv run ova serve --config configs/demo-base.yaml          # demo with the base model: http://127.0.0.1:8765/
```

`configs/default.yaml` runs the fine-tuned model, which is built locally (`python -m ova.finetune`, then
`scripts/train_lora.py`; see `docs/SETUP.md`) and not downloadable. With **Record** off (the default) no words are
written to disk; session timings go to `data/sessions/` (git-ignored).

## Repository map

- `src/ova/`: `agent/` (grammar, rules, confirmations, memory, prompt, vehicle and trip simulator), `engines/`
  (LLM, VAD, ASR, TTS), `pipeline/` (turn and session), `server/` (FastAPI, cockpit), `bench/` (scenarios,
  runner, scoring, reports), `finetune/` (data generation, judging, dataset build).
- `scenarios/`, `testsets/`: dev and frozen test scenarios, ASR and TTS test scripts.
- `results/`: published measurement reports with their raw traces, so the tables can be regenerated.
- `docs/`: [`STATUS.md`](docs/STATUS.md) (what is done and what is next), `SETUP.md`, `ASSETS.md`, and
  `superpowers/` with the design specs and implementation plans behind every change.

## Known limits

- The English ASR mishears accented speech and Italian place names; a misheard destination is why navigation now
  asks first.
- The small model can copy its own earlier replies from the history; a block-evicted history and a code filter
  reduce it.
- Trip questions ("Where are we going now?") are sometimes answered without reading the trip, at times with a
  destination remembered from the training data; LoRA v2 reduces it (15 to 9 such turns on the live-session
  scenarios) but does not remove it.
- A greeting ("Hi, how are you?") is refused as out of scope.
- Near-miss requests (in scope but resembling forbidden ones) are still refused too often.
- Recordings of real speakers for the ASR test sets (milestone 2) are still to be made.

## How it was built

Built off-hours on the author's own hardware, with Claude Code as a coding agent. Every change follows the same
loop, recorded in `docs/superpowers/`: a written design approved by the author, an implementation plan, tests
written first, an independent review, and a measurement on the dev split before any claim.

## Licence

MIT (see `LICENSE`). Model weights and other downloaded assets are not in this repository; each keeps its own
licence (`docs/ASSETS.md`).
