# Setup — reproducing this project on another PC

_Last updated: 2026-12-02. Every new requirement is added here in the same commit that introduces it._

## Reference machine

- Windows 11 Pro (26300)
- AMD Ryzen AI MAX PRO 390 (Strix Halo class), Radeon 8050S iGPU, ~48 GB RAM visible to Windows
- AMD GPU driver 32.0.22018.1004

## Prerequisites

| Tool | Version used | How to get it |
|---|---|---|
| git | 2.55 | https://git-scm.com |
| uv | 0.12.6 | https://docs.astral.sh/uv/ |
| Python | 3.12 (managed by uv: `uv python install 3.12`) | via uv |
| GitHub CLI (optional) | — | https://cli.github.com |
| Node.js (optional, tests only) | 24.19 | https://nodejs.org |

Python must be 3.12: AMD's PyTorch-on-Windows (ROCm) builds, needed later for the large TTS model, support 3.12 only.

## Steps

1. `git clone https://github.com/Asidual/offline-voice-agent.git`.
2. `uv sync`
3. Fetch assets listed in `docs/ASSETS.md` (verifies sha256): for the demo and the benchmark, `uv run python scripts/fetch_models.py --only <name>` for `llama-cpp-vulkan-win`, `qwen3-1.7b-q4_k_m`, `silero-vad`, `moonshine-base-en`, `piper-agent-voice` (about 1.5 GB), plus `piper-user-voices` and `demand-tcar-16k` for the benchmark's synthetic and noisy user turns. Without `--only` the script fetches every entry, fine-tune assets included (tens of GB).
4. `uv run pytest -q`, then `uv run pytest --run-models -q`. Node.js (`node` on the PATH) is needed only by the tests that run the browser code: `tests/server/test_cockpit_js.py` (the cockpit's state, scene, bands and timeline) and `test_stats_percentile_matches_numpy` in `tests/server/test_ws.py` (`engineering/stats.js`); without it they are skipped, and nothing at runtime uses it.

### LLM engine (llama.cpp)

- `uv run python scripts/fetch_models.py` downloads the Windows x64 **Vulkan** build of llama.cpp (`b12924`, ~38 MB) into `bin/llama.cpp/` and the Qwen3-1.7B Q4_K_M GGUF (~1.1 GB) into `models/llm/`. It needs internet only for this step; at runtime everything stays on 127.0.0.1.
- The Vulkan build uses the GPU through the normal AMD graphics driver; nothing else to install. (Observed on the reference machine: the log shows layers on `Vulkan0`, startup ~1-3 s.)
- `LlamaServer` launches `bin/llama.cpp/llama-server.exe -m <model> --port 8080 -c 4096 -ngl 99 --host 127.0.0.1` and writes its output to `data/logs/llama-server-<timestamp>.log` (git-ignored). If the server does not become healthy or exits early, the error message includes the tail of that log.
- The localhost HTTP clients (`LlamaClient`, the health check, `scripts/e2e_ws_check.py`) ignore system proxies (`trust_env=False`, and `proxy=None` for the WebSocket client), so a proxy set in the environment or in the Windows settings never sees the 127.0.0.1 traffic. Only `scripts/fetch_models.py` (downloads) honours proxy settings.
- Streaming chat completions in build b12924 include `timings` in the final chunk, so `LlamaClient.stream` takes token counts and speeds from there; the `/completion` + `/apply-template` fallback is not needed.
- `uv run pytest tests/engines/test_llm_integration.py --run-models -q` starts the real server with `configs/default.yaml` (fails with a clear message if the binary or model is missing) and checks the output grammar against it.

### Audio engines (sherpa-onnx: Silero VAD, Moonshine ASR, Piper TTS)

- `uv run python scripts/fetch_models.py` also fetches (from the `k2-fsa/sherpa-onnx` GitHub releases, pinned by sha256): Silero VAD v5 (2.3 MB) to `models/vad/`, Moonshine base English int8 (251 MB download) to `models/asr/moonshine/`, the Piper `en_US-ljspeech-medium` agent voice (67 MB) to `models/tts/piper/`, and the Piper `en_US-libritts_r-medium` multi-speaker voice (82 MB) to `models/tts/piper-users/` (simulated user turns in the benchmark harness; configured as `tts_user` in `configs/default.yaml`). Manifest entries may set `strip_top: true` to drop an archive's root directory so the config can point straight at `models/asr/moonshine` etc.
- All three engines run on the CPU through ONNX Runtime (2 threads each, `ONNX_THREADS` in `src/ova/audio.py`); no GPU is involved.
- **sherpa-onnx is pinned to 1.13.8 (with `sherpa-onnx-core==1.13.8`), not 2.x.** sherpa-onnx 2.0 removed the built-in espeak-ng phonemizer, so Piper voices produce no audio there (`Failed to convert ... to token IDs`). `sherpa-onnx-core` (it carries `onnxruntime.dll`) is listed explicitly because the lock otherwise omits it for 1.13.8; without it Windows loads its own older `C:\Windows\System32\onnxruntime.dll` (1.17.1) and the process dies with an access violation ("requested API version [28] is not available"). Revisit when Piper support in 2.x is documented.
- `uv run pytest tests/engines/test_audio_engines_integration.py --run-models -q` runs the three engines for real (TTS -> ASR round trip, VAD over silence + speech + silence).

### Web demo (`ova serve`)

- `uv run ova serve --config configs/default.yaml` starts llama-server (as above), loads Silero VAD, Moonshine and Piper once, and serves the demo at **http://127.0.0.1:8765** (startup ~5-10 s on the reference machine). Ctrl+C (or Ctrl+Break) shuts down uvicorn and stops llama-server; nothing is left running. Demo turn traces are appended to `data/traces/serve-<timestamp>.jsonl` (git-ignored). The demo's LLM is LoRA v1 (`models/llm/ft/v1/model-q4_k_m.gguf`, git-ignored: built by the fine-tune steps below or copied from the reference machine, sha256 in `docs/ASSETS.md`); `--config configs/demo-base.yaml` runs the downloaded base model instead.
- **Session files.** Each browser connection gets a folder `data/sessions/<YYYYMMDD-HHMMSS>/` (git-ignored; `…-2` when two start in the same second; its path is logged at connection time) with `events.jsonl` (every event sent to the browser and every JSON message received, one line each, with a time and a direction), `metrics.csv` (one row per finished turn) and, only while Record is on, `transcript.md` (a readable log of each turn: what was heard or typed, the rules verdict, the decision, the action, what the agent said). With **Record off** (the default) no words reach the session files or the traces: heard, typed, spoken and generated text, tool arguments and results, memory facts and destinations are blanked in `events.jsonl`, `metrics.csv` and the trace written to `data/traces/` (lengths and numbers are kept). One exception: the agent's memory, `data/memory.sqlite`, still stores each turn's text (what the user said and the agent's reply) and the facts saved by "remember", whatever Record says, because the agent needs them for the next turns. **Record on**: start the server with `--record` (`uv run ova serve --config configs/default.yaml --record`) or use the Record switch in the cockpit; the switch changes it for the rest of that connection (a new connection starts again as `--record` says), and `/api/info` reports the start state as `record`.
- **Metrics columns.** `metrics.csv` has the columns of `configs/session_metrics.yaml`, in that order. Edit the list to remove, add or reorder columns; the catalogue is `src/ova/server/session_metrics.py`. The default list leaves out `eot_delay_ms` and `v2v_ms`: they need the known end of speech of a scripted benchmark turn, so a live session always leaves them empty (add them back by name if wanted). A name outside the catalogue, or a repeated one, stops `ova serve` at start (before llama-server) with a message naming it and exit code 2. The same happens when `trip_start_place` in a live-trip config is not on the route of `configs/trip.yaml`.
- **Pages.** `http://127.0.0.1:8765/` is the cockpit (the demo stories on keys 1-5 run in the live session; `configs/scenery.yaml` holds the windshield's towns and tunnels, display only, served as `/api/scenery`), `/engineering/` the engineering view and `/results/` the saved benchmark runs.
- The server only binds to a loopback address (`server.host` must be 127.0.0.1/localhost) and the page loads nothing from the internet (plain HTML/JS/CSS, no CDN, no web fonts; a `default-src 'self'` Content-Security-Policy enforces it). The FastAPI docs pages are disabled because they load from a CDN. Other web pages open in the same browser cannot drive the demo: a request whose Host header is not 127.0.0.1/localhost gets HTTP 400, and a `/ws` handshake with an Origin other than `http://127.0.0.1:8765` / `http://localhost:8765` is refused (code 1008); clients that send no Origin (scripts) are allowed, and must send the `hello` message within 5 s.
- Browser: a recent **Chrome or Edge** (AudioWorklet + `getUserMedia`). Open `http://127.0.0.1:8765` (or `http://localhost:8765`; both count as secure contexts, so the microphone works without HTTPS): the cockpit connects at once (typed turns work straight away); press **Talk to Asid** and allow the microphone to speak. On `/engineering/` press **Start** instead. Headphones are recommended: the page asks for the browser's echo cancellation, but agent audio leaking into the mic can still trigger a barge-in.
- One client at a time: a second tab is disconnected with "busy" (WebSocket close code 1013) while the first is connected.
- uvicorn needs a WebSocket library to serve `/ws`; the project depends on **`websockets`** (pure Python with an optional C speed-up; also used as the client in `scripts/e2e_ws_check.py`).
- `uv run python scripts/e2e_ws_check.py` checks the demo end to end with the real models, without a microphone: it starts `ova serve`, streams user speech synthesised with the simulated-user voice to `/ws` at real-time pace, checks a tool call, a two-pass answer, a barge-in, that every socket of the server and llama-server is on 127.0.0.1, the cockpit events of a typed turn, the story `demo-eta`, the session files in `data/sessions/`, and that Ctrl+Break leaves no llama-server behind. Server output goes to `data/logs/e2e-serve-<timestamp>.log`. Needs ports 8080 and 8765 free.

### Benchmark harness (`ova synth-user-turns`, `ova bench`, `ova report`)

Nothing new to install; it uses the assets above. Needs port 8080 free (the bench starts its own llama-server; if one is left over, the start fails with a "port in use" message).

1. Simulated-user speech (once per scenario file, needed for audio mode only):
   `uv run ova synth-user-turns --scenarios scenarios/smoke.yaml --out data/user_turns/smoke`
   writes `<scenario>/<n>.wav` (16 kHz) + `<n>.json` (`speech_end_s`, text, speaker) and `turns.json`, spoken by the `tts_user` voice of `configs/default.yaml` (Piper LibriTTS-R, CC BY 4.0, synthetic user speech only). `--speakers 0,1,2,3,4` (default) are the speaker ids, cycled per scenario. Takes a few seconds.
2. A run (one config, one mode):
   `uv run ova bench --config configs/bench/strix-igpu.yaml --scenarios scenarios/smoke.yaml --mode text|audio --repeats 3 --out results/raw/<run>`
   writes `results/raw/<run>/<config_id>-<mode>-<timestamp>/traces.jsonl` (one line per user turn) and `run.json` (config, git commit and dirty flag, Python and package versions, OS/CPU/GPU and Windows GPU driver version, llama.cpp tag, `llama-server --version` and launch arguments, the GGUF's sha256 checked against the manifest, cold start, peak RSS; in audio mode each user-turn clip's scenario, turn, text, speaker, `speech_end_s` and WAV sha256; every null field has its reason under `unavailable`). `results/raw/` is git-ignored. Audio mode reads the clips from `data/user_turns/<scenarios file stem>` unless `--user-turns` says otherwise, and runs in real time (smoke, 1 repeat: ~1 min; text mode: ~15 s).
3. The report: `uv run ova report "results/raw/<run>/*/traces.jsonl" --out <report.md>` (the CLI expands the glob itself, so it works from PowerShell) - one table per config x mode with p50/p95/n per stage.

### Test-set recordings (`ova record`, M2)

`sounddevice` (PortAudio, installed by `uv sync`) records from the microphone; nothing else to install.

1. Microphone: in Windows Sound settings > Input > the microphone's properties, turn **off** audio enhancements / noise suppression / automatic gain for the device (they change the audio differently from take to take), set the input level so that normal speech peaks around -12 dBFS (the recorder flags takes that clip), and use the same microphone, room and distance for the M4 voice recordings.
2. `uv run ova record --list-devices` lists inputs; pass `--device <index or name>` if the default is not the right one.
3. `uv run ova record --script testsets/asr/script-en.yaml --out data/recordings/asr-en --manifest testsets/asr/recordings-en.json --notes "<room, mic, distance>"` - shows each utterance; Enter starts, Enter stops; then Enter keeps, `r` redoes, `s` skips, `q` quits. Re-running resumes at the first missing utterance. WAVs are 48 kHz mono PCM_24 under `data/` (git-ignored); the manifest (sha256, duration, peak, RMS, flagged problems, missing ids) is committed.
4. Scenario user turns for audio-mode runs: `--layout user_turns` with a script from `uv run ova script-from-scenarios` writes the `ova synth-user-turns` layout (16 kHz, `<turn>.json` with `speech_end_s`), usable with `ova bench --mode audio --user-turns <dir>`.

Bench configs: `configs/bench/strix-cpu.yaml` (LLM on the CPU: `n_gpu_layers: 0` and `device: none`, i.e. `llama-server -dev none`) and `configs/bench/strix-igpu.yaml` (LLM on the Radeon 8050S via Vulkan, `n_gpu_layers: 99`). They are full copies of `configs/default.yaml` (the config loader has no inheritance) with only `config_id`, `backend_label` and the LLM placement changed; VAD, ASR and TTS run on the CPU in both. `-dev none` matters: with `-ngl 0` alone the Vulkan build still runs large prompt batches on the iGPU (op offload, default on) - on the reference machine a 1690-token prompt was processed at 1091 tok/s with `-ngl 0` and 777 tok/s with `-ngl 0 -dev none` (one sample each).

### Fine-tune (milestone 5 work, `python -m ova.finetune`, `scripts/train_lora.py`)

Training and data generation only; the runtime never needs any of this. Plan: `docs/superpowers/plans/2026-12-06-fine-tune.md`.

1. Assets (ask the author first): `uv run python scripts/fetch_models.py --only <name>` for `qwen3-1.7b-hf-*` (10 entries: training base), `writer-qwen3.5-35b-a3b-q4_k_m`, `judge-granite-4.0-h-small-q4_k_m`, `rocm-torch-2.9.1`, `rocm-sdk-core-7.2.1`, `rocm-sdk-libraries-custom-7.2.1`, `rocm-meta-7.2.1`, `llama-cpp-src`. A file already on disk elsewhere can be hard-linked to its `dest` first; `fetch_models.py` then only verifies its sha256.
2. Training environment (Windows + AMD GPU; AMD documents this PyTorch build without training support, it trains anyway): `uv venv --python 3.12 bin/venv-train`, then `uv pip install --python bin/venv-train/Scripts/python.exe -r configs/train-env-windows-rocm.txt` (torch 2.9.1+rocm7.2.1, transformers 5.25.0, peft 0.22.0, accelerate 1.16.0, gguf from the llama.cpp source, sentencepiece, protobuf; about 5 GB). Check: `bin/venv-train/Scripts/python.exe -I -c "import torch; print(torch.cuda.get_device_name(0))"` prints the Radeon.
3. Data: `uv run python -m ova.finetune generate --n 2400 --seed 11 --out data/finetune/v1` (starts the writer with 4 parallel slots on port 8090 and a CPU llama-server with the agent's base GGUF on 8091 for exact token counts; resumable), then `... judge --out data/finetune/v1` (the judge on port 8092), then `... build --out data/finetune/v1` (`dataset/train.jsonl`, `val.jsonl`, `stats.json`). Writer and judge do not fit in memory together on the reference machine; run the steps one after the other.
4. Chat template: `bin/venv-train/Scripts/python.exe -I scripts/check_chat_template.py --data data/finetune/v1/dataset --port <port>` against a llama-server started with the GGUF under test compares the training prompts with llama-server's `/apply-template` (all identical for both the unsloth and the self-converted Qwen3-1.7B GGUF on 2026-12-06).
5. Training: `bin/venv-train/Scripts/python.exe -I scripts/train_lora.py --data data/finetune/v1/dataset --out models/llm/ft/v1` (LoRA, then merge, `convert_hf_to_gguf.py` and `llama-quantize` to `models/llm/ft/v1/model-q4_k_m.gguf`). Do not run it while the writer or the judge is loaded. It saves `<out>/checkpoint.pt` every 25 steps (`--checkpoint-every`: LoRA weights, optimizer, scheduler, RNG and batch order) and resumes from it when run again with the same data and arguments (it refuses a checkpoint from other data or arguments; `--fresh` starts over); `--no-export` stops after the adapter and `report.json` (smoke runs).
6. Comparison configs: `configs/finetune/base-selfconv.yaml` (base model through the same export chain) and `configs/finetune/ft-v1.yaml`, copies of `configs/bench/strix-igpu.yaml` (fixed trip and clock, as every benchmark needs) with only `config_id`, `backend_label` and `llm.model_path` changed; used with `ova bench --split dev`.
7. LoRA v2 (spec `docs/superpowers/specs/2026-12-08-car-state-and-lora-v2-design.md`), data with the benchmark's history budget: `uv run python -m ova.finetune generate --config configs/bench/strix-igpu.yaml --n 1400 --seed 21 --weights new=3 --out data/finetune/v2` (`--weights new=3`: the five v2 features of `src/ova/finetune/plan.py` three times as often; `name=k,name=k` also works), then `... judge --config configs/bench/strix-igpu.yaml --out data/finetune/v2`, then `... replay --from data/finetune/v1 --out data/finetune/v2 --config configs/bench/strix-igpu.yaml` (v1's kept dialogues, replayed with the current prompt as `v1-<id>` with their verdicts; a dialogue whose pass two or checks changed is dropped; CPU tokenizer on 8091, no GPU), then `... build --out data/finetune/v2`, the chat-template check (step 4) and training as in step 5 with `data/finetune/v2/dataset` and `models/llm/ft/v2`. The same round in one resumable runner: `powershell -ExecutionPolicy Bypass -File scripts/finetune_run.ps1 -Phase data` (generate, a retry pass for dialogues that failed on an error, judge and its retry, replay, build), then the chat-template check by hand, then `... -Phase train` (training with `--imatrix 200`, as v1). After a crash or power loss run the same command again: dialogues and verdicts are appended one fsync'd line at a time and a cut or failed line is removed and redone on resume, training resumes from its checkpoint, finished steps leave a marker in `data/finetune/<run>/.done/` and are skipped. Logs: `data/finetune/<run>-<step>.log`, timeline `data/finetune/<run>-pipeline.log`. Generation, judging and training keep Windows from sleeping on idle while they run (closing the lid still suspends).

### Recording the demo video (milestone 7)

The spec asks for a 2-minute video with live latency on screen (G5). Recording is not part of the project's runtime, and the recording tool is not a project asset: install **OBS Studio** (free, GPL-2.0, works offline) from https://obsproject.com/. To edit, use Clipchamp (bundled with Windows 11) for cuts and titles, or DaVinci Resolve (free) for more control.

1. Start the demo with Record on: `uv run ova serve --config configs/demo-v2.yaml --record` (or `configs/default.yaml`), so that the session folder in `data/sessions/` keeps the numbers shown in the video.
2. The latency overlay is already on screen: `/engineering/` shows each turn's stage timeline and the cockpit shows the turn's timing. Capture the browser window; no added graphics are needed.
3. OBS settings:
   - **Sources:** a *Window Capture* of the browser; *Audio Input Capture* (microphone) and *Desktop Audio* (the agent's voice).
   - **Audio tracks:** in *Settings → Output*, choose *Output Mode: Advanced*, then under *Recording* enable tracks 1 and 2. In *Edit → Advanced Audio Properties*, send the microphone to track 1 and Desktop Audio to track 2, so the two can be balanced while editing.
   - **Format:** record to MKV, which survives a crash, then convert it with *File → Remux Recordings* to MP4 for editing. Use 1920×1080 at 30 fps.
4. Wear headphones: agent audio from the speakers reaches the microphone and can trigger a barge-in.
5. Show that the demo is offline: switch on airplane mode on screen at the start.
6. Keep each turn at real speed: the video is about latency. Cut only between turns, and say so in the video.
7. If the agent speaks with the author's cloned voice, the video says so plainly (spec, consent and disclosure).
8. If the recording missed the agent's audio (OBS captured the microphone only), `uv run python scripts/rebuild_agent_voice.py --session data/sessions/<id> --config <the config the session ran> --video-start <first frame, ISO> --offset <s> --duration <video s> --out agent.wav` rebuilds it from the session: the sentences sent to the browser, synthesised again with the same Piper voice and placed at the browser's playback start (Piper adds a little randomness, so lengths can differ by a few tenths of a second). `--offset` is how far the session clock runs ahead of the video: compare one user turn's speech onset in the video with its `vad` event in `events.jsonl` (1.1 s for the 2026-12-10 recording). Mix it with the recording's audio in ffmpeg, and say in the video that the agent's voice is re-synthesised.

All steps work as of milestone 1. Steps 2 and 4 without `--run-models` (`uv sync`, `uv run pytest -q`) need no models; step 3 fetches what the `--run-models` tests, the web demo (`ova serve`, `scripts/e2e_ws_check.py`) and the benchmark harness (`ova synth-user-turns`, `ova bench`) need; `ova report` needs only recorded traces. `docs/STATUS.md` lists every command that works.

`uv sync` installs the runtime dependencies (numpy, scipy, sherpa-onnx, httpx, FastAPI, uvicorn, websockets, pydantic v2, PyYAML, psutil, soundfile, sounddevice) and the dev group (pytest, pytest-asyncio, ruff) into `.venv`, and installs the project itself (import name `ova`, source in `src/ova`, console script `ova`). Python is pinned to 3.12 in `.python-version`.
