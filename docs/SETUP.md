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

Python must be 3.12: AMD's PyTorch-on-Windows (ROCm) builds, needed later for the large TTS model, support 3.12 only.

## Steps

1. `git clone https://github.com/Asidual/offline-voice-agent.git` (private; needs access).
2. `uv sync`
3. Fetch assets listed in `docs/ASSETS.md`: `uv run python scripts/fetch_models.py` (verifies sha256).
4. `uv run pytest -q`, then `uv run pytest --run-models -q`.

### LLM engine (llama.cpp)

- `uv run python scripts/fetch_models.py` downloads the Windows x64 **Vulkan** build of llama.cpp (`b12924`, ~38 MB) into `bin/llama.cpp/` and the Qwen3-1.7B Q4_K_M GGUF (~1.1 GB) into `models/llm/`. It needs internet only for this step; at runtime everything stays on 127.0.0.1.
- The Vulkan build uses the GPU through the normal AMD graphics driver; nothing else to install. (Observed on the reference machine: the log shows layers on `Vulkan0`, startup ~1-3 s.)
- `LlamaServer` launches `bin/llama.cpp/llama-server.exe -m <model> --port 8080 -c 4096 -ngl 99 --host 127.0.0.1` and writes its output to `data/logs/llama-server-<timestamp>.log` (git-ignored). If the server does not become healthy or exits early, the error message includes the tail of that log.
- Streaming chat completions in build b12924 include `timings` in the final chunk, so `LlamaClient.stream` takes token counts and speeds from there; the `/completion` + `/apply-template` fallback is not needed.
- `uv run pytest tests/engines/test_llm_integration.py --run-models -q` starts the real server with `configs/default.yaml` (fails with a clear message if the binary or model is missing) and checks the output grammar against it.

### Audio engines (sherpa-onnx: Silero VAD, Moonshine ASR, Piper TTS)

- `uv run python scripts/fetch_models.py` also fetches (from the `k2-fsa/sherpa-onnx` GitHub releases, pinned by sha256): Silero VAD v5 (2.3 MB) to `models/vad/`, Moonshine base English int8 (251 MB download) to `models/asr/moonshine/`, the Piper `en_US-ljspeech-medium` agent voice (67 MB) to `models/tts/piper/`, and the Piper `en_US-libritts_r-medium` multi-speaker voice (82 MB) to `models/tts/piper-users/` (simulated user turns in the benchmark harness; configured as `tts_user` in `configs/default.yaml`). Manifest entries may set `strip_top: true` to drop an archive's root directory so the config can point straight at `models/asr/moonshine` etc.
- All three engines run on the CPU through ONNX Runtime (2 threads each, `ONNX_THREADS` in `src/ova/audio.py`); no GPU is involved.
- **sherpa-onnx is pinned to 1.13.8 (with `sherpa-onnx-core==1.13.8`), not 2.x.** sherpa-onnx 2.0 removed the built-in espeak-ng phonemizer, so Piper voices produce no audio there (`Failed to convert ... to token IDs`). `sherpa-onnx-core` (it carries `onnxruntime.dll`) is listed explicitly because the lock otherwise omits it for 1.13.8; without it Windows loads its own older `C:\Windows\System32\onnxruntime.dll` (1.17.1) and the process dies with an access violation ("requested API version [28] is not available"). Revisit when Piper support in 2.x is documented.
- `uv run pytest tests/engines/test_audio_engines_integration.py --run-models -q` runs the three engines for real (TTS -> ASR round trip, VAD over silence + speech + silence).

### Web demo (`ova serve`)

- `uv run ova serve --config configs/default.yaml` starts llama-server (as above), loads Silero VAD, Moonshine and Piper once, and serves the demo at **http://127.0.0.1:8765** (startup ~5-10 s on the reference machine). Ctrl+C (or Ctrl+Break) shuts down uvicorn and stops llama-server; nothing is left running. Demo turn traces are appended to `data/traces/serve-<timestamp>.jsonl` (git-ignored).
- The server only binds to a loopback address (`server.host` must be 127.0.0.1/localhost) and the page loads nothing from the internet (plain HTML/JS/CSS, no CDN, no web fonts; a `default-src 'self'` Content-Security-Policy enforces it). The FastAPI docs pages are disabled because they load from a CDN.
- Browser: a recent **Chrome or Edge** (AudioWorklet + `getUserMedia`). Open `http://127.0.0.1:8765` (or `http://localhost:8765`; both count as secure contexts, so the microphone works without HTTPS), press **Start** and allow the microphone. Headphones are recommended: the page asks for the browser's echo cancellation, but agent audio leaking into the mic can still trigger a barge-in.
- One client at a time: a second tab is disconnected with "busy" (WebSocket close code 1013) while the first is connected.
- uvicorn needs a WebSocket library to serve `/ws`; the project depends on **`websockets`** (pure Python with an optional C speed-up; also used as the client in `scripts/e2e_ws_check.py`).
- `uv run python scripts/e2e_ws_check.py` checks the demo end to end with the real models, without a microphone: it starts `ova serve`, streams user speech synthesised with the simulated-user voice to `/ws` at real-time pace, checks a tool call, a two-pass answer, a barge-in, that every socket of the server and llama-server is on 127.0.0.1, and that Ctrl+Break leaves no llama-server behind. Server output goes to `data/logs/e2e-serve-<timestamp>.log`. Needs ports 8080 and 8765 free.

Steps 2 and 4 (`uv sync`, `uv run pytest -q`) work now and need no models; step 3 and the `--run-models` part of step 4 work for the LLM and audio engines; the rest arrives as milestone 1 is implemented (see `docs/STATUS.md`).

`uv sync` installs the runtime dependencies (numpy, scipy, sherpa-onnx, httpx, FastAPI, uvicorn, websockets, pydantic v2, PyYAML, psutil, soundfile) and the dev group (pytest, pytest-asyncio, ruff) into `.venv`, and installs the project itself (import name `ova`, source in `src/ova`, console script `ova`). Python is pinned to 3.12 in `.python-version`.
