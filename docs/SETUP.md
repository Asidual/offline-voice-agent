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

Steps 2 and 4 (`uv sync`, `uv run pytest -q`) work now and need no models; step 3 and the `--run-models` part of step 4 work for the LLM and audio engines; the rest arrives as milestone 1 is implemented (see `docs/STATUS.md`).

`uv sync` installs the runtime dependencies (numpy, scipy, sherpa-onnx, httpx, FastAPI, uvicorn, pydantic v2, PyYAML, psutil, soundfile) and the dev group (pytest, pytest-asyncio, ruff) into `.venv`, and installs the project itself (import name `ova`, source in `src/ova`). Python is pinned to 3.12 in `.python-version`.
