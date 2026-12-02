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

Steps 2 and 4 (`uv sync`, `uv run pytest -q`) work now and need no models; step 3 and the `--run-models` part of step 4 now work for the LLM engine; the other engines arrive as milestone 1 is implemented (see `docs/STATUS.md`).

`uv sync` installs the runtime dependencies (numpy, scipy, sherpa-onnx, httpx, FastAPI, uvicorn, pydantic v2, PyYAML, psutil, soundfile) and the dev group (pytest, pytest-asyncio, ruff) into `.venv`, and installs the project itself (import name `ova`, source in `src/ova`). Python is pinned to 3.12 in `.python-version`.
