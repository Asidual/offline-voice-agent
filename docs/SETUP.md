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

Steps 2 and 4 (`uv sync`, `uv run pytest -q`) work now and need no models; step 3 and the `--run-models` part of step 4 become valid as milestone 1 is implemented; see `docs/STATUS.md`.

`uv sync` installs the runtime dependencies (numpy, scipy, sherpa-onnx, httpx, FastAPI, uvicorn, pydantic v2, PyYAML, psutil, soundfile) and the dev group (pytest, pytest-asyncio, ruff) into `.venv`, and installs the project itself (import name `ova`, source in `src/ova`). Python is pinned to 3.12 in `.python-version`.
