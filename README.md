# offline-voice-agent

Work in progress: an offline, on-device voice agent (VAD + streaming ASR, small GGUF LLM with grammar-constrained tool calls, streaming TTS), measured per stage on several hardware back-ends.
See `docs/STATUS.md` for the current state and `docs/SETUP.md` for setup.

Run the tests: `uv sync`, then `uv run pytest -q`.
