# Test sets

_Draft (M2 Task 10): completed at the freeze with the counts, splits, sign-off, the one-speaker limitation and how the freeze works._

## Recordings: where the audio lives

Decision by the author (2026-12-04): the WAV recordings are **not** committed. They live only under `data/recordings/` (git-ignored) and the author keeps a backup outside the repository. What is committed is one manifest per recorded set, with the sha256, duration and checks of every take:

| Set | Script | Recordings (local) | Manifest (committed) |
|---|---|---|---|
| ASR, English (165) | `asr/script-en.yaml` | `data/recordings/asr-en/` | `asr/recordings-en.json` |
| ASR, Italian (45) | `asr/script-it.yaml` | `data/recordings/asr-it/` | `asr/recordings-it.json` |
| TTS held-out, English (50) | `tts/heldout-en.yaml` | `data/recordings/tts-heldout/` | `tts/recordings-heldout.json` |
| End-to-end turns (7) | `asr/script-e2e.yaml` | `data/user_turns/e2e-author/` | `asr/recordings-e2e.json` |

`ova freeze --check --data` compares the local WAVs with the frozen sha256s, so a restored backup is verified before use. On another PC the recordings must be copied from the author's backup; they cannot be fetched.

## Noisy versions

Cabin noise from DEMAND TCAR (channel 1, `docs/ASSETS.md`), mixed at 20, 10 and 5 dB SNR with a fixed seed (`asr/noise.yaml`). The noisy files are derived data: they stay under `data/asr_noisy/` and are regenerated with `uv run ova make-noisy --in data/recordings/asr-en --out data/asr_noisy/en` (and `it`).
