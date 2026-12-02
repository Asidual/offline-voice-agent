"""Simulated-user speech for audio-mode runs: each scenario turn as a 16 kHz WAV.

Layout: ``<out>/<scenario>/<n>.wav`` (turn n, from 0) + ``<n>.json`` with ``speech_end_s`` (where
the speech ends in the clip), the text and the speaker; ``<out>/turns.json`` lists the voice and
speakers. The voice is `tts_user` (Piper LibriTTS-R, CC BY 4.0), used only for synthetic user
speech; speakers cycle per scenario (scenario i speaks with ``speaker_ids[i % len]``).

Speech end: the end of the last run of `END_MIN_WINDOWS` consecutive 10 ms windows whose RMS
exceeds `END_DBFS`. Isolated loud windows (clicks, the voice's noise floor) do not count. A soft
word ending under the level makes the recorded end slightly early, which makes `eot_delay_ms`
and `v2v_ms` slightly longer (pessimistic), never shorter.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

import numpy as np
import soundfile as sf

from ova.audio import SAMPLE_RATE, resample
from ova.bench.scenarios import Scenario

WINDOW_MS = 10
END_DBFS = -40.0
END_MIN_WINDOWS = 3
SYNTH_HINT = "run `ova synth-user-turns` for these scenarios first"


class UserVoice(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def synthesize(self, text: str, speaker_id: int | None = None) -> np.ndarray: ...


@dataclass
class UserTurnClip:
    samples: np.ndarray  # 16 kHz mono float32
    speech_end_s: float
    text: str
    speaker_id: int | None  # None when the clip's JSON does not say
    wav_sha256: str


def speech_end_s(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """End of the last loud run in `x` (see the module docstring), in seconds."""
    n = sample_rate * WINDOW_MS // 1000
    level = 10 ** (END_DBFS / 20)
    windows = len(x) // n
    rms = np.sqrt(np.mean(np.square(x[: windows * n].reshape(windows, n), dtype=np.float64), 1))
    loud = rms > level
    run = 0
    end = None
    for k, is_loud in enumerate(loud):
        run = run + 1 if is_loud else 0
        if run >= END_MIN_WINDOWS:
            end = k + 1
    if end is None:
        raise ValueError("no speech found in the clip")
    return end * WINDOW_MS / 1000


def synth_user_turns(
    scenarios: list[Scenario], voice: UserVoice, out_dir: Path, speaker_ids: list[int]
) -> list[Path]:
    """Synthesise every turn; returns the WAV paths."""
    if not speaker_ids:
        raise ValueError("speaker_ids must not be empty")
    out_dir = Path(out_dir)
    paths: list[Path] = []
    turns_meta = []
    for i, scenario in enumerate(scenarios):
        sid = speaker_ids[i % len(speaker_ids)]
        d = out_dir / scenario.id
        d.mkdir(parents=True, exist_ok=True)
        for n, text in enumerate(t.user for t in scenario.turns):
            x = resample(voice.synthesize(text, speaker_id=sid), voice.sample_rate, SAMPLE_RATE)
            x = np.clip(np.asarray(x, np.float32), -1.0, 1.0)
            end = speech_end_s(x)
            wav = d / f"{n}.wav"
            sf.write(wav, x, SAMPLE_RATE, subtype="PCM_16")
            meta = {
                "speech_end_s": end,
                "duration_s": round(len(x) / SAMPLE_RATE, 3),
                "text": text,
                "speaker_id": sid,
            }
            (d / f"{n}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            turns_meta.append({"scenario": scenario.id, "turn": n, **meta})
            paths.append(wav)
    manifest = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "speaker_ids": list(speaker_ids),
        "speech_end_rule": f"end of the last run of {END_MIN_WINDOWS} consecutive "
        f"{WINDOW_MS} ms windows above {END_DBFS} dBFS RMS",
        "turns": turns_meta,
    }
    (out_dir / "turns.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return paths


def load_user_turns(turns_dir: Path, scenarios: list[Scenario]) -> dict[tuple[str, int], UserTurnClip]:
    """Every scenario turn's clip, keyed by (scenario id, turn index). Fails if a clip is missing,
    not 16 kHz mono, or was synthesised for a different text."""
    turns_dir = Path(turns_dir)
    clips: dict[tuple[str, int], UserTurnClip] = {}
    for scenario in scenarios:
        for n, text in enumerate(t.user for t in scenario.turns):
            wav, meta_path = turns_dir / scenario.id / f"{n}.wav", turns_dir / scenario.id / f"{n}.json"
            if not wav.exists() or not meta_path.exists():
                raise FileNotFoundError(f"missing {wav} or {meta_path}; {SYNTH_HINT}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("text", text) != text:
                raise ValueError(
                    f"{meta_path} was synthesised for {meta['text']!r}, the scenario says "
                    f"{text!r}; re-run `ova synth-user-turns`"
                )
            samples, sr = sf.read(wav, dtype="float32", always_2d=False)
            if sr != SAMPLE_RATE or samples.ndim != 1:
                raise ValueError(f"{wav}: expected 16 kHz mono, got {sr} Hz, shape {samples.shape}")
            clips[(scenario.id, n)] = UserTurnClip(
                samples,
                float(meta["speech_end_s"]),
                text,
                meta.get("speaker_id"),
                hashlib.sha256(wav.read_bytes()).hexdigest(),
            )
    return clips
