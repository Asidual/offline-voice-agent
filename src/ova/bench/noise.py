"""Cabin noise mixed into the ASR recordings at fixed SNRs (spec section 7).

SNR is speech-active: the clean recording's power is measured over the 20 ms frames whose energy
is within `ACTIVE_RANGE_DB` of its loudest frame, so pauses do not lower it; the noise power is the
mean over the noise segment actually added. The segment starts at a random offset in the noise
recording (looped if shorter). If the mix would peak above `PEAK_LIMIT`, speech and noise are
scaled down together (the SNR is kept). Every file gets its own generator, derived from the seed,
the SNR and the utterance id, so any single file can be regenerated alone and identically.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from ova.audio import SAMPLE_RATE, resample

FRAME_MS = 20
ACTIVE_RANGE_DB = 30.0
PEAK_LIMIT = 0.99


def mean_power(x: np.ndarray) -> float:
    return float(np.mean(np.square(np.asarray(x, np.float64))))


def active_power(x: np.ndarray, sr: int) -> float:
    """Mean power over the frames within `ACTIVE_RANGE_DB` of the loudest frame."""
    n = sr * FRAME_MS // 1000
    frames = len(x) // n
    if frames == 0:
        return mean_power(x)
    e = np.mean(np.square(np.asarray(x[: frames * n], np.float64).reshape(frames, n)), 1)
    return float(np.mean(e[e >= e.max() * 10 ** (-ACTIVE_RANGE_DB / 10)]))


def mix_at_snr(
    clean: np.ndarray,
    noise: np.ndarray,
    snr_db: float,
    rng: np.random.Generator,
    peak_limit: float | None = PEAK_LIMIT,
) -> np.ndarray:
    """`clean` + a noise segment scaled to `snr_db` (both at the same sample rate)."""
    clean = np.asarray(clean, np.float64)
    noise = np.asarray(noise, np.float64)
    if len(noise) == 0:
        raise ValueError("empty noise recording")
    start = int(rng.integers(0, len(noise)))
    idx = (start + np.arange(len(clean))) % len(noise)
    seg = noise[idx]
    p_noise = mean_power(seg)
    if p_noise == 0:
        raise ValueError("silent noise segment")
    gain = np.sqrt(active_power(clean, SAMPLE_RATE) / (p_noise * 10 ** (snr_db / 10)))
    y = clean + gain * seg
    peak = float(np.max(np.abs(y)))
    if peak_limit is not None and peak > peak_limit:
        y *= peak_limit / peak
    return y.astype(np.float32)


@dataclass(frozen=True)
class NoiseConfig:
    noise_asset: str
    noise_file: Path
    snr_db: list[float]
    seed: int


def load_noise_config(path: Path) -> NoiseConfig:
    """`noise_file` is relative to the config file's directory."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return NoiseConfig(
        str(raw["noise_asset"]),
        (Path(path).parent / raw["noise_file"]).resolve(),
        [float(v) for v in raw["snr_db"]],
        int(raw["seed"]),
    )


def _rng(seed: int, snr_db: float, utterance_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}|{snr_db:g}|{utterance_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _load_16k(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(x[:, 0], sr, SAMPLE_RATE)


def make_noisy(recordings: Path, noise_file: Path, snrs: list[float], seed: int, out: Path) -> None:
    """`out/snr<NN>/<id>.wav` (16 kHz PCM_16) for every `<id>.wav` in `recordings`; existing
    files are kept (delete one to regenerate it)."""
    noise = _load_16k(Path(noise_file))
    for wav in sorted(Path(recordings).glob("*.wav")):
        clean = None
        for snr in snrs:
            target = Path(out) / f"snr{snr:02.0f}" / wav.name
            if target.exists():
                continue
            if clean is None:
                clean = _load_16k(wav)
            y = mix_at_snr(clean, noise, snr, _rng(seed, snr, wav.stem))
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            sf.write(part, y, SAMPLE_RATE, subtype="PCM_16", format="WAV")
            part.replace(target)
