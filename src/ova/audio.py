"""Audio helpers. Internal audio is 16 kHz mono float32 in [-1, 1], in 20 ms (320-sample) frames."""

from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

SAMPLE_RATE = 16000
FRAME_SAMPLES = 320  # 20 ms at 16 kHz
ONNX_THREADS = 2  # CPU threads for each sherpa-onnx engine (VAD, ASR, TTS); not configurable yet


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Polyphase resample of a mono signal; returns `x` itself when the rates are equal."""
    if sr_in == sr_out:
        return x
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


class FrameChunker:
    """Cuts an arbitrary-length sample stream into exact FRAME_SAMPLES frames, keeping the rest."""

    def __init__(self) -> None:
        self._rest = np.zeros(0, np.float32)

    def push(self, x: np.ndarray) -> list[np.ndarray]:
        buf = np.concatenate([self._rest, np.asarray(x, np.float32)])
        n = len(buf) // FRAME_SAMPLES
        self._rest = buf[n * FRAME_SAMPLES :]
        return [buf[i * FRAME_SAMPLES : (i + 1) * FRAME_SAMPLES] for i in range(n)]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * SAMPLE_RATE), np.float32)
