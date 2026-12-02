"""Silero VAD (sherpa-onnx): 20 ms frames in, speech_start / end_of_turn events out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import sherpa_onnx

from ova.audio import ONNX_THREADS, SAMPLE_RATE
from ova.config import VADCfg

WINDOW = 512  # samples per Silero window at 16 kHz (32 ms)
MAX_SPEECH_S = 60.0  # sherpa force-splits a segment at this length; longer than any turn
BUFFER_S = 120.0  # capacity of sherpa's segment buffer


@dataclass
class VADEvent:
    kind: Literal["speech_start", "end_of_turn"]
    samples: np.ndarray | None = None  # the whole speech segment, for "end_of_turn"


class SileroVAD:
    """Feed it 320-sample frames; it re-windows them to 512 samples for the model.

    `end_of_turn` carries the finished segment (padding included, as sherpa cuts it). A noise blip
    shorter than `min_speech_ms` yields a `speech_start` but no `end_of_turn`; use `is_speech`
    (speech in the latest window) to follow what the detector currently hears.
    """

    def __init__(self, cfg: VADCfg) -> None:
        config = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(cfg.model_path),
                threshold=cfg.threshold,
                min_silence_duration=cfg.end_of_turn_silence_ms / 1000,
                min_speech_duration=cfg.min_speech_ms / 1000,
                window_size=WINDOW,
                max_speech_duration=MAX_SPEECH_S,
            ),
            sample_rate=SAMPLE_RATE,
            num_threads=ONNX_THREADS,
            debug=False,
        )
        self._vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=BUFFER_S)
        self._pending = np.zeros(0, np.float32)
        self._was_speech = False

    @property
    def is_speech(self) -> bool:
        return bool(self._vad.is_speech_detected())

    def process(self, frame: np.ndarray) -> list[VADEvent]:
        events: list[VADEvent] = []
        self._pending = np.concatenate([self._pending, np.asarray(frame, np.float32)])
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            self._vad.accept_waveform(window)
            speech = self.is_speech
            if speech and not self._was_speech:
                events.append(VADEvent("speech_start"))
            self._was_speech = speech
            while not self._vad.empty():
                events.append(VADEvent("end_of_turn", np.asarray(self._vad.front.samples, np.float32)))
                self._vad.pop()
        return events

    def reset(self) -> None:
        self._vad.reset()
        self._pending = np.zeros(0, np.float32)
        self._was_speech = False
