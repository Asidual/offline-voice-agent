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
WINDOW_S = WINDOW / SAMPLE_RATE  # 0.032 s


@dataclass
class VADEvent:
    kind: Literal["speech_start", "end_of_turn"]
    samples: np.ndarray | None = None  # the whole speech segment, for "end_of_turn"


class SileroVAD:
    """Feed it 320-sample frames; it re-windows them to 512 samples for the model.

    Two detectors share the same windows:
    - the turn detector (`min_silence_duration = end_of_turn_silence_ms`, `min_speech_duration =
      min_speech_ms`) drives the events. `speech_start` fires once speech has lasted
      `min_speech_ms`; `end_of_turn` carries the finished segment (padding included, as sherpa cuts
      it) after `end_of_turn_silence_ms` of silence. A noise blip shorter than `min_speech_ms`
      yields no event at all.
    - a second detector with one-window (32 ms) hysteresis backs `is_speech`.

    `is_speech` is close to a per-window flag. Measured with real speech it turns True ~100-160 ms
    after the audio starts (this includes the voice's own lead-in; a few 32 ms windows) and False
    ~5-90 ms after speech stops (one or two windows plus the 20 ms frame granularity); a 250 ms
    burst keeps it True for ~160-290 ms. Use it to time how long the user has been speaking
    (barge-in). It is *not* the segment state of the turn detector, which stays open for
    `end_of_turn_silence_ms` after speech.
    """

    def __init__(self, cfg: VADCfg) -> None:
        def make(min_silence_s: float, min_speech_s: float, buffer_s: float):
            config = sherpa_onnx.VadModelConfig(
                silero_vad=sherpa_onnx.SileroVadModelConfig(
                    model=str(cfg.model_path),
                    threshold=cfg.threshold,
                    min_silence_duration=min_silence_s,
                    min_speech_duration=min_speech_s,
                    window_size=WINDOW,
                    max_speech_duration=MAX_SPEECH_S,
                ),
                sample_rate=SAMPLE_RATE,
                num_threads=ONNX_THREADS,
                debug=False,
            )
            return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=buffer_s)

        self._vad = make(cfg.end_of_turn_silence_ms / 1000, cfg.min_speech_ms / 1000, BUFFER_S)
        self._fast = make(WINDOW_S, WINDOW_S, MAX_SPEECH_S + 10)  # only its on/off flag is used
        self._pending = np.zeros(0, np.float32)
        self._was_speech = False

    @property
    def is_speech(self) -> bool:
        """Speech in the most recent windows (see the class docstring for the exact delays)."""
        return bool(self._fast.is_speech_detected())

    def process(self, frame: np.ndarray) -> list[VADEvent]:
        events: list[VADEvent] = []
        self._pending = np.concatenate([self._pending, np.asarray(frame, np.float32)])
        while len(self._pending) >= WINDOW:
            window, self._pending = self._pending[:WINDOW], self._pending[WINDOW:]
            self._vad.accept_waveform(window)
            self._fast.accept_waveform(window)
            while not self._fast.empty():  # its segments are not needed; keep the buffer empty
                self._fast.pop()
            speech = bool(self._vad.is_speech_detected())
            if speech and not self._was_speech:
                events.append(VADEvent("speech_start"))
            self._was_speech = speech
            while not self._vad.empty():
                events.append(VADEvent("end_of_turn", np.asarray(self._vad.front.samples, np.float32)))
                self._vad.pop()
        return events

    def reset(self) -> None:
        self._vad.reset()
        self._fast.reset()
        self._pending = np.zeros(0, np.float32)
        self._was_speech = False
