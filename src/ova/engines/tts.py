"""Piper TTS (VITS voices through sherpa-onnx)."""

from __future__ import annotations

import threading

import numpy as np
import sherpa_onnx

from ova.audio import ONNX_THREADS
from ova.config import TTSCfg


class PiperTTS:
    """One engine is shared by every turn and session; `synthesize` runs one call at a time
    (a turn revoked by a barge-in may still be synthesising in its worker thread when the next
    turn starts)."""

    def __init__(self, cfg: TTSCfg) -> None:
        d = cfg.model_dir
        models = sorted(d.glob("*.onnx"))
        if len(models) != 1:
            raise FileNotFoundError(f"expected exactly one .onnx voice in {d}, found {len(models)}")
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(models[0]),
                    tokens=str(d / "tokens.txt"),
                    data_dir=str(d / "espeak-ng-data"),
                ),
                num_threads=ONNX_THREADS,
                debug=False,
            ),
            max_num_sentences=1,
        )
        self._tts = sherpa_onnx.OfflineTts(config)
        self._speaker_id = cfg.speaker_id
        self._speed = cfg.speed
        self._lock = threading.Lock()

    @property
    def sample_rate(self) -> int:
        return int(self._tts.sample_rate)

    def synthesize(self, text: str, speaker_id: int | None = None) -> np.ndarray:
        """Speak `text` (with the configured speaker unless `speaker_id` is given, for
        multi-speaker voices); returns float32 mono samples at `sample_rate` (empty for blank
        text)."""
        if not text.strip():
            return np.zeros(0, np.float32)
        sid = self._speaker_id if speaker_id is None else speaker_id
        with self._lock:
            audio = self._tts.generate(text, sid=sid, speed=self._speed)
        return np.asarray(audio.samples, np.float32)
