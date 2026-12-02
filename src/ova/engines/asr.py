"""Moonshine ASR (sherpa-onnx, English, int8)."""

from __future__ import annotations

import numpy as np
import sherpa_onnx

from ova.audio import ONNX_THREADS, SAMPLE_RATE
from ova.config import ASRCfg

MIN_SAMPLES = SAMPLE_RATE // 10  # the Moonshine front end errors out on clips shorter than ~0.1 s


class MoonshineASR:
    def __init__(self, cfg: ASRCfg) -> None:
        d = cfg.model_dir
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine(
            preprocessor=str(d / "preprocess.onnx"),
            encoder=str(d / "encode.int8.onnx"),
            uncached_decoder=str(d / "uncached_decode.int8.onnx"),
            cached_decoder=str(d / "cached_decode.int8.onnx"),
            tokens=str(d / "tokens.txt"),
            num_threads=ONNX_THREADS,
            debug=False,
        )

    def transcribe(self, samples: np.ndarray) -> str:
        """Decode 16 kHz mono float32 audio; returns the stripped transcript.

        Clips under 0.1 s are too short for the model and give ''.
        """
        if len(samples) < MIN_SAMPLES:
            return ""
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, np.asarray(samples, np.float32))
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()
