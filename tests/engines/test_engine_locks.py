"""The shared ASR and TTS engines run one call at a time across threads (no models needed).

A turn revoked by a barge-in may still be synthesising in its worker thread when the next turn
starts, and `Runtime` shares one ASR across sessions while each session's `SerialDecoder` lock
only serialises that session's decodes.
"""

import threading
import time
from types import SimpleNamespace

import numpy as np

from ova.config import ASRCfg, TTSCfg
from ova.engines import asr as asr_mod
from ova.engines import tts as tts_mod


class Overlap:
    """Records the highest number of threads inside `enter`/`leave` at once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active = self.peak = 0

    def run(self, seconds: float = 0.05) -> None:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(seconds)
        with self._lock:
            self.active -= 1


def run_threads(fn, n: int = 4) -> None:
    threads = [threading.Thread(target=fn) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def test_piper_synthesize_runs_one_call_at_a_time(tmp_path, monkeypatch):
    overlap = Overlap()

    class FakeOfflineTts:
        sample_rate = 22050

        def __init__(self, config) -> None:
            pass

        def generate(self, text, sid, speed):
            overlap.run()
            return SimpleNamespace(samples=[0.0] * 10)

    fake = SimpleNamespace(
        OfflineTtsConfig=lambda **kw: kw,
        OfflineTtsModelConfig=lambda **kw: kw,
        OfflineTtsVitsModelConfig=lambda **kw: kw,
        OfflineTts=FakeOfflineTts,
    )
    monkeypatch.setattr(tts_mod, "sherpa_onnx", fake)
    (tmp_path / "voice.onnx").write_bytes(b"")
    tts = tts_mod.PiperTTS(TTSCfg(model_dir=tmp_path))
    run_threads(lambda: tts.synthesize("Hello there."))
    assert overlap.peak == 1


def test_moonshine_transcribe_runs_one_call_at_a_time(tmp_path, monkeypatch):
    overlap = Overlap()

    class FakeRecognizer:
        def create_stream(self):
            return SimpleNamespace(accept_waveform=lambda rate, x: None,
                                   result=SimpleNamespace(text=" hi "))

        def decode_stream(self, stream) -> None:
            overlap.run()

    fake = SimpleNamespace(
        OfflineRecognizer=SimpleNamespace(from_moonshine=lambda **kw: FakeRecognizer())
    )
    monkeypatch.setattr(asr_mod, "sherpa_onnx", fake)
    asr = asr_mod.MoonshineASR(ASRCfg(model_dir=tmp_path, partial_interval_ms=400))
    results: list[str] = []
    run_threads(lambda: results.append(asr.transcribe(np.zeros(16000, np.float32))))
    assert overlap.peak == 1 and results == ["hi"] * 4
