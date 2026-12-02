"""Real Silero VAD, Moonshine ASR and Piper TTS. Run with `uv run pytest --run-models`."""

import time
from pathlib import Path

import numpy as np
import pytest

from ova.audio import SAMPLE_RATE, FrameChunker, resample, silence
from ova.config import load_config
from ova.engines.asr import MoonshineASR
from ova.engines.tts import PiperTTS
from ova.engines.vad import SileroVAD

pytestmark = pytest.mark.models

SENTENCE = "Hello there, how are you today?"


@pytest.fixture(scope="module")
def cfg():
    return load_config(Path("configs/default.yaml"))


@pytest.fixture(scope="module")
def tts(cfg):
    return PiperTTS(cfg.tts)


@pytest.fixture(scope="module")
def speech16(tts):
    t0 = time.perf_counter()
    audio = tts.synthesize(SENTENCE)
    elapsed = time.perf_counter() - t0
    seconds = len(audio) / tts.sample_rate
    print(f"\nTTS: {seconds:.2f} s of audio in {elapsed:.2f} s (RTF {elapsed / seconds:.3f})")
    return resample(audio, tts.sample_rate, SAMPLE_RATE)


def test_tts_synthesizes_audio(tts):
    audio = tts.synthesize(SENTENCE)
    assert audio.dtype == np.float32 and tts.sample_rate > 0
    assert len(audio) / tts.sample_rate > 0.5
    assert np.abs(audio).max() <= 1.0


def test_asr_transcribes_tts_speech(cfg, speech16):
    asr = MoonshineASR(cfg.asr)
    t0 = time.perf_counter()
    text = asr.transcribe(speech16)
    print(f"\nASR: {text!r} decoded in {time.perf_counter() - t0:.2f} s")
    # Piper output varies run to run (VITS noise) and Moonshine hears the opening "Hello" as
    # "Below" in roughly a third of the runs, so check the part it gets right every time.
    assert "how are you" in text.lower()


def test_asr_tiny_or_empty_input_gives_empty_text(cfg):
    asr = MoonshineASR(cfg.asr)
    assert asr.transcribe(np.zeros(0, np.float32)) == ""
    assert asr.transcribe(np.zeros(160, np.float32)) == ""
    assert asr.transcribe(silence(1.0)) == ""


def test_vad_one_turn_from_synthetic_speech(cfg, speech16):
    vad = SileroVAD(cfg.vad)
    stream = np.concatenate([silence(1.0), speech16, silence(1.0)])
    events = []
    for frame in FrameChunker().push(stream):
        events.extend(vad.process(frame))
    assert [e.kind for e in events] == ["speech_start", "end_of_turn"]
    segment = events[1].samples
    speech_s, segment_s = len(speech16) / SAMPLE_RATE, len(segment) / SAMPLE_RATE
    print(f"\nVAD: speech {speech_s:.2f} s, segment {segment_s:.2f} s")
    assert abs(segment_s - speech_s) <= 0.3
    assert not vad.is_speech


def test_vad_ignores_silence(cfg):
    vad = SileroVAD(cfg.vad)
    assert [e for f in FrameChunker().push(silence(2.0)) for e in vad.process(f)] == []
    assert not vad.is_speech


def test_vad_reset_clears_state(cfg, speech16):
    vad = SileroVAD(cfg.vad)
    frames = FrameChunker().push(np.concatenate([silence(0.5), speech16[: SAMPLE_RATE]]))
    for frame in frames:
        vad.process(frame)
    assert vad.is_speech
    vad.reset()
    assert not vad.is_speech
