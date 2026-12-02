"""Real Silero VAD, Moonshine ASR and Piper TTS. Run with `uv run pytest --run-models`."""

import time
from pathlib import Path

import numpy as np
import pytest

from ova.audio import FRAME_SAMPLES, SAMPLE_RATE, FrameChunker, resample, silence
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


def _speech_flags(vad, stream):
    """is_speech after each 20 ms frame of `stream`, plus the events seen."""
    flags, events = [], []
    for frame in FrameChunker().push(stream):
        events.extend(vad.process(frame))
        flags.append(vad.is_speech)
    return flags, events


def test_vad_is_speech_follows_speech_closely(cfg, speech16):
    """is_speech is a near per-window flag, not the end-of-turn segment state."""
    lead, tail = 1.0, 1.5
    stream = np.concatenate([silence(lead), speech16, silence(tail)])
    flags, _ = _speech_flags(SileroVAD(cfg.vad), stream)
    t = lambda i: (i + 1) * FRAME_SAMPLES / SAMPLE_RATE
    speech_end = lead + len(speech16) / SAMPLE_RATE
    first_on = next(t(i) for i, f in enumerate(flags) if f)
    release = next(t(i) for i, f in enumerate(flags) if t(i) > speech_end and not f)
    print(f"\nVAD is_speech: onset {1000 * (first_on - lead):.0f} ms, "
          f"release {1000 * (release - speech_end):.0f} ms")
    assert not any(flags[: int(lead / 0.02) - 2])  # silence stays False
    assert 0 <= first_on - lead <= 0.2
    assert release - speech_end <= 0.15
    assert not flags[-1]


def test_vad_short_burst_is_not_sustained_speech(cfg, speech16):
    burst = speech16[8000:12000]  # 250 ms taken from the middle of the sentence
    stream = np.concatenate([silence(1.0), burst, silence(1.0)])
    flags, _ = _speech_flags(SileroVAD(cfg.vad), stream)
    seconds_on = sum(flags) * FRAME_SAMPLES / SAMPLE_RATE
    print(f"\nVAD burst: 250 ms burst -> is_speech True for {1000 * seconds_on:.0f} ms")
    assert 0 < seconds_on < 0.3
    assert not flags[-1]


def test_vad_blip_below_min_speech_gives_no_events(cfg, speech16):
    blip = speech16[8000:10400]  # 150 ms
    stream = np.concatenate([silence(1.0), blip, silence(1.0)])
    _, events = _speech_flags(SileroVAD(cfg.vad), stream)
    assert events == []


def test_vad_reset_clears_state(cfg, speech16):
    vad = SileroVAD(cfg.vad)
    frames = FrameChunker().push(np.concatenate([silence(0.5), speech16[: SAMPLE_RATE]]))
    for frame in frames:
        vad.process(frame)
    assert vad.is_speech
    vad.reset()
    assert not vad.is_speech
