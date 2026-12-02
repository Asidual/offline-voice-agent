import numpy as np

from ova.audio import FRAME_SAMPLES, SAMPLE_RATE, FrameChunker, resample, silence


def test_constants():
    assert SAMPLE_RATE == 16000 and FRAME_SAMPLES == 320


def test_resample_lengths():
    assert len(resample(np.zeros(48000, np.float32), 48000, 16000)) == 16000
    assert len(resample(np.zeros(44100, np.float32), 44100, 16000)) == 16000


def test_resample_identity_when_rates_equal():
    x = np.linspace(-1, 1, 1000, dtype=np.float32)
    assert np.array_equal(resample(x, 16000, 16000), x)


def test_resample_returns_float32_and_keeps_a_tone():
    t = np.arange(22050) / 22050
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    y = resample(x, 22050, 16000)
    assert y.dtype == np.float32 and len(y) == 16000
    spectrum = np.abs(np.fft.rfft(y))
    assert abs(int(np.argmax(spectrum)) - 440) <= 1  # 1 Hz bins for a 1 s signal


def test_frame_chunker_keeps_remainder():
    c = FrameChunker()
    assert len(c.push(np.zeros(700, np.float32))) == 2 and len(c.push(np.zeros(260, np.float32))) == 1


def test_frame_chunker_frames_are_exact_and_in_order():
    c = FrameChunker()
    x = np.arange(1000, dtype=np.float32)
    frames = c.push(x[:500]) + c.push(x[500:])
    assert len(frames) == 3 and all(len(f) == FRAME_SAMPLES for f in frames)
    assert np.array_equal(np.concatenate(frames), x[:960])
    assert c.push(np.zeros(0, np.float32)) == []


def test_silence():
    s = silence(0.5)
    assert s.dtype == np.float32 and len(s) == 8000 and not s.any()
