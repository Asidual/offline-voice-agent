import numpy as np
import pytest
import soundfile as sf
import yaml

from ova.bench.noise import active_power, load_noise_config, make_noisy, mean_power, mix_at_snr

SR = 16000


def bursts(amp: float = 0.3) -> np.ndarray:
    """0.5 s tone, 0.5 s silence, 0.5 s tone, 0.3 s silence."""
    t = np.arange(SR // 2) / SR
    tone = (amp * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    z = np.zeros(SR // 2, np.float32)
    return np.concatenate([tone, z, tone, np.zeros(round(0.3 * SR), np.float32)])


def white(seconds: float, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, round(seconds * SR)).astype(np.float32)


def snr_of(clean, mixed) -> float:
    return 10 * np.log10(active_power(clean, SR) / mean_power(mixed - clean))


def test_active_power_ignores_silences():
    x = bursts()
    assert active_power(x, SR) == pytest.approx(0.3**2 / 2, rel=0.02)
    assert mean_power(x) < active_power(x, SR) / 1.5


@pytest.mark.parametrize("snr", [20.0, 10.0, 5.0])
def test_mix_hits_target_snr(snr):
    clean = bursts()
    y = mix_at_snr(clean, white(10.0), snr, np.random.default_rng(0))
    assert y.shape == clean.shape and y.dtype == np.float32
    assert abs(snr_of(clean, y) - snr) < 0.1


def test_mix_never_clips_and_keeps_snr():
    clean = bursts(amp=0.95)
    y0 = mix_at_snr(clean, white(10.0), 5.0, np.random.default_rng(0), peak_limit=None)
    y = mix_at_snr(clean, white(10.0), 5.0, np.random.default_rng(0))
    assert np.max(np.abs(y0)) > 0.99 and np.max(np.abs(y)) <= 0.99 + 1e-6
    assert np.allclose(y, y0 * (0.99 / np.max(np.abs(y0))), atol=1e-6)  # one gain for speech and noise


def test_short_noise_is_looped():
    clean = bursts()
    y = mix_at_snr(clean, white(0.3), 10.0, np.random.default_rng(0))
    assert abs(snr_of(clean, y) - 10.0) < 0.1


def test_noise_offset_depends_on_rng():
    clean, noise = bursts(), white(10.0)
    a = mix_at_snr(clean, noise, 10.0, np.random.default_rng(1))
    b = mix_at_snr(clean, noise, 10.0, np.random.default_rng(2))
    assert not np.allclose(a, b)


def write_recordings(d, n=2):
    d.mkdir(parents=True)
    for i in range(n):
        sf.write(d / f"en-00{i + 1}.wav", np.repeat(bursts(), 3), 48000, subtype="PCM_24")


def test_make_noisy_deterministic_per_file(tmp_path):
    rec, out = tmp_path / "rec", tmp_path / "out"
    write_recordings(rec)
    noise = tmp_path / "noise.wav"
    sf.write(noise, white(20.0), SR, subtype="PCM_16")
    make_noisy(rec, noise, [20.0, 5.0], 42, out)
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.wav"))
    assert files == ["snr05/en-001.wav", "snr05/en-002.wav", "snr20/en-001.wav", "snr20/en-002.wav"]
    first = (out / "snr05" / "en-002.wav").read_bytes()
    assert sf.info(out / "snr05" / "en-002.wav").samplerate == SR
    (out / "snr05" / "en-002.wav").unlink()
    make_noisy(rec, noise, [5.0], 42, out)
    assert (out / "snr05" / "en-002.wav").read_bytes() == first
    assert (out / "snr05" / "en-001.wav").read_bytes() != first  # each file has its own noise segment


def test_noise_config(tmp_path):
    p = tmp_path / "noise.yaml"
    p.write_text(yaml.safe_dump({"noise_asset": "demand-tcar", "noise_file": "x.wav", "snr_db": [20, 10, 5], "seed": 42}))
    cfg = load_noise_config(p)
    assert cfg.snr_db == [20.0, 10.0, 5.0] and cfg.seed == 42 and cfg.noise_file == (tmp_path / "x.wav").resolve()
