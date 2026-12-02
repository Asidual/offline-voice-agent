import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ova.bench.record import (
    TakeCheck,
    check_take,
    estimate_speech_end,
    record_script,
    write_manifest,
)
from ova.bench.scenarios import Scenario, Turn
from ova.bench.synth_turns import load_user_turns
from ova.bench.testsets import Script, Utterance

SR = 48000


def tone(seconds: float, amp: float = 0.3) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def tone_then_silence(speech: float, quiet: float) -> np.ndarray:
    return np.concatenate([tone(speech), np.full(round(quiet * SR), 1e-5, np.float32)])


class FakeRecorder:
    sample_rate = SR
    device_name = "fake mic"

    def __init__(self, takes: list[np.ndarray]):
        self.takes = list(takes)
        self.running = False

    def start(self) -> None:
        assert not self.running
        self.running = True

    def stop(self) -> np.ndarray:
        assert self.running
        self.running = False
        return self.takes.pop(0)


class FakeUI:
    """`enters`: answers to wait_enter (True = go on, False = quit); `choices`: answers to choose."""

    def __init__(self, choices: list[str], enters: list[bool] | None = None):
        self.choices, self.enters = list(choices), list(enters or [])
        self.shown: list[str] = []
        self.checks: list[TakeCheck] = []

    def show(self, utterance, n, total):
        self.shown.append(utterance.id)

    def wait_enter(self, prompt: str) -> bool:
        return self.enters.pop(0) if self.enters else True

    def choose(self, check):
        self.checks.append(check)
        return self.choices.pop(0)


SCRIPT = Script("en", [Utterance("en-001", "One."), Utterance("en-002", "Two."), Utterance("en-003", "Three.")])


def no_part_files(d: Path) -> bool:
    return not list(d.rglob("*.part"))


def test_check_take_flags():
    assert check_take(np.full(SR, 1.0, np.float32), SR).problems == ["clipped"]
    assert "too quiet" in check_take(np.full(SR, 1e-4, np.float32), SR).problems
    assert "too short" in check_take(tone(0.2), SR).problems
    ok = check_take(tone(1.0), SR)
    assert ok.problems == [] and abs(ok.duration_s - 1.0) < 1e-6 and ok.peak == pytest.approx(0.3, abs=1e-3)


def test_speech_end_estimate():
    assert abs(estimate_speech_end(tone_then_silence(1.0, 0.8), SR) - 1.0) <= 0.02


def test_speech_end_ignores_noise_floor():
    noisy = tone_then_silence(1.0, 0.8) + np.random.default_rng(0).normal(0, 0.003, round(1.8 * SR)).astype(np.float32)
    assert abs(estimate_speech_end(noisy, SR) - 1.0) <= 0.04


def test_keep_writes_48k_pcm24(tmp_path):
    record_script(Script("en", SCRIPT.utterances[:1]), tmp_path, FakeRecorder([tone(1.0)]), FakeUI(["keep"]))
    info = sf.info(tmp_path / "en-001.wav")
    assert info.samplerate == SR and info.channels == 1 and info.subtype == "PCM_24"


def test_resume_skips_existing_and_leaves_no_part_file(tmp_path):
    rec = FakeRecorder([tone(1.0)])
    record_script(SCRIPT, tmp_path, rec, FakeUI(["keep"], enters=[True, True, False]))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["en-001.wav"] and no_part_files(tmp_path)
    ui = FakeUI(["keep", "keep"])
    record_script(SCRIPT, tmp_path, FakeRecorder([tone(1.0), tone(1.0)]), ui)
    assert ui.shown == ["en-002", "en-003"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["en-001.wav", "en-002.wav", "en-003.wav"]


def test_redo_and_skip(tmp_path):
    rec = FakeRecorder([tone(1.0, 0.1), tone(1.0, 0.5), tone(1.0)])
    record_script(Script("en", SCRIPT.utterances[:2]), tmp_path, rec, FakeUI(["redo", "keep", "skip"]))
    x, _ = sf.read(tmp_path / "en-001.wav")
    assert np.max(np.abs(x)) == pytest.approx(0.5, abs=1e-3)  # the second take replaced the first
    assert not (tmp_path / "en-002.wav").exists()


def test_quit_mid_take_writes_nothing(tmp_path):
    record_script(SCRIPT, tmp_path, FakeRecorder([tone(1.0)]), FakeUI(["quit"]))
    assert list(tmp_path.iterdir()) == []


def test_interrupt_during_take_stops_recorder_and_writes_nothing(tmp_path):
    rec = FakeRecorder([tone(1.0)])

    class CtrlC(FakeUI):
        def wait_enter(self, prompt):
            if rec.running:
                raise KeyboardInterrupt
            return True

    with pytest.raises(KeyboardInterrupt):
        record_script(SCRIPT, tmp_path, rec, CtrlC([]))
    assert not rec.running and list(tmp_path.iterdir()) == []


def test_user_turns_layout_loads_in_the_runner(tmp_path):
    scen = [Scenario("en-tool-03", [Turn("One."), Turn("Fan to two.")])]
    script = Script("en", [Utterance("en-tool-03-t0", "One."), Utterance("en-tool-03-t1", "Fan to two.")])
    rec = FakeRecorder([tone_then_silence(0.6, 0.4), tone_then_silence(0.8, 0.4)])
    record_script(script, tmp_path, rec, FakeUI(["keep", "keep"]), layout="user_turns")
    meta = json.loads((tmp_path / "en-tool-03" / "1.json").read_text(encoding="utf-8"))
    assert meta["text"] == "Fan to two." and abs(meta["speech_end_s"] - 0.8) <= 0.03
    clips = load_user_turns(tmp_path, scen)
    assert clips[("en-tool-03", 0)].samples.shape == (16000,)


def test_manifest_hashes_and_missing(tmp_path):
    record_script(Script("en", SCRIPT.utterances[:2]), tmp_path, FakeRecorder([np.full(SR, 1.0, np.float32), tone(1.0)]),
                  FakeUI(["keep", "skip"]))
    out = tmp_path / "m.json"
    m = write_manifest(Script("en", SCRIPT.utterances[:2]), tmp_path, out, {"device": "fake mic", "notes": "test"})
    assert json.loads(out.read_text(encoding="utf-8")) == m
    f = m["files"]["en-001"]
    assert f["sha256"] == hashlib.sha256((tmp_path / "en-001.wav").read_bytes()).hexdigest()
    assert f["sample_rate"] == SR and f["problems"] == ["clipped"] and m["missing"] == ["en-002"]
    assert m["session"] == {"device": "fake mic", "notes": "test"}


def test_speech_end_ignores_a_key_click_at_the_end():
    x = tone_then_silence(1.0, 0.8)
    click = round(1.6 * SR)
    x[click:click + 200] = 0.5  # ~4 ms Enter click on a laptop microphone
    assert abs(estimate_speech_end(x, SR) - 1.0) <= 0.02


def test_manifest_paths_are_relative_to_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "data" / "rec"
    record_script(Script("en", SCRIPT.utterances[:1]), out, FakeRecorder([tone(1.0)]), FakeUI(["keep"]))
    m = write_manifest(Script("en", SCRIPT.utterances[:1]), out, tmp_path / "m.json", {})
    assert m["files"]["en-001"]["path"] == "data/rec/en-001.wav"
