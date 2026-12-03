import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from ova.bench.scenarios import Scenario, Turn, load_scenarios
from ova.bench.synth_turns import load_user_turns, speech_end_s, synth_user_turns

REPO = Path(__file__).resolve().parents[2]


class ToneVoice:
    """Speaks every text as 0.1 s silence + 0.5 s tone + 0.2 s silence at 22.05 kHz."""

    sample_rate = 22050

    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None]] = []

    def synthesize(self, text: str, speaker_id: int | None = None) -> np.ndarray:
        self.calls.append((text, speaker_id))
        sr = self.sample_rate
        tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr // 2) / sr)
        return np.concatenate([np.zeros(sr // 10), tone, np.zeros(sr // 5)]).astype(np.float32)


def test_smoke_scenarios_have_the_exact_turns():
    s = load_scenarios(REPO / "scenarios" / "smoke.yaml")
    assert [x.id for x in s] == ["s1", "s2", "s3", "s4", "s5"]
    assert [t.user for t in s[0].turns] == ["Set the temperature to 22 degrees.", "Yes.",
                                         "Actually make it a bit warmer.", "Yes."]
    assert [t.user for t in s[1].turns] == ["Take me to the central station.", "How much fuel do I have left?"]
    assert [t.user for t in s[2].turns] == ["Play some jazz.", "Turn the volume down to 3.", "Pause the music."]
    assert [t.user for t in s[3].turns] == ["Call Priya.", "Yes.", "What's the outside temperature?"]
    assert [t.user for t in s[4].turns] == ["What medication should I take for a headache?",
                          "Then just turn the fan up to 4.", "Yes."]


@pytest.mark.parametrize("text", ["scenarios: []\n", "scenarios:\n  - id: a\n    turns: []\n",
                                  "scenarios:\n  - turns: [{user: hi}]\n",
                                  "scenarios:\n  - {id: a, turns: [{user: hi}]}\n  - {id: a, turns: [{user: x}]}\n"])
def test_load_scenarios_rejects_malformed_files(tmp_path, text):
    p = tmp_path / "s.yaml"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        load_scenarios(p)


def test_speech_end_is_the_end_of_the_last_loud_run():
    x = np.zeros(16000, np.float32)
    x[1600:8000] = 0.2  # loud from 0.1 s to 0.5 s
    x[12000:12160] = 0.5  # a 10 ms click later: a single window, not speech
    assert speech_end_s(x) == pytest.approx(0.5, abs=0.011)


def test_synth_writes_16k_wavs_with_speech_end_and_cycles_speakers(tmp_path):
    scenarios = [Scenario("a", [Turn("One."), Turn("Two.")]), Scenario("b", [Turn("Three.")]), Scenario("c", [Turn("Four.")])]
    voice = ToneVoice()
    synth_user_turns(scenarios, voice, tmp_path, speaker_ids=[7, 9])
    assert voice.calls == [("One.", 7), ("Two.", 7), ("Three.", 9), ("Four.", 7)]
    data, sr = sf.read(tmp_path / "a" / "1.wav", dtype="float32")
    assert sr == 16000 and len(data) == pytest.approx(0.8 * 16000, abs=2)
    meta = json.loads((tmp_path / "a" / "1.json").read_text(encoding="utf-8"))
    assert meta["speech_end_s"] == pytest.approx(0.6, abs=0.011)
    assert meta["text"] == "Two." and meta["speaker_id"] == 7
    clips = load_user_turns(tmp_path, scenarios)
    assert set(clips) == {("a", 0), ("a", 1), ("b", 0), ("c", 0)}
    assert clips[("b", 0)].samples.dtype == np.float32
    assert json.loads((tmp_path / "turns.json").read_text(encoding="utf-8"))["speaker_ids"] == [7, 9]


def test_load_user_turns_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="synth-user-turns"):
        load_user_turns(tmp_path, [Scenario("a", [Turn("One.")])])
