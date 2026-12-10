import importlib.util
import sys
from datetime import datetime
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "rebuild_agent_voice", Path(__file__).parents[1] / "scripts" / "rebuild_agent_voice.py"
)
rav = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = rav  # dataclasses look their module up
spec.loader.exec_module(rav)

T0 = datetime.fromisoformat("2026-12-10T11:48:00")


def ev(t: str, **event) -> dict:
    return {"t": f"2026-12-10T11:48:{t}", "dir": "out", "event": event}


def test_reply_pairs_sentences_with_the_next_playback_and_applies_the_offset():
    events = [
        ev("10.000", type="sentence", turn_id="a", stage="tts", text="Hello."),
        ev("10.500", type="sentence", turn_id="a", stage="sent", text="Hello."),
        ev("10.520", type="playback", playing=True),
        ev("10.900", type="sentence", turn_id="a", stage="sent", text="Again."),
        ev("12.000", type="playback", playing=False),
    ]
    (r,) = rav.replies(events, T0, offset=1.0)
    assert r.turn_id == "a"
    assert round(r.play_start, 2) == 9.52 and round(r.play_stop, 2) == 11.0
    assert [text for _, text in r.sentences] == ["Hello.", "Again."]


def test_later_sentences_play_back_to_back_or_when_they_arrive():
    r = rav.Reply("a", play_start=10.0, play_stop=14.0, sentences=[(9.9, "One."), (10.2, "Two."), (13.9, "Three.")])
    # 0.1 s delay; "Two." arrives while "One." still plays; "Three." arrives after "Two." ends
    assert [round(s, 2) for s in rav.place(r, [1.0, 1.0, 0.5])] == [10.0, 11.0, 14.0]


def test_a_reply_never_played_is_skipped():
    events = [ev("10.500", type="sentence", turn_id="a", stage="sent", text="Hello.")]
    assert rav.replies(events, T0, offset=0.0) == []
