"""Cockpit Task 4: the session recorder (`ova.server.recorder`): events log, metrics CSV, transcript."""

import copy
import csv
import json
import logging
from datetime import datetime

from fakes import RecordingSink, tr

from ova.server.recorder import SessionRecorder, redact
from ova.trace import TurnTrace

NOW = datetime(2026, 12, 8, 21, 0, 5)
MS = 1_000_000


class ListWriter:
    """TraceWriter stand-in that keeps the traces it is given."""

    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []

    def write(self, trace: TurnTrace) -> None:
        self.traces.append(trace)


def make_trace(**values) -> TurnTrace:
    t = tr()
    t.mark("text_injected", 10 * MS)
    t.mark("first_audio_out", 510 * MS)
    for k, v in values.items():
        t.set(k, v)
    return t


def recorder(tmp_path, columns=("turn_id", "user_text", "v2v_ms"), record=False, writer=None, now=lambda: NOW):
    return SessionRecorder(tmp_path, list(columns), record=record, trace_writer=writer, now=now)


def test_redact_blanks_words_keeps_counts():
    assert redact({"type": "llm_delta", "turn_id": "t", "t_ms": 1.0, "pass": 1, "i": 3, "text": "abc"}) == {
        "type": "llm_delta", "turn_id": "t", "t_ms": 1.0, "pass": 1, "i": 3, "text": "", "text_chars": 3,
    }
    assert redact({"type": "tool_call", "name": "navigate_to", "arguments": {"destination": "Riva"}, "ok": True,
                   "result": {"destination": "Riva"}})["arguments"] == {"destination": ""}
    assert redact({"type": "vad", "speech": True}) == {"type": "vad", "speech": True}


def test_redact_covers_every_word_field():
    original = [
        {"type": "partial", "text": "turn left"},
        {"type": "transcript", "text": "turn left"},
        {"type": "say", "text": "ok"},
        {"type": "sentence", "index": 0, "text": "Sure.", "stage": "model"},
        {"type": "disclosure", "text": "offline"},
        {"type": "memory_saved", "fact": "likes tea"},
        {"type": "context", "pass": 1, "facts": ["a", "bcd"], "history_turns": 2},
        {"type": "tool_call", "name": "n", "arguments": {"d": "Riva", "k": 3, "x": {"y": "z"}, "l": ["a", 1]},
         "ok": True, "result": {"dest": "Riva", "eta": 4, "ok": True}},
        {"type": "pending_call", "name": "call_contact", "arguments": {"contact": "Anna"}},
        {"type": "answer", "answer": "yes", "call": {"name": "call_contact", "arguments": {"contact": "Anna"}}},
        {"type": "text", "text": "hello there"},
    ]
    snapshot = copy.deepcopy(original)
    out = [redact(e) for e in original]
    assert original == snapshot  # the input is not changed
    assert out[0] == {"type": "partial", "text": "", "text_chars": 9}
    assert out[3] == {"type": "sentence", "index": 0, "text": "", "text_chars": 5, "stage": "model"}
    assert out[5] == {"type": "memory_saved", "fact": "", "fact_chars": 9}
    assert out[6]["facts"] == ["", ""] and out[6]["history_turns"] == 2
    assert out[7]["arguments"] == {"d": "", "k": 3, "x": {"y": ""}, "l": ["", 1]}
    assert out[7]["result"] == {"dest": "", "eta": 4, "ok": True} and out[7]["name"] == "n"
    assert out[8]["arguments"] == {"contact": ""} and out[8]["name"] == "call_contact"
    assert out[9]["call"] == {"name": "call_contact", "arguments": {"contact": ""}} and out[9]["answer"] == "yes"
    assert out[10] == {"type": "text", "text": "", "text_chars": 11}
    for e in (out[1], out[2], out[4]):
        assert e["text"] == "" and e["text_chars"] > 0


async def test_recorder_writes_events_and_csv(tmp_path):
    rec = recorder(tmp_path)
    assert rec.folder == tmp_path / "20261208-210005"
    inner = RecordingSink()
    sink = rec.wrap(inner)
    await sink.send_event({"type": "say", "text": "Hello"})
    assert inner.events == [{"type": "say", "text": "Hello"}]  # the client still gets the words
    rec.write(make_trace(typed_text="Hi"))
    lines = (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert first["event"] == {"type": "say", "text": "", "text_chars": 5} and "t" in first and first["dir"] == "out"
    csv_lines = (rec.folder / "metrics.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0] == "turn_id,user_text,v2v_ms"
    assert csv_lines[1] == "t1,,"  # no v2v without user_speech_end_true; text blanked
    assert not (rec.folder / "transcript.md").exists()


async def test_audio_passes_through_and_is_not_logged(tmp_path):
    import numpy as np

    rec = recorder(tmp_path)
    inner = RecordingSink()
    await rec.wrap(inner).send_audio(np.zeros(4, np.float32), 16000)
    assert len(inner.audio_calls) == 1
    assert not (rec.folder / "events.jsonl").exists()


async def test_events_are_full_while_recording(tmp_path):
    rec = recorder(tmp_path, record=True)
    await rec.wrap(RecordingSink()).send_event({"type": "say", "text": "Hello"})
    rec.log_control({"type": "text", "text": "Hi there"})
    lines = [json.loads(x) for x in (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == {"type": "say", "text": "Hello"}
    assert lines[1]["dir"] == "in" and lines[1]["event"] == {"type": "text", "text": "Hi there"}


def test_control_messages_are_blanked_when_not_recording(tmp_path):
    rec = recorder(tmp_path)
    rec.log_control({"type": "text", "text": "Hi there"})
    rec.log_control({"type": "scenario", "id": "en-info-01"})
    lines = [json.loads(x) for x in (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == {"type": "text", "text": "", "text_chars": 8}
    assert lines[1]["event"] == {"type": "scenario", "id": "en-info-01"}


def test_same_second_folders_do_not_collide(tmp_path):
    a, b, c = (recorder(tmp_path) for _ in range(3))
    assert [r.folder.name for r in (a, b, c)] == ["20261208-210005", "20261208-210005-2", "20261208-210005-3"]
    assert all(r.folder.is_dir() for r in (a, b, c))


def test_csv_quotes_commas_quotes_and_newlines(tmp_path):
    text = 'Say "hi", then\nstop'
    rec = recorder(tmp_path, record=True)
    rec.write(make_trace(typed_text=text))
    rec.write(make_trace(typed_text="second"))
    with (rec.folder / "metrics.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows == [["turn_id", "user_text", "v2v_ms"], ["t1", text, ""], ["t1", "second", ""]]


async def test_record_toggle_mid_session(tmp_path):
    rec = recorder(tmp_path)
    sink = rec.wrap(RecordingSink())
    await sink.send_event({"type": "say", "text": "A"})
    rec.set_record(True)
    assert rec.record is True
    await sink.send_event({"type": "say", "text": "B"})
    rec.write(make_trace(typed_text="Hi", spoken_text="Hello"))
    events = [json.loads(x)["event"] for x in (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0] == {"type": "say", "text": "", "text_chars": 1}
    assert events[1] == {"type": "say", "text": "B"}
    md = (rec.folder / "transcript.md").read_text(encoding="utf-8")
    assert md.startswith("# Session 20261208-210005\n")
    assert "_Recording resumed at 21:00:05._" in md
    assert md.count("## ") == 1
    rec.set_record(False)
    rec.write(make_trace(typed_text="secret"))
    md = (rec.folder / "transcript.md").read_text(encoding="utf-8")
    assert md.rstrip().endswith("_Recording paused at 21:00:05._") and md.count("## ") == 1 and "secret" not in md
    rec.set_record(False)  # no change: nothing appended
    assert (rec.folder / "transcript.md").read_text(encoding="utf-8") == md


def test_started_with_record_on_writes_the_header(tmp_path):
    rec = recorder(tmp_path, record=True)
    assert (rec.folder / "transcript.md").read_text(encoding="utf-8").startswith("# Session 20261208-210005")


def test_transcript_block_for_gated_turn(tmp_path):
    rec = recorder(tmp_path, record=True)
    t = make_trace(
        typed_text="Set the temperature to 21 degrees.",
        pending_call={"name": "set_temperature", "arguments": {"celsius": 21}},
        spoken_text="Shall I set the temperature to 21 degrees?",
    )
    rec.write(t)
    md = (rec.folder / "transcript.md").read_text(encoding="utf-8")
    assert md == (
        "# Session 20261208-210005\n\n"
        "## 21:00:05 — turn t1\n"
        '- Typed: "Set the temperature to 21 degrees."\n'
        "- Rules: passed\n"
        '- Decision: in scope; call `set_temperature` {"celsius": 21}\n'
        "- Action: held for a yes\n"
        '- Asid said: "Shall I set the temperature to 21 degrees?"\n\n'
    )


async def test_transcript_blocks_for_other_turns(tmp_path):
    rec = recorder(tmp_path, record=True)
    sink = rec.wrap(RecordingSink())
    await sink.send_event(
        {"type": "tool_call", "turn_id": "t1", "t_ms": 5.0, "name": "set_temperature", "ok": True,
         "arguments": {"celsius": 21}, "result": {"celsius": 21}, "pass": None}
    )
    rec.write(make_trace(transcript="yes", confirmation="confirmed", tool_name="set_temperature",
                         tool_args={"celsius": 21}, tool_ok=True, spoken_text="Done.", barged_in=True))
    t = tr()
    t.set("transcript", "tell me a joke")
    t.set("in_scope", False)
    t.set("refusal", "out_of_scope")
    t.set("fence_rule", "off_topic")
    t.set("spoken_text", "I can't help with that.")
    rec.write(t)
    t = tr()
    t.set("typed_text", "Call Zed")
    t.set("rejected_call", {"name": "call_contact", "arguments": {"name": "Zed"}})
    t.set("tool_error", "unknown_contact")
    rec.write(t)
    md = (rec.folder / "transcript.md").read_text(encoding="utf-8")
    assert (
        '- Heard: "yes"\n- Rules: passed\n'
        '- Decision: in scope; call `set_temperature` {"celsius": 21}\n'
        '- Action: answered yes by code, ran, ok, result {"celsius": 21}\n'
        '- Asid said: "Done."\n'
        "- Flags: interrupted, excluded (barged_in)\n"
    ) in md
    assert "- Rules: blocked by `off_topic` (out_of_scope)\n- Decision: out of scope\n" in md
    assert '- Decision: in scope; call `call_contact` {"name": "Zed"}\n- Action: failed: unknown_contact\n' in md
    assert "- Flags:" not in md.split("## ")[3]  # the third block has none


async def test_tool_result_cache_is_per_turn_and_dropped_after_write(tmp_path):
    rec = recorder(tmp_path, columns=["turn_id", "tool_result"], record=True)
    sink = rec.wrap(RecordingSink())
    await sink.send_event({"type": "tool_call", "turn_id": "t1", "name": "n", "ok": True, "arguments": {},
                           "result": {"v": 1}, "t_ms": 1.0, "pass": 1})
    await sink.send_event({"type": "tool_call", "turn_id": "other", "name": "n", "ok": True, "arguments": {},
                           "result": {"v": 2}, "t_ms": 1.0, "pass": 1})
    rec.write(make_trace())
    rec.write(make_trace())  # the cache entry is gone: no result the second time
    rows = (rec.folder / "metrics.csv").read_text(encoding="utf-8").splitlines()
    assert rows[1] == 't1,"{""v"": 1}"' and rows[2] == "t1,"


def test_forwarded_trace_has_no_words_when_not_recording(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    t = make_trace(
        typed_text="Navigate to Riva", transcript="navigate to riva", spoken_text="Okay.", remember="likes tea",
        tool_name="navigate_to", tool_args={"destination": "Riva", "n": 2}, tool_ok=True,
        pending_call={"name": "call_contact", "arguments": {"contact": "Anna"}}, llm_passes=1,
    )
    before = t.to_dict()
    rec.write(t)
    assert t.to_dict() == before  # the original is untouched
    (fwd,) = writer.traces
    assert fwd is not t
    assert fwd.to_dict() == {
        **before,
        "values": {
            **before["values"], "typed_text": "", "transcript": "", "spoken_text": "", "remember": "",
            "tool_args": {"destination": "", "n": 2},
            "pending_call": {"name": "call_contact", "arguments": {"contact": ""}},
        },
    }
    assert fwd.events == t.events


def test_forwarded_trace_is_identical_when_recording(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, record=True, writer=writer)
    t = make_trace(typed_text="Hi", spoken_text="Hello", tool_args={"destination": "Riva"}, remember="x")
    rec.write(t)
    assert writer.traces[0].to_dict() == t.to_dict()


def test_forwarding_follows_the_toggle(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    rec.set_record(True)
    rec.write(make_trace(typed_text="Hi"))
    rec.set_record(False)
    rec.write(make_trace(typed_text="Hi"))
    assert [t.values["typed_text"] for t in writer.traces] == ["Hi", ""]


async def test_unwritable_folder_never_raises(tmp_path, caplog):
    root = tmp_path / "root"
    root.write_text("a file, not a folder")
    writer = ListWriter()
    rec = recorder(root, record=True, writer=writer)
    inner = RecordingSink()
    sink = rec.wrap(inner)
    with caplog.at_level(logging.ERROR):
        await sink.send_event({"type": "say", "text": "A"})
        await sink.send_event({"type": "say", "text": "B"})
        rec.log_control({"type": "text", "text": "x"})
        rec.write(make_trace(typed_text="Hi"))
        rec.write(make_trace(typed_text="Hi"))
        rec.set_record(False)
    assert [e["text"] for e in inner.events] == ["A", "B"]
    assert len(writer.traces) == 2
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    for name in ("events.jsonl", "metrics.csv", "transcript.md"):
        assert sum(name in m for m in errors) == 1  # logged once per file


def test_a_failing_trace_writer_does_not_stop_the_csv(tmp_path):
    class Boom:
        def write(self, trace):
            raise OSError("disk full")

    rec = recorder(tmp_path, writer=Boom())
    rec.write(make_trace(typed_text="Hi"))
    assert (rec.folder / "metrics.csv").read_text(encoding="utf-8").splitlines()[0] == "turn_id,user_text,v2v_ms"


def test_redact_vehicle_state_blanks_destination_media_and_contact():
    state = {"temperature_c": 21, "media_query": "Daft Punk", "media_state": "playing", "destination": "Riva",
             "active_call": "Anna", "clock": "14:30", "trip_km_done": 12}
    event = {"type": "vehicle_state", "state": state,
             "trip": {"destination": "Riva", "eta": "15:10", "km_total": 40}}
    snapshot = copy.deepcopy(event)
    out = redact(event)
    assert event == snapshot  # the input is not changed
    assert out["state"] == {**state, "media_query": "", "destination": "", "active_call": ""}
    assert out["trip"] == {"destination": "", "eta": "15:10", "km_total": 40}


def test_redact_vehicle_state_keeps_nulls():
    event = {"type": "vehicle_state", "state": {"media_query": None, "destination": None, "active_call": None,
                                                 "media_state": "stopped"}, "trip": None}
    assert redact(event) == event


def test_redact_trip_blanks_the_destination_but_keeps_from_and_null():
    event = {"type": "trip", "from": "Milan", "to": "the central station", "km_done": 3, "eta": "15:10"}
    assert redact(event) == {**event, "to": ""}
    idle = {"type": "trip", "from": None, "to": None, "km_done": 0}
    assert redact(idle) == idle


async def test_vehicle_state_words_never_reach_the_log_with_record_off(tmp_path):
    rec = recorder(tmp_path)
    await rec.wrap(RecordingSink()).send_event(
        {"type": "vehicle_state", "state": {"destination": "Riva", "active_call": "Anna", "media_query": "jazz"},
         "trip": {"destination": "Riva"}}
    )
    text = (rec.folder / "events.jsonl").read_text(encoding="utf-8")
    assert not any(word in text for word in ("Riva", "Anna", "jazz"))


# --- final review: one events.jsonl handle per session ---------------------------------------


def _count_event_opens(monkeypatch) -> list[str]:
    """Spy on `Path.open`: how often events.jsonl was opened for writing."""
    from pathlib import Path

    opens: list[str] = []
    real = Path.open

    def spy(self, mode="r", *args, **kwargs):
        if self.name == "events.jsonl" and "r" not in mode:  # reads (read_text) do not count
            opens.append(mode)
        return real(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy)
    return opens


async def test_events_file_is_opened_once_and_flushed_per_line(tmp_path, monkeypatch):
    opens = _count_event_opens(monkeypatch)
    rec = recorder(tmp_path)
    sink = rec.wrap(RecordingSink())
    for i in range(5):
        await sink.send_event({"type": "llm_delta", "pass": 1, "i": i, "text": "x"})
        # readable before close: every line is flushed as it is written
        assert len((rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()) == i + 1
    rec.log_control({"type": "playback", "playing": True})
    assert opens == ["a"]  # one handle for the session, not one per event
    rec.close()
    rec.close()  # idempotent
    assert len((rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()) == 6


async def test_events_after_close_are_still_logged(tmp_path):
    rec = recorder(tmp_path)
    rec.close()
    await rec.wrap(RecordingSink()).send_event({"type": "vad", "speech": True})
    rec.close()
    lines = (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["event"] for x in lines] == [{"type": "vad", "speech": True}]


async def test_a_failing_events_write_is_contained(tmp_path, monkeypatch, caplog):
    from pathlib import Path

    class Broken:
        def write(self, s):
            raise OSError("disk full")

        def flush(self):
            pass

        def close(self):
            pass

    real = Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: Broken() if self.name == "events.jsonl" else real(self, *a, **k))
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    inner = RecordingSink()
    sink = rec.wrap(inner)
    with caplog.at_level(logging.ERROR):
        await sink.send_event({"type": "say", "text": "A"})
        await sink.send_event({"type": "say", "text": "B"})
        rec.log_control({"type": "text", "text": "x"})
        rec.write(make_trace(typed_text="Hi"))
        rec.close()
    assert [e["text"] for e in inner.events] == ["A", "B"] and len(writer.traces) == 1
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert sum("events.jsonl" in m for m in errors) == 1  # logged once
    assert (rec.folder / "metrics.csv").is_file()


# --- live-session fixes (spec 2026-12-08): a dropped held call, with Record off ---------------


async def test_dropped_answer_and_its_line_are_blanked_when_not_recording(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    sink = rec.wrap(RecordingSink())
    line = "I haven't called Sam Okafor."
    dropped = {"type": "answer", "turn_id": "t1", "t_ms": 2.0, "answer": "dropped",
               "call": {"name": "call_contact", "arguments": {"name": "Sam Okafor"}}}
    await sink.send_event(dropped)
    await sink.send_event({"type": "sentence", "turn_id": "t1", "t_ms": 9.0, "index": 1, "text": line, "stage": "tts"})
    await sink.send_event({"type": "say", "text": line})
    rec.write(make_trace(typed_text="Okay, what time is it?", spoken_text=f"It is nine. {line}",
                         confirmation="dropped", dropped_line=True))
    events = [json.loads(x)["event"] for x in (rec.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0] == {**dropped, "call": {"name": "call_contact", "arguments": {"name": ""}}}
    assert events[1]["text"] == "" and events[1]["text_chars"] == len(line)
    assert events[2] == {"type": "say", "text": "", "text_chars": len(line)}
    assert "Sam" not in (rec.folder / "events.jsonl").read_text(encoding="utf-8")
    (fwd,) = writer.traces
    assert fwd.values["spoken_text"] == "" and fwd.values["dropped_line"] is True
    assert fwd.values["confirmation"] == "dropped"


def test_transcript_block_for_dropped_hold(tmp_path):
    rec = recorder(tmp_path, record=True)
    t = make_trace(
        typed_text="What is the speed?", confirmation="dropped", dropped_line=True,
        dropped_call={"name": "set_temperature", "arguments": {"celsius": 21}},
        spoken_text="Sorry, I can't read the speed. I haven't changed the temperature.",
    )
    rec.write(t)
    t = make_trace(
        typed_text="Call Sam instead.", confirmation="dropped", dropped_line=False,
        dropped_call={"name": "call_contact", "arguments": {"name": "Priya Natarajan"}},
        pending_call={"name": "call_contact", "arguments": {"name": "Sam Okafor"}},
        spoken_text="Shall I call Sam Okafor?",
    )
    rec.write(t)
    blocks = (rec.folder / "transcript.md").read_text(encoding="utf-8").split("## ")
    assert (
        "- Decision: in scope; no call\n"
        "- Action: none\n"
        "- Held call dropped (no yes heard): set_temperature(celsius=21)\n"
        '- Asid said: "Sorry, I can\'t read the speed. I haven\'t changed the temperature."\n'
    ) in blocks[1]
    assert (
        "- Action: held for a yes\n"
        '- Held call dropped (no yes heard): call_contact(name="Priya Natarajan")\n'
    ) in blocks[2]


def test_forwarded_trace_blanks_the_dropped_call_words(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    rec.write(make_trace(confirmation="dropped",
                         dropped_call={"name": "call_contact", "arguments": {"name": "Sam Okafor"}}))
    assert writer.traces[0].values["dropped_call"] == {"name": "call_contact", "arguments": {"name": ""}}


def test_forwarded_trace_blanks_the_rejected_call_words(tmp_path):
    writer = ListWriter()
    rec = recorder(tmp_path, writer=writer)
    rec.write(make_trace(tool_error="unknown_contact",
                         rejected_call={"name": "call_contact", "arguments": {"name": "Marco"}}))
    assert writer.traces[0].values["rejected_call"] == {"name": "call_contact", "arguments": {"name": ""}}


def test_redact_blanks_media_query_in_a_status_result():
    ev = {"type": "tool_call", "name": "get_vehicle_status", "arguments": {"field": "media"},
          "result": {"media_query": "my song", "media_state": "playing", "volume": 5}}
    out = redact(ev)
    assert out["result"]["media_query"] != "my song" and out["result"]["volume"] == 5
