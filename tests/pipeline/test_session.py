import asyncio
import json
import time
from pathlib import Path

import numpy as np
from fakes import FakeASR, FakeTTS, FakeVAD, J, RecordingSink, make_deps

from ova.agent.grammar import ToolCall
from ova.config import AppConfig, load_config
from ova.engines.vad import VADEvent
from ova.pipeline.session import Session
from ova.trace import TraceWriter

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
FRAME = 320
# A non-gated call (climate and calls need a confirmation, tested in test_turn.py).
SET22 = J(call=("set_volume", {"level": 7}), say="Setting the volume to 7.")
NO_PARTIALS = 100000  # R4: tests not about partials keep FakeASR's texts for final decodes


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def frames(n: int) -> np.ndarray:
    return np.zeros(n * FRAME, np.float32)


def script(starts: list[int], eots: list[int]) -> dict[int, list[VADEvent]]:
    out: dict[int, list[VADEvent]] = {}
    for i in starts:
        out.setdefault(i, []).append(VADEvent("speech_start"))
    for i in eots:
        out.setdefault(i, []).append(VADEvent("end_of_turn"))
    return out


def config(partial_interval_ms: int = NO_PARTIALS) -> AppConfig:
    c = load_config(CONFIG)
    asr = c.asr.model_copy(update={"partial_interval_ms": partial_interval_ms})
    return c.model_copy(update={"asr": asr, "backend_label": "test-backend"})


def make_session(tmp_path, outputs, texts, vad_script, speech_frames=(), mode="audio",
                 partial_interval_ms=NO_PARTIALS, asr_delay_s=0.0, **dep_kw):
    deps = make_deps(outputs, **dep_kw)
    sink, vad, asr = RecordingSink(), FakeVAD(vad_script, set(speech_frames)), FakeASR(texts, asr_delay_s)
    s = Session(deps, vad, asr, config(partial_interval_ms), sink, TraceWriter(tmp_path / "t.jsonl"), mode=mode)
    return s, deps, sink, vad, asr


# --- brief tests --------------------------------------------------------------------------


async def test_full_audio_turn_writes_trace(tmp_path):
    s, deps, sink, _, _ = make_session(tmp_path, [SET22], ["set the temperature to 22"], script([0], [50]))
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    ev = t["events"]
    assert {"vad_end_of_turn", "asr_final", "first_audio_out"} <= ev.keys() and deps.vehicle.volume == 7
    assert t["mode"] == "audio" and t["config_id"] == "default"
    assert {"type": "transcript", "text": "set the temperature to 22"} in sink.events
    metrics = [e for e in sink.events if e["type"] == "metrics"]
    assert len(metrics) == 1 and metrics[0]["turn_id"] == t["turn_id"]
    assert metrics[0]["backend"] == "test-backend" and "ttfa_ms" in metrics[0]["metrics"]


async def test_empty_transcript_no_llm_call(tmp_path):
    s, deps, sink, _, _ = make_session(tmp_path, [SET22], [" ... "], script([0], [50]))
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    assert deps.llm.calls == [] and t["values"]["empty_transcript"] is True
    assert deps.tts.texts == [] and sink.audio_calls == []
    assert not any(e["type"] == "metrics" for e in sink.events)


async def test_barge_in_during_thinking_cancels_and_stops_audio(tmp_path):
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22, J(say="Okay.")], ["set the temperature to 22", "never mind"],
        script([0, 60], [50, 110]), speech_frames=range(60, 80), first_token_delay_s=0.3,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)  # the first turn is now waiting for the LLM's first token
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    traces = read_jsonl(tmp_path / "t.jsonl")
    assert {"type": "stop_audio"} in sink.events and any(t["values"].get("barged_in") for t in traces)
    first, second = traces
    assert first["values"]["barged_in"] is True and "llm_request" in first["events"]
    assert "first_audio_out" not in first["events"] and deps.vehicle.volume == 5
    # The barge-in speech continued as the next user turn.
    assert len(deps.llm.calls) == 2 and "first_audio_out" in second["events"]
    assert deps.llm.calls[1][-1] == {"role": "user", "content": "never mind"}
    assert deps.tts.texts == ["Okay."]
    assert [e["turn_id"] for e in sink.events if e["type"] == "metrics"] == [first["turn_id"], second["turn_id"]]


async def test_short_noise_does_not_barge_in_and_is_dropped(tmp_path):
    s, deps, sink, _, asr = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0, 60], [50, 95]),
        speech_frames=range(60, 70), first_token_delay_s=0.3,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)
    await s.push_audio(frames(40), 16000); await s.wait_idle()
    traces = read_jsonl(tmp_path / "t.jsonl")
    assert {"type": "stop_audio"} not in sink.events
    assert len(deps.llm.calls) == 1 and any(t["values"].get("ignored_during_agent") for t in traces)
    assert deps.vehicle.volume == 7 and len(asr.calls) == 1  # the dropped segment is not decoded


async def test_start_sends_exact_disclosure(tmp_path):
    s, deps, sink, _, _ = make_session(tmp_path, [], [""], {})
    await s.start()
    assert sink.events[0] == {"type": "disclosure", "text": "Hi, I'm Assistant, an AI assistant. My voice is synthetic."}
    assert deps.tts.texts == ["Hi, I'm Assistant, an AI assistant. My voice is synthetic."]
    assert len(sink.audio_calls) == 1


async def test_48k_input_is_resampled_to_16k_frames(tmp_path):
    s, _, _, vad, _ = make_session(tmp_path, [], [""], {})
    await s.push_audio(np.zeros(48000, np.float32), 48000)
    assert vad.frames_seen == 50 and all(len(f) == 320 for f in vad.frames)


async def test_partial_emitted_after_interval(tmp_path):
    s, _, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the", "set the temperature to 22"], script([0], [30]), partial_interval_ms=400,
    )
    await s.push_audio(frames(40), 16000); await s.wait_idle()
    assert any(e["type"] == "partial" for e in sink.events)
    kinds = [e["type"] for e in sink.events]
    assert kinds.index("partial") < kinds.index("transcript")
    assert {"type": "partial", "text": "set the"} in sink.events
    assert {"type": "transcript", "text": "set the temperature to 22"} in sink.events
    assert "asr_first_partial" in read_jsonl(tmp_path / "t.jsonl")[0]["events"]


# --- additional coverage ------------------------------------------------------------------


async def test_44k_input_in_10ms_blocks_gives_exact_frames(tmp_path):
    s, _, _, vad, _ = make_session(tmp_path, [], [""], {})
    for _ in range(100):
        await s.push_audio(np.zeros(441, np.float32), 44100)
    assert vad.frames_seen == 50 and all(len(f) == 320 for f in vad.frames)


async def test_new_speech_start_aborts_pending_segment(tmp_path):  # R11
    s, deps, _, _, asr = make_session(tmp_path, [SET22], ["set the temperature to 22"], script([0, 10], [40]))
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    aborted, turn = read_jsonl(tmp_path / "t.jsonl")
    assert aborted["values"]["aborted_segment"] is True and "vad_end_of_turn" not in aborted["events"]
    assert "first_audio_out" in turn["events"] and len(asr.calls) == 1 and len(deps.llm.calls) == 1


async def test_partials_are_skipped_while_a_decode_runs(tmp_path):  # R12
    s, _, sink, _, asr = make_session(
        tmp_path, [SET22], ["set the", "set the temperature to 22"], script([0], [40]),
        partial_interval_ms=100, asr_delay_s=0.05,
    )
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert asr.max_concurrent == 1 and len(asr.calls) == 2  # one partial, then the final decode
    assert [e["text"] for e in sink.events if e["type"] == "partial"] == ["set the"]


async def test_barge_in_during_final_decode_keeps_decodes_serial(tmp_path):
    s, deps, sink, _, asr = make_session(
        tmp_path, [J(say="Okay.")], ["set the temperature to 22", "never mind"],
        script([0, 60], [50, 110]), speech_frames=range(60, 80), asr_delay_s=0.2,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.02)  # the first segment's final decode is running in its thread
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    first, second = read_jsonl(tmp_path / "t.jsonl")
    assert first["values"]["barged_in"] is True and "asr_final" not in first["events"]
    assert asr.max_concurrent == 1 and len(asr.calls) == 2
    assert [c[-1]["content"] for c in deps.llm.calls] == ["never mind"]
    assert "first_audio_out" in second["events"] and {"type": "stop_audio"} in sink.events


async def test_barge_in_while_client_is_playing(tmp_path):
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [40]), speech_frames=range(20),
    )
    s.set_client_playing(True)
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert sink.events.count({"type": "stop_audio"}) == 1
    assert len(deps.llm.calls) == 1 and deps.vehicle.volume == 7


async def test_speech_while_client_is_playing_without_barge_in_is_dropped(tmp_path):
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [40]), speech_frames=range(10),
    )
    s.set_client_playing(True)
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} not in sink.events and deps.llm.calls == []
    assert read_jsonl(tmp_path / "t.jsonl")[0]["values"]["ignored_during_agent"] is True


async def test_inject_text_runs_turn_and_sends_metrics(tmp_path):
    s, deps, sink, _, _ = make_session(tmp_path, [SET22], [""], {}, mode="text")
    await s.inject_text("set the temperature to 22")
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    assert deps.vehicle.volume == 7 and t["mode"] == "text"
    assert "text_injected" in t["events"] and "first_audio_out" in t["events"]
    m = next(e for e in sink.events if e["type"] == "metrics")
    assert m["turn_id"] == t["turn_id"] and m["metrics"]["ttfa_ms"] >= 0


async def test_true_speech_end_is_recorded(tmp_path):
    s, _, _, _, _ = make_session(tmp_path, [SET22], ["set the temperature to 22"], script([0], [50]))
    await s.push_audio(frames(60), 16000, true_speech_end_ns=123)
    await s.wait_idle()
    assert read_jsonl(tmp_path / "t.jsonl")[0]["events"]["user_speech_end_true"] == 123


async def test_turn_ids_are_unique_across_turns(tmp_path):
    s, _, _, _, _ = make_session(tmp_path, [J(say="One."), J(say="Two.")], ["first", "second"],
                                 script([0, 60], [50, 110]))
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    ids = [t["turn_id"] for t in read_jsonl(tmp_path / "t.jsonl")]
    assert len(ids) == 2 and len(set(ids)) == 2


# --- Task 11 (R16): close, playback-only barge-in, no audio after stop_audio --------------


async def test_close_cancels_running_turn_and_writes_its_trace(tmp_path):
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [50]), first_token_delay_s=0.3,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)  # the turn is waiting for the LLM's first token
    await s.close()
    await asyncio.wait_for(s.wait_idle(), 0.01)  # nothing left running
    await asyncio.sleep(0.35)  # past the moment the LLM would have answered
    assert deps.tts.texts == [] and sink.audio_calls == [] and deps.vehicle.volume == 5
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    assert t["values"]["session_closed"] is True and "first_audio_out" not in t["events"]
    assert not any(e["type"] == "metrics" for e in sink.events)
    await s.close()  # idempotent


async def test_barge_in_during_client_playback_marks_trace(tmp_path):
    s, _, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [40]), speech_frames=range(20),
    )
    s.set_client_playing(True)  # the previous turn has finished; only the client still plays
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} in sink.events
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    assert t["values"]["barge_in_playback"] is True and "barge_in" in t["events"]


class OrderedSink(RecordingSink):
    """Logs sends in order; sending stop_audio yields for a while, like a slow socket."""

    def __init__(self) -> None:
        super().__init__()
        self.log: list[str] = []

    async def send_audio(self, samples, sample_rate):
        self.log.append("audio")
        await super().send_audio(samples, sample_rate)

    async def send_event(self, event):
        self.log.append(event["type"] if event["type"] != "transcript" else f"transcript:{event['text']}")
        await super().send_event(event)
        if event["type"] == "stop_audio":
            await asyncio.sleep(0.05)


class SlowTTS(FakeTTS):
    def synthesize(self, text):
        time.sleep(0.03)
        return super().synthesize(text)


async def test_no_audio_from_cancelled_turn_after_stop_audio(tmp_path):
    long = J(say=" ".join(f"This is sentence number {i} of the long answer." for i in range(10)))
    deps = make_deps([long, J(say="Okay.")], tts=SlowTTS())
    sink, vad = OrderedSink(), FakeVAD(script([0, 60], [50, 110]), set(range(60, 80)))
    s = Session(deps, vad, FakeASR(["tell me a story", "stop"]), config(), sink, None, mode="audio")
    await s.push_audio(frames(60), 16000)
    await sink.wait_for_audio(1)  # the long answer is being spoken, sentences queued
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    i, j = sink.log.index("stop_audio"), sink.log.index("transcript:stop")
    assert "audio" not in sink.log[i:j]  # the cancelled turn's speaker sent nothing more
    assert sink.log[-2:] == ["metrics", "vehicle_state"] and "audio" in sink.log[j:]  # the next turn still speaks


# --- cockpit: vad flag, typed text, nothing of a cancelled turn after stop_audio ------------


async def test_vad_events_on_speech_flag_changes(tmp_path):
    s, _, sink, _, _ = make_session(tmp_path, [SET22], [""], {}, speech_frames={2, 3, 4})
    await s.push_audio(frames(8), 16000)
    vad = [e for e in sink.events if e["type"] == "vad"]
    assert [e["speech"] for e in vad] == [True, False]
    assert all("turn_id" not in e for e in vad)


async def test_inject_text_records_typed_text(tmp_path):
    s, _, _, _, _ = make_session(tmp_path, [SET22], [""], {}, mode="text")
    await s.inject_text("Set the fan to 3")
    assert read_jsonl(tmp_path / "t.jsonl")[0]["values"]["typed_text"] == "Set the fan to 3"


async def test_no_turn_events_after_stop_audio_on_barge_in(tmp_path):
    # Same arrangement as test_no_audio_from_cancelled_turn_after_stop_audio: a slow TTS keeps the
    # speaker mid-synthesis and the sink yields on stop_audio, so a turn sink that was not revoked
    # would send the old turn's events (the model is still streaming) before the next transcript.
    long = J(say=" ".join(f"This is sentence number {i} of the long answer." for i in range(10)),
             remember="The user likes long answers.")
    deps = make_deps([long, J(say="Okay.")], tts=SlowTTS(), chunk_delay_s=0.005)
    sink, vad = OrderedSink(), FakeVAD(script([0, 60], [50, 110]), set(range(60, 80)))
    s = Session(deps, vad, FakeASR(["tell me a story", "stop"]), config(), sink, None, mode="audio")
    await s.push_audio(frames(60), 16000)
    await sink.wait_for_audio(1)  # the long answer is being spoken, the model still streaming
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    i, j = sink.log.index("stop_audio"), sink.log.index("transcript:stop")
    assert "llm_delta" in sink.log[:i]  # the first turn was under way
    assert not {"llm_delta", "llm_done", "sentence", "memory_saved"} & set(sink.log[i:j])


# --- R19: barge-in counts speech from its onset, not from the VAD's speech_start -----------


async def test_barge_in_counts_speech_from_onset_before_speech_start(tmp_path):
    # Speech (is_speech) from frame 60; the VAD's speech_start only at frame 80 (as after a short
    # first word). 300 ms of speech is reached at frame 74: before speech_start.
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22, J(say="Okay.")], ["set the temperature to 22", "never mind"],
        script([0, 80], [50, 130]), speech_frames=range(60, 100), first_token_delay_s=0.3,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)  # the first turn is waiting for the LLM
    await s.push_audio(frames(15), 16000)  # frames 60-74: 300 ms of speech, no speech_start yet
    assert {"type": "stop_audio"} in sink.events
    await s.push_audio(frames(65), 16000); await s.wait_idle()
    first, second = read_jsonl(tmp_path / "t.jsonl")
    assert first["values"]["barged_in"] is True and deps.vehicle.volume == 5
    # The speech still continues as the next user turn, and its trace carries the barge-in time.
    assert deps.llm.calls[1][-1] == {"role": "user", "content": "never mind"}
    ev = second["events"]
    assert ev["barge_speech_onset"] < ev["barge_in"] < ev["user_speech_start"]
    assert "first_audio_out" in second["events"] and sink.events.count({"type": "stop_audio"}) == 1


async def test_barge_in_speech_count_resets_after_a_gap(tmp_path):
    # Two 200 ms runs of speech separated by 300 ms of non-speech: neither reaches 300 ms.
    s, deps, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [50]),
        speech_frames=set(range(60, 70)) | set(range(85, 95)), first_token_delay_s=0.5,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)
    await s.push_audio(frames(40), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} not in sink.events and deps.vehicle.volume == 7


async def test_barge_in_speech_count_bridges_short_gaps(tmp_path):
    # 200 ms of speech, a 100 ms dip (e.g. between words), 120 ms more: 320 ms -> barge-in.
    s, _, sink, _, _ = make_session(
        tmp_path, [SET22], ["set the temperature to 22"], script([0], [50]),
        speech_frames=set(range(60, 70)) | set(range(75, 81)), first_token_delay_s=0.5,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)
    await s.push_audio(frames(30), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} in sink.events


class FailingWriter:
    def __init__(self) -> None:
        self.attempts = 0

    def write(self, trace) -> None:
        self.attempts += 1
        raise OSError("disk full")


async def test_trace_write_failure_does_not_end_the_session(tmp_path):
    deps = make_deps([SET22, J(say="Okay.")])
    sink, vad, asr = RecordingSink(), FakeVAD(script([0, 5], [50])), FakeASR(["set the temperature to 22"])
    writer = FailingWriter()
    s = Session(deps, vad, asr, config(), sink, writer, mode="audio")
    await s.push_audio(frames(60), 16000)  # writes the aborted segment's trace (R11) in push_audio
    await s.wait_idle()
    await s.inject_text("never mind")  # the next turn still runs
    assert writer.attempts == 3 and len(deps.llm.calls) == 2 and deps.vehicle.volume == 7
    assert deps.tts.texts == ["Setting the volume to 7.", "Okay."]
    assert [e["type"] for e in sink.events].count("metrics") == 2


async def test_playback_only_barge_in_marks_stored_turn_interrupted(tmp_path):
    s, deps, sink, _, _ = make_session(
        tmp_path, [J(say="Here is a long answer."), SET22], ["set the temperature to 22"],
        script([0], [40]), speech_frames=range(20),
    )
    await s.inject_text("tell me something")  # stored as turn 0, finished
    s.set_client_playing(True)  # its audio is still playing on the client
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} in sink.events
    rows = deps.memory._db.execute("SELECT idx, interrupted FROM turns ORDER BY idx").fetchall()
    assert rows == [(0, 1), (1, 0)]


# --- M2 Task 3: simulated barge-in for the benchmark -------------------------------------------


async def test_interrupt_cancels_running_turn_like_a_barge_in(tmp_path):
    long = J(say=" ".join(f"This is sentence number {i} of the long answer." for i in range(10)))
    deps = make_deps([long], tts=SlowTTS())
    sink = OrderedSink()
    s = Session(deps, FakeVAD({}), FakeASR([""]), config(), sink, TraceWriter(tmp_path / "t.jsonl"), mode="text")
    task = asyncio.create_task(s.inject_text("tell me a story"))
    await sink.wait_for_audio(1)
    await s.interrupt()
    await task
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    assert t["values"]["barged_in"] is True and t["values"]["simulated_barge_in"] is True
    assert "stop_audio" in sink.log
    rows = deps.memory._db.execute("SELECT interrupted FROM turns").fetchall()
    assert rows == [(1,)]


async def test_interrupt_after_turn_finished_marks_stored_turn(tmp_path):
    deps = make_deps([J(say="Short.")])
    sink = RecordingSink()
    s = Session(deps, FakeVAD({}), FakeASR([""]), config(), sink, None, mode="text")
    await s.inject_text("hi")
    await s.interrupt()  # its audio would still be playing on a real client
    assert {"type": "stop_audio"} in sink.events
    assert deps.memory._db.execute("SELECT interrupted FROM turns").fetchall() == [(1,)]


async def test_interrupt_leaves_no_barge_state_behind(tmp_path):
    s, deps, _, _, _ = make_session(tmp_path, [J(say="Short."), SET22], ["set the temperature to 22"],
                                       script([0], [40]))
    await s.inject_text("hi")
    await s.interrupt()
    await s.push_audio(frames(50), 16000); await s.wait_idle()  # next user turn, no barge-in
    t = read_jsonl(tmp_path / "t.jsonl")[-1]
    assert "barge_in" not in t["events"] and deps.vehicle.volume == 7


# --- an answer over the confirmation question (spec 2026-12-03, 5.4) ----------------------


def other_tasks() -> set[asyncio.Task]:
    return {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}


def question_playing(tmp_path, texts, speech_frames, **kw):
    """The last turn proposed set_temperature 22 and its question is still playing."""
    s, deps, sink, _vad, asr = make_session(tmp_path, [], texts, script([0], [40]),
                                           speech_frames=speech_frames, **kw)
    deps.pending, deps.pending_asked = ToolCall("set_temperature", {"celsius": 22}), True
    s.set_client_playing(True)
    return s, deps, sink, asr


async def test_short_yes_during_question_is_the_answer(tmp_path):
    s, deps, sink, _ = question_playing(tmp_path, ["Yes."], range(10))  # 200 ms: no barge-in
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} in sink.events and deps.vehicle.temperature_c == 22
    assert deps.llm.calls == [] and deps.pending is None
    t = read_jsonl(tmp_path / "t.jsonl")[-1]["values"]
    assert t["answer_during_question"] is True and t["confirmation"] == "confirmed"
    assert "ignored_during_agent" not in t


async def test_short_other_during_question_is_ignored_and_pending_kept(tmp_path):
    s, deps, sink, _ = question_playing(tmp_path, ["hm"], range(10))
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert {"type": "stop_audio"} not in sink.events and deps.llm.calls == []
    assert deps.pending == ToolCall("set_temperature", {"celsius": 22}) and deps.vehicle.temperature_c == 20
    assert read_jsonl(tmp_path / "t.jsonl")[-1]["values"]["ignored_during_agent"] is True


async def test_barge_in_during_question_keeps_pending_for_next_turn(tmp_path):
    s, deps, sink, _ = question_playing(tmp_path, ["Yes."], range(20))  # 400 ms: barge-in
    await s.push_audio(frames(50), 16000); await s.wait_idle()
    assert sink.events.count({"type": "stop_audio"}) == 1 and deps.vehicle.temperature_c == 22


async def test_close_cancels_answer_check(tmp_path):
    s, deps, _, _ = question_playing(tmp_path, ["Yes."], range(10), asr_delay_s=0.5)
    await s.push_audio(frames(50), 16000)
    checks = set(s._answer_tasks)
    await s.close()
    await s.wait_idle()
    assert len(checks) == 1 and all(t.cancelled() for t in checks) and not s._answer_tasks
    t = read_jsonl(tmp_path / "t.jsonl")[-1]["values"]  # a cut answer check leaves its trace
    assert t["session_closed"] is True and "answer_during_question" not in t
    assert deps.vehicle.temperature_c == 20 and other_tasks() == set()


class VerySlowTTS(FakeTTS):
    def synthesize(self, text):
        time.sleep(0.5)
        return super().synthesize(text)


async def test_yes_before_the_question_is_heard_is_ignored(tmp_path):
    """Final review: a short yes while the question is still being synthesised is not an answer."""
    s, deps, sink, _vad, _asr = make_session(
        tmp_path, [J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")],
        ["set the temperature to 22", "Yes."], script([0, 50], [40, 60]),
        speech_frames=range(50, 60), tts=VerySlowTTS())
    await s.push_audio(frames(41), 16000)
    for _ in range(200):
        if deps.pending is not None:
            break
        await asyncio.sleep(0.01)
    assert deps.pending is not None and not deps.pending_asked
    await s.push_audio(frames(25), 16000); await s.wait_idle()
    assert deps.vehicle.temperature_c == 20 and {"type": "stop_audio"} not in sink.events
    assert deps.pending == ToolCall("set_temperature", {"celsius": 22}) and deps.pending_asked
    traces = read_jsonl(tmp_path / "t.jsonl")  # the ignored "Yes." is written before the proposal
    assert [t["values"].get("ignored_during_agent", False) for t in traces] == [True, False]


async def test_short_follow_up_after_an_answer_does_not_start_a_parallel_turn(tmp_path):
    """Review minor: "Yes." over the question, then a quick "Thanks." that starts during its decode."""
    s, deps, _sink, _vad, _asr = make_session(
        tmp_path, [], ["Yes.", "Thanks."], script([0, 15], [10, 25]),
        speech_frames=[*range(5), *range(15, 20)], asr_delay_s=0.3, tts=VerySlowTTS())
    deps.pending, deps.pending_asked = ToolCall("set_temperature", {"celsius": 22}), True
    s.set_client_playing(True)
    await s.push_audio(frames(16), 16000)  # the yes ends at frame 10; the follow-up starts at 15
    await asyncio.sleep(0.5)  # the yes is decoded; its turn is speaking "Done, 22 degrees."
    await s.push_audio(frames(12), 16000); await s.wait_idle()
    assert deps.vehicle.temperature_c == 22 and deps.llm.calls == []
    flags = [t["values"].get("ignored_during_agent", False) for t in read_jsonl(tmp_path / "t.jsonl")]
    assert sorted(flags) == [False, True]


async def test_stale_yes_does_not_approve_a_newer_proposal(tmp_path):
    """Review minor: the yes answers the question that was playing when it was said."""
    s, deps, _sink, _asr = question_playing(tmp_path, ["Yes."], range(10), asr_delay_s=0.3)
    await s.push_audio(frames(50), 16000)
    await asyncio.sleep(0.1)  # decoding the yes; meanwhile another question is asked
    deps.pending, deps.pending_asked = ToolCall("set_fan", {"level": 4}), True
    await s.wait_idle()
    assert deps.vehicle.fan_level == 2 and deps.vehicle.temperature_c == 20
    assert deps.pending == ToolCall("set_fan", {"level": 4})
    assert read_jsonl(tmp_path / "t.jsonl")[-1]["values"]["ignored_during_agent"] is True


async def test_close_cancels_every_answer_check(tmp_path):
    s, deps, _, _ = question_playing(tmp_path, ["Yes.", "No."], [*range(5), *range(15, 20)], asr_delay_s=0.5)
    s._vad.script = script([0, 15], [10, 25])
    await s.push_audio(frames(30), 16000)
    checks = set(s._answer_tasks)
    assert len(checks) == 2
    await s.close()
    await s.wait_idle()
    assert all(t.cancelled() for t in checks) and not s._answer_tasks and other_tasks() == set()
    assert deps.vehicle.temperature_c == 20


# --- interview demo, Task 4: richer turn events ----------------------------------------------


async def test_metrics_event_has_timeline_llm_tool_and_class(tmp_path):
    s, _, sink, _, _ = make_session(tmp_path, [SET22], [""], {}, mode="text")
    await s.inject_text("set the volume to 7")
    t = read_jsonl(tmp_path / "t.jsonl")[0]
    m = next(e for e in sink.events if e["type"] == "metrics")
    assert m["input"] == "text"
    assert m["timeline"]["text_injected"] == 0.0 and m["timeline"]["first_audio_out"] > 0
    assert m["tool"] == {"name": "set_volume", "ok": True}
    assert m["turn_class"] == "model_text"
    assert m["llm"] == {k: v for k, v in t["values"].items() if k.startswith("llm_")}


async def test_vehicle_state_event_after_metrics(tmp_path):
    s, deps, sink, _, _ = make_session(tmp_path, [SET22], [""], {}, mode="text")
    deps.vehicle.destination, deps.vehicle.trip_km_done = "Riva del Garda", 48
    await s.inject_text("set the volume to 7")
    kinds = [e["type"] for e in sink.events]
    assert kinds[-2:] == ["metrics", "vehicle_state"]
    v = sink.events[-1]
    assert v["state"]["volume"] == 7 and v["state"]["destination"] == "Riva del Garda"
    assert v["trip"]["km_left"] == 62 and v["trip"]["eta"] == "15:23"
    assert v["trip"]["last_waypoint"] == "Peschiera del Garda"


async def test_vehicle_state_event_without_trip(tmp_path):
    s, _, sink, _, _ = make_session(tmp_path, [SET22], [""], {}, mode="text")
    await s.inject_text("set the volume to 7")
    assert sink.events[-1]["type"] == "vehicle_state" and sink.events[-1]["trip"] is None


async def test_metrics_event_flags_turns_the_report_excludes(tmp_path):
    s, _, sink, _, _ = make_session(
        tmp_path, [SET22, J(say="Okay.")], ["set the temperature to 22", "never mind"],
        script([0, 60], [50, 110]), speech_frames=range(60, 80), first_token_delay_s=0.3,
    )
    await s.push_audio(frames(60), 16000)
    await asyncio.sleep(0.05)
    await s.push_audio(frames(60), 16000); await s.wait_idle()
    first, second = [e for e in sink.events if e["type"] == "metrics"]
    assert first["excluded"] == "barged_in"  # as `ova report` leaves it out of every row
    assert second["excluded"] is None


# --- live-session fixes (spec 2026-12-08): a dropped held call on an interrupted turn ---------


async def test_interrupted_turn_says_no_dropped_line(tmp_path):
    """Barge-in on the reply of a turn that dropped a held call: no dropped line, nothing after
    stop_audio."""
    long = J(say=" ".join(f"This is sentence number {i} of the long answer." for i in range(10)))
    deps = make_deps([long], tts=SlowTTS())
    deps.pending, deps.pending_asked = ToolCall("set_temperature", {"celsius": 21}), True
    sink = OrderedSink()
    s = Session(deps, FakeVAD({}), FakeASR([""]), config(), sink, TraceWriter(tmp_path / "t.jsonl"), mode="text")
    task = asyncio.create_task(s.inject_text("Okay, tell me a story."))
    await sink.wait_for_audio(1)
    await s.interrupt()
    await task
    i = sink.log.index("stop_audio")
    assert "answer" in sink.log[:i]
    assert not {"sentence", "say", "audio", "memory_saved"} & set(sink.log[i:])
    line = "I haven't changed the temperature."
    assert line not in deps.tts.texts and all(e.get("text") != line for e in sink.events)
    v = read_jsonl(tmp_path / "t.jsonl")[0]["values"]
    assert v["confirmation"] == "dropped" and v["dropped_line"] is False and v["barged_in"] is True
    assert line not in v["spoken_text"]
