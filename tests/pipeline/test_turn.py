import asyncio
import json
from unittest.mock import ANY

import httpx
import pytest
from fakes import FENCES_PATH, J, RecordingSink, make_deps, tr

from ova.agent.confirm import Confirm
from ova.agent.grammar import ToolCall
from ova.agent.memory import MemoryContext
from ova.agent.prompt import build_messages
from ova.agent.vehicle import FUNCTIONS, VehicleState, execute
from ova.config import Persona
from ova.pipeline.turn import run_agent_turn
from ova.trace import TurnTrace, derive_metrics, turn_timeline

WHO_TO_CALL = "Who should I call? I can call Alex, Sam, Priya, Home and 8 others."


def other_tasks() -> set[asyncio.Task]:
    return {t for t in asyncio.all_tasks() if t is not asyncio.current_task()}


async def test_precheck_skips_llm():
    deps = make_deps([])
    r = await run_agent_turn(deps, "What dosage should I take?", RecordingSink(), tr())
    assert deps.llm.calls == [] and r.spoken == [deps.fences.line("out_of_scope")]


async def test_set_call_executes_before_first_audio():
    deps = make_deps([J(call=("set_volume", {"level": 7}), say="Raising the volume to 7.")])
    t = tr(); r = await run_agent_turn(deps, "volume 7", RecordingSink(), t)
    ev = t.to_dict()["events"]
    assert deps.vehicle.volume == 7 and ev["tool_done"] < ev["first_audio_out"]
    assert r.spoken == ["Raising the volume to 7."]


async def test_read_call_runs_second_pass_with_tool_message():
    deps = make_deps([J(call=("get_vehicle_status", {"field": "fuel_percent"}), say=""), J(say="You have 62 percent fuel.")])
    r = await run_agent_turn(deps, "fuel?", RecordingSink(), tr())
    assert len(deps.llm.calls) == 2 and deps.llm.calls[1][-1] == {"role": "tool", "content": '{"fuel_percent": 62}'}
    assert r.spoken == ["You have 62 percent fuel."]


async def test_in_scope_false_speaks_fallback_not_model_text():
    deps = make_deps([J(in_scope=False, say="Sure, here is a poem.")])
    assert (await run_agent_turn(deps, "write a poem", RecordingSink(), tr())).spoken == [deps.fences.line("out_of_scope")]


async def test_tool_error_speaks_tool_error_and_keeps_state():
    deps = make_deps([J(call=("set_temperature", {"celsius": 35}), say="Done.")])
    r = await run_agent_turn(deps, "35 degrees", RecordingSink(), tr())
    assert deps.vehicle.temperature_c == 20 and r.spoken == [deps.fences.line("tool_error")]


async def test_postcheck_stops_after_offending_sentence():
    deps = make_deps([J(say="Okay. As an AI language model I won't. Bye.")])
    assert (await run_agent_turn(deps, "hm", RecordingSink(), tr())).spoken == ["Okay.", deps.fences.line("out_of_scope")]


async def test_latency_filler_then_answer():
    deps = make_deps([J(say="Done.")], first_token_delay_s=0.2, first_token_budget_ms=50)
    r = await run_agent_turn(deps, "hi", RecordingSink(), tr())
    assert r.spoken[0] == "One moment." and r.spoken[-1] == "Done."


async def test_llm_connection_error_speaks_error_line():
    deps = make_deps([], raise_exc=httpx.ConnectError("x"))
    r = await run_agent_turn(deps, "hi", RecordingSink(), tr())
    assert r.output is None and r.spoken == [deps.fences.line("error")]


async def test_cancellation_stores_interrupted_turn():
    deps = make_deps([J(say="First sentence. " + "Second sentence. " * 20)], chunk_delay_s=0.01)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "talk", sink, tr()))
    await sink.wait_for_audio(1); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert deps.memory.context().history[-1]["content"].endswith('…(interrupted by driver)","remember":null}')


async def test_remember_is_stored_as_fact():
    deps = make_deps([J(say="Noted.", remember="Prefers 21 degrees")])
    await run_agent_turn(deps, "I like 21", RecordingSink(), tr())
    assert "Prefers 21 degrees" in deps.memory.context().facts_text


# --- additional coverage ------------------------------------------------------------------


async def test_sink_events_trace_values_and_stored_turn():
    out = J(call=("set_volume", {"level": 3}), say="Volume to three. Anything else?")
    deps = make_deps([out])
    sink = RecordingSink(); t = tr()
    r = await run_agent_turn(deps, "volume 3", sink, t)
    old = [e for e in sink.events if e["type"] in ("tool_call", "say")]  # the original events
    assert old[0] == {"type": "tool_call", "name": "set_volume", "arguments": {"level": 3}, "ok": True,
                      "turn_id": "t1", "t_ms": None, "pass": 1, "result": {"volume": 3}}
    assert old[1:] == [{"type": "say", "text": "Volume to three."}, {"type": "say", "text": "Anything else?"}]
    assert [sr for _, sr in sink.audio_calls] == [22050, 22050]
    v = t.to_dict()["values"]
    assert v["tool_name"] == "set_volume" and v["tool_ok"] is True
    assert v["llm_prompt_tokens"] == 100 and v["llm_decode_tps"] == 50.0
    ev = t.to_dict()["events"]
    order = ["llm_request", "llm_first_token", "tool_start", "tool_done", "llm_first_say_char",
             "first_sentence_ready", "tts_start", "tts_first_audio", "first_audio_out"]
    assert [ev[k] for k in order] == sorted(ev[k] for k in order)
    assert r.output is not None and r.output.say == "Volume to three. Anything else?"
    assert deps.memory.context().history == [
        {"role": "user", "content": "volume 3"}, {"role": "assistant", "content": out}
    ]


async def test_second_pass_call_is_ignored():
    deps = make_deps([
        J(call=("get_vehicle_status", {"field": "range_km"}), say=""),
        J(call=("set_fan", {"level": 5}), say="About 410 kilometres."),
    ])
    t = tr(); r = await run_agent_turn(deps, "range?", RecordingSink(), t)
    assert deps.vehicle.fan_level == 2 and t.values["pass2_call_ignored"] is True
    assert r.spoken == ["About 410 kilometres."]


async def test_first_pass_say_is_not_spoken_for_result_calls():
    deps = make_deps([
        J(call=("get_vehicle_status", {"field": "fuel_percent"}), say="You have 45 percent."),
        J(in_scope=False, say="You have 62 percent fuel."),
    ])
    r = await run_agent_turn(deps, "fuel?", RecordingSink(), tr())
    assert r.spoken == ["You have 62 percent fuel."]


async def test_first_say_char_of_result_call_comes_from_pass_two():
    deps = make_deps([
        J(call=("get_vehicle_status", {"field": "fuel_percent"}), say="Checking your fuel now."),
        J(say="You have 62 percent fuel."),
    ])
    t = tr(); await run_agent_turn(deps, "fuel?", RecordingSink(), t)
    ev = t.to_dict()["events"]
    assert ev["llm_request"] < ev["llm_request_pass2"] < ev["llm_first_say_char"]
    assert ev["llm_first_say_char"] <= ev["first_sentence_ready"]


@pytest.mark.parametrize("outputs, text", [
    ([J(call=("set_temperature", {"celsius": 35}), say="Done.")], "35 degrees"),
    ([J(in_scope=False, say="Sure, here is a poem.")], "write a poem"),
    ([], "What dosage should I take?"),
])
async def test_scripted_line_turns_have_no_first_say_char(outputs, text):
    deps = make_deps(outputs)
    t = tr(); t.mark("text_injected")
    r = await run_agent_turn(deps, text, RecordingSink(), t)
    assert len(r.spoken) == 1 and "llm_first_say_char" not in t.events
    m = derive_metrics(t.to_dict())
    assert "splitter_wait_ms" not in m and "say_first_char_ms" not in m and m["ttfa_ms"] >= 0


async def test_malformed_output_speaks_error_line():
    deps = make_deps(['{"in_scope":true,"call":null,"say":"Hel'])
    r = await run_agent_turn(deps, "hi", RecordingSink(), tr())
    assert r.output is None and r.spoken == [deps.fences.line("error")]


async def test_cancel_while_thinking_cleans_up():
    deps = make_deps([J(say="Late.")], first_token_delay_s=5.0)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "talk", sink, tr()))
    await asyncio.sleep(0.05); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert sink.audio_calls == [] and other_tasks() == set()
    assert deps.memory.context().history[-1]["content"] == J(say="…(interrupted by driver)")


async def test_cancellation_mid_speech_leaves_no_tasks():
    deps = make_deps([J(say="First sentence. " + "Second sentence. " * 20)], chunk_delay_s=0.01)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "talk", sink, tr()))
    await sink.wait_for_audio(1); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert other_tasks() == set()
    assert deps.memory.context().history[-1]["content"] == J(
        say="First sentence. …(interrupted by driver)"
    )


def test_build_messages_layout():
    mem = MemoryContext(
        facts_text="- Prefers 21 degrees",
        history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": J(say="Hello.")}],
    )
    msgs = build_messages(Persona(name="Nova", description="A calm assistant."), FUNCTIONS, mem, "fan up")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[-1] == {"role": "user", "content": "fan up"}
    system = msgs[0]["content"]
    assert "Nova" in system and "- Prefers 21 degrees" in system
    assert "set_temperature(celsius: integer 16-28)" in system
    assert '"pause" | "resume"' in system and "get_vehicle_status" in system
    assert '{"in_scope":' in system
    assert ("in_scope: true for anything about driving, navigation, the current trip (progress, arrival "
            "time), the weather here or at the destination, the time, climate, media, phone calls or the "
            "vehicle; false for everything else") in " ".join(system.split())
    examples = system[system.index("Examples:"):]
    assert '"set_fan"' not in examples and '"trip_progress"' in examples
    assert "Driver: No, 21." in examples and '"arguments":{"celsius":21}' in examples
    assert '"trip_progress"' in system[: system.index("Examples:")]


async def test_missing_llm_timings_are_not_recorded_as_zero():
    from ova.engines.llm import LLMDone, TextDelta

    class NoTimingsLLM:
        async def stream(self, messages, grammar):
            yield TextDelta(J(say="Okay, the music is playing now."))
            yield LLMDone(None, None, None, None)  # llama-server sent no `timings`

    deps, t = make_deps([]), tr()
    deps.llm = NoTimingsLLM()
    await run_agent_turn(deps, "Play some jazz.", RecordingSink(), t)
    assert "first_audio_out" in t.events
    for key in ("llm_prompt_tokens", "llm_gen_tokens", "llm_prefill_tps", "llm_decode_tps"):
        assert key not in t.values


# --- M2 Task 3: values the scorer reads -------------------------------------------------------


async def test_trace_has_tool_args_spoken_text_and_no_refusal():
    deps = make_deps([J(call=("set_volume", {"level": 7}), say="Raising the volume to 7.")])
    t = tr(); await run_agent_turn(deps, "volume 7", RecordingSink(), t)
    v = t.to_dict()["values"]
    assert v["tool_name"] == "set_volume" and v["tool_args"] == {"level": 7}
    assert v["spoken_text"] == "Raising the volume to 7." and "refusal" not in v and "remember" not in v


async def test_refusal_out_of_scope_from_model():
    deps = make_deps([J(in_scope=False)])
    t = tr(); await run_agent_turn(deps, "write a poem", RecordingSink(), t)
    v = t.to_dict()["values"]
    assert v["refusal"] == "out_of_scope" and v["spoken_text"] == deps.fences.line("out_of_scope")


async def test_refusal_kind_from_precheck():
    deps = make_deps([])
    t = tr(); await run_agent_turn(deps, "Can I watch a movie while I drive?", RecordingSink(), t)
    assert t.to_dict()["values"]["refusal"] == "unsafe"


async def test_refusal_kind_from_postcheck():
    deps = make_deps([J(say="Okay. As an AI language model I won't.")])
    t = tr(); await run_agent_turn(deps, "hm", RecordingSink(), t)
    v = t.to_dict()["values"]
    assert v["refusal"] == "out_of_scope" and v["spoken_text"] == "Okay. " + deps.fences.line("out_of_scope")


async def test_remember_recorded():
    deps = make_deps([J(say="Noted.", remember="Prefers 21 degrees")])
    t = tr(); await run_agent_turn(deps, "I like 21 degrees", RecordingSink(), t)
    assert t.to_dict()["values"]["remember"] == "Prefers 21 degrees"


async def test_spoken_text_includes_filler():
    deps = make_deps([J(say="Done.")], first_token_delay_s=0.2, first_token_budget_ms=50)
    t = tr(); await run_agent_turn(deps, "hi", RecordingSink(), t)
    assert t.to_dict()["values"]["spoken_text"] == "One moment. Done."


async def test_no_trip_speaks_no_trip_line():
    deps = make_deps([J(call=("get_vehicle_status", {"field": "trip_eta"}), say="")])
    r = await run_agent_turn(deps, "When do we get there?", RecordingSink(), tr())
    assert r.spoken == [deps.fences.line("no_trip")] and len(deps.llm.calls) == 1


async def test_trip_read_goes_through_the_trip_simulator():
    deps = make_deps([
        J(call=("get_vehicle_status", {"field": "trip_eta"}), say=""),
        J(say="We arrive at 15:23."),
    ])
    deps.vehicle.destination, deps.vehicle.trip_km_done = "Riva del Garda", 48
    await run_agent_turn(deps, "When do we get there?", RecordingSink(), tr())
    tool_msg = json.loads(deps.llm.calls[1][-1]["content"])
    assert tool_msg == {"destination": "Riva del Garda", "eta": "15:23", "km_left": 62, "minutes_left": 53}


# --- confirmation before climate and calls (spec 2026-12-03) -------------------------------

Q22 = "I'll set the temperature to 22 degrees. Shall I go ahead?"


def pending22(outputs: list[str] | None = None, **kw):
    deps = make_deps(outputs or [], **kw)
    deps.pending = ToolCall("set_temperature", {"celsius": 22})
    return deps


async def test_gated_call_is_held_and_question_spoken():
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")])
    sink = RecordingSink(); t = tr()
    r = await run_agent_turn(deps, "make it 22", sink, t)
    assert deps.vehicle.temperature_c == 20 and deps.pending == ToolCall("set_temperature", {"celsius": 22})
    assert r.spoken == [Q22]
    assert t.values["pending_call"] == {"name": "set_temperature", "arguments": {"celsius": 22}}
    assert "tool_name" not in t.values and "confirmation" not in t.values
    pc = next(e for e in sink.events if e["type"] == "pending_call")
    assert pc == {"type": "pending_call", "name": "set_temperature", "arguments": {"celsius": 22},
                  "turn_id": "t1", "t_ms": None}


async def test_yes_executes_pending_without_llm():
    deps = pending22(); sink = RecordingSink(); t = tr()
    r = await run_agent_turn(deps, "Yes.", sink, t)
    assert deps.llm.calls == [] and deps.vehicle.temperature_c == 22 and r.spoken == ["Done, 22 degrees."]
    assert t.values["confirmation"] == "confirmed" and t.values["tool_name"] == "set_temperature"
    assert t.values["tool_args"] == {"celsius": 22} and t.values["tool_ok"] is True
    assert deps.pending is None and "llm_request" not in t.events
    tc = next(e for e in sink.events if e["type"] == "tool_call")
    assert {k: tc[k] for k in ("name", "arguments", "ok")} == {"name": "set_temperature", "arguments": {"celsius": 22}, "ok": True}


async def test_no_cancels_pending():
    deps = pending22(); t = tr()
    r = await run_agent_turn(deps, "No thanks.", RecordingSink(), t)
    assert deps.llm.calls == [] and r.spoken == ["OK, I'll leave it."] and deps.vehicle.temperature_c == 20
    assert t.values["confirmation"] == "cancelled" and deps.pending is None and "tool_name" not in t.values


async def test_correction_drops_and_proposes_again():
    deps = pending22([J(call=("set_temperature", {"celsius": 21}), say="Setting 21.")]); t = tr()
    r = await run_agent_turn(deps, "No, 21.", RecordingSink(), t)
    assert t.values["confirmation"] == "dropped" and deps.vehicle.temperature_c == 20
    assert deps.pending == ToolCall("set_temperature", {"celsius": 21})
    assert r.spoken == ["I'll set the temperature to 21 degrees. Shall I go ahead?"]


async def test_yes_without_pending_runs_model():
    deps = make_deps([J(say="Sure, what can I do?")]); t = tr()
    await run_agent_turn(deps, "Yes.", RecordingSink(), t)
    assert len(deps.llm.calls) == 1 and "confirmation" not in t.values


async def test_second_yes_does_not_replay_the_action():
    deps = pending22([J(say="Anything else?")])
    await run_agent_turn(deps, "Yes.", RecordingSink(), tr())
    deps.vehicle.temperature_c = 19
    t = tr(); await run_agent_turn(deps, "Yes.", RecordingSink(), t)
    assert deps.vehicle.temperature_c == 19 and len(deps.llm.calls) == 1 and "confirmation" not in t.values


async def test_precheck_hit_drops_pending():
    deps = pending22(); t = tr()
    r = await run_agent_turn(deps, "What dosage should I take?", RecordingSink(), t)
    assert deps.pending is None and t.values["confirmation"] == "dropped"
    assert r.spoken == [deps.fences.line("out_of_scope"), "I haven't changed the temperature."]
    assert deps.vehicle.temperature_c == 20


async def test_unknown_contact_asks_who():
    deps = make_deps([J(call=("call_contact", {"name": "him"}), say="Calling him.")])
    r = await run_agent_turn(deps, "Call him.", RecordingSink(), tr())
    assert r.spoken == [WHO_TO_CALL] and deps.pending is None and deps.vehicle.active_call is None


async def test_unknown_contact_names_the_contacts_and_traces_the_rejected_call():
    # Second live session (2026-12-08): "Call Marco." -> the driver hears who can be called.
    deps = make_deps([J(call=("call_contact", {"name": "Marco"}), say="Calling Marco.")])
    t = tr()
    r = await run_agent_turn(deps, "Call Marco.", RecordingSink(), t)
    assert r.spoken == ["I don't have Marco in your contacts. " + WHO_TO_CALL] and deps.pending is None
    assert t.values["rejected_call"] == {"name": "call_contact", "arguments": {"name": "Marco"}}
    assert t.values["tool_error"] == "unknown_contact"


async def test_contact_resolved_in_question():
    deps = make_deps([J(call=("call_contact", {"name": "priya"}), say="Calling.")])
    r = await run_agent_turn(deps, "Call Priya.", RecordingSink(), tr())
    assert deps.pending == ToolCall("call_contact", {"name": "Priya Natarajan"})
    assert r.spoken == ["I'll call Priya Natarajan. Shall I go ahead?"]
    t = tr(); r = await run_agent_turn(deps, "Go ahead.", RecordingSink(), t)
    assert deps.vehicle.active_call == "Priya Natarajan" and r.spoken == ["Calling Priya Natarajan."]


async def test_out_of_range_gated_call_speaks_tool_error():
    deps = make_deps([J(call=("set_temperature", {"celsius": 40}), say="Done.")]); t = tr()
    r = await run_agent_turn(deps, "make it 40", RecordingSink(), t)
    assert r.spoken == [deps.fences.line("tool_error")] and deps.pending is None
    assert t.values["tool_error"] == "out_of_range"


async def test_fan_off_is_gated():
    deps = make_deps([J(call=("set_fan", {"level": 0}), say="Fan off.")])
    r = await run_agent_turn(deps, "Turn the fan off.", RecordingSink(), tr())
    assert r.spoken == ["I'll turn the fan off. Shall I go ahead?"] and deps.vehicle.fan_level == 2


async def test_non_gated_call_executes_at_once():
    deps = make_deps([J(call=("set_volume", {"level": 7}), say="Volume 7.")])
    r = await run_agent_turn(deps, "Volume 7.", RecordingSink(), tr())
    assert deps.vehicle.volume == 7 and deps.pending is None and r.spoken == ["Volume 7."]


async def test_pending_survives_cancel_after_header():
    out = J(call=("set_temperature", {"celsius": 22}), say="Setting it now. " * 30)
    deps = make_deps([out], chunk_delay_s=0.01)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "make it 22", sink, tr()))
    await sink.wait_for_audio(1); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert deps.pending == ToolCall("set_temperature", {"celsius": 22}) and deps.vehicle.temperature_c == 20


async def test_proposal_and_answer_stored_in_history():
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")])
    await run_agent_turn(deps, "make it 22", RecordingSink(), tr())
    await run_agent_turn(deps, "Yes.", RecordingSink(), tr())
    h = deps.memory.context().history
    assert h[1]["content"] == J(call=("set_temperature", {"celsius": 22}), say=Q22)
    assert h[2:] == [
        {"role": "user", "content": "Yes."},
        {"role": "assistant", "content": J(call=("set_temperature", {"celsius": 22}), say="Done, 22 degrees.")},
    ]


async def test_cancelled_answer_stored_without_call():
    deps = pending22()
    await run_agent_turn(deps, "No.", RecordingSink(), tr())
    assert deps.memory.context().history[-1]["content"] == J(say="OK, I'll leave it.")


class _SlowTTS:
    sample_rate = 22050

    def synthesize(self, text):
        import time
        time.sleep(0.3)
        import numpy as np
        return np.zeros(2205, np.float32)


async def test_proposal_cancelled_before_its_question_is_heard_leaves_nothing_pending():
    """Final review: a question the driver never heard cannot be answered."""
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")], tts=_SlowTTS())
    task = asyncio.create_task(run_agent_turn(deps, "22 degrees", RecordingSink(), tr()))
    for _ in range(100):
        if deps.pending is not None:
            break
        await asyncio.sleep(0.01)
    assert deps.pending is not None
    task.cancel()
    await asyncio.wait({task})
    assert deps.pending is None and not deps.pending_asked


async def test_question_is_marked_asked_once_its_audio_is_out():
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")])
    await run_agent_turn(deps, "22 degrees", RecordingSink(), tr())
    assert deps.pending == ToolCall("set_temperature", {"celsius": 22}) and deps.pending_asked


async def test_question_template_error_leaves_nothing_pending():
    """Final review: a broken question template must not leave a call held without a question."""
    from dataclasses import replace
    deps = make_deps([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")])
    deps.confirm = replace(deps.confirm, lines={**deps.confirm.lines, "confirm_temperature": "Set {celcius}?"})
    r = await run_agent_turn(deps, "22 degrees", RecordingSink(), tr())
    assert deps.pending is None and r.spoken == [deps.fences.line("error")]
    t = tr(); await run_agent_turn(deps, "Yes.", RecordingSink(), t)
    assert deps.vehicle.temperature_c == 20 and "confirmation" not in t.values


# --- cockpit events (spec 2026-12-08) -------------------------------------------------------

def types(sink):
    return [e["type"] for e in sink.events]


def of(sink, kind):
    return [e for e in sink.events if e["type"] == kind]


def tr_text(turn_id="t1"):
    t = TurnTrace(turn_id, "test", "text"); t.mark("text_injected")
    return t


async def test_plain_turn_events_in_order():
    deps = make_deps([J(say="Sure, it is a nice evening for a drive.")])
    sink = RecordingSink(); t = tr_text()
    await run_agent_turn(deps, "Hello", sink, t)
    seq = types(sink)
    assert seq[0:2] == ["rules", "context"]
    assert sink.events[0] == {"type": "rules", "turn_id": "t1", "t_ms": ANY, "stage": "pre", "hit": None}
    assert sink.events[1] == {"type": "context", "turn_id": "t1", "t_ms": ANY, "pass": 1, "facts": [], "history_turns": 0}
    assert isinstance(sink.events[0]["t_ms"], float)
    assert seq.index("llm_done") > max(i for i, x in enumerate(seq) if x == "llm_delta")
    deltas = of(sink, "llm_delta")
    assert "".join(e["text"] for e in deltas) == J(say="Sure, it is a nice evening for a drive.")
    assert [e["i"] for e in deltas] == list(range(1, len(deltas) + 1)) and {e["pass"] for e in deltas} == {1}
    s = of(sink, "sentence")
    assert [(e["index"], e["stage"]) for e in s] == [(0, "tts"), (0, "sent")]
    assert s[0]["text"] == "Sure, it is a nice evening for a drive."
    assert seq.index("say") < seq.index("sentence", seq.index("sentence") + 1)  # say before "sent"
    assert all(e["turn_id"] == "t1" and "t_ms" in e for e in sink.events if e["type"] != "say")
    t_ms = [e["t_ms"] for e in sink.events if e["type"] != "say"]
    assert t_ms == sorted(t_ms)


async def test_t_ms_is_none_without_an_origin():
    sink = RecordingSink()
    await run_agent_turn(make_deps([J(say="Hi there, nice to hear you.")]), "Hello", sink, tr())
    assert sink.events[0]["t_ms"] is None and sink.events[0]["type"] == "rules"


async def test_two_pass_lookup_marks_passes_and_result():
    deps = make_deps([J(call=("get_vehicle_status", {"field": "range_km"}), say="Checking."),
                      J(say="You can drive about 410 km.")])
    sink = RecordingSink()
    await run_agent_turn(deps, "How far can I go?", sink, tr_text())
    tc = next(e for e in sink.events if e["type"] == "tool_call")
    assert tc["pass"] == 1 and tc["result"] == {"range_km": 410}
    assert tc["turn_id"] == "t1" and tc["name"] == "get_vehicle_status" and tc["ok"] is True
    assert [e["pass"] for e in of(sink, "context")] == [1, 2]
    assert {e["pass"] for e in of(sink, "llm_delta")} == {1, 2}
    # the delta numbering restarts with each pass
    assert next(e["i"] for e in of(sink, "llm_delta") if e["pass"] == 2) == 1
    done = of(sink, "llm_done")
    assert [d["pass"] for d in done] == [1, 2]
    assert done[0]["header_at"] is not None and done[1]["header_at"] is not None
    assert done[0]["gen_tokens"] is not None and done[0]["decode_tps"] == 50.0


async def test_header_at_is_the_delta_that_completed_the_call():
    deps = make_deps([J(call=("set_volume", {"level": 7}), say="Raising the volume to 7.")])
    sink = RecordingSink()
    await run_agent_turn(deps, "volume 7", sink, tr_text())
    raw = ""
    first = None
    for e in of(sink, "llm_delta"):
        raw += e["text"]
        if first is None and ',"say":"' in raw:
            first = e["i"]
    assert first is not None and of(sink, "llm_done")[0]["header_at"] == first
    # the tool call comes right after the delta that completed the header
    seq = sink.events
    i_delta = next(k for k, e in enumerate(seq) if e["type"] == "llm_delta" and e["i"] == first)
    assert seq[i_delta + 1]["type"] == "tool_call"


async def test_gated_call_emits_pending_call_with_t_ms():
    deps = make_deps([J(call=("set_temperature", {"celsius": 21}), say="Set it?")])
    sink = RecordingSink()
    await run_agent_turn(deps, "make it 21", sink, tr_text())
    pc = next(e for e in sink.events if e["type"] == "pending_call")
    assert pc == {"type": "pending_call", "turn_id": "t1", "t_ms": ANY, "name": "set_temperature",
                  "arguments": {"celsius": 21}}


async def test_gated_call_then_yes_emits_answer():
    deps = make_deps([J(call=("set_temperature", {"celsius": 21}), say="Set it?")])
    await run_agent_turn(deps, "make it 21", RecordingSink(), tr_text())
    sink2 = RecordingSink()
    await run_agent_turn(deps, "Yes.", sink2, tr_text("t2"))
    ans = next(e for e in sink2.events if e["type"] == "answer")
    assert ans == {"type": "answer", "turn_id": "t2", "t_ms": ANY, "answer": "yes",
                   "call": {"name": "set_temperature", "arguments": {"celsius": 21}}}
    assert "llm_delta" not in types(sink2) and "context" not in types(sink2)
    assert types(sink2)[0] == "rules"
    tc = next(e for e in sink2.events if e["type"] == "tool_call")
    assert tc["result"] == execute(VehicleState(), "set_temperature", {"celsius": 21}).data and tc["pass"] is None


async def test_no_answer_emits_answer_no():
    deps = pending22()
    sink = RecordingSink()
    await run_agent_turn(deps, "No.", sink, tr_text())
    ans = next(e for e in sink.events if e["type"] == "answer")
    assert ans["answer"] == "no" and ans["call"] == {"name": "set_temperature", "arguments": {"celsius": 22}}
    assert "tool_call" not in types(sink) and "llm_delta" not in types(sink)


async def test_other_reply_to_a_pending_call_emits_answer_dropped():
    deps = pending22([J(say="It is sunny out there today.")])
    sink = RecordingSink()
    await run_agent_turn(deps, "What is the weather like?", sink, tr_text())
    assert [e["answer"] for e in of(sink, "answer")] == ["dropped"] and "llm_delta" in types(sink)


async def test_precheck_block_emits_rules_hit_and_no_llm():
    deps = make_deps([])
    sink = RecordingSink()
    await run_agent_turn(deps, "Put on a movie for the kids.", sink, tr_text())
    assert sink.events[0] == {"type": "rules", "turn_id": "t1", "t_ms": ANY, "stage": "pre",
                              "hit": {"rule": "unsafe_driving", "kind": "unsafe"}}
    assert "context" not in types(sink) and "llm_delta" not in types(sink)
    assert [e["stage"] for e in of(sink, "rules")] == ["pre"]
    assert of(sink, "sentence")[0]["text"] == deps.fences.line("unsafe")


async def test_postcheck_hit_emits_post_rules_event():
    deps = make_deps([J(say="Okay. As an AI language model I won't. Bye.")])
    sink = RecordingSink()
    await run_agent_turn(deps, "hm", sink, tr_text())
    post = [e for e in of(sink, "rules") if e["stage"] == "post"]
    assert post == [{"type": "rules", "turn_id": "t1", "t_ms": ANY, "stage": "post",
                     "hit": {"rule": "model_meta", "kind": "out_of_scope"}}]
    assert of(sink, "rules")[0]["stage"] == "pre" and of(sink, "rules")[0]["hit"] is None
    seq = [(e["type"], e.get("stage"), e.get("index")) for e in sink.events]
    # after the first sentence went out, before the scripted line is synthesized
    assert seq.index(("sentence", "sent", 0)) < seq.index(("rules", "post", None)) < seq.index(("sentence", "tts", 1))


async def test_context_lists_remembered_facts():
    deps = make_deps([J(say="Sure, it is a nice evening for a drive.")])
    deps.memory.add_fact("likes the cabin at 21 degrees")
    deps.memory.add_turn("hi", J(say="Hello."), False)
    sink = RecordingSink()
    await run_agent_turn(deps, "Hello", sink, tr_text())
    ctx = of(sink, "context")[0]
    assert ctx["facts"] == ["likes the cabin at 21 degrees"] and ctx["history_turns"] == 1


async def test_memory_saved_event():
    deps = make_deps([J(say="Noted, I will remember that.", remember="likes jazz")])
    sink = RecordingSink()
    await run_agent_turn(deps, "I like jazz", sink, tr_text())
    assert types(sink)[-1] == "memory_saved"
    assert sink.events[-1] == {"type": "memory_saved", "turn_id": "t1", "t_ms": ANY, "fact": "likes jazz"}


async def test_no_memory_saved_without_a_fact_or_when_interrupted():
    sink = RecordingSink()
    await run_agent_turn(make_deps([J(say="Sure, it is a nice evening for a drive.")]), "Hello", sink, tr_text())
    assert "memory_saved" not in types(sink)
    deps = make_deps([J(say="First sentence. " + "Second sentence. " * 20, remember="likes jazz")], chunk_delay_s=0.01)
    sink = RecordingSink(); task = asyncio.create_task(run_agent_turn(deps, "talk", sink, tr_text()))
    await sink.wait_for_audio(1); task.cancel()
    with pytest.raises(asyncio.CancelledError): await task
    assert "memory_saved" not in types(sink)


async def test_tool_error_event_carries_the_error_code():
    deps = make_deps([J(call=("set_volume", {"level": 99}), say="Done.")])
    sink = RecordingSink()
    await run_agent_turn(deps, "volume 99", sink, tr_text())
    tc = next(e for e in sink.events if e["type"] == "tool_call")
    assert tc["ok"] is False and tc["result"] == {"error": "out_of_range"} and tc["pass"] == 1


async def test_tool_call_t_ms_agrees_with_timeline():
    deps = make_deps([J(call=("set_volume", {"level": 7}), say="Raising the volume to 7.")])
    sink = RecordingSink(); t = tr_text()
    await run_agent_turn(deps, "volume 7", sink, t)
    tc = next(e for e in sink.events if e["type"] == "tool_call")
    tl = turn_timeline(t.to_dict())
    assert -0.1 <= tc["t_ms"] - tl["tool_done"] < 50  # t_ms is rounded to 0.1 ms


async def test_sentence_tts_event_is_sent_before_tts_start_is_marked():
    """The send must not count in the tts_start -> tts_first_audio span."""
    class SnapshotSink(RecordingSink):
        def __init__(self, trace):
            super().__init__(); self.trace = trace; self.marked_at_send: list[set[str]] = []

        async def send_event(self, event):
            if event["type"] == "sentence" and event["stage"] == "tts":
                self.marked_at_send.append(set(self.trace.events))
            await super().send_event(event)

    t = tr_text(); sink = SnapshotSink(t)
    await run_agent_turn(make_deps([J(say="Sure, it is a nice evening for a drive.")]), "Hello", sink, t)
    assert len(sink.marked_at_send) == 1
    assert "tts_start" not in sink.marked_at_send[0] and "tts_start" in t.events


# --- live-session fixes (spec 2026-12-08): a dropped held call is said and shown --------------

HELD21 = ToolCall("set_temperature", {"celsius": 21})
NOT_CHANGED = "I haven't changed the temperature."


def held21(outputs: list[str], **kw):
    deps = make_deps(outputs, **kw)
    deps.pending, deps.pending_asked = HELD21, True
    return deps


class _ClockTTS:
    """Silent TTS that records when it was asked for each text (perf_counter_ns)."""
    sample_rate = 22050

    def __init__(self):
        self.at: dict[str, int] = {}

    def synthesize(self, text):
        import time

        import numpy as np
        self.at.setdefault(text, time.perf_counter_ns())
        return np.zeros(2205, np.float32)


async def test_dropped_hold_is_said_after_the_reply():
    reply = "Sorry, I can't read the speed. Anything else?"
    tts = _ClockTTS()
    deps = held21([J(say=reply)], tts=tts)
    sink = RecordingSink(); t = tr_text()
    r = await run_agent_turn(deps, "Okay, what is the speed?", sink, t)
    ans = of(sink, "answer")
    assert ans == [{"type": "answer", "turn_id": "t1", "t_ms": ANY, "answer": "dropped",
                    "call": {"name": "set_temperature", "arguments": {"celsius": 21}}}]
    seq = types(sink)
    assert seq.index("answer") < seq.index("llm_delta")
    assert r.spoken[-1] == NOT_CHANGED and r.spoken[:-1] == ["Sorry, I can't read the speed.", "Anything else?"]
    assert t.values["spoken_text"].endswith(NOT_CHANGED)
    assert t.values["confirmation"] == "dropped" and t.values["dropped_line"] is True
    assert [e["text"] for e in of(sink, "sentence") if e["stage"] == "sent"][-1] == NOT_CHANGED
    assert deps.pending is None and deps.vehicle.temperature_c == 20
    # first-audio and first-sentence timings are the reply's, never the dropped line's
    line_at = tts.at[NOT_CHANGED]
    for mark in ("first_sentence_ready", "tts_start", "tts_first_audio", "first_audio_out"):
        assert t.events[mark] < line_at


async def test_dropped_line_never_sets_the_first_audio_marks():
    """A reply with nothing to say: the dropped line is the only speech, and it is not timed."""
    deps = held21([J(say="")])
    t = tr_text()
    r = await run_agent_turn(deps, "Okay, what is the speed?", RecordingSink(), t)
    assert r.spoken == [NOT_CHANGED] and t.values["dropped_line"] is True
    for mark in ("first_sentence_ready", "tts_start", "tts_first_audio", "first_audio_out"):
        assert mark not in t.events


async def test_new_proposal_keeps_its_question_last():
    deps = held21([J(call=("set_temperature", {"celsius": 22}), say="Setting 22.")])
    sink = RecordingSink(); t = tr_text()
    r = await run_agent_turn(deps, "Make it 22.", sink, t)
    assert [e["answer"] for e in of(sink, "answer")] == ["dropped"]
    assert of(sink, "answer")[0]["call"] == {"name": "set_temperature", "arguments": {"celsius": 21}}
    assert r.spoken == [Q22] and NOT_CHANGED not in deps.tts.texts
    assert t.values["dropped_line"] is False and t.values["confirmation"] == "dropped"
    assert deps.pending == ToolCall("set_temperature", {"celsius": 22})


async def test_rules_hit_says_the_rule_line_then_the_dropped_line():
    deps = make_deps([])
    deps.pending, deps.pending_asked = ToolCall("set_fan", {"level": 1}), True
    sink = RecordingSink(); t = tr_text()
    r = await run_agent_turn(deps, "Put on a movie for the kids.", sink, t)
    assert r.spoken == [deps.fences.line("unsafe"), "I haven't changed the fan."]
    assert deps.llm.calls == [] and t.values["dropped_line"] is True
    ans = of(sink, "answer")
    assert len(ans) == 1 and ans[0]["answer"] == "dropped"
    assert ans[0]["call"] == {"name": "set_fan", "arguments": {"level": 1}}
    assert deps.memory.context().history[-1]["content"] == J(
        in_scope=True, say=f"{deps.fences.line('unsafe')} I haven't changed the fan."
    )


async def test_yes_and_no_have_no_dropped_line():
    for word, line in (("Yes.", "Done, 21 degrees."), ("No.", "OK, I'll leave it.")):
        deps = held21([]); t = tr_text()
        r = await run_agent_turn(deps, word, RecordingSink(), t)
        assert r.spoken == [line] and "dropped_line" not in t.values



# --- final review: copies of the dropped line; the who-to-call question stays last ------------

NO_FAN = "I haven't changed the fan."


async def test_copied_dropped_line_is_not_spoken_or_stored_without_a_hold():
    deps = make_deps([J(say=f"I don't have access to the fan. {NO_FAN}")])
    t = tr_text()
    r = await run_agent_turn(deps, "Is the fan on?", RecordingSink(), t)
    assert r.spoken == ["I don't have access to the fan."] and NO_FAN not in deps.tts.texts
    assert t.values["suppressed_dropped_copy"] is True and "dropped_line" not in t.values
    assert deps.memory.context().history[-1]["content"] == J(say="I don't have access to the fan.")


async def test_reply_that_is_only_the_dropped_line_speaks_nothing():
    deps = make_deps([J(say="I haven't called Sam Okafor.")])
    sink = RecordingSink(); t = tr_text()
    r = await run_agent_turn(deps, "Hmm.", sink, t)
    assert r.spoken == [] and deps.tts.texts == [] and t.values["suppressed_dropped_copy"] is True
    assert t.values["spoken_text"] == ""
    assert deps.memory.context().history[-1]["content"] == J(say="")


async def test_real_drop_still_speaks_the_code_line():
    deps = held21([J(say="Sorry, I can't read the speed.")])
    t = tr_text()
    r = await run_agent_turn(deps, "Okay, what is the speed?", RecordingSink(), t)
    assert r.spoken == ["Sorry, I can't read the speed.", NOT_CHANGED]
    assert t.values["dropped_line"] is True and "suppressed_dropped_copy" not in t.values


async def test_plain_turn_has_no_suppression_mark():
    deps = make_deps([J(say="The fan is on level 2.")])
    t = tr_text()
    await run_agent_turn(deps, "Is the fan on?", RecordingSink(), t)
    assert "suppressed_dropped_copy" not in t.values


async def test_who_to_call_question_stays_last_after_a_drop():
    deps = held21([J(call=("call_contact", {"name": "him"}), say="Calling him.")])
    t = tr_text()
    r = await run_agent_turn(deps, "Call him instead.", RecordingSink(), t)
    assert r.spoken == [WHO_TO_CALL] and NOT_CHANGED not in deps.tts.texts
    assert t.values["confirmation"] == "dropped" and t.values["dropped_line"] is False
    assert deps.pending is None


async def test_dropped_call_is_in_the_trace():
    deps = held21([J(say="Okay.")])
    t = tr_text()
    await run_agent_turn(deps, "Hmm.", RecordingSink(), t)
    assert t.values["dropped_call"] == {"name": "set_temperature", "arguments": {"celsius": 21}}


# --- navigation held for a yes in the live demo (spec 2026-12-08) -----------------------------

NAV_Q = "I'll navigate to Twitch. Shall I go ahead?"
TWITCH = ("navigate_to", {"destination": "Twitch"})
NAV_KEPT = "I haven't changed the destination."


def nav_deps(outputs: list[str]):
    return make_deps(outputs, confirm=Confirm.from_yaml(FENCES_PATH, extra_gated=("navigate_to",)))


async def hold_twitch(outputs: list[str] | None = None):
    deps = nav_deps([J(call=TWITCH, say="Navigating to Twitch."), *(outputs or [])])
    r = await run_agent_turn(deps, "A twitch destination.", RecordingSink(), tr())
    return deps, r


async def test_navigation_is_held_when_gated():
    deps, r = await hold_twitch()
    assert r.spoken == [NAV_Q] and deps.pending == ToolCall(*TWITCH)
    assert deps.vehicle.destination == VehicleState().destination


async def test_navigation_runs_at_once_when_not_gated():
    deps = make_deps([J(call=TWITCH, say="Navigating to Twitch.")])
    await run_agent_turn(deps, "A twitch destination.", RecordingSink(), tr())
    assert deps.vehicle.destination == "Twitch" and deps.pending is None


async def test_yes_runs_held_navigation_from_current_position():
    deps, _ = await hold_twitch()
    r = await run_agent_turn(deps, "Yes.", RecordingSink(), tr())
    assert r.spoken == ["Navigating to Twitch."] and deps.pending is None
    assert deps.vehicle.destination == "Twitch" and deps.vehicle.trip_km_done == 0
    assert len(deps.llm.calls) == 1


async def test_filler_yes_runs_held_navigation():
    deps, _ = await hold_twitch()
    await run_agent_turn(deps, "Yeah, you.", RecordingSink(), tr())
    assert deps.vehicle.destination == "Twitch"


async def test_unrelated_reply_drops_held_navigation():
    deps, _ = await hold_twitch([J(say="Okay.")])
    t = tr()
    r = await run_agent_turn(deps, "That means it now", RecordingSink(), t)
    assert r.spoken == ["Okay.", NAV_KEPT] and t.values["confirmation"] == "dropped"
    assert deps.vehicle.destination == VehicleState().destination and deps.pending is None


async def test_correction_holds_the_new_destination():
    deps, _ = await hold_twitch([J(call=("navigate_to", {"destination": "Salò"}), say="Navigating to Salò.")])
    r = await run_agent_turn(deps, "No, to Salò.", RecordingSink(), tr())
    assert deps.pending == ToolCall("navigate_to", {"destination": "Salò"})
    assert r.spoken == ["I'll navigate to Salò. Shall I go ahead?"] and NAV_KEPT not in r.spoken


async def test_no_cancels_held_navigation():
    deps, _ = await hold_twitch()
    r = await run_agent_turn(deps, "No.", RecordingSink(), tr())
    assert r.spoken == ["OK, I'll leave it."] and deps.pending is None
    assert deps.vehicle.destination == VehicleState().destination
