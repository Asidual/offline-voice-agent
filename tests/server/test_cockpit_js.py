"""The cockpit's pure client state (`static/cockpit/state.js`), driven by node like `stats.js`."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

STATE_JS = Path(__file__).resolve().parents[2] / "src" / "ova" / "server" / "static" / "cockpit" / "state.js"
PENDING = "…pending"  # state.js's value for a form key whose value has not closed yet

NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

FOLD = """
const S = require(process.argv[1]);
let data = "";
process.stdin.on("data", (c) => (data += c));
process.stdin.on("end", () => {
  let st = S.newState();
  for (const ev of JSON.parse(data)) st = S.applyEvent(st, ev);
  process.stdout.write(JSON.stringify({state: st, pending: S.PENDING}));
});
"""


def run_state(events: list[dict]) -> dict:
    """Fold `applyEvent` over `events` from `newState()`; the final state as JSON."""
    out = subprocess.run(
        [NODE, "-e", FOLD, str(STATE_JS)], input=json.dumps(events), capture_output=True,
        text=True, encoding="utf-8", check=True,
    )
    result = json.loads(out.stdout)
    assert result["pending"] == PENDING
    return result["state"]


# --- event builders (shapes as in ova.server.app's protocol docstring) ------------------------

T = "t1"


def transcript(text: str) -> dict:
    return {"type": "transcript", "text": text}


def partial(text: str) -> dict:
    return {"type": "partial", "text": text}


def ev(kind: str, t_ms: float = 10.0, turn_id: str = T, **fields) -> dict:
    return {"type": kind, "turn_id": turn_id, "t_ms": t_ms, **fields}


def rules(hit=None, stage="pre") -> dict:
    return ev("rules", 1.0, stage=stage, hit=hit)


def context(n: int = 1, facts=(), history_turns: int = 0) -> dict:
    return ev("context", 2.0, **{"pass": n}, facts=list(facts), history_turns=history_turns)


def deltas(raw: str, n: int = 1, size: int = 3) -> list[dict]:
    chunks = [raw[i:i + size] for i in range(0, len(raw), size)]
    return [ev("llm_delta", 40.0 + i, **{"pass": n}, i=i + 1, text=c) for i, c in enumerate(chunks)]


def llm_done(n: int, header_at, gen_tokens: int = 30) -> dict:
    return ev("llm_done", 300.0, **{"pass": n}, gen_tokens=gen_tokens, decode_tps=130.0, header_at=header_at)


def sentence(index: int, text: str, stage: str) -> dict:
    return ev("sentence", 400.0, index=index, text=text, stage=stage)


def metrics(turn_id: str = T) -> dict:
    return {"type": "metrics", "turn_id": turn_id, "metrics": {"ttfa_ms": 500}, "input": "text",
            "timeline": {"text_injected": 0, "first_audio_out": 500}, "llm": {}, "tool": None,
            "turn_class": "model_text", "excluded": None}


CALL = {"name": "set_temperature", "arguments": {"celsius": 21}}
HELD_TURN = [
    transcript("Set the temperature to 21 degrees."), rules(), context(),
    *deltas(json.dumps({"in_scope": True, "call": CALL, "say": "", "remember": None}, separators=(",", ":"))),
    ev("pending_call", 80.0, **CALL),
    llm_done(1, 9),
    sentence(0, "Set the temperature to 21 degrees?", "tts"),
    sentence(0, "Set the temperature to 21 degrees?", "sent"),
    metrics(),
]


def answer_turn(word: str) -> list[dict]:
    t2 = "t2"
    out = [transcript(word.capitalize() + "."), ev("rules", 1.0, t2, stage="pre", hit=None),
           ev("answer", 2.0, t2, answer=word, call=CALL)]
    if word == "yes":
        out.append(ev("tool_call", 3.0, t2, **CALL, ok=True, result={"temperature_c": 21}, **{"pass": None}))
    line = "Done." if word == "yes" else "Okay, I won't."
    return [*out, ev("sentence", 5.0, t2, index=0, text=line, stage="tts"),
            ev("sentence", 90.0, t2, index=0, text=line, stage="sent"), metrics(t2)]


# --- the four-row form ----------------------------------------------------------------------


def test_form_fills_as_deltas_arrive():
    s = run_state([transcript("Hi"), *deltas('{"in_scope":true,"call":null,"say":"Hel')])
    assert s["turn"]["form"] == {"in_scope": True, "call": None, "say": "Hel", "remember": PENDING}


def test_form_keeps_an_open_call_pending_until_it_closes():
    s = run_state([transcript("Hi"), *deltas('{"in_scope":true,"call":{"name":"set_te')])
    assert s["turn"]["form"] == {"in_scope": True, "call": PENDING, "say": PENDING, "remember": PENDING}
    s = run_state([transcript("Hi"), *deltas('{"in_scope":tr')])
    assert s["turn"]["form"]["in_scope"] == PENDING


def test_form_complete_reply_and_escaped_say():
    raw = '{"in_scope":true,"call":{"name":"set_fan","arguments":{"level":3}},"say":"Fan \\"3\\", ok.","remember":null}'
    s = run_state([transcript("Fan 3"), *deltas(raw)])
    assert s["turn"]["form"] == {"in_scope": True, "call": {"name": "set_fan", "arguments": {"level": 3}},
                                 "say": 'Fan "3", ok.', "remember": None}
    s = run_state([transcript("Fan 3"), *deltas('{"in_scope":true,"call":null,"say":"Fan \\"3\\')])
    assert s["turn"]["form"]["say"] == 'Fan "3'  # a half-written escape is left out


def test_number_value_is_pending_until_its_delimiter():
    s = run_state([transcript("x"), *deltas('{"in_scope":true,"call":{"name":"f","arguments":{"n":2')])
    assert s["turn"]["form"]["call"] == PENDING


# --- confirmation gate, blocks, passes ------------------------------------------------------


def test_gate_held_after_the_question_is_sent():
    s = run_state(HELD_TURN[:-3])  # pending_call, but the question has not been sent yet
    assert s["turn"]["gate"] == "held" and s["core"] != "held"
    s = run_state(HELD_TURN)
    assert s["turn"]["gate"] == "held" and s["core"] == "held"
    assert s["turn"]["action"]["name"] == "set_temperature" and s["turn"]["action"]["ok"] is None


def test_gate_held_then_released():
    s = run_state([*HELD_TURN, *answer_turn("yes")])
    assert s["turn"]["gate"] == "released" and s["core"] == "idle"
    assert s["turn"]["answer"] == "yes" and s["turn"]["heard"] == "Yes."
    assert s["turn"]["action"] == {"name": "set_temperature", "arguments": {"celsius": 21}, "ok": True,
                                   "result": {"temperature_c": 21}, "pass": None}
    assert s["turn"]["passes"] == []  # the model was not called


def test_gate_held_then_cancelled():
    s = run_state([*HELD_TURN, *answer_turn("no")])
    assert s["turn"]["gate"] == "cancelled" and s["core"] == "idle" and s["turn"]["answer"] == "no"


def test_held_gate_carries_into_the_answer_turn():
    s = run_state([*HELD_TURN, transcript("Yes.")])
    assert s["turn"]["gate"] == "held" and s["turn"]["action"]["name"] == "set_temperature"


def test_block_sets_core_blocked():
    hit = {"rule": "video_while_driving", "kind": "unsafe"}
    events = [transcript("Play a movie"), rules(hit), sentence(0, "I can't play video while you drive.", "tts")]
    s = run_state(events)
    assert s["core"] == "blocked" and s["turn"]["rules"] == {"stage": "pre", "hit": hit}
    s = run_state([*events, sentence(0, "I can't play video while you drive.", "sent"), metrics()])
    assert s["core"] == "idle" and s["turn"]["rules"]["hit"] == hit


def test_post_check_hit_is_kept():
    hit = {"rule": "no_medical_advice", "kind": "unsafe"}
    s = run_state([transcript("x"), rules(), context(), *deltas('{"in_scope":true'), rules(hit, "post")])
    assert s["turn"]["rules"] == {"stage": "post", "hit": hit} and s["core"] == "blocked"


def test_two_passes_kept_apart():
    p1 = '{"in_scope":true,"call":{"name":"get_vehicle_status","arguments":{"field":"range_km"}},"say":"","remember":null}'
    p2 = '{"in_scope":true,"call":null,"say":"About 410 km.","remember":null}'
    s = run_state([
        transcript("Range?"), rules(), context(1), *deltas(p1, 1, 12), llm_done(1, 9, 31),
        ev("tool_call", 120.0, name="get_vehicle_status", arguments={"field": "range_km"}, ok=True,
           result={"range_km": 410}, **{"pass": 1}),
        context(2), *deltas(p2, 2, 16), llm_done(2, 4, 20),
    ])
    passes = s["turn"]["passes"]
    assert [p["header_at"] for p in passes] == [9, 4]
    assert [p["raw"] for p in passes] == [p1, p2] and [p["gen_tokens"] for p in passes] == [31, 20]
    assert passes[0]["deltas"] == len(deltas(p1, 1, 12))
    assert s["turn"]["form"]["say"] == "About 410 km." and s["turn"]["action"]["pass"] == 1


def test_new_turn_starts_after_metrics():
    s = run_state([partial("Set"), transcript("Set the fan to 3"), rules(), metrics(),
                   {"type": "vehicle_state", "state": {"fan_level": 3}, "trip": None}])
    assert s["turn"]["heard"] == "Set the fan to 3" and s["turn"]["rules"]["stage"] == "pre"
    assert s["vehicle"]["state"]["fan_level"] == 3 and s["turn"]["timeline"]["first_audio_out"] == 500
    s = run_state([transcript("Set the fan to 3"), rules(), metrics(), partial("What")])
    turn = s["turn"]
    assert turn["heard"] == "What" and turn["rules"] is None and turn["passes"] == [] and turn["timeline"] is None
    assert [e["type"] for e in turn["events"]] == ["partial"]


def test_turn_records_ids_times_sentences_and_typed():
    s = run_state([transcript("Hi"), rules(), context(), sentence(0, "Hello.", "tts"), sentence(0, "Hello.", "sent")])
    turn = s["turn"]
    assert turn["id"] == T and turn["typed"] is True
    assert turn["t"]["rules"] == 1.0 and turn["t"]["context"] == 2.0
    assert turn["sentences"] == [{"index": 0, "text": "Hello.", "stage": "sent"}]
    s = run_state([{"type": "vad", "speech": True}, partial("Hi"), transcript("Hi")])
    assert s["turn"]["typed"] is False


# --- the core and the session-wide state ----------------------------------------------------


def test_core_follows_the_signals():
    assert run_state([])["core"] == "idle"
    assert run_state([{"type": "vad", "speech": True}])["core"] == "listening"
    base = [transcript("Hi"), rules(), context()]
    assert run_state(base)["core"] == "thinking"
    speaking = [*base, *deltas('{"in_scope":true,"call":null,"say":"Hi. '), sentence(0, "Hi.", "tts")]
    assert run_state(speaking)["core"] == "speaking"
    assert run_state([*speaking, *deltas("How are", size=8)])["core"] == "speaking"  # tokens keep coming
    played = [*speaking, {"type": "playback", "playing": True}, metrics()]
    assert run_state(played)["core"] == "speaking"  # the turn ended, the audio still plays
    assert run_state([*played, {"type": "playback", "playing": False}])["core"] == "idle"


def test_context_facts_and_memory_saved():
    s = run_state([transcript("I like 20 degrees"), rules(), context(1, ["likes jazz", "has a dog"], 3),
                   ev("memory_saved", 600.0, fact="prefers 20 degrees")])
    assert s["turn"]["context"] == {"pass": 1, "facts": 2, "history_turns": 3}
    assert s["facts"] == ["likes jazz", "has a dog", "prefers 20 degrees"]
    assert s["turn"]["memorySaved"] == "prefers 20 degrees"


def test_session_wide_events():
    trip = {"type": "trip", "from": "Salò", "to": "Riva del Garda", "km_done": 3, "km_total": 50,
            "clock": "21:02", "eta": "21:45", "speed_kmh": 70, "time_scale": 8, "fixed": False,
            "position_km": 63, "heading": "north"}
    s = run_state([trip, {"type": "record", "on": True}, {"type": "notice", "text": "busy"},
                   {"type": "scenario", "id": "demo-eta", "state": "started", "of": 1}])
    assert s["trip"]["position_km"] == 63 and s["record"] is True and s["notice"]["text"] == "busy"
    assert s["scenario"]["id"] == "demo-eta" and run_state([])["record"] is False


def test_stop_audio_marks_the_turn_interrupted():
    s = run_state([transcript("Tell me everything"), rules(), sentence(0, "Well.", "tts"), {"type": "stop_audio"}])
    assert s["turn"]["interrupted"] is True


# --- fix round 1: dropped holds, barge-in, noise ---------------------------------------------


def test_carried_hold_is_dropped_when_the_model_runs():
    """Neither yes nor no: the server drops the held call and the model answers the new request."""
    t2 = "t2"
    s = run_state([*HELD_TURN, transcript("How far can I drive?"), ev("rules", 1.0, t2, stage="pre", hit=None),
                   ev("context", 2.0, t2, **{"pass": 1}, facts=[], history_turns=1)])
    assert s["turn"]["gate"] is None and s["turn"]["action"] is None and s["turn"]["carried"] is False
    s = run_state([*HELD_TURN, transcript("How far can I drive?"), ev("rules", 1.0, t2, stage="pre", hit=None),
                   ev("context", 2.0, t2, **{"pass": 1}, facts=[], history_turns=1),
                   ev("tool_call", 50.0, t2, name="get_vehicle_status", arguments={"field": "range_km"}, ok=True,
                      result={"range_km": 410}, **{"pass": 1})])
    assert s["turn"]["gate"] is None and s["turn"]["action"]["name"] == "get_vehicle_status"


def test_carried_hold_is_dropped_on_a_block():
    hit = {"rule": "video_while_driving", "kind": "unsafe"}
    s = run_state([*HELD_TURN, transcript("Play a movie"), ev("rules", 1.0, "t2", stage="pre", hit=hit)])
    assert s["turn"]["gate"] is None and s["turn"]["action"] is None and s["turn"]["carried"] is False
    assert s["core"] == "blocked"


def test_barge_in_keeps_listening_while_the_user_talks():
    events = [transcript("Tell me everything"), rules(), context(), sentence(0, "Well.", "tts"),
              {"type": "playback", "playing": True}, {"type": "vad", "speech": True}, {"type": "stop_audio"},
              {"type": "playback", "playing": False}, metrics()]
    s = run_state(events)
    assert s["vad"] is True and s["core"] == "listening"
    s = run_state([*events[:6], {"type": "stop_audio"}, metrics(), {"type": "playback", "playing": False}])
    assert s["core"] == "listening"


def test_noise_transcript_does_not_start_a_turn():
    s = run_state([transcript("Hi"), rules(), metrics(), {"type": "vad", "speech": True},
                   {"type": "vad", "speech": False}, transcript(" ... "), {"type": "listen_timeout"}])
    assert s["turn"]["heard"] == "Hi" and s["core"] == "idle"


def test_listen_timeout_rests_a_turn_that_never_reached_the_agent():
    s = run_state([transcript("Hi"), rules(), metrics(), {"type": "vad", "speech": True}, partial("hm"),
                   {"type": "vad", "speech": False}, transcript(""), {"type": "listen_timeout"}])
    assert s["core"] == "idle"
