"""The cockpit's pure client code, driven by node like `stats.js`: the state (`static/cockpit/state.js`),
the windshield (`scene.js`) and the core's microphone bands (`core.js`)."""

import json
import shutil
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest
import yaml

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


# --- Task 8: the windshield scene (`scene.js`) and the core's microphone bands (`core.js`) ----

STATIC_COCKPIT = STATE_JS.parent
SCENERY = yaml.safe_load((STATE_JS.parents[5] / "configs" / "scenery.yaml").read_text(encoding="utf-8"))

CALL_JS = """
const M = require(process.argv[1]);
let data = "";
process.stdin.on("data", (c) => (data += c));
process.stdin.on("end", () => {
  const args = JSON.parse(data);
  const fn = new Function("M", "args", process.argv[2]);
  process.stdout.write(JSON.stringify(fn(M, args)));
});
"""


def call_js(name: str, body: str, args=None):
    """Run `body` (a function body of `M`, the module `static/cockpit/<name>`, and `args`) in node."""
    out = subprocess.run(
        [NODE, "-e", CALL_JS, str(STATIC_COCKPIT / name), body], input=json.dumps(args),
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    return json.loads(out.stdout)


def scene(trip: dict | None, scenery: dict = SCENERY) -> dict:
    return call_js("scene.js", "return M.sceneAt(args[0], args[1]);", [trip, scenery])


def at(km, heading="north", **extra) -> dict:
    """A live trip event on the route at `km`."""
    return {"type": "trip", "from": "Salò", "to": "Riva del Garda", "km_done": 3, "km_total": 50,
            "clock": "21:02", "eta": "21:45", "speed_kmh": 70, "time_scale": 8, "fixed": False,
            "position_km": km, "heading": heading, **extra}


def test_scene_in_tunnel():
    assert scene(at(86.5))["inTunnel"] is True
    assert scene(at(86.5, "south"))["inTunnel"] is True
    assert scene(at(88))["inTunnel"] is False
    assert scene(at(65))["inTunnel"] is True  # an integer mark inside [64.5, 65.3]


def test_scene_lake_right_heading_north_left_heading_south():
    assert scene(at(70))["lakeSide"] == "right"
    assert scene(at(70, "south"))["lakeSide"] == "left"
    assert scene(at(70, None))["lakeSide"] == "right"  # parked on the route: seen facing north
    left_north = {**SCENERY, "lake_side_heading_north": "left"}
    assert scene(at(70), left_north)["lakeSide"] == "left" and scene(at(70, "south"), left_north)["lakeSide"] == "right"


def test_scene_off_route_is_generic():
    generic = {"generic": True, "town": None, "inTunnel": False, "lakeSide": None, "km": None}
    assert scene(at(None, None)) == generic
    assert scene(None) == generic
    assert scene(at(86.5), {}) == {"generic": False, "town": None, "inTunnel": False, "lakeSide": None, "km": 86.5}


def test_scene_town_near_mark():
    assert scene(at(79.6))["town"] == "Gargnano"
    assert scene(at(81, "south"))["town"] == "Gargnano"  # within ±1 km of the mark
    assert scene(at(81.2))["town"] is None
    assert scene(at(97.5))["town"] == "Limone sul Garda"
    s = scene(at(79.6))
    assert s == {"generic": False, "town": "Gargnano", "inTunnel": False, "lakeSide": "right", "km": 79.6}


def test_scene_no_lake_before_lake_from_km():
    assert scene(at(30))["lakeSide"] is None
    assert scene(at(59.9, "south"))["lakeSide"] is None
    assert scene(at(60))["lakeSide"] == "right"


def test_tunnel_phase_ahead_inside_and_heading():
    tunnels = SCENERY["tunnels"]

    def phase(km, heading="north"):
        return call_js("scene.js", "return M.tunnelPhase(...args);", [km, heading, tunnels])

    assert phase(80) == {"inside": 0, "ahead": 0}
    ahead = phase(85.6)  # 0.6 km before the entry at 86.2
    assert ahead["inside"] == 0 and 0 < ahead["ahead"] < 1
    assert phase(85.6, "south") == {"inside": 0, "ahead": 0}  # behind us when driving south
    assert phase(88.2, "south")["ahead"] > 0  # south, the entry is at 87.6
    assert phase(86.9) == {"inside": 1, "ahead": 0}


MOTION = """
const m = M.newMotion(), out = [];
for (const [trip, now, probes] of args) {
  M.motionTick(m, trip, now);
  out.push(probes.map((t) => M.motionAt(m, t)));
}
return out;
"""


def motion(steps: list) -> list:
    """Feed trip ticks to a motion tracker; at each tick, the displayed value at the probe times."""
    return call_js("scene.js", MOTION, steps)


def test_motion_interpolates_between_position_changes():
    out = motion([
        [at(62), 0, [0, 500]],
        [at(62), 1000, [1000]],
        [at(63), 2000, [2000, 2500, 3000, 9000]],  # first change: spread over one tick
        [at(63), 3000, []],
        [at(64), 8000, [8000, 11000, 14000, 20000]],  # next change: spread over the 6 s seen between changes
    ])
    assert out[0] == [62, 62] and out[1] == [62]
    assert out[2] == [62, 62.5, 63, 63]
    assert out[4][0] == 63 and out[4][1] == pytest.approx(63.5) and out[4][2:] == [64, 64]


def test_motion_heading_south_counts_down():
    out = motion([[at(90, "south"), 0, []], [at(89, "south"), 1000, [1500, 2000]]])
    assert out[1] == [89.5, 89]


def test_motion_holds_still_for_a_fixed_trip_and_snaps_on_jumps():
    out = motion([[at(62, fixed=True), 0, [0]], [at(63, fixed=True), 1000, [1000, 1500]]])
    assert out == [[62], [63, 63]]
    out = motion([[at(62), 0, []], [at(80), 1000, [1000, 1500]]])  # a scenario's trip ended: no 18 km slide
    assert out[1] == [80, 80]
    out = motion([[at(62), 0, []], [at(63, "south"), 1000, [1000]]])  # a new heading: snap
    assert out[1] == [63]


def test_motion_off_route_follows_km_done():
    off = {**at(None, None), "to": "the central station", "km_done": 2}
    out = motion([[off, 0, [0]], [{**off, "km_done": 3}, 1000, [1500, 2000]]])
    assert out == [[2], [2.5, 3]]
    assert motion([[None, 0, [0]]]) == [[None]]


def test_mic_bands_are_twelve_log_bands_from_90_hz_to_4_khz():
    ranges = call_js("core.js", "return M.bandRanges(48000, 2048);")
    hz = 48000 / 2048
    assert len(ranges) == 12
    assert ranges[0][0] <= 90 / hz <= ranges[0][1] and ranges[-1][0] <= 4000 / hz <= ranges[-1][1]
    assert all(a[0] <= b[0] for a, b in pairwise(ranges))


BANDS = """
const DT = 1000 / 60;
const ranges = M.bandRanges(48000, 2048), floors = M.newFloors(), out = new Float32Array(12);
const quiet = new Float32Array(1024).fill(-90);
const loud = quiet.slice();
const k = Math.round(1000 / (48000 / 2048));
for (let i = k - 1; i <= k + 1; i++) loud[i] = -30;
const noise = new Float32Array(1024).fill(-50);
for (let i = 0; i < 60; i++) M.bandLevels(quiet, ranges, floors, out, true, DT);
const rest = Array.from(out);
for (let i = 0; i < 6; i++) M.bandLevels(loud, ranges, floors, out, false, DT);
const voice = Array.from(out);
const band = ranges.findIndex(([a, b]) => a <= k && k <= b);
for (let i = 0; i < 3000; i++) M.bandLevels(noise, ranges, floors, out, true, DT);
return {rest, voice, band, noise: Array.from(out)};
"""


def test_mic_bands_rms_over_an_adaptive_floor():
    r = call_js("core.js", BANDS)
    assert max(r["rest"]) == 0
    voice, band = r["voice"], r["band"]
    assert voice[band] > 0.8 and max(v for i, v in enumerate(voice) if i != band) < 0.05
    assert max(r["noise"]) < 0.05  # a steady cabin noise sinks into the floor


# --- fix round 1: a steady floor at mic start, and a road drawn only when it changes ----------

SILENT_START = """
const DT = 1000 / 120;
const ranges = M.bandRanges(48000, 2048), floors = M.newFloors(), out = new Float32Array(12);
const k = Math.round(1000 / (48000 / 2048));
const silent = new Float32Array(1024).fill(-Infinity); // zero-magnitude bins, as Chromium gives them
const partial = new Float32Array(1024).fill(-120); // a window not yet full reads tens of dB low
const ambient = new Float32Array(1024).fill(-70);
const voice = ambient.slice();
for (let i = k - 1; i <= k + 1; i++) voice[i] = -30;
const mixed = ambient.slice();
mixed[k] = -Infinity; // one zero bin in a band: that frame is skipped
M.bandLevels(silent, ranges, floors, out, true, DT);
for (let i = 0; i < 3; i++) M.bandLevels(partial, ranges, floors, out, true, DT);
for (let i = 0; i < 60; i++) M.bandLevels(ambient, ranges, floors, out, true, DT);
const settled = Array.from(out);
M.bandLevels(partial, ranges, floors, out, true, DT); // one low frame later on
for (let i = 0; i < 12; i++) M.bandLevels(voice, ranges, floors, out, false, DT);
const spoken = Array.from(out);
const before = Array.from(out);
M.bandLevels(mixed, ranges, floors, out, false, DT);
const band = ranges.findIndex(([a, b]) => a <= k && k <= b);
return {settled, spoken, band, skipped: Array.from(out).every((v, i) => v === before[i])};
"""


def test_mic_floor_survives_a_silent_start():
    r = call_js("core.js", SILENT_START)
    assert max(r["settled"]) < 0.05  # a silent first frame does not saturate the ambient frames after it
    spoken, band = r["spoken"], r["band"]
    assert spoken[band] > 0.8 and max(v for i, v in enumerate(spoken) if i != band) < 0.05
    assert r["skipped"] is True


def road_key(**view) -> str:
    base = {"W": 2880, "H": 1221, "heading": "north", "travelled": 62.0, "scenery": True,
            "scene": {"generic": False, "town": None, "inTunnel": False, "lakeSide": "right", "km": 62.0}}
    v = {**base, **view}
    return call_js("scene.js", "return M.roadKey(args);", {**v, "scenery": {} if v["scenery"] else None})


def test_road_redraws_only_when_the_picture_changes():
    still = road_key()
    assert road_key() == still  # the car holds still: no redraw
    assert road_key(travelled=62.004) != still  # it moved (4 m)
    assert road_key(W=1920) != still and road_key(H=814) != still  # resized (a new canvas size clears it)
    assert road_key(heading="south") != still
    assert road_key(scenery=False) != still  # the scenery arrived
    generic = {"generic": True, "town": None, "inTunnel": False, "lakeSide": None, "km": None}
    assert road_key(scene=generic) != still


# --- Task 9: the five-lane timeline and the replay (`timeline.js`) ----------------------------

LANE_ORDER = ["asr", "rules", "model", "action", "voice"]
TYPED_TIMELINE = {"text_injected": 0, "llm_request": 12, "llm_first_token": 55, "tool_start": 300, "tool_done": 301,
                  "llm_first_say_char": 310, "first_sentence_ready": 520, "tts_start": 521, "tts_first_audio": 700,
                  "first_audio_out": 705}


def lanes_of(turn: dict) -> dict:
    """`lanes(turn)` of timeline.js, keyed by lane (the order is checked separately)."""
    out = call_js("timeline.js", "return M.lanes(args);", turn)
    assert [x["lane"] for x in out] == LANE_ORDER
    return {x["lane"]: x for x in out}


def bare_turn(timeline: dict | None) -> dict:
    """A turn as state.js keeps it, with only its metrics timeline."""
    return {"t": {}, "timeline": timeline, "events": [], "passes": [], "answer": None, "rules": None,
            "action": None, "gate": None, "typed": True, "sentences": [], "done": timeline is not None}


def test_lanes_from_metrics_timeline():
    out = call_js("timeline.js", "return M.lanes(args);", bare_turn(TYPED_TIMELINE))
    assert [x["lane"] for x in out] == LANE_ORDER
    lane = {x["lane"]: x for x in out}
    assert lane["model"]["bars"][0] == {"from": 12, "to": 520, "kind": "pass1"}
    assert lane["action"]["bars"][0] == {"from": 300, "to": 301, "kind": "code"}
    assert lane["voice"]["bars"][0] == {"from": 521, "to": 705, "kind": "tts"}
    assert lane["asr"]["bars"] == []  # typed: no speech recognition


def test_lane_labels_one_per_lane():
    lane = lanes_of(bare_turn(TYPED_TIMELINE))
    assert all(isinstance(x["label"], str) for x in lane.values())
    assert lane["model"]["label"] == "pass 1 · 55 ms to first token"
    assert lane["asr"]["label"] == "typed: no speech recognition"
    assert lane["voice"]["label"] == "first audio at 705 ms"
    assert lane["action"]["label"] == "ran in 1 ms"
    voice = {**TYPED_TIMELINE, "vad_end_of_turn": 0, "asr_final": 85}
    del voice["text_injected"]
    lane = lanes_of({**bare_turn(voice), "typed": False})
    assert lane["asr"]["bars"] == [{"from": 0, "to": 85, "kind": "asr"}]
    assert lane["asr"]["label"] == "transcript at 85 ms"


def test_answer_turn_model_lane_says_not_called():
    turn = run_state([*HELD_TURN, *answer_turn("yes")])["turn"]
    lane = lanes_of(turn)
    assert lane["model"]["label"] == "not called, 0 tokens" and lane["model"]["bars"] == []
    assert lane["rules"]["label"] == "yes recognised at 2 ms"
    assert lane["action"]["label"] == "released by code" and lane["action"]["bars"][0]["from"] == 3
    no = lanes_of(run_state([*HELD_TURN, *answer_turn("no")])["turn"])
    assert no["model"]["label"] == "not called, 0 tokens" and no["action"]["label"] == "cancelled by code"


def test_live_bars_from_event_times_before_metrics():
    lane = lanes_of(run_state(HELD_TURN[:-1])["turn"])  # everything but metrics
    assert lane["rules"]["bars"] == [{"from": 1, "to": 1, "kind": "code"}]
    assert lane["rules"]["label"] == "checked at 1 ms"
    assert lane["model"]["bars"] == [{"from": 2, "to": 300, "kind": "pass1"}]  # context to llm_done
    assert lane["model"]["label"] == "pass 1 · 40 ms to first token · 30 tokens"
    assert lane["action"]["bars"] == [{"from": 80, "to": 80, "kind": "held"}]
    assert lane["action"]["label"] == "held for a yes"
    assert lane["voice"]["bars"] == [{"from": 400, "to": 400, "kind": "tts"}]
    assert lane["voice"]["label"] == "first audio at 400 ms"
    mid = lanes_of(run_state(HELD_TURN[:6])["turn"])  # the first deltas only: the bar grows with them
    assert mid["model"]["bars"] == [{"from": 2, "to": 42, "kind": "pass1"}]
    assert mid["voice"]["bars"] == [] and mid["voice"]["label"] == ""


def test_two_passes_and_a_block():
    look = {"name": "get_vehicle_status", "arguments": {"field": "range_km"}}
    events = [
        transcript("Range?"), rules(), context(1),
        *deltas(json.dumps({"in_scope": True, "call": look, "say": "", "remember": None})),
        llm_done(1, 9), ev("tool_call", 310.0, **look, ok=True, result={"range_km": 410}, **{"pass": 1}),
        ev("context", 320.0, **{"pass": 2}, facts=[], history_turns=0),
        ev("llm_delta", 360.0, **{"pass": 2}, i=1, text='{"in_scope":true'),
        ev("llm_done", 600.0, **{"pass": 2}, gen_tokens=20, decode_tps=130.0, header_at=None),
    ]
    lane = lanes_of(run_state(events)["turn"])
    assert [b["kind"] for b in lane["model"]["bars"]] == ["pass1", "pass2"]
    assert lane["model"]["bars"][1] == {"from": 320, "to": 600, "kind": "pass2"}
    assert lane["model"]["label"] == "2 passes · 40 ms to first token · 50 tokens"
    hit = {"rule": "video_while_driving", "kind": "unsafe"}
    blocked = lanes_of(run_state([transcript("Play a movie"), rules(hit), sentence(0, "No.", "tts")])["turn"])
    assert blocked["rules"]["bars"] == [{"from": 1, "to": 1, "kind": "block"}]
    assert blocked["rules"]["label"] == "blocked at 1 ms"
    assert blocked["model"]["label"] == "not called, 0 tokens" and blocked["action"]["label"] == "skipped"


def test_axis_rounds_up():
    def axis(end_ms):
        tl = {"text_injected": 0, "tts_start": 0, "first_audio_out": end_ms}
        return call_js("timeline.js", "return M.axisMs(args);", bare_turn(tl))

    assert axis(705) == 1000 and axis(3300) == 4000
    assert axis(909) == 1000 and axis(910) == 2000  # at least the last bar end plus 10 %
    assert axis(6000) == 7000 and axis(9000) == 10000
    assert axis(12000) == 15000  # past the last step: whole 5 s steps
    assert call_js("timeline.js", "return M.axisMs(args);", bare_turn(None)) == 1000


def test_replay_is_ten_times_slower():
    events = [ev("rules", 0.0), {"type": "say", "text": "x"}, ev("context", 12.0), ev("llm_done", 430.0)]
    sched = call_js("timeline.js", "return M.replaySchedule(args, 10);", events)
    assert [x["at_ms"] for x in sched if "t_ms" in x["ev"]] == [0, 120, 4300]  # t_ms 0, 12, 430
    assert [x["at_ms"] for x in sched] == [0, 0, 120, 4300]  # an event without t_ms keeps its place
    assert [x["ev"] for x in sched] == events
    late = call_js("timeline.js", "return M.replaySchedule(args, 10);", [ev("rules", 50.0), ev("rules", 20.0)])
    assert [x["at_ms"] for x in late] == [500, 500]  # never earlier than the event before it


def test_notice_counts_and_sticky_flag():
    s = run_state([{"type": "notice", "text": "busy"}, {"type": "notice", "text": "gone", "sticky": True}])
    assert s["notice"] == {"text": "gone", "n": 2, "sticky": True}
    assert run_state([{"type": "notice", "text": "busy"}])["notice"] == {"text": "busy", "n": 1, "sticky": False}


def test_empty_turn_has_no_bars_and_no_labels():
    lane = lanes_of(run_state([])["turn"])  # the page before any turn
    assert all(x["bars"] == [] and x["label"] == "" for x in lane.values())


# --- Task 9 fix round 1: where a lane's label goes (`labelPlacement`) -------------------------


def placement(bars: list[tuple[float, float]], axis: float = 1000, room: float | None = None) -> dict:
    """`labelPlacement` of timeline.js for bars given as (from, to) in ms; `room`: the label's width in %."""
    args = [[{"from": a, "to": b, "kind": "tts"} for a, b in bars], axis]
    if room is not None:
        args.append(room)
    return call_js("timeline.js", "return M.labelPlacement(...args);", args)


def test_label_after_or_before_the_bars():
    assert placement([(0, 85)]) == {"mode": "after", "at": 8.5}
    assert placement([(400, 900)]) == {"mode": "before", "at": 40}  # ends past 72 %, room before it
    assert placement([]) == {"mode": "note", "at": 0}


def test_label_never_inside_a_short_first_bar_of_several():
    # a fast first sentence: voice lane 25 % -> 90 %, three short bars, no gap wide enough
    out = placement([(250, 400), (420, 650), (670, 900)])
    assert out == {"mode": "end", "at": 100}


def test_label_inside_the_widest_bar_when_it_holds_the_label():
    assert placement([(100, 150), (200, 800)]) == {"mode": "inside", "at": 20}  # not the first bar


def test_label_in_the_largest_gap_between_bars():
    # an action lane: a tool at 50 ms and a fact saved at 900 ms
    out = placement([(50, 52), (900, 902), (60, 70)])
    assert out["mode"] == "gap" and out["at"] == pytest.approx(7)  # after the tool, not inside it


def test_label_room_is_the_measured_label_width():
    voice = [(250, 400), (420, 650), (670, 900)]
    assert placement(voice, room=15) == {"mode": "before", "at": 25}  # a short label fits before the bars
    assert placement(voice, room=26) == {"mode": "end", "at": 100}  # no bar or gap holds it
    assert placement([(0, 700)], room=40) == {"mode": "inside", "at": 0}  # no room after 70 % for a long label
    assert placement([(0, 700)], room=20) == {"mode": "after", "at": 70}


# --- final review: late tokens under a held question, phantom turns, the time-scale label ------


def test_late_tokens_keep_the_held_core():
    """The model keeps writing its (unspoken) say after the question was sent: still held."""
    late = [ev("llm_delta", 500.0 + i, **{"pass": 1}, i=20 + i, text=c) for i, c in enumerate(["Sure", ", setting"])]
    s = run_state([*HELD_TURN[:-1], *late])
    assert s["core"] == "held" and s["turn"]["gate"] == "held"
    s = run_state([*HELD_TURN, *late])  # tokens after the turn's metrics
    assert s["core"] == "held"
    # the next turn drops the hold and runs the model: thinking again
    t2 = "t2"
    s = run_state([*HELD_TURN, transcript("How far can I drive?"), ev("rules", 1.0, t2, stage="pre", hit=None),
                   ev("context", 2.0, t2, **{"pass": 1}, facts=[], history_turns=1),
                   ev("llm_delta", 40.0, t2, **{"pass": 1}, i=1, text='{"in')])
    assert s["core"] == "thinking"


REPLY = [
    transcript("Range?"), rules(), context(),
    *deltas('{"in_scope":true,"call":null,"say":"About 410 km.","remember":null}'),
    sentence(0, "About 410 km.", "tts"), sentence(0, "About 410 km.", "sent"), metrics(),
    {"type": "playback", "playing": True},
]


def test_phantom_turn_gives_the_screen_back_to_the_reply():
    """Speech over the reply that never becomes a turn (the server's ignored_during_agent or
    aborted_segment: no transcript, no metrics) must not leave its partial over the reply."""
    phantom = [{"type": "vad", "speech": True}, partial("wait what"), {"type": "vad", "speech": False}]
    s = run_state([*REPLY, *phantom])
    assert s["turn"]["heard"] == "wait what"  # while it may still become a turn
    s = run_state([*REPLY, *phantom, {"type": "listen_timeout"}])
    turn = s["turn"]
    assert turn["id"] == T and turn["heard"] == "Range?" and turn["done"] is True
    assert turn["sentences"] == [{"index": 0, "text": "About 410 km.", "stage": "sent"}]
    assert s["turnEnded"] is True and s["core"] == "speaking"  # the reply still plays
    s = run_state([*REPLY, *phantom, {"type": "listen_timeout"}, {"type": "playback", "playing": False}])
    assert s["core"] == "idle"
    # a noise transcript closes it the same way
    s = run_state([*REPLY, *phantom, transcript(" ... ")])
    assert s["turn"]["heard"] == "Range?" and s["turnEnded"] is True
    # a slow final transcript after the timeout still starts its own turn
    s = run_state([*REPLY, *phantom, {"type": "listen_timeout"}, transcript("Wait, what about Arco?"),
                   ev("rules", 1.0, "t2", stage="pre", hit=None)])
    assert s["turn"]["heard"] == "Wait, what about Arco?" and s["turn"]["id"] == "t2" and s["turn"]["typed"] is False


def test_phantom_turn_over_a_held_question_keeps_the_hold():
    s = run_state([*HELD_TURN, {"type": "vad", "speech": True}, partial("uh huh"), {"type": "vad", "speech": False},
                   {"type": "listen_timeout"}])
    assert s["turn"]["id"] == T and s["turn"]["gate"] == "held" and s["core"] == "held"
    s = run_state([*HELD_TURN, {"type": "vad", "speech": True}, partial("uh huh"), {"type": "vad", "speech": False},
                   {"type": "listen_timeout"}, *answer_turn("yes")])
    assert s["turn"]["gate"] == "released" and s["turn"]["carried"] is True


def time_scale_label(trip):
    return call_js("state.js", "return M.timeScaleLabel(args);", trip)


def test_time_scale_label_for_a_live_accelerated_trip_only():
    assert time_scale_label(at(62)) == "8× time"
    assert time_scale_label(at(62, time_scale=1.5)) == "1.5× time"
    assert time_scale_label(at(62, time_scale=1)) == ""  # real time
    assert time_scale_label(at(62, fixed=True)) == ""  # a scenario's fixed trip does not move
    assert time_scale_label(None) == ""  # no trip yet


# --- live-session fixes (spec 2026-12-08): a dropped held call is shown ------------------------


def dropped_turn(call: dict = CALL, hit=None, model: bool = True) -> list[dict]:
    """The turn after a held question: neither yes nor no (or a rule hit), so the code drops it."""
    t2 = "t2"
    out = [transcript("Okay, what is the speed?"), ev("rules", 1.0, t2, stage="pre", hit=hit),
           ev("answer", 2.0, t2, answer="dropped", call=call)]
    if model and hit is None:
        out += [ev("context", 3.0, t2, **{"pass": 1}, facts=[], history_turns=1),
                *[{**d, "turn_id": t2} for d in deltas('{"in_scope":true,"call":null,"say":"I cannot."}')],
                ev("llm_done", 60.0, t2, **{"pass": 1}, gen_tokens=12, decode_tps=130.0, header_at=8)]
    return out


def held(call: dict) -> list[dict]:
    return [transcript("x"), rules(), ev("pending_call", 80.0, **call),
            sentence(0, "Shall I?", "tts"), sentence(0, "Shall I?", "sent"), metrics()]


def test_answer_dropped_sets_its_own_gate_and_a_notice():
    s = run_state([*HELD_TURN, *dropped_turn()])
    turn = s["turn"]
    assert turn["gate"] == "dropped" and turn["answer"] == "dropped" and turn["carried"] is False
    assert turn["action"]["name"] == "set_temperature" and turn["action"]["arguments"] == {"celsius": 21}
    assert turn["dropped"] == CALL
    assert s["notice"]["text"] == "Temperature not changed: no yes heard." and s["notice"]["sticky"] is False
    fan = {"name": "set_fan", "arguments": {"level": 1}}
    assert run_state([*held(fan), *dropped_turn(fan)])["notice"]["text"] == "Fan not changed: no yes heard."
    sam = {"name": "call_contact", "arguments": {"name": "Sam Okafor"}}
    assert run_state([*held(sam), *dropped_turn(sam)])["notice"]["text"] == "Call not made: no yes heard."


def test_answer_dropped_on_a_rules_hit_keeps_the_dropped_call():
    hit = {"rule": "video_while_driving", "kind": "unsafe"}
    s = run_state([*HELD_TURN, *dropped_turn(hit=hit)])
    assert s["turn"]["gate"] == "dropped" and s["turn"]["action"]["name"] == "set_temperature"
    assert s["core"] == "blocked" and s["notice"]["text"] == "Temperature not changed: no yes heard."


def test_answer_dropped_then_a_new_held_call():
    c22 = {"name": "set_temperature", "arguments": {"celsius": 22}}
    s = run_state([*HELD_TURN, *dropped_turn(model=False), ev("pending_call", 80.0, "t2", **c22),
                   ev("sentence", 90.0, "t2", index=0, text="Shall I?", stage="tts"),
                   ev("sentence", 95.0, "t2", index=0, text="Shall I?", stage="sent"), metrics("t2")])
    turn = s["turn"]
    assert turn["gate"] == "held" and turn["action"]["arguments"] == {"celsius": 22}
    assert turn["dropped"] == CALL and s["core"] == "held"


def held_tile_line(call):
    return call_js("state.js", "return M.heldTileLine(args);", call)


def test_held_tile_line():
    assert held_tile_line({"name": "set_temperature", "arguments": {"celsius": 21}}) == "→ 21 °C · waiting for yes"
    assert held_tile_line({"name": "set_fan", "arguments": {"level": 1}}) == "fan → 1 · waiting for yes"
    assert held_tile_line({"name": "set_fan", "arguments": {"level": 0}}) == "fan off · waiting for yes"
    assert held_tile_line({"name": "call_contact", "arguments": {"name": "Sam Okafor"}}) == ""
    assert held_tile_line(None) == ""
    assert held_tile_line({"name": "navigate_to", "arguments": {"destination": "Salò"}}) == ""


def held_nav_line(call):
    return call_js("state.js", "return M.heldNavLine(args);", call)


def test_held_nav_line():
    assert held_nav_line({"name": "navigate_to", "arguments": {"destination": "Salò"}}) == "→ Salò · waiting for yes"
    assert held_nav_line({"name": "set_temperature", "arguments": {"celsius": 21}}) == ""
    assert held_nav_line(None) == ""


def test_dropped_navigation_notice():
    nav = {"name": "navigate_to", "arguments": {"destination": "Twitch"}}
    assert run_state([*held(nav), *dropped_turn(nav)])["notice"]["text"] == "Destination not changed: no yes heard."


def test_dropped_answer_lanes():
    lane = lanes_of(run_state([*HELD_TURN, *dropped_turn()])["turn"])
    assert lane["action"]["label"] == "dropped by code"
    assert lane["action"]["bars"] == [{"from": 2, "to": 2, "kind": "code"}]
    assert lane["rules"]["label"] == "checked at 1 ms"  # neither yes nor no: nothing recognised
    assert lane["model"]["label"].startswith("pass 1")
    early = lanes_of(run_state([*HELD_TURN, *dropped_turn()[:3]])["turn"])  # before the model starts
    assert early["model"]["label"] == "" and early["action"]["label"] == "dropped by code"


# --- live-session fixes, fix round 1: the dropped call named apart from the turn's own action --


def lookup_after_drop() -> list[dict]:
    """A dropped hold, then the turn runs its own look-up (pass 1)."""
    return [*HELD_TURN, *dropped_turn(),
            ev("tool_call", 400.0, "t2", name="get_vehicle_status", arguments={"field": "local_time"}, ok=True,
               result={"time": "21:00"}, **{"pass": 1})]


def test_dropped_answer_lane_names_the_turns_own_call():
    lane = lanes_of(run_state(lookup_after_drop())["turn"])
    assert lane["action"]["label"] == "held call dropped · get_vehicle_status ran at 400 ms"
    assert [b["from"] for b in lane["action"]["bars"]] == [2, 400]
    c22 = {"name": "set_temperature", "arguments": {"celsius": 22}}
    held_again = [*HELD_TURN, *dropped_turn(model=False), ev("pending_call", 80.0, "t2", **c22)]
    assert lanes_of(run_state(held_again)["turn"])["action"]["label"] == (
        "held call dropped · set_temperature held for a yes"
    )


PANELS_JS = STATIC_COCKPIT / "panels.js"
ACT_TITLE = """
let data = "";
process.stdin.on("data", (c) => (data += c));
process.stdin.on("end", async () => {
  const M = await import(require("node:url").pathToFileURL(process.argv[1]).href);
  process.stdout.write(JSON.stringify(M.actTitle(JSON.parse(data))));
});
"""


def act_title(turn: dict) -> str:
    """`actTitle(turn)` of panels.js (an ES module; the function touches no DOM)."""
    out = subprocess.run([NODE, "-e", ACT_TITLE, str(PANELS_JS)], input=json.dumps(turn), capture_output=True,
                         text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


def test_action_title_is_neutral_when_the_dropped_call_is_shown():
    assert act_title(run_state(lookup_after_drop())["turn"]) == "Action"
    lookup = run_state([transcript("Time?"), rules(), ev("tool_call", 50.0, name="get_vehicle_status",
                                                         arguments={"field": "local_time"}, ok=True,
                                                         result={"time": "21:00"}, **{"pass": 1})])["turn"]
    assert act_title(lookup) == "Looked up in the car"  # without a drop the title is unchanged
    assert act_title(run_state([*HELD_TURN, *dropped_turn()])["turn"]) == "Action"
