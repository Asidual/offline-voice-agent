"""Interview demo: typed turns, dev scenarios, demo stories, trip ticker, record (`ova.server.demo`)."""

import asyncio
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from fakes import (
    FENCES_PATH,
    TRIP_PATH,
    FakeASR,
    FakeVAD,
    J,
    RecordingSink,
    make_deps,
    without_cockpit,
)

from ova.agent.confirm import Confirm
from ova.agent.trip import SimClock, Trip, load_trip
from ova.bench.scenarios import Expect, Scenario, Turn, load_scenarios
from ova.config import load_config
from ova.engines.vad import VADEvent
from ova.server.demo import (
    BUSY,
    SCENARIO_RUNNING,
    TEXT_LENGTH,
    UNKNOWN_SCENARIO,
    DemoConnection,
    demo_scenarios,
)
from ova.server.recorder import SessionRecorder

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "default.yaml"
OK = J(say="Okay, that is done for you now.")
VOLUME = J(call=("set_volume", {"level": 7}), say="Setting the volume to 7.")


STORIES = {s.id: s for s in load_scenarios(REPO / "scenarios" / "demo.yaml")}
SNAPSHOT_KEYS = {"from", "to", "km_done", "km_total", "clock", "eta", "speed_kmh", "time_scale", "fixed",
                 "position_km", "heading"}


class Factory:
    """`live_trip`: a live trip on the system clock; `sim`: the demo's live trip on an 8x SimClock from
    Salò at 21:00, whose real seconds are `self.t[0]` (they move only when a test moves them)."""

    def __init__(self, outputs=(), live_trip=False, sim=False) -> None:
        self.outputs, self.live_trip, self.sim = list(outputs), live_trip, sim
        self.built: list[tuple] = []
        self.t = [0.0]

    def __call__(self):
        kw = {"trip": Trip(load_trip(TRIP_PATH), live=True)} if self.live_trip else {}
        if self.sim:
            clock = SimClock(datetime(2026, 12, 8, 21, 0), 8.0, monotonic=lambda: self.t[0])
            kw = {"trip": Trip(load_trip(TRIP_PATH), live=True, now=clock, start_place="Salò")}
        deps = make_deps(list(self.outputs), **kw)
        deps.trip.start_session(deps.vehicle)
        vad, asr = FakeVAD({}), FakeASR([""])
        self.built.append((deps, vad, asr))
        return deps, vad, asr


def scenario(n_turns: int = 2, sid: str = "s", **initial) -> Scenario:
    return Scenario(sid, [Turn(f"turn {i}", Expect()) for i in range(n_turns)], split="dev",
                    tags=["info"], initial_state=dict(initial))


async def until(cond, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def conn(factory: Factory, scenarios=(), **kw) -> tuple[DemoConnection, RecordingSink]:
    """A connection whose trip ticker stays quiet unless the test sets `trip_tick_s`."""
    sink = RecordingSink()
    kw.setdefault("trip_tick_s", 3600.0)
    c = DemoConnection(load_config(CONFIG), factory, sink, None, {s.id: s for s in scenarios},
                       playback_grace_s=0.0, playback_cap_s=kw.pop("cap", 0.2), **kw)
    return c, sink


def trips(sink: RecordingSink) -> list[dict]:
    return [e for e in sink.events if e["type"] == "trip"]


def kinds(sink: RecordingSink) -> list[str]:
    return [e["type"] for e in sink.events]


def scenario_events(sink: RecordingSink) -> list[tuple]:
    return [(e["state"], e.get("index")) for e in sink.events if e["type"] == "scenario"]


async def test_text_turn_runs_and_echoes_transcript():
    c, sink = conn(Factory([VOLUME]))
    await c.start()
    sink.events.clear()
    await c.on_text("  set the volume to 7 ")
    await until(lambda: "vehicle_state" in kinds(sink))
    events = without_cockpit(sink.events)
    assert [e["type"] for e in events] == ["transcript", "tool_call", "say", "metrics", "vehicle_state"]
    assert events[0] == {"type": "transcript", "text": "set the volume to 7"}
    assert events[3]["input"] == "text"
    await c.close()


@pytest.mark.parametrize("text", ["", "   ", "x" * 501])
async def test_text_length_is_checked(text):
    f = Factory([VOLUME])
    c, sink = conn(f)
    await c.start()
    sink.events.clear()
    await c.on_text(text)
    assert sink.events == [{"type": "notice", "text": TEXT_LENGTH}]
    assert f.built[0][0].llm.calls == []
    await c.close()


def test_demo_scenarios_exclude_test_split_and_interrupts():
    found = demo_scenarios([REPO / "scenarios" / "suite-en.yaml", REPO / "scenarios" / "smoke.yaml"])
    assert "en-info-01" in found and found["en-info-01"][0] == "suite-en.yaml"
    for _, s in found.values():
        assert s.split != "test" and not any(t.interrupt for t in s.turns)
    assert any(f == "smoke.yaml" for f, _ in found.values())


async def test_scenario_uses_fixed_trip_and_initial_state():
    f = Factory([OK] * 4, live_trip=True)
    c, sink = conn(f, [scenario(2, destination="Riva del Garda", trip_km_done=48)])
    await c.start()
    await c.on_scenario("s")
    await until(lambda: ("done", None) in scenario_events(sink))
    assert scenario_events(sink) == [("started", None), ("turn", 0), ("turn", 1), ("done", None)]
    scen_deps = f.built[1][0]
    assert scen_deps.trip.live is False
    first = next(e for e in sink.events if e["type"] == "vehicle_state")
    assert first["trip"]["km_left"] == 62
    assert len(f.built) == 2 and c._deps is f.built[0][0]  # the live session is back
    assert c._deps.trip.live is True
    await c.close()


async def test_scenario_uses_the_benchmark_confirmation_rules():
    # The demo holds navigation (confirm_navigation); a suite scenario replays the benchmark's rules.
    f = Factory([OK] * 4)

    def demo_factory():
        deps, vad, asr = f()
        deps.confirm = Confirm.from_yaml(FENCES_PATH, extra_gated=("navigate_to",))
        return deps, vad, asr

    c, sink = conn(demo_factory, [scenario(2)])
    await c.start()
    await c.on_scenario("s")
    await until(lambda: ("done", None) in scenario_events(sink))
    assert "navigate_to" not in f.built[1][0].confirm.gated
    assert "navigate_to" in c._deps.confirm.gated  # the live session is back, with its rules
    await c.close()


async def test_scenario_waits_for_playback():
    f = Factory([OK] * 4)
    c, sink = conn(f, [scenario(2)], cap=5.0)
    await c.start()
    c.set_client_playing(True)  # the client is still playing
    await c.on_scenario("s")
    await until(lambda: "vehicle_state" in kinds(sink))
    await asyncio.sleep(0.2)
    assert ("turn", 1) not in scenario_events(sink)
    c.set_client_playing(False)
    await until(lambda: ("done", None) in scenario_events(sink))
    await c.close()


async def test_scenario_advances_when_playback_never_ends():
    c, sink = conn(Factory([OK] * 4), [scenario(2)], cap=0.2)
    await c.start()
    c.set_client_playing(True)
    await c.on_scenario("s")
    await until(lambda: ("done", None) in scenario_events(sink), timeout_s=3.0)
    await c.close()


async def test_scenario_refused_while_busy():
    c, sink = conn(Factory([OK] * 6), [scenario(2)], cap=5.0)
    await c.start()
    c.set_client_playing(True)  # keeps the scenario waiting after its first turn
    await c.on_scenario("s")
    await c.on_scenario("s")
    await c.on_text("hello there")
    notices = [e["text"] for e in sink.events if e["type"] == "notice"]
    assert notices == [SCENARIO_RUNNING, SCENARIO_RUNNING]
    await c.on_scenario("nope")
    assert sink.events[-1] == {"type": "notice", "text": SCENARIO_RUNNING}
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    await c.on_scenario("nope")
    assert sink.events[-1] == {"type": "notice", "text": UNKNOWN_SCENARIO}
    await c.close()


async def test_text_refused_while_a_turn_runs():
    class SlowFactory(Factory):
        def __call__(self):
            deps, vad, asr = super().__call__()
            deps.llm.first_token_delay_s = 0.3
            return deps, vad, asr

    c, sink = conn(SlowFactory([OK, OK]), [scenario(2)])
    await c.start()
    await c.on_text("first")
    await c.on_text("second")
    await c.on_scenario("s")
    notices = [e["text"] for e in sink.events if e["type"] == "notice"]
    assert notices == [BUSY, BUSY]
    await c.close()


async def test_scenario_stop_after_current_turn():
    f = Factory([OK] * 6)
    c, sink = conn(f, [scenario(3)], cap=5.0)
    await c.start()
    c.set_client_playing(True)
    await c.on_scenario("s")
    await until(lambda: "vehicle_state" in kinds(sink))
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    assert scenario_events(sink) == [("started", None), ("turn", 0), ("stopped", None)]
    assert len(f.built) == 2  # start, scenario; the live session is resumed, not rebuilt
    await c.close()


async def test_mic_audio_dropped_during_scenario():
    f = Factory([OK] * 4)
    c, sink = conn(f, [scenario(2)], cap=5.0)
    await c.start()
    c.set_client_playing(True)
    await c.on_scenario("s")
    await until(lambda: "vehicle_state" in kinds(sink))
    await c.push_audio(np.zeros(1600, np.float32), 16000)
    assert f.built[1][1].frames_seen == 0
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    await c.push_audio(np.zeros(1600, np.float32), 16000)
    assert f.built[0][1].frames_seen == 5  # live again: 100 ms in 20 ms frames
    await c.close()


async def test_close_during_scenario_closes_every_memory():
    f = Factory([OK] * 4)
    c, _ = conn(f, [scenario(2)], cap=5.0)
    await c.start()
    c.set_client_playing(True)
    await c.on_scenario("s")
    await asyncio.sleep(0.05)
    await c.close()
    for deps, _, _ in f.built:
        with pytest.raises(RuntimeError, match="closed"):
            deps.memory.context()


async def test_failed_scenario_setup_reports_stopped_and_reopens_live():
    class FailOnSecond(Factory):
        def __call__(self):
            if len(self.built) == 1:
                self.built.append(None)
                raise RuntimeError("cannot open memory")
            return super().__call__()

    f = FailOnSecond([VOLUME])
    c, sink = conn(f, [scenario(2)])
    await c.start()
    await c.on_scenario("s")
    await until(lambda: ("stopped", None) in scenario_events(sink))
    assert scenario_events(sink) == [("stopped", None)]
    await c.on_text("Set the volume to 7.")  # the live session is back
    await until(lambda: "metrics" in kinds(sink))
    assert BUSY not in [e.get("text") for e in sink.events]
    await c.close()


async def test_scenario_refused_while_the_user_is_speaking():
    f = Factory([OK] * 4)
    c, sink = conn(f, [scenario(2)])
    await c.start()
    vad = f.built[0][1]
    vad.script = {0: [VADEvent("speech_start")]}  # the user started a sentence, no end yet
    await c.push_audio(np.zeros(320, np.float32), 16000)
    await c.on_scenario("s")
    assert {"type": "notice", "text": BUSY} in sink.events
    assert scenario_events(sink) == [] and len(f.built) == 1
    await c.close()


async def test_scenario_refused_while_a_voice_turn_runs():
    f = Factory([OK] * 4)
    c, sink = conn(f, [scenario(2)])
    await c.start()
    deps, vad, asr = f.built[0]
    deps.llm.first_token_delay_s = 0.3
    asr.texts = ["what time is it"]
    vad.script = {0: [VADEvent("speech_start")], 2: [VADEvent("end_of_turn")]}
    await c.push_audio(np.zeros(3 * 320, np.float32), 16000)  # three 20 ms frames: a full turn
    await until(lambda: "transcript" in kinds(sink))
    await c.on_scenario("s")
    assert {"type": "notice", "text": BUSY} in sink.events and scenario_events(sink) == []
    await c.close()


# --- cockpit: demo stories, parked live session, trip ticker, restart, record ----------------

CLIMATE_21 = J(call=("set_temperature", {"celsius": 21}), say="Set the temperature to 21 degrees?")


async def test_story_runs_in_the_live_session():
    f = Factory([CLIMATE_21, OK], sim=True)
    c, sink = conn(f, [scenario(2, sid="demo-climate")], stories=STORIES)
    await c.start()
    live_before = c._session
    await c.on_scenario("demo-climate")  # a story wins over a scenario with the same id
    await until(lambda: ("done", None) in scenario_events(sink))
    assert scenario_events(sink) == [("started", None), ("turn", 0), ("turn", 1), ("done", None)]
    assert c._session is live_before and c._deps.vehicle.temperature_c == 21
    assert len(f.built) == 1 and c._deps.trip.live  # no rebuild, no initial_state, the live trip
    await c.close()


async def test_story_drops_mic_audio_and_stops_after_the_current_turn():
    f = Factory([CLIMATE_21, OK], sim=True)
    c, sink = conn(f, stories=STORIES, cap=5.0)
    await c.start()
    c.set_client_playing(True)
    await c.on_scenario("demo-climate")
    await until(lambda: "vehicle_state" in kinds(sink))
    await c.push_audio(np.zeros(1600, np.float32), 16000)
    assert f.built[0][1].frames_seen == 0
    await c.on_text("hello there")
    assert sink.events[-1] == {"type": "notice", "text": SCENARIO_RUNNING}
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    assert scenario_events(sink) == [("started", None), ("turn", 0), ("stopped", None)]
    assert c._deps.pending is not None  # the question is still open in the live session
    await c.close()


async def test_isolated_scenario_parks_and_resumes_the_live_session():
    f = Factory([OK] * 4, sim=True)
    c, sink = conn(f, [scenario(2)], cap=5.0)
    await c.start()
    live, live_deps = c._session, c._deps
    live_deps.vehicle.temperature_c = 18
    live_deps.memory.add_fact("The driver likes jazz.")
    clock = live_deps.trip._now
    assert not clock.paused
    c.set_client_playing(True)
    await c.on_scenario("s")
    await until(lambda: "vehicle_state" in kinds(sink))
    assert clock.paused and c._session is not live and c._deps is f.built[1][0]
    assert c._deps.vehicle.temperature_c == 20  # the scenario's own fresh state
    c.set_client_playing(False)  # reaches the scenario session now, the live one when it is back
    await until(lambda: ("done", None) in scenario_events(sink))
    assert c._session is live and c._deps is live_deps and len(f.built) == 2
    assert live_deps.vehicle.temperature_c == 18
    assert "likes jazz" in live_deps.memory.context().facts_text
    assert not clock.paused and live._playing is False
    with pytest.raises(RuntimeError, match="closed"):
        f.built[1][0].memory.context()  # the scenario's memory is closed
    await c.close()


async def test_isolated_scenario_failure_restores_the_parked_session():
    class FailOnSecond(Factory):
        def __call__(self):
            if len(self.built) == 1:
                self.built.append(None)
                raise RuntimeError("cannot open memory")
            return super().__call__()

    f = FailOnSecond([OK], sim=True)
    c, sink = conn(f, [scenario(2)])
    await c.start()
    live = c._session
    await c.on_scenario("s")
    await until(lambda: ("stopped", None) in scenario_events(sink))
    assert c._session is live and not c._deps.trip._now.paused
    f.built[0][0].memory.context()  # still open
    await c.close()


async def test_trip_ticker_sends_snapshots():
    f = Factory([OK] * 4, sim=True)
    c, sink = conn(f, [scenario(2)], cap=5.0, trip_tick_s=0.01)
    await c.start()
    await until(lambda: len(trips(sink)) >= 2)
    first = trips(sink)[0]
    assert set(first) == {"type", *SNAPSHOT_KEYS}
    assert first["fixed"] is False and first["from"] == "Salò" and first["to"] == "Riva del Garda"
    c.set_client_playing(True)
    await c.on_scenario("s")
    await until(lambda: "vehicle_state" in kinds(sink))
    n = len(trips(sink))
    await until(lambda: len(trips(sink)) >= n + 2)
    assert all(e["fixed"] is True for e in trips(sink)[n:])  # the isolated scenario's fixed trip
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    n = len(trips(sink))
    await until(lambda: len(trips(sink)) >= n + 2)
    assert trips(sink)[-1]["fixed"] is False
    await c.close()
    n = len(trips(sink))
    await asyncio.sleep(0.05)
    assert len(trips(sink)) == n  # the ticker stops with the connection


async def test_trip_ticker_survives_a_failure():
    f = Factory([OK], sim=True)
    c, sink = conn(f, trip_tick_s=0.01)
    await c.start()
    trip = c._deps.trip
    real, calls = trip.snapshot, []

    def flaky(state):
        calls.append(1)
        if len(calls) <= 2:
            raise RuntimeError("snapshot failed")
        return real(state)

    trip.snapshot = flaky
    await until(lambda: len(calls) > 2 and trips(sink))
    assert trips(sink)[-1]["to"] == "Riva del Garda"
    await c.close()


async def test_trip_restart_restarts_from_start_place():
    f = Factory([OK] * 4, sim=True)
    c, sink = conn(f, [scenario(2)], cap=5.0)
    await c.start()
    deps = c._deps
    f.t[0] += 3600.0  # 8 simulated hours: the live trip has arrived
    deps.trip.snapshot(deps.vehicle)
    assert deps.vehicle.destination is None and deps.vehicle.trip_from_km == 110
    sink.events.clear()
    await c.on_trip_restart()
    v = deps.vehicle
    assert v.destination == "Riva del Garda" and v.trip_km_done == 0 and v.trip_from_km == 60
    assert sink.events == [{"type": "trip", **deps.trip.snapshot(v)}]
    assert sink.events[0]["from"] == "Salò" and sink.events[0]["km_done"] == 0

    c.set_client_playing(True)
    await c.on_scenario("s")
    sink.events.clear()
    await c.on_trip_restart()
    assert sink.events == [{"type": "notice", "text": SCENARIO_RUNNING}]
    c.on_scenario_stop()
    c.set_client_playing(False)
    await until(lambda: ("stopped", None) in scenario_events(sink))
    await c.close()


async def test_record_message_toggles_the_recorder(tmp_path):
    rec = SessionRecorder(tmp_path, ["turn_id"], record=False, trace_writer=None)
    c, sink = conn(Factory(), recorder=rec)
    await c.start()
    sink.events.clear()
    await c.on_record(True)
    assert rec.record is True and sink.events == [{"type": "record", "on": True}]
    await c.on_record("yes")
    await c.on_record(1)
    assert rec.record is True and sink.events == [{"type": "record", "on": True}]
    await c.on_record(False)
    assert rec.record is False and sink.events[-1] == {"type": "record", "on": False}
    await c.close()


async def test_record_message_without_recorder_still_answers():
    c, sink = conn(Factory())
    await c.start()
    sink.events.clear()
    await c.on_record(True)
    assert sink.events == [{"type": "record", "on": True}]
    await c.close()


async def test_close_during_isolated_scenario_closes_both_sessions():
    class SlowScenario(Factory):
        def __call__(self):
            deps, vad, asr = super().__call__()
            if len(self.built) == 2:  # the scenario's session: a turn that takes a while
                deps.llm.first_token_delay_s = 5.0
            return deps, vad, asr

    f = SlowScenario([OK] * 4, sim=True)
    c, _ = conn(f, [scenario(2)], trip_tick_s=0.01)
    await c.start()
    await c.on_scenario("s")
    await until(lambda: len(f.built) == 2)
    await asyncio.sleep(0.05)
    await c.close()
    for deps, _, _ in f.built:
        with pytest.raises(RuntimeError, match="closed"):
            deps.memory.context()
    others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert others == []
