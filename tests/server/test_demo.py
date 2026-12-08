"""Interview demo, Task 6: typed turns and dev scenarios (`ova.server.demo`)."""

import asyncio
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import TRIP_PATH, FakeASR, FakeVAD, J, RecordingSink, make_deps, without_cockpit

from ova.agent.trip import Trip, load_trip
from ova.bench.scenarios import Expect, Scenario, Turn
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

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "default.yaml"
OK = J(say="Okay, that is done for you now.")
VOLUME = J(call=("set_volume", {"level": 7}), say="Setting the volume to 7.")


class Factory:
    def __init__(self, outputs=(), live_trip=False) -> None:
        self.outputs, self.live_trip = list(outputs), live_trip
        self.built: list[tuple] = []

    def __call__(self):
        kw = {"trip": Trip(load_trip(TRIP_PATH), live=True)} if self.live_trip else {}
        deps = make_deps(list(self.outputs), **kw)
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
    sink = RecordingSink()
    c = DemoConnection(load_config(CONFIG), factory, sink, None, {s.id: s for s in scenarios},
                       playback_grace_s=0.0, playback_cap_s=kw.pop("cap", 0.2), **kw)
    return c, sink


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
    assert f.built[2][0].trip.live is True  # a fresh live session afterwards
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
    assert len(f.built) == 3  # start, scenario, live again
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
    assert f.built[2][1].frames_seen == 5  # live again: 100 ms in 20 ms frames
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
