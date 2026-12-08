"""One demo connection: the live voice session, typed turns, demo stories, dev scenarios, the trip
ticker and the Record switch (specs 2026-12-04 and 2026-12-08).

Free conversation (voice or typed) runs in a live session: the config's trip (live in the demo)
and the AI disclosure at the start. Both kinds of scripted run type their user turns in one after
the other, each after the previous turn is idle and the browser has finished playing (at most
`playback_cap_s`), and can be stopped after the current turn; while one runs, microphone audio is
dropped and typed turns are refused.

- A **demo story** (`stories`, the cockpit's keys 1-5) runs inside the live session, from the
  drive's current state, so its effects stay visible.
- A **scenario** (the More menu) runs in its own fresh session with the scenario's `initial_state`
  and a **fixed** trip, as in the benchmark, so its trip answers match the benchmark's. The live
  session is parked meanwhile (not closed; its trip paused) and comes back as it was (vehicle,
  memory, trip position and clock) when the scenario ends, without a second disclosure.

A ticker sends the current session's trip (`{"type": "trip", **Trip.snapshot}`) every
`trip_tick_s`; during a scenario that is the scenario's fixed trip. `trip_restart` restarts the
live trip from its start place, and `record` switches the session recorder's Record on or off.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np

from ova.agent.confirm import Confirm
from ova.agent.trip import Trip
from ova.agent.vehicle import VehicleState
from ova.bench.scenarios import Scenario, load_scenarios
from ova.config import AppConfig
from ova.pipeline.session import Session
from ova.pipeline.turn import AgentDeps, AudioSink
from ova.runtime import DepsFactory
from ova.server.recorder import SessionRecorder
from ova.trace import TraceWriter

log = logging.getLogger(__name__)

MAX_TEXT_CHARS = 500
BUSY = "Busy: wait for the current turn to finish."
SCENARIO_RUNNING = "A scenario is running: stop it first."
UNKNOWN_SCENARIO = "Unknown scenario."
TEXT_LENGTH = f"Text must be 1-{MAX_TEXT_CHARS} characters."


def demo_scenarios(files: list[Path]) -> dict[str, tuple[str, Scenario]]:
    """id -> (file name, scenario) for the scenarios the demo offers: not the test split, and no
    simulated interruption (barge-in is shown live). A repeated id keeps the first."""
    out: dict[str, tuple[str, Scenario]] = {}
    for path in files:
        for s in load_scenarios(Path(path)):
            if s.split == "test" or any(t.interrupt for t in s.turns):
                continue
            if s.id in out:
                log.warning("scenario %s in %s already offered from %s", s.id, path, out[s.id][0])
                continue
            out[s.id] = (Path(path).name, s)
    return out


class DemoConnection:
    def __init__(
        self,
        cfg: AppConfig,
        deps_factory: DepsFactory,
        sink: AudioSink,
        trace_writer: TraceWriter | None,
        scenarios: dict[str, Scenario],
        stories: dict[str, Scenario] | None = None,
        recorder: SessionRecorder | None = None,
        playback_grace_s: float = 0.5,
        playback_cap_s: float = 60.0,
        trip_tick_s: float = 1.0,
    ) -> None:
        self._cfg, self._factory, self._sink, self._writer = cfg, deps_factory, sink, trace_writer
        self._scenarios, self._stories = scenarios, dict(stories or {})
        self._recorder = recorder
        self._grace_s, self._cap_s, self._tick_s = playback_grace_s, playback_cap_s, trip_tick_s
        self._session: Session | None = None  # the current session: live, or a scenario's
        self._deps: AgentDeps | None = None
        self._parked: tuple[Session, AgentDeps] | None = None  # the live session during a scenario
        self._playing = False
        self._not_playing = asyncio.Event()
        self._not_playing.set()
        self._scenario_task: asyncio.Task | None = None
        self._text_task: asyncio.Task | None = None
        self._ticker: asyncio.Task | None = None
        self._stop_requested = False
        self._closed = False

    # --- session lifecycle --------------------------------------------------------------

    async def open(self) -> int:
        """Build the live session and start the trip ticker; returns the agent voice's sample
        rate (for `audio_format`)."""
        self._session, self._deps = self._build(None)
        self._ticker = asyncio.create_task(self._tick())
        return self._deps.tts.sample_rate

    async def disclose(self) -> None:
        """Speak the AI disclosure notice (once per connection)."""
        assert self._session is not None
        await self._session.start()

    async def start(self) -> None:
        """`open` then `disclose`."""
        await self.open()
        await self.disclose()

    def _build(self, scenario: Scenario | None) -> tuple[Session, AgentDeps]:
        """A new session: the live one (`scenario` None), or a scenario's with its fixed state."""
        deps, vad, asr = self._factory()
        if scenario is not None:  # the benchmark's fixed state, not the live trip
            deps.vehicle = VehicleState()
            for key, value in scenario.initial_state.items():
                setattr(deps.vehicle, key, value)
            deps.trip = Trip(deps.trip.cfg, live=False)
            # and the benchmark's confirmation rules: the demo's `confirm_navigation` is not in them
            deps.confirm = Confirm.from_yaml(self._cfg.fences_path)
        session = Session(deps, vad, asr, self._cfg, self._sink, self._writer, mode="live")
        session.set_client_playing(self._playing)
        return session, deps

    @staticmethod
    async def _close_pair(session: Session, deps: AgentDeps) -> None:
        try:
            await session.close()
        finally:
            deps.memory.close()

    def _park(self) -> None:
        """Put the live session aside (its trip paused) for a scenario."""
        assert self._session is not None and self._deps is not None
        self._deps.trip.pause()
        self._parked = (self._session, self._deps)
        self._session = self._deps = None

    async def _unpark(self) -> None:
        """Close the scenario's session and bring the parked live session back (its trip resumed)."""
        current = (self._session, self._deps)
        parked, self._parked = self._parked, None
        if parked is not None:
            self._session, self._deps = parked
            parked[1].trip.resume()
            parked[0].set_client_playing(self._playing)
        if current[0] is not None and current[1] is not None:
            await self._close_pair(current[0], current[1])

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        tasks = (self._scenario_task, self._text_task, self._ticker)
        for task in tasks:
            if task is not None and not task.done():
                task.cancel()
        for task in tasks:
            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.exception("demo task failed")
        pairs = [(self._session, self._deps), self._parked or (None, None)]
        self._session = self._deps = self._parked = None
        for session, deps in pairs:
            if session is not None and deps is not None:
                try:
                    await self._close_pair(session, deps)
                except Exception:
                    log.exception("closing a demo session failed")

    # --- trip ---------------------------------------------------------------------------

    async def _send_trip(self) -> None:
        deps = self._deps
        if deps is not None:
            await self._sink.send_event({"type": "trip", **deps.trip.snapshot(deps.vehicle)})

    async def _tick(self) -> None:
        """Send the current session's trip every `trip_tick_s`; a failure is logged (once in a
        row) and the ticker goes on."""
        failing = False
        while True:
            await asyncio.sleep(self._tick_s)
            try:
                await self._send_trip()
                failing = False
            except Exception:
                if not failing:
                    log.exception("trip ticker failed (not logged again until it recovers)")
                failing = True

    async def on_trip_restart(self) -> None:
        """Restart the live trip from its start place (refused while a scenario or story runs)."""
        if self._scenario_running():
            await self._notice(SCENARIO_RUNNING)
            return
        deps = self._deps
        if deps is None:
            return
        deps.trip.start_session(deps.vehicle)
        await self._send_trip()

    # --- client input -------------------------------------------------------------------

    def _scenario_running(self) -> bool:
        return self._scenario_task is not None and not self._scenario_task.done()

    def _busy(self) -> bool:
        text_running = self._text_task is not None and not self._text_task.done()
        return text_running or self._session is None or not self._session.idle

    async def _notice(self, text: str) -> None:
        await self._sink.send_event({"type": "notice", "text": text})

    async def push_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        if self._scenario_running() or self._session is None:
            return  # a scenario or story types its own turns
        await self._session.push_audio(samples, sample_rate)

    def set_client_playing(self, playing: bool) -> None:
        self._playing = playing
        if playing:
            self._not_playing.clear()
        else:
            self._not_playing.set()
        if self._session is not None:  # a parked session gets the state when it comes back
            self._session.set_client_playing(playing)

    async def on_record(self, on: object) -> None:
        """Switch Record on or off (a non-bool is ignored) and tell the client the state."""
        if not isinstance(on, bool):
            return
        if self._recorder is not None:
            self._recorder.set_record(on)
        await self._sink.send_event({"type": "record", "on": on})

    async def on_text(self, text: object) -> None:
        text = text.strip() if isinstance(text, str) else ""
        if not 1 <= len(text) <= MAX_TEXT_CHARS:
            await self._notice(TEXT_LENGTH)
            return
        if self._scenario_running():
            await self._notice(SCENARIO_RUNNING)
            return
        if self._busy():
            await self._notice(BUSY)
            return
        assert self._session is not None
        await self._sink.send_event({"type": "transcript", "text": text})
        self._text_task = asyncio.create_task(self._session.inject_text(text))

    async def on_scenario(self, sid: object) -> None:
        """Run a demo story (in the live session) or, failing that, a scenario (isolated)."""
        if self._scenario_running():
            await self._notice(SCENARIO_RUNNING)
            return
        story = self._stories.get(sid) if isinstance(sid, str) else None
        scenario = story or (self._scenarios.get(sid) if isinstance(sid, str) else None)
        if scenario is None:
            await self._notice(UNKNOWN_SCENARIO)
            return
        if self._busy():
            await self._notice(BUSY)
            return
        self._stop_requested = False
        run = self._run_story(scenario) if story is not None else self._run_scenario(scenario)
        self._scenario_task = asyncio.create_task(run)

    def on_scenario_stop(self) -> None:
        self._stop_requested = True

    # --- scenario -----------------------------------------------------------------------

    async def _event(self, s: Scenario, state: str, index: int | None = None) -> None:
        ev: dict = {"type": "scenario", "id": s.id, "state": state, "of": len(s.turns)}
        if index is not None:
            ev["index"] = index
        await self._sink.send_event(ev)

    async def _wait_playback(self) -> None:
        if self._grace_s:  # the last sentences may still be on their way to the browser
            await asyncio.sleep(self._grace_s)
        try:
            await asyncio.wait_for(self._not_playing.wait(), self._cap_s)
        except TimeoutError:
            log.warning("the client kept playing for %.0f s; going on with the scenario", self._cap_s)

    async def _play(self, s: Scenario) -> str:
        """Type the turns of `s` into the current session; "done", or "stopped" after a stop."""
        await self._event(s, "started")
        for i, turn in enumerate(s.turns):
            session = self._session
            assert session is not None
            await self._event(s, "turn", i)
            await self._sink.send_event({"type": "transcript", "text": turn.user})
            await session.inject_text(turn.user)
            await session.wait_idle()
            await self._wait_playback()
            if self._stop_requested and i < len(s.turns) - 1:
                return "stopped"
        return "done"

    async def _run_story(self, s: Scenario) -> None:
        try:
            state = await self._play(s)
        except asyncio.CancelledError:
            raise  # the connection is closing
        except Exception:
            log.exception("story %s failed", s.id)
            state = "stopped"
        await self._event(s, state)

    async def _run_scenario(self, s: Scenario) -> None:
        state = "stopped"
        self._park()
        try:
            self._session, self._deps = self._build(s)
            state = await self._play(s)
        except asyncio.CancelledError:
            raise  # the connection is closing; close() closes both sessions
        except Exception:
            log.exception("scenario %s failed", s.id)
        try:  # back to the live session, whatever happened to the scenario
            await self._unpark()
        except Exception:
            log.exception("closing the session of scenario %s failed", s.id)
        await self._event(s, state)
