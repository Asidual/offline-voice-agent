"""One demo connection: the current voice session, typed turns and dev scenarios (spec 2026-12-04).

Free conversation (voice or typed) runs in a live session: the config's trip (live in the demo)
and the AI disclosure at the start. A scenario runs in its own fresh session with the scenario's
`initial_state` and a **fixed** trip, as in the benchmark, so its trip answers match the
benchmark's; its user turns are typed in one after the other, each after the previous turn is
idle and the browser has finished playing (at most `playback_cap_s`). While it runs, microphone
audio is dropped. When it ends (or is stopped after the current turn) a fresh live session takes
over, without a second disclosure.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import numpy as np

from ova.agent.trip import Trip
from ova.agent.vehicle import VehicleState
from ova.bench.scenarios import Scenario, load_scenarios
from ova.config import AppConfig
from ova.pipeline.session import Session
from ova.pipeline.turn import AgentDeps, AudioSink
from ova.runtime import DepsFactory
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
        playback_grace_s: float = 0.5,
        playback_cap_s: float = 60.0,
    ) -> None:
        self._cfg, self._factory, self._sink, self._writer = cfg, deps_factory, sink, trace_writer
        self._scenarios = scenarios
        self._grace_s, self._cap_s = playback_grace_s, playback_cap_s
        self._session: Session | None = None
        self._deps: AgentDeps | None = None
        self._playing = False
        self._not_playing = asyncio.Event()
        self._not_playing.set()
        self._scenario_task: asyncio.Task | None = None
        self._text_task: asyncio.Task | None = None
        self._stop_requested = False
        self._closed = False

    # --- session lifecycle --------------------------------------------------------------

    async def open(self) -> int:
        """Build the live session; returns the agent voice's sample rate (for `audio_format`)."""
        await self._replace_session(None)
        assert self._deps is not None
        return self._deps.tts.sample_rate

    async def disclose(self) -> None:
        """Speak the AI disclosure notice (once per connection)."""
        assert self._session is not None
        await self._session.start()

    async def start(self) -> None:
        """`open` then `disclose`."""
        await self.open()
        await self.disclose()

    async def _replace_session(self, scenario: Scenario | None) -> None:
        await self._close_current()
        deps, vad, asr = self._factory()
        if scenario is not None:  # the benchmark's fixed state, not the live trip
            deps.vehicle = VehicleState()
            for key, value in scenario.initial_state.items():
                setattr(deps.vehicle, key, value)
            deps.trip = Trip(deps.trip.cfg, live=False)
        session = Session(deps, vad, asr, self._cfg, self._sink, self._writer, mode="live")
        session.set_client_playing(self._playing)
        self._session, self._deps = session, deps

    async def _close_current(self) -> None:
        session, deps = self._session, self._deps
        self._session = self._deps = None
        if session is None or deps is None:
            return
        try:
            await session.close()
        finally:
            deps.memory.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for task in (self._scenario_task, self._text_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (self._scenario_task, self._text_task):
            if task is not None:
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                except Exception:
                    log.exception("demo task failed")
        await self._close_current()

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
            return  # a scenario types its own turns
        await self._session.push_audio(samples, sample_rate)

    def set_client_playing(self, playing: bool) -> None:
        self._playing = playing
        if playing:
            self._not_playing.clear()
        else:
            self._not_playing.set()
        if self._session is not None:
            self._session.set_client_playing(playing)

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
        if self._scenario_running():
            await self._notice(SCENARIO_RUNNING)
            return
        scenario = self._scenarios.get(sid) if isinstance(sid, str) else None
        if scenario is None:
            await self._notice(UNKNOWN_SCENARIO)
            return
        if self._busy():
            await self._notice(BUSY)
            return
        self._stop_requested = False
        self._scenario_task = asyncio.create_task(self._run_scenario(scenario))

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

    async def _run_scenario(self, s: Scenario) -> None:
        state = "done"
        try:
            await self._replace_session(s)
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
                    state = "stopped"
                    break
        except asyncio.CancelledError:
            raise  # the connection is closing; close() takes care of the session
        except Exception:
            log.exception("scenario %s failed", s.id)
            state = "stopped"
        try:  # back to free conversation, whatever happened to the scenario
            await self._replace_session(None)
        except Exception:
            log.exception("cannot rebuild the live session after scenario %s", s.id)
        await self._event(s, state)
