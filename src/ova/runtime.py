"""Real engines, loaded once per process, and the factory for one session's dependencies.

Shared across sessions: the LLM client (one llama-server), the ASR and the TTS engines (stateless
per call). Fresh per session: the VAD (it carries stream state), the conversation memory (a new
session id) and the simulated vehicle.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from datetime import datetime

from ova.agent.confirm import Confirm
from ova.agent.fences import Fences
from ova.agent.grammar import build_gbnf
from ova.agent.memory import Memory
from ova.agent.trip import SimClock, Trip, load_trip
from ova.agent.vehicle import FUNCTIONS, VehicleState
from ova.config import AppConfig, load_persona
from ova.engines.asr import MoonshineASR
from ova.engines.llm import LlamaClient
from ova.engines.tts import PiperTTS
from ova.engines.vad import SileroVAD
from ova.pipeline.decoder import Transcriber
from ova.pipeline.session import VoiceActivity
from ova.pipeline.turn import AgentDeps

DepsFactory = Callable[[], tuple[AgentDeps, VoiceActivity, Transcriber]]


def load_confirm(cfg: AppConfig) -> Confirm:
    """The confirmation rules of `cfg`: the fences file's, plus `navigate_to` with `confirm_navigation`."""
    return Confirm.from_yaml(cfg.fences_path, ("navigate_to",) if cfg.confirm_navigation else ())


class Runtime:
    def __init__(self, cfg: AppConfig) -> None:
        """Load the ASR and TTS models and connect to the (already running) llama-server."""
        self.cfg = cfg
        self.llm = LlamaClient(f"http://127.0.0.1:{cfg.llm.port}", cfg.llm)
        self.asr = MoonshineASR(cfg.asr)
        self.tts = PiperTTS(cfg.tts)
        self.fences = Fences.from_yaml(cfg.fences_path)
        self.confirm = load_confirm(cfg)
        self.persona = load_persona(cfg.persona_path)
        self.grammar = build_gbnf(FUNCTIONS)
        self.trip_cfg = load_trip(cfg.trip_path)

    def session_deps(self) -> tuple[AgentDeps, SileroVAD, MoonshineASR]:
        """A `DepsFactory`: dependencies for one new session. Call on the event-loop thread
        (the memory's SQLite connection belongs to the thread that opens it, R10)."""
        cfg = self.cfg
        memory = Memory(cfg.memory.db_path, uuid.uuid4().hex, cfg.memory, self.llm.count_tokens)
        deps = AgentDeps(
            llm=self.llm,
            tts=self.tts,
            fences=self.fences,
            memory=memory,
            vehicle=VehicleState(),
            functions=FUNCTIONS,
            persona=self.persona,
            grammar=self.grammar,
            splitter_cfg=cfg.splitter,
            first_token_budget_ms=cfg.llm.first_token_budget_ms,
            trip=self._trip(),
            confirm=self.confirm,
        )
        deps.trip.start_session(deps.vehicle)
        return deps, SileroVAD(cfg.vad), self.asr

    def _trip(self) -> Trip:
        cfg = self.cfg
        if not cfg.trip_live:
            return Trip(self.trip_cfg)
        start = datetime.now()
        if cfg.trip_start_clock is not None:
            hour, minute = cfg.trip_start_clock.split(":")
            start = start.replace(hour=int(hour), minute=int(minute), second=0, microsecond=0)
        clock = SimClock(start, cfg.trip_time_scale)  # one per session
        return Trip(self.trip_cfg, live=True, now=clock, start_place=cfg.trip_start_place)

    async def aclose(self) -> None:
        await self.llm.aclose()
