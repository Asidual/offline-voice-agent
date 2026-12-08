"""Test doubles for the pipeline: scripted LLM/VAD/ASR, silent TTS, recording sink, deps factory."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from ova.agent.confirm import Confirm
from ova.agent.fences import Fences
from ova.agent.grammar import build_gbnf
from ova.agent.memory import Memory
from ova.agent.trip import Trip, load_trip
from ova.agent.vehicle import FUNCTIONS, VehicleState
from ova.config import MemoryCfg, Persona, SplitterCfg
from ova.engines.llm import LLMDone, TextDelta
from ova.engines.vad import VADEvent
from ova.pipeline.turn import AgentDeps
from ova.trace import TurnTrace

FENCES_PATH = Path(__file__).resolve().parent.parent / "configs" / "fences.yaml"
TRIP_PATH = FENCES_PATH.parent / "trip.yaml"


class FakeLLM:
    """Streams one scripted output per call in `chunk`-character deltas, then `LLMDone`."""

    def __init__(
        self,
        outputs: list[str],
        first_token_delay_s: float = 0.0,
        chunk: int = 3,
        chunk_delay_s: float = 0.0,
        raise_exc: BaseException | None = None,
    ) -> None:
        self.outputs = list(outputs)
        self.first_token_delay_s = first_token_delay_s
        self.chunk = chunk
        self.chunk_delay_s = chunk_delay_s
        self.raise_exc = raise_exc
        self.calls: list[list[dict]] = []

    async def stream(self, messages: list[dict], grammar: str) -> AsyncIterator[TextDelta | LLMDone]:
        self.calls.append(list(messages))
        if self.raise_exc is not None:
            raise self.raise_exc
        text = self.outputs[len(self.calls) - 1]
        if self.first_token_delay_s:
            await asyncio.sleep(self.first_token_delay_s)
        for i in range(0, len(text), self.chunk):
            if i and self.chunk_delay_s:
                await asyncio.sleep(self.chunk_delay_s)
            yield TextDelta(text[i : i + self.chunk])
        yield LLMDone(prompt_tokens=100, gen_tokens=len(text) // 4, prefill_tps=1000.0, decode_tps=50.0)


class FakeTTS:
    """Returns 0.1 s of silence per call and records the texts it was asked to speak."""

    def __init__(self, sample_rate: int = 22050) -> None:
        self.sample_rate = sample_rate
        self.texts: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.zeros(self.sample_rate // 10, np.float32)


class RecordingSink:
    """AudioSink that records everything it is sent."""

    def __init__(self) -> None:
        self.audio_calls: list[tuple[np.ndarray, int]] = []
        self.events: list[dict] = []

    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        self.audio_calls.append((samples, sample_rate))

    async def send_event(self, event: dict) -> None:
        self.events.append(event)

    async def wait_for_audio(self, n: int, timeout_s: float = 5.0) -> None:
        async with asyncio.timeout(timeout_s):
            while len(self.audio_calls) < n:
                await asyncio.sleep(0.001)


class FakeVAD:
    """Scripted VAD keyed by frame index. `end_of_turn` events without samples get the frames
    seen since the last `speech_start`; `is_speech` is True on the frames in `speech_frames`."""

    def __init__(
        self, script: dict[int, list[VADEvent]], speech_frames: set[int] = frozenset()
    ) -> None:
        self.script = script
        self.speech_frames = set(speech_frames)
        self.frames: list[np.ndarray] = []
        self.frames_seen = 0
        self.is_speech = False
        self._segment_start = 0

    def process(self, frame: np.ndarray) -> list[VADEvent]:
        i = self.frames_seen
        self.frames.append(frame)
        self.frames_seen += 1
        self.is_speech = i in self.speech_frames
        out = []
        for e in self.script.get(i, []):
            if e.kind == "speech_start":
                self._segment_start = i
            elif e.samples is None:
                e = VADEvent("end_of_turn", np.concatenate(self.frames[self._segment_start :]))
            out.append(e)
        return out

    def reset(self) -> None:
        self.is_speech = False


class FakeASR:
    """Returns texts[min(i, len - 1)] for the i-th call (R4); records the length of each clip and
    the highest number of overlapping calls."""

    def __init__(self, texts: list[str], delay_s: float = 0.0) -> None:
        self.texts = list(texts)
        self.delay_s = delay_s
        self.calls: list[int] = []
        self.max_concurrent = 0
        self._running = 0
        self._lock = threading.Lock()

    def transcribe(self, samples: np.ndarray) -> str:
        with self._lock:
            i = len(self.calls)
            self.calls.append(len(samples))
            self._running += 1
            self.max_concurrent = max(self.max_concurrent, self._running)
        try:
            if self.delay_s:
                time.sleep(self.delay_s)
            return self.texts[min(i, len(self.texts) - 1)]
        finally:
            with self._lock:
                self._running -= 1


def J(
    in_scope: bool = True,
    call: tuple[str, dict] | None = None,
    say: str = "",
    remember: str | None = None,
) -> str:
    """Compact model output JSON (fixed key order), as the grammar produces it."""
    out: dict[str, Any] = {
        "in_scope": in_scope,
        "call": None if call is None else {"name": call[0], "arguments": call[1]},
        "say": say,
        "remember": remember,
    }
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


_LLM_KWARGS = ("first_token_delay_s", "chunk", "chunk_delay_s", "raise_exc")


def make_deps(outputs: list[str], **overrides: Any) -> AgentDeps:
    """AgentDeps with fakes; FakeLLM kwargs go to FakeLLM, everything else overrides AgentDeps."""
    llm_kwargs = {k: overrides.pop(k) for k in _LLM_KWARGS if k in overrides}
    mem_cfg = MemoryCfg(db_path=":memory:", history_budget_tokens=1024, facts_budget_tokens=256)
    fields: dict[str, Any] = {
        "llm": FakeLLM(outputs, **llm_kwargs),
        "tts": FakeTTS(),
        "fences": Fences.from_yaml(FENCES_PATH),
        "memory": Memory(":memory:", "test", mem_cfg, lambda s: len(s.split())),
        "vehicle": VehicleState(),
        "functions": FUNCTIONS,
        "persona": Persona(name="Assistant", description="A concise, friendly in-car voice assistant."),
        "grammar": build_gbnf(FUNCTIONS),
        "splitter_cfg": SplitterCfg(first_min_chars=25, max_chars=200),
        "first_token_budget_ms": 1500,
        "trip": Trip(load_trip(TRIP_PATH)),
        "confirm": Confirm.from_yaml(FENCES_PATH),
    }
    fields.update(overrides)
    return AgentDeps(**fields)


# Events of the live cockpit (spec 2026-12-08); tests of the older event sequences leave them out.
COCKPIT_EVENTS = frozenset(
    {"rules", "context", "llm_delta", "llm_done", "answer", "sentence", "memory_saved", "trip"}
)


def without_cockpit(events: list[dict]) -> list[dict]:
    return [e for e in events if e["type"] not in COCKPIT_EVENTS]


def tr() -> TurnTrace:
    return TurnTrace("t1", "test", "text")
