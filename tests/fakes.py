"""Test doubles for the pipeline: scripted LLM, silent TTS, recording audio sink, deps factory."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np

from ova.agent.fences import Fences
from ova.agent.grammar import build_gbnf
from ova.agent.memory import Memory
from ova.agent.vehicle import FUNCTIONS, VehicleState
from ova.config import MemoryCfg, Persona, SplitterCfg
from ova.engines.llm import LLMDone, TextDelta
from ova.pipeline.turn import AgentDeps
from ova.trace import TurnTrace

FENCES_PATH = Path(__file__).resolve().parent.parent / "configs" / "fences.yaml"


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
    }
    fields.update(overrides)
    return AgentDeps(**fields)


def tr() -> TurnTrace:
    return TurnTrace("t1", "test", "text")
