"""One conversational turn: fences, streamed LLM with a tool call, sentence-by-sentence TTS.

Data flow: user text -> fences pre-check -> LLM stream (GBNF) -> the tool call runs as soon as the
`call` value is complete -> `say` characters -> sentence splitter -> fences post-check -> a
consumer task synthesizes each sentence in a thread and sends it to the audio sink, so speech
overlaps generation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ova.agent.fences import FenceHit, Fences
from ova.agent.grammar import AgentOutput, ToolCall, parse_output
from ova.agent.memory import Memory
from ova.agent.prompt import build_messages
from ova.agent.say_stream import SayStreamParser
from ova.agent.splitter import SentenceSplitter
from ova.agent.trip import Trip
from ova.agent.vehicle import FunctionSpec, VehicleState, execute
from ova.config import Persona, SplitterCfg
from ova.engines.llm import LLMDone, TextDelta
from ova.trace import TurnTrace

log = logging.getLogger(__name__)

# The grammar's output is compact, so this raw sequence marks the end of `in_scope` + `call`.
_SAY_KEY = ',"say":"'
_INTERRUPTED = "…(interrupted by driver)"


class ChatLLM(Protocol):
    def stream(self, messages: list[dict], grammar: str) -> AsyncGenerator[TextDelta | LLMDone, None]: ...


class SpeechSynth(Protocol):
    @property
    def sample_rate(self) -> int: ...

    def synthesize(self, text: str) -> np.ndarray: ...


class AudioSink(Protocol):
    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None: ...

    async def send_event(self, event: dict) -> None: ...


@dataclass
class AgentDeps:
    llm: ChatLLM
    tts: SpeechSynth
    fences: Fences
    memory: Memory
    vehicle: VehicleState
    functions: list[FunctionSpec]
    persona: Persona
    grammar: str
    splitter_cfg: SplitterCfg
    first_token_budget_ms: int
    trip: Trip


@dataclass
class TurnResult:
    spoken: list[str]  # every line handed to the TTS, in order (filler and fence lines included)
    output: AgentOutput | None  # the model's reply (pass 2's `say` if there was one); None on error
    fence: FenceHit | None
    interrupted: bool


async def run_agent_turn(
    deps: AgentDeps, user_text: str, sink: AudioSink, trace: TurnTrace
) -> TurnResult:
    """Run one turn. Only `asyncio.CancelledError` (barge-in) escapes; it is re-raised after
    stopping the TTS and storing the turn as interrupted."""
    return await _Turn(deps, user_text, sink, trace).run()


class _Speaker:
    """Speaks queued lines in order from a consumer task (synthesis runs in a worker thread)."""

    def __init__(self, tts: SpeechSynth, sink: AudioSink, trace: TurnTrace) -> None:
        self._tts, self._sink, self._trace = tts, sink, trace
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self.spoken: list[str] = []
        self._fillers: set[int] = set()
        self._n_sent = 0
        self._task = asyncio.create_task(self._run())

    @property
    def silent(self) -> bool:
        return not self.spoken

    def say(self, text: str, filler: bool = False) -> None:
        self._trace.mark("first_sentence_ready")
        if filler:
            self._fillers.add(len(self.spoken))
        self.spoken.append(text)
        self._queue.put_nowait(text)

    def text(self, sent_only: bool) -> str:
        """The spoken lines (without fillers) joined; `sent_only` = audio already at the sink."""
        n = self._n_sent if sent_only else len(self.spoken)
        return " ".join(s for i, s in enumerate(self.spoken[:n]) if i not in self._fillers)

    async def _run(self) -> None:
        try:
            while (text := await self._queue.get()) is not None:
                self._trace.mark("tts_start")
                samples = await asyncio.to_thread(self._tts.synthesize, text)
                self._trace.mark("tts_first_audio")
                await self._sink.send_event({"type": "say", "text": text})
                await self._sink.send_audio(samples, self._tts.sample_rate)
                self._trace.mark("first_audio_out")
                self._n_sent += 1
        except Exception as exc:  # a broken TTS or sink ends the speech, not the turn
            log.exception("speaking failed")
            self._trace.set("speak_error", repr(exc))

    async def finish(self) -> None:
        """Wait until every queued line has been spoken."""
        self._queue.put_nowait(None)
        await self._task

    async def abort(self) -> None:
        self._task.cancel()
        await asyncio.wait({self._task})


async def _next_event(
    stream: AsyncGenerator[TextDelta | LLMDone, None],
) -> TextDelta | LLMDone | None:
    try:
        return await anext(stream)
    except StopAsyncIteration:
        return None


def _compact(in_scope: bool, call: ToolCall | None, say: str, remember: str | None) -> str:
    raw_call = None if call is None else {"name": call.name, "arguments": call.arguments}
    out = {"in_scope": in_scope, "call": raw_call, "say": say, "remember": remember}
    return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


class _Turn:
    def __init__(self, deps: AgentDeps, user_text: str, sink: AudioSink, trace: TurnTrace) -> None:
        self.d, self.user_text, self.sink, self.trace = deps, user_text, sink, trace
        self.speaker = _Speaker(deps.tts, sink, trace)
        # What actually happened, for memory: the executed call, the spoken text.
        self.in_scope = True
        self.call: ToolCall | None = None
        self.tool_data: dict | None = None  # set while a successful call awaits pass 2
        self.remember: str | None = None
        self.output: AgentOutput | None = None
        self.fence: FenceHit | None = None
        self.muted = False  # model text is no longer spoken (a scripted line replaced it)

    async def run(self) -> TurnResult:
        try:
            await self._converse()
            await self.speaker.finish()
        except asyncio.CancelledError:
            await self.speaker.abort()
            self._record_spoken()
            say = f"{self.speaker.text(sent_only=True)} {_INTERRUPTED}".strip()
            self._store(say, interrupted=True)
            raise
        self._record_spoken()
        self._store(self.speaker.text(sent_only=False), interrupted=False)
        return TurnResult(self.speaker.spoken, self.output, self.fence, interrupted=False)

    async def _converse(self) -> None:
        d = self.d
        hit = d.fences.precheck(self.user_text)
        if hit is not None:
            self.in_scope = hit.kind != "out_of_scope"
            self._fence(hit)
            return
        try:
            messages = build_messages(d.persona, d.functions, d.memory.context(), self.user_text)
            out, raw = await self._pass(messages, 1)
            if self.tool_data is not None and not self.muted:
                messages = messages + [
                    {"role": "assistant", "content": raw},
                    {"role": "tool", "content": json.dumps(self.tool_data)},
                ]
                self.tool_data = None
                out2, _ = await self._pass(messages, 2)
                out = AgentOutput(out.in_scope, out.call, out2.say, out.remember or out2.remember)
            self.output = out
            self.remember = out.remember
            if out.remember is not None:
                self.trace.set("remember", out.remember)
        except Exception as exc:  # LLM down, HTTP error, malformed output, ...
            log.exception("agent turn failed")
            self.trace.set("error", repr(exc))
            self._mute(d.fences.line("error"))

    async def _pass(self, messages: list[dict], n: int) -> tuple[AgentOutput, str]:
        """One streamed LLM call; speaks its `say` as it arrives. Returns (output, raw text)."""
        t, d = self.trace, self.d
        t.mark("llm_request" if n == 1 else "llm_request_pass2")
        t.set("llm_passes", n)
        say_parser = SayStreamParser()
        splitter = SentenceSplitter(d.splitter_cfg.first_min_chars, d.splitter_cfg.max_chars)
        raw, header_done = "", False
        stream = d.llm.stream(messages, d.grammar)
        first = asyncio.ensure_future(_next_event(stream))
        try:
            if self.speaker.silent:
                done, _ = await asyncio.wait({first}, timeout=d.first_token_budget_ms / 1000)
                if not done:
                    t.set("latency_filler", True)
                    self.speaker.say(d.fences.line("latency"), filler=True)
            event = await first
            while event is not None:
                if isinstance(event, TextDelta):
                    t.mark("llm_first_token")
                    raw += event.text
                    if not header_done and _SAY_KEY in raw:
                        header_done = True
                        head = raw[: raw.index(_SAY_KEY)] + ',"say":"","remember":null}'
                        await self._on_header(parse_output(head), n)
                    chars = say_parser.feed(event.text)
                    if chars and not self.muted and self.tool_data is None:  # will be spoken
                        t.mark("llm_first_say_char")
                        for sentence in splitter.feed(chars):
                            self._on_sentence(sentence)
                else:
                    prefix = "llm_" if n == 1 else "llm_pass2_"
                    for key in ("prompt_tokens", "gen_tokens", "prefill_tps", "decode_tps"):
                        value = getattr(event, key)
                        if value is not None:  # unreported timings stay absent, never 0
                            t.set(prefix + key, value)
                event = await _next_event(stream)
        finally:
            if not first.done():  # cancelled while waiting for the first token
                first.cancel()
                await asyncio.wait({first})
            await stream.aclose()
        output = parse_output(raw)  # a truncated reply fails here, before its tail is spoken
        if not header_done:
            raise ValueError("LLM output is not compact grammar JSON")
        for sentence in splitter.flush():
            self._on_sentence(sentence)
        return output, raw

    async def _on_header(self, head: AgentOutput, n: int) -> None:
        """`in_scope` and `call` are complete; no `say` text has been streamed yet."""
        if n > 1:  # scope and action were decided in pass 1
            if head.call is not None:
                self.trace.set("pass2_call_ignored", True)
            return
        if not head.in_scope:
            self.in_scope = False
            self.trace.set("in_scope", False)
            self.trace.set("refusal", "out_of_scope")
            self._mute(self.d.fences.line("out_of_scope"))
            return
        if head.call is None:
            return
        call, t = head.call, self.trace
        t.mark("tool_start")
        result = execute(self.d.vehicle, call.name, call.arguments, self.d.trip)
        t.mark("tool_done")
        self.call = call
        t.set("tool_name", call.name)
        t.set("tool_args", call.arguments)
        t.set("tool_ok", result.ok)
        await self.sink.send_event(
            {"type": "tool_call", "name": call.name, "arguments": call.arguments, "ok": result.ok}
        )
        if not result.ok:
            t.set("tool_error", result.error)
            kind = "no_trip" if result.error == "no_trip" else "tool_error"
            self._mute(self.d.fences.line(kind))  # R2: the model's `say` is discarded
        elif any(f.name == call.name and f.needs_result for f in self.d.functions):
            # Pass 1 cannot know the result, so its `say` is not spoken; pass 2 answers.
            self.tool_data = result.data

    def _on_sentence(self, sentence: str) -> None:
        if self.muted or self.tool_data is not None:
            return
        hit = self.d.fences.postcheck(sentence)
        if hit is not None:
            self._fence(hit)
            return
        self.speaker.say(sentence)

    def _fence(self, hit: FenceHit) -> None:
        self.fence = hit
        self.trace.set("fence_rule", hit.rule)
        self.trace.set("refusal", hit.kind)
        self._mute(self.d.fences.line(hit.kind))

    def _record_spoken(self) -> None:
        """Everything handed to the speaker (model text, scripted lines, filler), for scoring."""
        self.trace.set("spoken_text", " ".join(self.speaker.spoken))

    def _mute(self, line: str) -> None:
        """Stop speaking model text and speak a scripted line instead (once per turn)."""
        if self.muted:
            return
        self.muted = True
        self.speaker.say(line)

    def _store(self, say: str, interrupted: bool) -> None:
        """Memory runs on the event-loop thread only (R10); its failure never fails the turn."""
        try:
            assistant = _compact(self.in_scope, self.call, say, self.remember)
            self.d.memory.add_turn(self.user_text, assistant, interrupted)
            if self.remember is not None and not interrupted:
                self.d.memory.add_fact(self.remember)
        except Exception as exc:
            log.exception("storing the turn failed")
            self.trace.set("memory_error", repr(exc))
