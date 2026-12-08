"""One conversational turn: fences, streamed LLM with a tool call, sentence-by-sentence TTS.

Data flow: user text -> fences pre-check -> LLM stream (GBNF) -> the tool call runs as soon as the
`call` value is complete -> `say` characters -> sentence splitter -> fences post-check -> a
consumer task synthesizes each sentence in a thread and sends it to the audio sink, so speech
overlaps generation.

Confirmation (spec 2026-12-03): a call to a gated function (`deps.confirm.gated`) is not run. It
is checked without side effects, held in `deps.pending` and a scripted question replaces the
model's `say`. The pending lives for one answered turn: a whole-utterance yes runs exactly that
call and a no drops it, both with a scripted line and no LLM call; anything else drops it and is a
normal turn (a correction is proposed again). A dropped call is never silent (spec 2026-12-08): an
`answer` "dropped" event goes out before the model runs, and once the turn's own reply has been
spoken the agent says `confirm.dropped(call)` - unless the turn was interrupted or held a new call
(its question stays the last thing said, also "Who should I call?"). The line is not timed:
first-audio and first-sentence marks belong to the reply. On a turn that dropped nothing, a model
sentence that is a dropped line (copied from the history) is neither spoken nor stored, so the copy
cannot feed itself; the trace marks it `suppressed_dropped_copy`.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ova.agent.confirm import Confirm
from ova.agent.fences import FenceHit, Fences
from ova.agent.grammar import AgentOutput, ToolCall, parse_output
from ova.agent.memory import Memory, MemoryContext
from ova.agent.prompt import build_messages
from ova.agent.say_stream import SayStreamParser
from ova.agent.splitter import SentenceSplitter
from ova.agent.trip import Trip
from ova.agent.vehicle import FunctionSpec, ToolResult, VehicleState, execute, prepare_call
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
    confirm: Confirm
    pending: ToolCall | None = None  # a gated call awaiting the driver's yes (this session only)
    pending_asked: bool = False  # the pending's question has reached the audio sink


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

    def __init__(
        self,
        tts: SpeechSynth,
        sink: AudioSink,
        trace: TurnTrace,
        event: Callable[..., dict],
    ) -> None:
        self._tts, self._sink, self._trace, self._event = tts, sink, trace, event
        # Lines to speak, in order; a dict is an event to send at its place in that order, a future
        # is resolved once everything queued before it is out (`drain`).
        self._queue: asyncio.Queue[str | dict | asyncio.Future | None] = asyncio.Queue()
        self.spoken: list[str] = []
        self._fillers: set[int] = set()
        self._untimed: set[int] = set()  # line indexes that set no trace marks
        self._on_sent: dict[int, Callable[[], None]] = {}  # line index -> called once its audio is out
        self._n_sent = 0
        self._task = asyncio.create_task(self._run())

    @property
    def silent(self) -> bool:
        return not self.spoken

    def say(
        self,
        text: str,
        filler: bool = False,
        on_sent: Callable[[], None] | None = None,
        timed: bool = True,
    ) -> None:
        """Queue `text`; `timed=False`: a line after the reply that must not set the first-sentence
        or TTS / first-audio marks."""
        if timed:
            self._trace.mark("first_sentence_ready")
        else:
            self._untimed.add(len(self.spoken))
        if filler:
            self._fillers.add(len(self.spoken))
        if on_sent is not None:
            self._on_sent[len(self.spoken)] = on_sent
        self.spoken.append(text)
        self._queue.put_nowait(text)

    def queue_event(self, event: dict) -> None:
        """Send `event` once the lines queued before it have been spoken (and before later ones)."""
        self._queue.put_nowait(event)

    async def drain(self) -> None:
        """Wait until every line queued so far has been spoken (or speaking has stopped)."""
        done: asyncio.Future = asyncio.get_running_loop().create_future()
        self._queue.put_nowait(done)
        await asyncio.wait({done, self._task}, return_when=asyncio.FIRST_COMPLETED)

    def text(self, sent_only: bool) -> str:
        """The spoken lines (without fillers) joined; `sent_only` = audio already at the sink."""
        n = self._n_sent if sent_only else len(self.spoken)
        return " ".join(s for i, s in enumerate(self.spoken[:n]) if i not in self._fillers)

    async def _run(self) -> None:
        try:
            while (text := await self._queue.get()) is not None:
                if isinstance(text, dict):
                    await self._sink.send_event(text)
                    continue
                if isinstance(text, asyncio.Future):
                    if not text.done():
                        text.set_result(None)
                    continue
                index = self._n_sent
                timed = index not in self._untimed
                # sent before the mark: the send is orchestration glue, not part of the TTS span
                await self._sink.send_event(self._event("sentence", index=index, text=text, stage="tts"))
                if timed:
                    self._trace.mark("tts_start")
                samples = await asyncio.to_thread(self._tts.synthesize, text)
                if timed:
                    self._trace.mark("tts_first_audio")
                await self._sink.send_event({"type": "say", "text": text})
                await self._sink.send_audio(samples, self._tts.sample_rate)
                if timed:
                    self._trace.mark("first_audio_out")
                await self._sink.send_event(self._event("sentence", index=index, text=text, stage="sent"))
                if (on_sent := self._on_sent.pop(self._n_sent, None)) is not None:
                    on_sent()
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


def _hit(hit: FenceHit | None) -> dict | None:
    return None if hit is None else {"rule": hit.rule, "kind": hit.kind}


class _Turn:
    def __init__(self, deps: AgentDeps, user_text: str, sink: AudioSink, trace: TurnTrace) -> None:
        self.d, self.user_text, self.sink, self.trace = deps, user_text, sink, trace
        self.speaker = _Speaker(deps.tts, sink, trace, self._event)
        # What actually happened, for memory: the executed call, the spoken text.
        self.in_scope = True
        self.call: ToolCall | None = None  # executed this turn
        self.stored_call: ToolCall | None = None  # what history records: executed or proposed
        self.proposed: ToolCall | None = None  # the pending this turn set
        self.tool_data: dict | None = None  # set while a successful call awaits pass 2
        self.remember: str | None = None
        self.output: AgentOutput | None = None
        self.fence: FenceHit | None = None
        self.muted = False  # model text is no longer spoken (a scripted line replaced it)
        self.ctx: MemoryContext | None = None  # the memory context of this turn's prompts
        self.stored_fact: str | None = None  # the fact `_store` saved, for the memory_saved event
        self.dropped: ToolCall | None = None  # the held call this turn dropped (neither yes nor no)
        self.asked_who = False  # "Who should I call?" was said: the question stays last

    def _event(self, kind: str, **fields: object) -> dict:
        """A cockpit event: `type`, `turn_id` and `t_ms` (ms since the turn's origin, None before
        one is marked) ahead of `fields`."""
        ms = self.trace.ms_since_origin()
        return {
            "type": kind,
            "turn_id": self.trace.turn_id,
            "t_ms": None if ms is None else round(ms, 1),
            **fields,
        }

    async def _emit(self, kind: str, **fields: object) -> None:
        await self.sink.send_event(self._event(kind, **fields))

    async def run(self) -> TurnResult:
        try:
            await self._converse()
            await self._say_dropped()
            await self.speaker.finish()
        except asyncio.CancelledError:
            await self.speaker.abort()
            self._forget_unasked()
            self._record_spoken()
            say = f"{self.speaker.text(sent_only=True)} {_INTERRUPTED}".strip()
            self._store(say, interrupted=True)
            raise
        self._forget_unasked()
        self._record_spoken()
        self._store(self.speaker.text(sent_only=False), interrupted=False)
        if self.stored_fact is not None:
            await self._emit("memory_saved", fact=self.stored_fact)
        return TurnResult(self.speaker.spoken, self.output, self.fence, interrupted=False)

    def _forget_unasked(self) -> None:
        """A question that never reached the driver cannot be answered: drop its pending."""
        d = self.d
        if self.proposed is not None and d.pending is self.proposed and not d.pending_asked:
            d.pending, self.stored_call = None, None
            self.trace.set("pending_unasked", True)

    async def _say_dropped(self) -> None:
        """After the turn's own reply has been spoken: say that the dropped call did not run.
        Not when this turn asked a question (a new held call, or who to call): it stays last."""
        if self.dropped is None or self.proposed is not None or self.asked_who:
            return
        line = self.d.confirm.dropped(self.dropped)
        await self.speaker.drain()  # a barge-in here cancels the turn before the line is queued

        def spoken() -> None:
            self.trace.set("dropped_line", True)

        self.speaker.say(line, on_sent=spoken, timed=False)

    async def _drop(self, pending: ToolCall) -> None:
        """The held call is dropped: the driver's reply was neither yes nor no, or a rule hit."""
        self.dropped = pending
        self.trace.set("confirmation", "dropped")
        self.trace.set("dropped_line", False)  # True once the line's audio is out
        self.trace.set("dropped_call", {"name": pending.name, "arguments": pending.arguments})
        await self._emit("answer", answer="dropped", call={"name": pending.name, "arguments": pending.arguments})

    async def _converse(self) -> None:
        d = self.d
        pending, d.pending, d.pending_asked = d.pending, None, False  # lives for one answered turn
        hit = d.fences.precheck(self.user_text)
        await self._emit("rules", stage="pre", hit=_hit(hit))
        if hit is not None:
            if pending is not None:
                await self._drop(pending)
            self.in_scope = hit.kind != "out_of_scope"
            self._fence(hit)
            return
        try:
            if pending is not None:
                answer = d.confirm.classify(self.user_text)
                if answer in ("yes", "no"):
                    await self._emit(
                        "answer",
                        answer=answer,
                        call={"name": pending.name, "arguments": pending.arguments},
                    )
                if answer == "yes":
                    self.trace.set("confirmation", "confirmed")
                    await self._run_confirmed(pending)
                    return
                if answer == "no":
                    self.trace.set("confirmation", "cancelled")
                    self._mute(d.confirm.line("cancelled"))
                    return
                await self._drop(pending)
            self.ctx = d.memory.context()
            messages = build_messages(d.persona, d.functions, self.ctx, self.user_text)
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
        if self.ctx is not None:  # before the request is marked: sending it is not LLM time
            facts = [ln.removeprefix("- ") for ln in self.ctx.facts_text.splitlines()]
            await self._emit("context", **{"pass": n}, facts=facts, history_turns=len(self.ctx.history) // 2)
        t.mark("llm_request" if n == 1 else "llm_request_pass2")
        t.set("llm_passes", n)
        say_parser = SayStreamParser()
        splitter = SentenceSplitter(d.splitter_cfg.first_min_chars, d.splitter_cfg.max_chars)
        raw, header_done = "", False
        n_delta, header_at = 0, None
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
                    n_delta += 1
                    await self._emit("llm_delta", **{"pass": n}, i=n_delta, text=event.text)
                    if not header_done and _SAY_KEY in raw:
                        header_done = True
                        header_at = n_delta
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
                    await self._emit(
                        "llm_done",
                        **{"pass": n},
                        gen_tokens=event.gen_tokens,
                        decode_tps=event.decode_tps,
                        header_at=header_at,
                    )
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
        call = head.call
        if call.name in self.d.confirm.gated:
            await self._propose(call)
            return
        result = await self._run_tool(call, n)
        if result.ok and any(f.name == call.name and f.needs_result for f in self.d.functions):
            # Pass 1 cannot know the result, so its `say` is not spoken; pass 2 answers.
            self.tool_data = result.data

    async def _run_tool(self, call: ToolCall, n: int | None = None) -> ToolResult:
        """Execute `call` (from pass `n`; None when the driver's yes ran it); on failure speak the
        tool-error (or no-trip) line instead of model text."""
        t = self.trace
        t.mark("tool_start")
        result = execute(self.d.vehicle, call.name, call.arguments, self.d.trip)
        t.mark("tool_done")
        self.call = self.stored_call = call
        t.set("tool_name", call.name)
        t.set("tool_args", call.arguments)
        t.set("tool_ok", result.ok)
        await self._emit(
            "tool_call",
            name=call.name,
            arguments=call.arguments,
            ok=result.ok,
            result=result.data if result.ok else {"error": result.error},
            **{"pass": n},
        )
        if not result.ok:
            t.set("tool_error", result.error)
            kind = "no_trip" if result.error == "no_trip" else "tool_error"
            self._mute(self.d.fences.line(kind))  # R2: the model's `say` is discarded
        return result

    async def _propose(self, call: ToolCall) -> None:
        """A gated call: check it, hold it and ask; the model's `say` is not spoken."""
        d, t = self.d, self.trace
        arguments, error = prepare_call(call.name, call.arguments)
        if error is not None:
            t.set("tool_error", error)
            t.set("rejected_call", {"name": call.name, "arguments": call.arguments})
            self.asked_who = error == "unknown_contact"
            asked = call.arguments.get("name") if isinstance(call.arguments, dict) else None
            line = d.confirm.who_to_call(asked) if self.asked_who else d.fences.line("tool_error")
            self._mute(line)
            return
        pending = ToolCall(call.name, arguments)
        question = d.confirm.question(pending)  # a broken template fails here, before anything is held
        d.pending = self.stored_call = self.proposed = pending
        d.pending_asked = False

        def asked() -> None:
            if d.pending is pending:
                d.pending_asked = True

        t.set("pending_call", {"name": pending.name, "arguments": pending.arguments})
        await self._emit("pending_call", name=pending.name, arguments=pending.arguments)
        self._mute(question, on_sent=asked)

    async def _run_confirmed(self, pending: ToolCall) -> None:
        """The driver said yes: run exactly the proposed call; no LLM call."""
        result = await self._run_tool(pending)
        if result.ok:
            self._mute(self.d.confirm.done(pending))

    def _on_sentence(self, sentence: str) -> None:
        if self.muted or self.tool_data is not None:
            return
        hit = self.d.fences.postcheck(sentence)
        if hit is not None:
            self.speaker.queue_event(self._event("rules", stage="post", hit=_hit(hit)))
            self._fence(hit)
            return
        if self.dropped is None and self.d.confirm.is_dropped_line(sentence):
            self.trace.set("suppressed_dropped_copy", True)  # nothing was held: a copied line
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

    def _mute(self, line: str, on_sent: Callable[[], None] | None = None) -> None:
        """Stop speaking model text and speak a scripted line instead (once per turn)."""
        if self.muted:
            return
        self.muted = True
        self.speaker.say(line, on_sent=on_sent)

    def _store(self, say: str, interrupted: bool) -> None:
        """Memory runs on the event-loop thread only (R10); its failure never fails the turn."""
        try:
            assistant = _compact(self.in_scope, self.stored_call, say, self.remember)
            self.d.memory.add_turn(self.user_text, assistant, interrupted)
            if self.remember is not None and not interrupted:
                self.d.memory.add_fact(self.remember)
                self.stored_fact = self.remember
        except Exception as exc:
            log.exception("storing the turn failed")
            self.trace.set("memory_error", repr(exc))
