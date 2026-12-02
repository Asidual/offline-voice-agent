"""One conversation: microphone audio in, one agent turn per user utterance out.

push_audio -> resample to 16 kHz -> 20 ms frames -> VAD. A `speech_start` opens a pending segment
with its own trace; while it grows, a partial transcript is decoded every `partial_interval_ms`.
`end_of_turn` decodes the whole segment and runs `run_agent_turn` as a task. While the agent is
active (a turn task running, or the client playing audio), speech lasting `barge_in_min_speech_ms`
cancels the turn, stops playback and then continues as the next user turn; a segment that ends
while the agent is active without reaching that threshold is dropped.

Each turn speaks through its own `_TurnSink`, revoked before `stop_audio` is sent (barge-in) or
when the session closes, so a cancelled turn cannot send audio after `stop_audio`.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from ova.audio import FRAME_SAMPLES, SAMPLE_RATE, FrameChunker, resample
from ova.config import AppConfig
from ova.engines.vad import VADEvent
from ova.pipeline.decoder import SerialDecoder, Transcriber
from ova.pipeline.turn import AgentDeps, AudioSink, run_agent_turn
from ova.trace import TraceWriter, TurnTrace, derive_metrics

log = logging.getLogger(__name__)

DISCLOSURE = "Hi, I'm {name}, an AI assistant. My voice is synthetic."
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE  # 20
# `speech_start` fires after `min_speech_ms` of speech, so partials decode a little audio from
# before it (that delay plus a margin for the VAD window) to include the start of the utterance.
PREROLL_MARGIN_MS = 100


class VoiceActivity(Protocol):
    @property
    def is_speech(self) -> bool: ...

    def process(self, frame: np.ndarray) -> list[VADEvent]: ...


class _TurnSink:
    """Forwards one turn's output to the session sink until revoked."""

    def __init__(self, sink: AudioSink) -> None:
        self._sink = sink
        self.revoked = False

    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        if not self.revoked:
            await self._sink.send_audio(samples, sample_rate)

    async def send_event(self, event: dict) -> None:
        if not self.revoked:
            await self._sink.send_event(event)


@dataclass
class _Segment:
    """User speech between `speech_start` and `end_of_turn`."""

    trace: TurnTrace
    frames: list[np.ndarray]  # pre-roll + every frame since speech_start (for partials)
    next_partial: int  # frame count since speech_start at which the next partial is due
    n_frames: int = 0
    speech_frames: int = 0  # frames with vad.is_speech since speech_start (barge-in timing)
    barged_in: bool = False


class Session:
    def __init__(
        self,
        deps: AgentDeps,
        vad: VoiceActivity,
        asr: Transcriber,
        cfg: AppConfig,
        sink: AudioSink,
        trace_writer: TraceWriter | None,
        mode: Literal["live", "audio", "text"] = "live",
    ) -> None:
        self._deps, self._vad, self._cfg = deps, vad, cfg
        self._sink, self._writer, self._mode = sink, trace_writer, mode
        self._id = uuid.uuid4().hex[:8]
        self._n_traces = 0
        self._chunker = FrameChunker()
        self._preroll: deque[np.ndarray] = deque(
            maxlen=(cfg.vad.min_speech_ms + PREROLL_MARGIN_MS) // FRAME_MS
        )
        self._partial_frames = max(1, cfg.asr.partial_interval_ms // FRAME_MS)
        self._segment: _Segment | None = None
        self._decoder = SerialDecoder(asr)
        self._turn_task: asyncio.Task | None = None
        self._turn_trace: TurnTrace | None = None
        self._turn_sink: _TurnSink | None = None
        self._playing = False
        self._closed = False

    # --- public API ---------------------------------------------------------------------

    async def start(self) -> None:
        """Speak the AI disclosure notice."""
        text = DISCLOSURE.format(name=self._deps.persona.name)
        await self._sink.send_event({"type": "disclosure", "text": text})
        tts = self._deps.tts
        samples = await asyncio.to_thread(tts.synthesize, text)
        await self._sink.send_audio(samples, tts.sample_rate)

    async def push_audio(
        self, samples: np.ndarray, sample_rate: int, true_speech_end_ns: int | None = None
    ) -> None:
        # resample is stateless, so each whole push is resampled before chunking.
        x = resample(np.asarray(samples, np.float32), sample_rate, SAMPLE_RATE)
        for frame in self._chunker.push(x):
            await self._on_frame(frame, true_speech_end_ns)

    def set_client_playing(self, playing: bool) -> None:
        self._playing = playing

    async def inject_text(self, text: str) -> None:
        """Run one turn on typed text and wait for it (a barge-in ends it early)."""
        trace = self._new_trace()
        trace.mark("text_injected")
        task = self._start_turn(trace, text=text)
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not task.cancelled() or (current is not None and current.cancelling()):
                raise  # we were cancelled ourselves, not the turn by a barge-in

    async def close(self) -> None:
        """Stop for good (e.g. the client disconnected): cancel and await a running turn and any
        partial decode. A cancelled turn's trace is written with `session_closed = true`."""
        if self._closed:
            return
        self._closed = True
        if self._turn_sink is not None:
            self._turn_sink.revoked = True
        task, trace = self._turn_task, self._turn_trace
        partial = self._decoder.partial_task
        running = {t for t in (task, partial) if t is not None and not t.done()}
        for t in running:
            t.cancel()
        if running:
            await asyncio.wait(running)
        if task in running and task.cancelled() and trace is not None:
            trace.set("session_closed", True)
            self._write(trace)

    async def wait_idle(self) -> None:
        """Wait until no turn and no partial decode is running."""
        while pending := {
            t for t in (self._turn_task, self._decoder.partial_task) if t and not t.done()
        }:
            await asyncio.wait(pending)

    # --- audio path ---------------------------------------------------------------------

    async def _on_frame(self, frame: np.ndarray, true_speech_end_ns: int | None) -> None:
        events = self._vad.process(frame)
        self._preroll.append(frame)
        if self._segment is not None:
            self._segment.frames.append(frame)
        for event in events:
            if event.kind == "speech_start":
                self._open_segment()
            else:
                await self._end_of_turn(event.samples, true_speech_end_ns)
        seg = self._segment
        if seg is None:
            return
        seg.n_frames += 1
        if self._vad.is_speech:
            seg.speech_frames += 1
        min_ms = self._cfg.session.barge_in_min_speech_ms
        if not seg.barged_in and self._agent_active() and seg.speech_frames * FRAME_MS >= min_ms:
            await self._barge_in(seg)
        if seg.n_frames >= seg.next_partial:
            seg.next_partial += self._partial_frames
            self._partial(seg)

    def _open_segment(self) -> None:
        if self._segment is not None:  # R11: the new speech replaces the pending segment
            self._segment.trace.set("aborted_segment", True)
            self._write(self._segment.trace)
        trace = self._new_trace()
        trace.mark("user_speech_start")
        self._segment = _Segment(trace, list(self._preroll), next_partial=self._partial_frames)

    async def _end_of_turn(self, samples: np.ndarray | None, true_speech_end_ns: int | None) -> None:
        seg, self._segment = self._segment, None
        if seg is None:
            log.warning("end_of_turn without speech_start; ignored")
            return
        trace = seg.trace
        trace.mark("vad_end_of_turn")
        if true_speech_end_ns is not None:
            trace.mark("user_speech_end_true", true_speech_end_ns)
        if self._agent_active() and not seg.barged_in:
            trace.set("ignored_during_agent", True)
            self._write(trace)
            return
        self._start_turn(trace, samples=np.concatenate(seg.frames) if samples is None else samples)

    def _agent_active(self) -> bool:
        return self._playing or (self._turn_task is not None and not self._turn_task.done())

    async def _barge_in(self, seg: _Segment) -> None:
        seg.barged_in = True
        seg.trace.mark("barge_in")
        if self._turn_sink is not None:  # before any await: nothing of the old turn follows
            self._turn_sink.revoked = True
        await self._sink.send_event({"type": "stop_audio"})
        task, trace = self._turn_task, self._turn_trace
        if task is None or task.done() or trace is None:
            # The turn has finished; only the client's playback is interrupted (R16).
            seg.trace.set("barge_in_playback", True)
            return
        trace.set("barged_in", True)
        task.cancel()
        await asyncio.wait({task})
        if task.cancelled():  # a cancelled turn does not write its own trace
            await self._finish(trace, metrics=True)

    def _partial(self, seg: _Segment) -> None:
        trace = seg.trace

        async def on_text(text: str) -> None:
            trace.mark("asr_first_partial")
            await self._sink.send_event({"type": "partial", "text": text})

        self._decoder.try_partial(np.concatenate(seg.frames), on_text)

    # --- turns --------------------------------------------------------------------------

    def _start_turn(
        self, trace: TurnTrace, samples: np.ndarray | None = None, text: str | None = None
    ) -> asyncio.Task:
        self._turn_trace = trace
        self._turn_sink = sink = _TurnSink(self._sink)
        self._turn_task = asyncio.create_task(self._turn(trace, sink, samples, text))
        return self._turn_task

    async def _turn(
        self, trace: TurnTrace, sink: _TurnSink, samples: np.ndarray | None, text: str | None
    ) -> None:
        """Final decode (audio input) + agent turn. Writes the trace unless cancelled."""
        try:
            if samples is not None:
                text = await self._final_transcript(trace, sink, samples)
            if text is not None:
                await run_agent_turn(self._deps, text, sink, trace)
        except Exception as exc:  # e.g. the ASR failed; run_agent_turn itself only raises on cancel
            log.exception("turn failed")
            trace.set("error", repr(exc))
            text = None
        if self._turn_trace is trace:  # done: a barge-in from here on only stops playback
            self._turn_trace = None
        await self._finish(trace, metrics=text is not None)

    async def _final_transcript(
        self, trace: TurnTrace, sink: _TurnSink, samples: np.ndarray
    ) -> str | None:
        """The segment's transcript, or None when it has no letters or digits (noise)."""
        text = await self._decoder.decode(samples)
        trace.mark("asr_final")
        trace.set("transcript", text)
        await sink.send_event({"type": "transcript", "text": text})
        if not any(c.isalnum() for c in text):
            trace.set("empty_transcript", True)
            return None
        return text

    # --- traces -------------------------------------------------------------------------

    def _new_trace(self) -> TurnTrace:
        self._n_traces += 1
        return TurnTrace(f"{self._id}-{self._n_traces}", self._cfg.config_id, self._mode)

    def _write(self, trace: TurnTrace) -> None:
        if self._writer is not None:
            self._writer.write(trace)

    async def _finish(self, trace: TurnTrace, metrics: bool) -> None:
        """Write the trace; for a turn that reached the agent, also send its metrics."""
        self._write(trace)
        if not metrics:
            return
        event = {
            "type": "metrics",
            "turn_id": trace.turn_id,
            "metrics": derive_metrics(trace.to_dict()),
            "backend": self._cfg.backend_label,
        }
        try:
            await self._sink.send_event(event)
        except Exception:  # a broken sink must not fail the (background) turn task
            log.exception("sending metrics failed")
