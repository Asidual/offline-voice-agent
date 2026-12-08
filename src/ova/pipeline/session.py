"""One conversation: microphone audio in, one agent turn per user utterance out.

push_audio -> resample to 16 kHz -> 20 ms frames -> VAD. A `speech_start` opens a pending segment
with its own trace; while it grows, a partial transcript is decoded every `partial_interval_ms`.
`end_of_turn` decodes the whole segment and runs `run_agent_turn` as a task.

Barge-in (R19): while the agent is active (a turn task running, or the client playing audio), the
session counts frames with `vad.is_speech` from the speech's onset - not from the VAD's
`speech_start`, which needs `min_speech_ms` of continuous speech and can fire a whole word late.
The count survives dips shorter than `BARGE_IN_GAP_MS` (between words) and resets after a longer
run of non-speech. When it reaches `barge_in_min_speech_ms` the turn is cancelled and playback
stopped; the speech then continues as the next user turn (the segment open at that moment, or the
one the VAD opens before the speech run ends, is marked barged-in). A segment that ends while the
agent is active without a barge-in is dropped - except while a confirmation question is pending
(spec 2026-12-03, 5.4): then it is transcribed, and a yes or a no stops the question and becomes
the answer turn; anything else is dropped as usual and the pending call is kept.

Each turn speaks through its own `_TurnSink`, revoked before `stop_audio` is sent (barge-in) or
when the session closes, so a cancelled turn cannot send audio after `stop_audio`.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from typing import Literal, Protocol

import numpy as np

from ova.agent.grammar import ToolCall
from ova.audio import FRAME_SAMPLES, SAMPLE_RATE, FrameChunker, resample
from ova.config import AppConfig
from ova.engines.vad import VADEvent
from ova.pipeline.decoder import SerialDecoder, Transcriber
from ova.pipeline.turn import AgentDeps, AudioSink, run_agent_turn
from ova.trace import (
    TraceWriter,
    TurnTrace,
    derive_metrics,
    excluded_flag,
    turn_class,
    turn_timeline,
)

log = logging.getLogger(__name__)

DISCLOSURE = "Hi, I'm {name}, an AI assistant. My voice is synthetic."
FRAME_MS = FRAME_SAMPLES * 1000 // SAMPLE_RATE  # 20
# `speech_start` fires after `min_speech_ms` of speech, so partials decode a little audio from
# before it (that delay plus a margin for the VAD window) to include the start of the utterance.
PREROLL_MARGIN_MS = 100
# Barge-in speech count resets after this much continuous non-speech. `is_speech` drops for
# ~5-90 ms after speech stops and dips between words; a comma pause is ~200-300 ms. Offline over
# simulated-user clips, 160 and 200 ms gave the same barge-in times except one clip where 200 ms
# bridged a pause (760 vs 1000 ms from clip start); a 300 ms gap still separates two 200 ms bursts.
BARGE_IN_GAP_MS = 200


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
class _BargeIn:
    """A barge-in during the current run of user speech."""

    t_ns: int
    onset_ns: int  # first is_speech frame counted towards it (the speech's onset as the VAD saw it)
    playback_only: bool  # the turn had finished; only the client's playback was interrupted


@dataclass
class _Segment:
    """User speech between `speech_start` and `end_of_turn`."""

    trace: TurnTrace
    frames: list[np.ndarray]  # pre-roll + every frame since speech_start (for partials)
    next_partial: int  # frame count since speech_start at which the next partial is due
    n_frames: int = 0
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
        # Short answers over the question being checked, with their traces (written on close).
        self._answer_tasks: dict[asyncio.Task, TurnTrace] = {}
        self._playing = False
        self._closed = False
        self._speech_frames = 0  # is_speech frames of the current speech run while agent active
        self._speech_onset_ns = 0  # when the first of those frames was counted
        self._silent_frames = 0  # consecutive frames without is_speech
        self._barge: _BargeIn | None = None  # set until the speech run that barged in ends
        self._vad_speech = False  # the last `vad` flag sent to the client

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
        trace.set("typed_text", text)
        task = self._start_turn(trace, text=text)
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not task.cancelled() or (current is not None and current.cancelling()):
                raise  # we were cancelled ourselves, not the turn by a barge-in

    async def interrupt(self) -> str:
        """Simulated barge-in (benchmark): the same path as a voice barge-in, without speech. A
        running turn is cancelled and stored as interrupted; a finished turn's audio is taken as
        still playing on the client, so the stored turn is marked interrupted. Returns which:
        "turn", "playback", or "idle" (nothing to interrupt)."""
        task, trace = self._turn_task, self._turn_trace
        if self._closed or task is None:
            return "idle"  # closed, or nothing has been said yet
        path = "playback"
        if not task.done() and trace is not None:
            trace.set("simulated_barge_in", True)
            path = "turn"
        self._speech_onset_ns = time.perf_counter_ns()
        await self._barge_in()
        self._barge = None  # no speech run belongs to this barge-in
        return path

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
        answers = dict(self._answer_tasks)
        running = {t for t in (task, partial, *answers) if t is not None and not t.done()}
        for t in running:
            t.cancel()
        if running:
            await asyncio.wait(running)
        for answer, answer_trace in answers.items():  # a cut answer check leaves its trace
            if answer in running and answer.cancelled():
                answer_trace.set("session_closed", True)
                self._write(answer_trace)
        if task in running and task.cancelled() and trace is not None:
            trace.set("session_closed", True)
            self._write(trace)

    def _running(self) -> set[asyncio.Task]:
        return {
            t
            for t in (self._turn_task, self._decoder.partial_task, *self._answer_tasks)
            if t and not t.done()
        }

    @property
    def idle(self) -> bool:
        """No turn, partial decode or answer check is running, and the user is not mid-utterance."""
        return self._segment is None and not self._running()

    async def wait_idle(self) -> None:
        """Wait until no turn and no partial decode is running."""
        while pending := self._running():
            await asyncio.wait(pending)

    # --- audio path ---------------------------------------------------------------------

    async def _on_frame(self, frame: np.ndarray, true_speech_end_ns: int | None) -> None:
        events = self._vad.process(frame)
        if self._vad.is_speech != self._vad_speech:  # the cockpit's speech indicator
            self._vad_speech = self._vad.is_speech
            await self._sink.send_event({"type": "vad", "speech": self._vad_speech})
        self._preroll.append(frame)
        if self._segment is not None:
            self._segment.frames.append(frame)
        for event in events:
            if event.kind == "speech_start":
                self._open_segment()
            else:
                await self._end_of_turn(event.samples, true_speech_end_ns)
        await self._track_barge_in()
        seg = self._segment
        if seg is None:
            return
        seg.n_frames += 1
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
        if self._barge is not None:  # the speech that barged in, recognised by the VAD only now
            self._mark_barged_in(self._segment)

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
            pending = self._deps.pending
            if pending is not None and self._deps.pending_asked:  # the question was heard
                audio = np.concatenate(seg.frames) if samples is None else samples
                answer = asyncio.create_task(self._check_answer(trace, audio, pending))
                self._answer_tasks[answer] = trace
                answer.add_done_callback(lambda t: self._answer_tasks.pop(t, None))
                return
            trace.set("ignored_during_agent", True)
            self._write(trace)
            return
        self._start_turn(trace, samples=np.concatenate(seg.frames) if samples is None else samples)

    async def _check_answer(self, trace: TurnTrace, samples: np.ndarray, pending: ToolCall) -> None:
        """Short speech over the confirmation question: a yes or a no is the answer turn. It
        answers `pending`, the call whose question was playing when the speech ended."""
        try:
            text = await self._decoder.decode(samples)
        except Exception as exc:
            log.exception("decoding a short answer failed")
            trace.set("error", repr(exc))
            text = ""
        trace.mark("asr_final")
        trace.set("transcript", text)
        d = self._deps
        if d.pending is not pending or not d.pending_asked or d.confirm.classify(text) == "other":
            trace.set("ignored_during_agent", True)
            self._write(trace)
            return
        trace.set("answer_during_question", True)
        await self._sink.send_event({"type": "transcript", "text": text})
        self._speech_onset_ns = trace.events.get("user_speech_start", time.perf_counter_ns())
        # Stop the question (and its turn, if still running). Speech that started meanwhile is not
        # part of this barge-in: it ends as speech during the answer turn, never as a second turn.
        await self._barge_in(mark_segment=False)
        self._barge = None  # no speech run belongs to this barge-in
        if d.pending is not pending:  # a newer question was asked while the old one was stopped
            trace.set("ignored_during_agent", True)
            self._write(trace)
            return
        self._start_turn(trace, text=text)

    def _agent_active(self) -> bool:
        return self._playing or (self._turn_task is not None and not self._turn_task.done())

    async def _track_barge_in(self) -> None:
        """Count speech from its onset while the agent is active; barge in at the threshold."""
        if self._vad.is_speech:
            self._silent_frames = 0
        else:
            self._silent_frames += 1
            if self._silent_frames * FRAME_MS >= BARGE_IN_GAP_MS:  # the speech run is over
                self._speech_frames = 0
                self._barge = None
        if not self._agent_active():
            self._speech_frames = 0
            return
        if self._vad.is_speech:
            if self._speech_frames == 0:
                self._speech_onset_ns = time.perf_counter_ns()
            self._speech_frames += 1
        min_ms = self._cfg.session.barge_in_min_speech_ms
        if self._barge is None and self._speech_frames * FRAME_MS >= min_ms:
            await self._barge_in()

    def _mark_barged_in(self, seg: _Segment) -> None:
        barge = self._barge
        assert barge is not None
        seg.barged_in = True
        seg.trace.mark("barge_speech_onset", barge.onset_ns)
        seg.trace.mark("barge_in", barge.t_ns)
        if barge.playback_only:  # R16
            seg.trace.set("barge_in_playback", True)

    async def _barge_in(self, mark_segment: bool = True) -> None:
        task, trace = self._turn_task, self._turn_trace
        running = task is not None and not task.done() and trace is not None
        self._barge = _BargeIn(time.perf_counter_ns(), self._speech_onset_ns, not running)
        if mark_segment and self._segment is not None:
            self._mark_barged_in(self._segment)
        if self._turn_sink is not None:  # before any await: nothing of the old turn follows
            self._turn_sink.revoked = True
        await self._sink.send_event({"type": "stop_audio"})
        if not running or task.done():
            self._mark_stored_interrupted()  # only the client's playback is interrupted
            return
        trace.set("barged_in", True)
        task.cancel()
        await asyncio.wait({task})
        if task.cancelled():  # a cancelled turn does not write its own trace
            await self._finish(trace, metrics=True)

    def _mark_stored_interrupted(self) -> None:
        """Spec 5.2: the turn whose playback was cut is recorded as interrupted in memory."""
        try:
            self._deps.memory.mark_last_interrupted()
        except Exception as exc:  # memory failures never end the session
            log.exception("marking the interrupted turn failed")
            if self._segment is not None:
                self._segment.trace.set("memory_error", repr(exc))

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
        """Write the trace; a failure (e.g. disk full) is logged and never ends the session."""
        if self._writer is None:
            return
        try:
            self._writer.write(trace)
        except Exception:
            log.exception("writing trace %s failed", trace.turn_id)

    async def _finish(self, trace: TurnTrace, metrics: bool) -> None:
        """Write the trace; for a turn that reached the agent, also send its metrics."""
        self._write(trace)
        if not metrics:
            return
        data = trace.to_dict()
        values, events = data.get("values", {}), data.get("events", {})
        event = {
            "type": "metrics",
            "turn_id": trace.turn_id,
            "metrics": derive_metrics(data),
            "backend": self._cfg.backend_label,
            "input": "text" if "text_injected" in events else "voice",
            "timeline": turn_timeline(data),
            "llm": {k: v for k, v in values.items() if k.startswith("llm_")},
            "tool": (
                {"name": values["tool_name"], "ok": values.get("tool_ok")}
                if "tool_name" in values else None
            ),
            "turn_class": turn_class(values, events),
            "excluded": excluded_flag(values),  # set: left out of the report's rows
        }
        try:
            await self._sink.send_event(event)
            await self._sink.send_event(self._vehicle_event())
        except Exception:  # a broken sink must not fail the (background) turn task
            log.exception("sending metrics failed")

    def _vehicle_event(self) -> dict:
        """The vehicle after the turn and, during a trip, where it is and when it arrives."""
        vehicle, trip = self._deps.vehicle, self._deps.trip
        info = None
        if vehicle.destination is not None and trip is not None:
            progress = trip.read(vehicle, "trip_progress")
            eta = trip.read(vehicle, "trip_eta")
            if progress.ok and eta.ok:
                info = {**(progress.data or {}), **(eta.data or {})}
        return {"type": "vehicle_state", "state": asdict(vehicle), "trip": info}
