"""Benchmark runner: every scenario through a real `Session`, one trace per user turn.

One run = one config x one mode. `run_bench` starts llama-server (its launch-to-healthy time is
`cold_start_s`), loads the engines through `ova.runtime.Runtime`, runs one scenario as a warm-up
(traces tagged ``values.warmup = true``, left out of the report), then
``for repeat in range(repeats): for scenario in scenarios`` (R21: repeat-major, so consecutive LLM
prompts share only the system prompt in llama-server's cache). The warm-up scenario is the last
one, so the first measured scenario does not follow a run of itself (its first prompt would be a
near-complete cache hit, as with any scenario run twice in a row). Each scenario run gets a fresh
`Session` (fresh memory, vehicle and VAD) and a `NullSink`. The session's spoken AI disclosure
(`Session.start`) is not played: it is a fixed line, not a turn, and is not measured.

Modes:
- ``text``: each user line goes in through `Session.inject_text` (TTFA from the injection);
  turns follow each other without a pause.
- ``audio``: each turn's clip from `synth-user-turns` plus `TRAILING_SILENCE_S` of silence is fed
  in 20 ms frames on an absolute real-time schedule - frame k (0-based) is pushed at
  ``start + (k + 1) * 20 ms``, when its last sample has been "spoken", as a microphone would
  deliver it; lateness does not accumulate. The pacing runs in a worker thread (`time.sleep` is
  sub-millisecond on Windows, the event loop's timers are not: +-15 ms) and hands each frame to
  the event loop. The true speech end (``start + speech_end_s``) is passed with the frames from
  the one containing it on, so a VAD end-of-turn inside the utterance gets no true end. Then
  `Session.wait_idle` and a `TURN_GAP_S` pause. The next user turn starts when the agent's audio
  has been produced, not when it would have finished playing.

Trace values added per turn: ``warmup``, ``scenario``, ``repeat`` (null for the warm-up),
``turn_index``, ``user_text``, ``agent_audio_ms`` (agent audio produced in the turn),
``llm_idle_gap_ms`` (R22: from the end of the previous LLM request in this run to this turn's
``llm_request``; absent for the first and for turns without an LLM call), ``feed_max_lag_ms``
(audio mode: the latest frame push vs its schedule). A user turn that produced no agent turn (the
VAD never ended it) is written as a trace with ``no_turn = true``.

Scenario files (`ova.bench.scenarios`): `split` / `tags` select the scenarios run (``run.json``
``filter``); a scenario's ``initial_state`` is applied to its fresh `VehicleState`. Answered
traces also get ``split``, ``scenario_tags`` and ``vehicle_state`` (the simulator state after the
turn). A turn marked ``interrupt: true`` is cut at its first answer audio (the latency filler does
not count) with `Session.interrupt` (a simulated barge-in, in both modes): the sink holds that
audio as if still playing, so the cut lands while the turn runs (``interrupt_path = "turn"``) and
the turn is stored as interrupted; ``interrupt_missed = true`` when the turn ended without audio.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import AsyncExitStack
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ova.audio import FRAME_SAMPLES, SAMPLE_RATE, silence
from ova.bench.resources import ResourceSampler
from ova.bench.runinfo import (
    config_snapshot,
    git_info,
    host_info,
    llama_info,
    model_files,
    rel,
    sha256_file,
    software_info,
)
from ova.bench.scenarios import Scenario, filter_scenarios, load_scenarios
from ova.bench.synth_turns import UserTurnClip, load_user_turns
from ova.config import AppConfig, load_config
from ova.engines.llm import LLMDone, TextDelta
from ova.pipeline.decoder import Transcriber
from ova.pipeline.session import Session, VoiceActivity
from ova.pipeline.turn import AgentDeps, ChatLLM
from ova.trace import NS_PER_MS, TraceWriter, TurnTrace

log = logging.getLogger(__name__)

DepsFactory = Callable[[], tuple[AgentDeps, VoiceActivity, Transcriber]]
Mode = Literal["text", "audio"]

TRAILING_SILENCE_S = 1.5
TURN_GAP_S = 0.5
FRAME_NS = FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE  # 20 ms
RESOURCE_INTERVAL_MS = 100


class NullSink:
    """Discards the agent's audio and events, adding up the audio's duration. `run_agent_turn`
    marks ``first_audio_out`` as soon as `send_audio` returns - for this sink, the moment the
    first audio is handed over (nothing is played or sent anywhere)."""

    def __init__(self, filler_text: str | None = None) -> None:
        self.audio_s = 0.0
        # Set on the current turn's first answer audio (the latency filler does not count).
        self.first_audio = asyncio.Event()
        # `hold`: that first answer audio stays "playing" (send_audio does not return) until
        # `release()` - a simulated interruption then always lands while the turn is running.
        self.hold = False
        self._released = asyncio.Event()
        self._filler = filler_text
        self._last_say: str | None = None

    def next_turn(self, hold: bool = False) -> None:
        self.audio_s = 0.0
        self.first_audio.clear()
        self.hold = hold
        self._released.clear()
        self._last_say = None

    def release(self) -> None:
        self._released.set()

    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        self.audio_s += len(samples) / sample_rate
        if self._filler is not None and self._last_say == self._filler:
            return
        self.first_audio.set()
        if self.hold:
            await self._released.wait()

    async def send_event(self, event: dict) -> None:
        if event.get("type") == "say":
            self._last_say = event.get("text")


class _Collector:
    """Session trace writer that keeps traces until the runner has tagged them."""

    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []

    def write(self, trace: TurnTrace) -> None:
        self.traces.append(trace)

    def drain(self) -> list[TurnTrace]:
        out, self.traces = self.traces, []
        return out


class _LLMClock:
    """End times (perf_counter ns) of every LLM request in the run, for ``llm_idle_gap_ms``."""

    def __init__(self) -> None:
        self._ends: list[int] = []

    def wrap(self, llm: ChatLLM) -> ChatLLM:
        return _TimedLLM(llm, self._ends)

    def idle_gap_ms(self, request_ns: int) -> float | None:
        before = [t for t in self._ends if t <= request_ns]
        return (request_ns - max(before)) / NS_PER_MS if before else None


class _TimedLLM:
    def __init__(self, llm: ChatLLM, ends: list[int]) -> None:
        self._llm, self._ends = llm, ends

    async def stream(
        self, messages: list[dict], grammar: str
    ) -> AsyncGenerator[TextDelta | LLMDone, None]:
        inner = self._llm.stream(messages, grammar)
        try:
            async for event in inner:
                yield event
        finally:
            await inner.aclose()
            self._ends.append(time.perf_counter_ns())


class _Bench:
    def __init__(
        self,
        cfg: AppConfig,
        mode: Mode,
        deps_factory: DepsFactory,
        writer: TraceWriter,
        clips: dict[tuple[str, int], UserTurnClip] | None,
    ) -> None:
        self.cfg, self.mode, self.factory = cfg, mode, deps_factory
        self.writer, self.clips = writer, clips
        self.clock = _LLMClock()
        # user turns (warm-up / measured), user turns without an agent turn, trace lines written
        self.counts = {"warmup": 0, "measured": 0, "no_turn": 0, "traces": 0}

    async def scenario(self, s: Scenario, warmup: bool, repeat: int | None) -> None:
        log.info("%s: scenario %s", "warm-up" if warmup else f"repeat {repeat}", s.id)
        deps, vad, asr = self.factory()
        deps.llm = self.clock.wrap(deps.llm)
        sink, collector = NullSink(deps.fences.line("latency")), _Collector()
        session = Session(deps, vad, asr, self.cfg, sink, collector, mode=self.mode)
        for key, value in s.initial_state.items():
            setattr(deps.vehicle, key, value)
        tags: dict[str, Any] = {
            "warmup": warmup, "scenario": s.id, "repeat": repeat, "split": s.split,
            "scenario_tags": list(s.tags),
        }  # fmt: skip
        try:
            for i, turn in enumerate(s.turns):
                text = turn.user
                sink.next_turn(hold=turn.interrupt)
                tags.update(turn_index=i, user_text=text)
                lag_ms = None
                if self.mode == "text":
                    task = asyncio.create_task(session.inject_text(text))
                else:
                    assert self.clips is not None
                    lag_ms = await self._feed(session, self.clips[(s.id, i)])
                    task = asyncio.create_task(session.wait_idle())
                extra = await self._maybe_interrupt(session, sink, task) if turn.interrupt else {}
                await task
                if self.mode == "audio":
                    await session.wait_idle()
                extra["vehicle_state"] = asdict(deps.vehicle)
                self._record(collector.drain(), tags, lag_ms, sink.audio_s, extra=extra)
                if self.mode == "audio" and TURN_GAP_S:
                    await asyncio.sleep(TURN_GAP_S)
        finally:
            try:
                await session.close()
                leftover = collector.drain()  # e.g. a turn cancelled by an interrupted run
                if leftover:
                    self._record(leftover, tags, None, sink.audio_s, require_turn=False)
            finally:
                deps.memory.close()

    @staticmethod
    async def _maybe_interrupt(session: Session, sink: NullSink, turn: asyncio.Task) -> dict:
        """Cut the agent's reply at its first answer audio (a simulated barge-in), if that audio
        comes before the turn ends; otherwise the interruption is recorded as missed. The sink holds
        that audio until the cut, so the cut always finds the turn running."""
        audio = asyncio.create_task(sink.first_audio.wait())
        try:
            await asyncio.wait({turn, audio}, return_when=asyncio.FIRST_COMPLETED)
            if not sink.first_audio.is_set():
                return {"interrupt_missed": True}
            path = await session.interrupt()
            return {"interrupted_by_runner": True, "interrupt_path": path}
        finally:
            audio.cancel()
            sink.release()

    async def _feed(self, session: Session, clip: UserTurnClip) -> float:
        """Push the clip + trailing silence in real time; returns the worst push lateness (ms)."""
        audio = np.concatenate([clip.samples, silence(TRAILING_SILENCE_S)]).astype(np.float32)
        n = len(audio) // FRAME_SAMPLES
        frames = audio[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES)
        loop = asyncio.get_running_loop()
        stop = threading.Event()
        worst = [0]

        async def push(k: int, due: int, true_end: int) -> None:
            worst[0] = max(worst[0], time.perf_counter_ns() - due)
            await session.push_audio(frames[k], SAMPLE_RATE, true_end if due >= true_end else None)

        def pace() -> None:
            start = time.perf_counter_ns()
            true_end = start + round(clip.speech_end_s * 1e9)
            for k in range(n):
                due = start + (k + 1) * FRAME_NS
                while (delay := due - time.perf_counter_ns()) > 0:
                    time.sleep(delay / 1e9)
                if stop.is_set():
                    return
                asyncio.run_coroutine_threadsafe(push(k, due, true_end), loop).result()

        try:
            await asyncio.to_thread(pace)
        finally:
            stop.set()
        return round(worst[0] / NS_PER_MS, 2)

    def _record(
        self,
        traces: list[TurnTrace],
        tags: dict[str, Any],
        lag_ms: float | None,
        audio_s: float,
        require_turn: bool = True,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Tag and write one user turn's traces; `extra` goes on the answered trace(s) only."""
        answered = [
            t for t in traces
            if not t.values.get("aborted_segment") and not t.values.get("ignored_during_agent")
        ]  # fmt: skip
        if require_turn and not answered:
            missing = TurnTrace(
                f"{tags['scenario']}-r{tags['repeat']}-t{tags['turn_index']}-missing",
                self.cfg.config_id,
                self.mode,
            )
            missing.set("no_turn", True)
            log.warning("no agent turn for %s turn %d", tags["scenario"], tags["turn_index"])
            traces.append(missing)
            self.counts["no_turn"] += 1
        for t in traces:
            for key, value in tags.items():
                t.set(key, value)
            if "llm_request" in t.events:
                gap = self.clock.idle_gap_ms(t.events["llm_request"])
                if gap is not None:
                    t.set("llm_idle_gap_ms", round(gap, 1))
            if lag_ms is not None:
                t.set("feed_max_lag_ms", lag_ms)
            if t in answered:
                t.set("agent_audio_ms", round(audio_s * 1000))
                for key, value in (extra or {}).items():
                    t.set(key, value)
            self.writer.write(t)
            self.counts["traces"] += 1
        if require_turn:
            self.counts["warmup" if tags["warmup"] else "measured"] += 1


def _clip_provenance(turns_dir: Path, clips: dict[tuple[str, int], UserTurnClip]) -> tuple:
    """Per clip: scenario, turn, text, speaker, speech end and the WAV's sha256."""
    unavailable: dict[str, str] = {}
    rows = []
    for i, ((sid, n), clip) in enumerate(clips.items()):
        rows.append({
            "scenario": sid,
            "turn": n,
            "text": clip.text,
            "speaker_id": clip.speaker_id,
            "speech_end_s": clip.speech_end_s,
            "wav_sha256": clip.wav_sha256,
        })  # fmt: skip
        if clip.speaker_id is None:
            unavailable[f"user_turns.clips.{i}.speaker_id"] = f"{sid}/{n}.json has no speaker_id"
    return {"dir": rel(turns_dir), "clips": rows}, unavailable


def _merge(info: dict[str, Any], unavailable: dict[str, str], key: str, part: tuple) -> None:
    values, missing = part
    info[key] = values
    unavailable.update(missing)


async def run_bench(
    cfg_path: Path,
    scenarios_path: Path,
    mode: Mode,
    repeats: int,
    out_dir: Path,
    *,
    user_turns_dir: Path | None = None,
    deps_factory: DepsFactory | None = None,
    split: str | None = None,
    tags: list[str] | None = None,
) -> Path:
    """Run the benchmark; returns the path of the run's ``traces.jsonl`` (``run.json`` sits next
    to it, in ``<out_dir>/<config_id>-<mode>-<timestamp>/``). `deps_factory` replaces the real
    engines and llama-server (tests); production uses `Runtime.session_deps`."""
    if mode not in ("text", "audio"):
        raise ValueError(f"mode must be 'text' or 'audio', not {mode!r}")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    cfg = load_config(cfg_path)
    if cfg.trip_live:
        raise ValueError("benchmark configs need trip_live: false")
    if cfg.confirm_navigation:
        raise ValueError("benchmark configs need confirm_navigation: false")
    scenarios = filter_scenarios(load_scenarios(scenarios_path), split, tags)
    if not scenarios:
        raise ValueError(f"{scenarios_path}: no scenario matches split={split!r} tags={tags!r}")
    if split == "test":
        log.warning("running the TEST split: report its numbers, do not tune on them")
    clips = None
    if mode == "audio":
        user_turns_dir = Path(user_turns_dir or Path("data/user_turns") / Path(scenarios_path).stem)
        clips = load_user_turns(user_turns_dir, scenarios)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(out_dir) / f"{cfg.config_id}-{mode}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    traces_path = run_dir / "traces.jsonl"
    unavailable: dict[str, str] = {}
    info: dict[str, Any] = {
        "config_id": cfg.config_id,
        "backend_label": cfg.backend_label,
        "mode": mode,
        "repeats": repeats,
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "finished": None,
        "completed": False,
        "config_file": rel(cfg_path),
        "scenarios_file": rel(scenarios_path),
        # The files the run is scored against: a later scorer re-scores only if both still match.
        "inputs": {
            "scenarios": {"path": rel(scenarios_path), "sha256": sha256_file(scenarios_path)},
            "fences": {"path": rel(cfg.fences_path), "sha256": sha256_file(cfg.fences_path)},
        },
        "scenario_ids": [s.id for s in scenarios],
        "filter": {"split": split or "any", "tags": list(tags or [])},
        "warmup_scenario": scenarios[-1].id,
        "disclosure_played": False,
        "cold_start_s": None,
        "engines_load_s": None,
        "peak_rss_mb": None,
        "resource_sampling": f"psutil RSS (working set on Windows) every {RESOURCE_INTERVAL_MS} ms; "
        "GPU memory mapped by the driver may not be included",
        "config": config_snapshot(cfg),
    }
    if clips is not None:  # audio mode: what defines eot_delay_ms and v2v_ms
        info["audio_feed"] = {
            "frame_ms": FRAME_NS // 1_000_000,
            "trailing_silence_s": TRAILING_SILENCE_S,
            "gap_after_turn_s": TURN_GAP_S,
            "schedule": "absolute: frame k pushed at start + (k+1) * 20 ms (thread-paced)",
        }
        _merge(info, unavailable, "user_turns", _clip_provenance(user_turns_dir, clips))
    _merge(info, unavailable, "git", git_info())
    _merge(info, unavailable, "software", software_info())
    _merge(info, unavailable, "host", host_info())
    _merge(info, unavailable, "model_files", model_files(cfg))

    bench: _Bench | None = None

    def write_run_json() -> None:
        info["finished"] = datetime.now().astimezone().isoformat(timespec="seconds")
        info["turns"] = bench.counts if bench is not None else None
        if bench is None:
            unavailable["turns"] = "the run failed before the first scenario"
        if info["peak_rss_mb"] is None:
            unavailable.setdefault(
                "peak_rss_mb", "the run failed before resource sampling started"
            )
        info["unavailable"] = unavailable
        (run_dir / "run.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    async def stop_sampler(sampler: ResourceSampler) -> None:
        try:
            info["peak_rss_mb"] = await sampler.stop()
        except Exception as exc:
            unavailable["peak_rss_mb"] = f"the resource sampler failed to stop: {exc!r}"
            raise
        for name, mb in info["peak_rss_mb"].items():
            if mb is None:
                unavailable[f"peak_rss_mb.{name}"] = "process never sampled (exited or denied)"

    # Cleanup unwinds in reverse order of registration - stop the sampler, close the runtime,
    # stop llama-server, write run.json - and every step runs even if an earlier one raised.
    async with AsyncExitStack() as cleanup:
        cleanup.callback(write_run_json)
        command = None
        llama = None
        if deps_factory is None:
            from ova.engines.llm import LlamaServer
            from ova.runtime import Runtime

            llama = LlamaServer(cfg.llm)
            command = llama.command()
            log.info("starting llama-server: %s", " ".join(command))
            cleanup.callback(llama.stop)
            info["cold_start_s"] = round(await asyncio.to_thread(llama.start), 3)
            info["llama_server_log"] = rel(llama.log_path) if llama.log_path else None
            t0 = time.perf_counter()
            runtime = Runtime(cfg)
            cleanup.push_async_callback(runtime.aclose)
            info["engines_load_s"] = round(time.perf_counter() - t0, 3)
            deps_factory = runtime.session_deps
        else:
            unavailable["cold_start_s"] = "no llama-server: deps_factory override (tests)"
            unavailable["engines_load_s"] = "no engines loaded: deps_factory override (tests)"
        _merge(info, unavailable, "llama_cpp", llama_info(cfg, command))

        pids = {"ova": os.getpid()}
        if llama is not None:
            pids["llama-server"] = llama.pid
        sampler = ResourceSampler(pids, RESOURCE_INTERVAL_MS)
        await sampler.start()
        cleanup.push_async_callback(stop_sampler, sampler)

        bench = _Bench(cfg, mode, deps_factory, TraceWriter(traces_path), clips)
        await bench.scenario(scenarios[-1], warmup=True, repeat=None)
        for r in range(repeats):  # R21: repeat-major
            for s in scenarios:
                await bench.scenario(s, warmup=False, repeat=r)
        info["completed"] = True
    return traces_path
