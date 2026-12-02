"""Per-turn event traces (perf_counter_ns timestamps) and derived latency metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

NS_PER_MS = 1_000_000


class TurnTrace:
    """Collects named timestamps (ns) and free-form values for one conversational turn."""

    def __init__(self, turn_id: str, config_id: str, mode: str) -> None:
        self.turn_id = turn_id
        self.config_id = config_id
        self.mode = mode
        self.events: dict[str, int] = {}
        self.values: dict[str, Any] = {}

    def mark(self, event: str, t_ns: int | None = None) -> None:
        """Record an event once; later marks of the same event are ignored."""
        if event in self.events:
            return
        self.events[event] = time.perf_counter_ns() if t_ns is None else t_ns

    def set(self, key: str, value: Any) -> None:
        self.values[key] = value

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "config_id": self.config_id,
            "mode": self.mode,
            "events": dict(self.events),
            "values": dict(self.values),
        }


class TraceWriter:
    """Appends one JSON line per trace to a JSONL file."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def write(self, trace: TurnTrace) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace.to_dict()) + "\n")


def derive_metrics(trace: dict) -> dict[str, float]:
    """Latency metrics in milliseconds; only metrics whose events all exist are returned."""
    ev: dict[str, int] = trace.get("events", {})
    out: dict[str, float] = {}

    def span(name: str, start: str, end: str) -> int | None:
        if start in ev and end in ev:
            out[name] = (ev[end] - ev[start]) / NS_PER_MS
            return ev[end] - ev[start]
        return None

    span("eot_delay_ms", "user_speech_end_true", "vad_end_of_turn")
    span("asr_final_ms", "vad_end_of_turn", "asr_final")
    span("asr_first_partial_ms", "user_speech_start", "asr_first_partial")
    span("llm_ttft_ms", "llm_request", "llm_first_token")
    span("say_first_char_ms", "llm_request", "llm_first_say_char")
    span("tool_ms", "tool_start", "tool_done")
    span("splitter_wait_ms", "llm_first_say_char", "first_sentence_ready")
    span("tts_first_audio_ms", "tts_start", "tts_first_audio")

    origin = "vad_end_of_turn" if "vad_end_of_turn" in ev else "text_injected"
    span("ttfa_ms", origin, "first_audio_out")
    span("v2v_ms", "user_speech_end_true", "first_audio_out")

    # Orchestration: time spent in our own glue between stages, not in a model. Before the LLM
    # request (fences pre-check, memory context with its /tokenize calls, prompt building) it is
    # counted from the final transcript (audio) or from the injected text (text mode), never both.
    glue_start = "asr_final" if "asr_final" in ev else "text_injected"
    deltas = (
        _delta(ev, glue_start, "llm_request"),
        _delta(ev, "first_sentence_ready", "tts_start"),
        _delta(ev, "tts_first_audio", "first_audio_out"),
    )
    parts = [d for d in deltas if d is not None]
    if parts:
        out["orchestration_ms"] = sum(parts) / NS_PER_MS
    return out


def _delta(ev: dict[str, int], start: str, end: str) -> int | None:
    return ev[end] - ev[start] if start in ev and end in ev else None
