"""The columns of a session's `metrics.csv`: a catalogue of named columns, each computed from one
turn's trace; `configs/session_metrics.yaml` picks and orders them."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import yaml

from ova.trace import TIMELINE_EVENTS, derive_metrics, excluded_flag, turn_class, turn_timeline

_METRIC_KEYS = (
    "eot_delay_ms",
    "asr_final_ms",
    "asr_first_partial_ms",
    "llm_ttft_ms",
    "say_first_char_ms",
    "tool_ms",
    "splitter_wait_ms",
    "tts_first_audio_ms",
    "ttfa_ms",
    "v2v_ms",
    "orchestration_ms",
)


@dataclass(frozen=True)
class Column:
    text: bool  # carries words (heard, typed, spoken, generated): blank unless Record is on
    get: Callable[[dict, dict], object]  # (trace dict, the turn's extras) -> the cell


def _values(trace: dict) -> dict:
    return trace.get("values", {})


def _value(key: str) -> Callable[[dict, dict], object]:
    return lambda trace, extras: _values(trace).get(key, "")


def _json(data: object) -> object:
    return "" if data in (None, "") else json.dumps(data, ensure_ascii=False)


def _pending(trace: dict) -> dict:
    return _values(trace).get("pending_call") or {}


def _in_scope(trace: dict, extras: dict) -> object:
    values = _values(trace)
    return not (values.get("in_scope") is False or values.get("refusal") == "out_of_scope")


def _metric(key: str) -> Callable[[dict, dict], object]:
    return lambda trace, extras: derive_metrics(trace).get(key, "")


def _timeline(event: str) -> Callable[[dict, dict], object]:
    return lambda trace, extras: turn_timeline(trace).get(event, "")


CATALOGUE: dict[str, Column] = {
    # Identity and labels
    "turn_id": Column(False, lambda t, e: t.get("turn_id", "")),
    "time": Column(False, lambda t, e: e.get("time", "")),
    "input": Column(False, lambda t, e: "text" if "text_injected" in t.get("events", {}) else "voice"),
    "turn_class": Column(False, lambda t, e: turn_class(_values(t), t.get("events", {}))),
    "excluded": Column(False, lambda t, e: excluded_flag(_values(t)) or ""),
    # Decision
    "rules_hit": Column(False, _value("fence_rule")),
    "refusal": Column(False, _value("refusal")),
    "in_scope": Column(False, _in_scope),
    "call_name": Column(False, lambda t, e: _values(t).get("tool_name") or _pending(t).get("name", "")),
    "call_args": Column(
        True, lambda t, e: _json(_values(t).get("tool_args") or _pending(t).get("arguments"))
    ),
    "tool_ok": Column(False, _value("tool_ok")),
    "tool_result": Column(True, lambda t, e: _json(e.get("tool_result"))),
    "gated": Column(False, lambda t, e: "pending_call" in _values(t)),
    "answer": Column(False, lambda t, e: _values(t).get("confirmation", "")),
    "remember": Column(True, _value("remember")),
    # Words
    "user_text": Column(True, lambda t, e: _values(t).get("typed_text") or _values(t).get("transcript") or ""),
    "reply_text": Column(True, _value("spoken_text")),
    # Model numbers
    "llm_passes": Column(False, _value("llm_passes")),
    "prompt_tokens": Column(False, _value("llm_prompt_tokens")),
    "gen_tokens": Column(False, _value("llm_gen_tokens")),
    "decode_tps": Column(False, _value("llm_decode_tps")),
    "pass2_gen_tokens": Column(False, _value("llm_pass2_gen_tokens")),
    "pass2_decode_tps": Column(False, _value("llm_pass2_decode_tps")),
    # Latencies and timeline points
    **{key: Column(False, _metric(key)) for key in _METRIC_KEYS},
    **{f"tl_{event}": Column(False, _timeline(event)) for event in TIMELINE_EVENTS},
}


def load_columns(path: Path) -> list[str]:
    """The ordered column names of `{"columns": [...]}`; a name outside the catalogue (or a repeated
    one) is an error naming all of them."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    columns = data.get("columns") if isinstance(data, dict) else None
    if not isinstance(columns, list) or not all(isinstance(c, str) for c in columns):
        raise ValueError(f"{path}: expected `columns:` followed by a list of column names")
    unknown = [c for c in columns if c not in CATALOGUE]
    if unknown:
        raise ValueError(f"{path}: unknown column(s) {', '.join(unknown)}; known: {', '.join(CATALOGUE)}")
    repeated = sorted({c for c in columns if columns.count(c) > 1})
    if repeated:
        raise ValueError(f"{path}: repeated column(s) {', '.join(repeated)}")
    return columns


def csv_row(trace: dict, extras: dict, columns: list[str], record: bool) -> list:
    """One CSV row for a trace dict; text columns are empty unless `record` is on."""
    row = []
    for name in columns:
        column = CATALOGUE[name]
        row.append("" if column.text and not record else column.get(trace, extras))
    return row
