"""The session recorder: one folder per connection with `events.jsonl` (every event sent to the client
and every control message received), `metrics.csv` (one row per finished turn) and, while Record is on,
`transcript.md`.

Words (heard, typed, spoken, generated) reach the disk only while Record is on: with it off, the events
log and the forwarded trace carry blanks plus lengths. A write failure is logged once per file and
never ends the session (as for traces in `Session._write`).

`events.jsonl` gets one line per event, every `llm_delta` included, on the event loop: it stays open
for the whole session (each line flushed, so the file is readable as it grows) instead of being
opened for every event. `close()` closes it when the connection ends.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import IO, Any

import numpy as np

from ova.pipeline.turn import AudioSink
from ova.server.session_metrics import csv_row
from ova.trace import TraceWriter, TurnTrace, excluded_flag

log = logging.getLogger(__name__)

# Event or control-message type -> the field that carries words.
_TEXT_FIELDS = {
    "partial": "text",
    "transcript": "text",
    "say": "text",
    "sentence": "text",
    "llm_delta": "text",
    "disclosure": "text",
    "memory_saved": "fact",
    "text": "text",  # control message: a typed turn
}
# Trace values holding what someone said (or the model wrote), blanked from a forwarded trace.
_TRACE_WORDS = ("transcript", "typed_text", "spoken_text", "remember")

EVENTS, METRICS, TRANSCRIPT = "events.jsonl", "metrics.csv", "transcript.md"


def _blank(data: Any) -> Any:
    """`data` with every string (also inside dicts and lists) replaced by an empty one."""
    if isinstance(data, str):
        return ""
    if isinstance(data, dict):
        return {k: _blank(v) for k, v in data.items()}
    if isinstance(data, list):
        return [_blank(v) for v in data]
    return data


def _blank_keys(data: dict, keys: tuple[str, ...]) -> dict:
    """A copy of `data` with the string values under `keys` blanked (None and other values kept)."""
    return {k: "" if k in keys and isinstance(v, str) else v for k, v in data.items()}


def redact(event: dict) -> dict:
    """A copy of `event` without words: text blanked (its length kept as `<field>_chars`), string
    arguments and results blanked; names, numbers and everything else kept."""
    out = dict(event)
    kind = event.get("type")
    field = _TEXT_FIELDS.get(kind)
    if field is not None and isinstance(event.get(field), str):
        out[field] = ""
        out[f"{field}_chars"] = len(event[field])
    if kind == "context" and isinstance(event.get("facts"), list):
        out["facts"] = _blank(event["facts"])
    if kind in ("tool_call", "pending_call") and "arguments" in event:
        out["arguments"] = _blank(event["arguments"])
    if kind == "tool_call" and "result" in event:
        out["result"] = _blank(event["result"])
    if kind == "vehicle_state":
        if isinstance(event.get("state"), dict):  # free strings the user said: places, tracks, contacts
            out["state"] = _blank_keys(event["state"], ("destination", "media_query", "active_call"))
        if isinstance(event.get("trip"), dict):
            out["trip"] = _blank_keys(event["trip"], ("destination", "to"))
    if kind == "trip":  # `from` is always a route place or null; `to` can be what the user said
        out = _blank_keys(out, ("to",))
    if kind == "answer" and isinstance(event.get("call"), dict):
        call = dict(event["call"])
        if "arguments" in call:
            call["arguments"] = _blank(call["arguments"])
        out["call"] = call
    return out


class _RecordingSink:
    """The client's sink with every event also logged (and tool results remembered for the CSV)."""

    def __init__(self, recorder: SessionRecorder, inner: AudioSink) -> None:
        self._recorder, self._inner = recorder, inner

    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        await self._inner.send_audio(samples, sample_rate)

    async def send_event(self, event: dict) -> None:
        self._recorder._log_event("out", event)
        await self._inner.send_event(event)

    def __getattr__(self, name: str) -> Any:  # anything else the connection's sink offers
        return getattr(self._inner, name)


class SessionRecorder:
    def __init__(
        self,
        root: Path,
        columns: list[str],
        record: bool,
        trace_writer: TraceWriter | None,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.record = record
        self._columns, self._writer, self._now = list(columns), trace_writer, now
        self._failed: set[str] = set()  # files whose write failure has been logged
        self._tool_results: dict[str, Any] = {}  # turn_id -> result of its tool_call event
        self._md_started = False
        self._events: IO[str] | None = None  # events.jsonl, open from the first event to close()
        self._closed = False
        self.folder = self._make_folder(Path(root))
        if record:
            self._append_transcript("")

    def _make_folder(self, root: Path) -> Path:
        """`<root>/<YYYYMMDD-HHMMSS>`, or `…-2`, `…-3` when that second is taken."""
        base = self._now().strftime("%Y%m%d-%H%M%S")
        n = 1
        while True:
            folder = root / (base if n == 1 else f"{base}-{n}")
            try:
                folder.mkdir(parents=True)
                return folder
            except FileExistsError:
                if folder.is_dir() and n < 1000:
                    n += 1
                    continue
                log.exception("creating session folder %s failed", folder)
                return folder
            except OSError:
                log.exception("creating session folder %s failed", folder)
                return folder

    # --- public -------------------------------------------------------------------------------

    def set_record(self, on: bool) -> None:
        if on == self.record:
            return
        self.record = on
        self._append_transcript(f"_Recording {'resumed' if on else 'paused'} at {self._clock()}._\n\n")

    def wrap(self, sink: AudioSink) -> AudioSink:
        return _RecordingSink(self, sink)

    def log_control(self, msg: dict) -> None:
        """Log a control message received from the client."""
        self._log_event("in", msg)

    def close(self) -> None:
        """Close `events.jsonl` (the connection ended); safe to call twice. An event logged after
        this still reaches the file (opened for that line only)."""
        self._closed = True
        self._drop_events()

    def write(self, trace: TurnTrace) -> None:
        """TraceWriter-compatible: the turn's CSV row and (Record on) transcript block, and the trace
        forwarded to the trace writer, with its words blanked while Record is off."""
        record = self.record
        data = trace.to_dict()
        extras = {
            "time": self._now().isoformat(timespec="seconds"),
            "tool_result": self._tool_results.pop(trace.turn_id, None),
        }
        self._write_csv(csv_row(data, extras, self._columns, record))
        if record:
            self._append_transcript(self._block(data, extras["tool_result"]))
        if self._writer is not None:
            try:
                self._writer.write(self._copy(trace, record))
            except Exception:
                log.exception("writing trace %s failed", trace.turn_id)

    # --- files --------------------------------------------------------------------------------

    def _clock(self) -> str:
        return self._now().strftime("%H:%M:%S")

    def _first_failure(self, name: str) -> bool:
        """True the first time a file fails: it is logged then, and later failures stay quiet."""
        first = name not in self._failed
        self._failed.add(name)
        return first

    def _log_event(self, direction: str, event: dict) -> None:
        try:
            if direction == "out" and event.get("type") == "tool_call" and "turn_id" in event:
                self._tool_results[event["turn_id"]] = event.get("result")
            shown = event if self.record else redact(event)
            line = {"t": self._now().isoformat(timespec="milliseconds"), "dir": direction, "event": shown}
            text = json.dumps(line, ensure_ascii=False, default=str) + "\n"
            if self._closed:
                with (self.folder / EVENTS).open("a", encoding="utf-8") as f:
                    f.write(text)
                return
            if self._events is None:
                self._events = (self.folder / EVENTS).open("a", encoding="utf-8")
            self._events.write(text)
            self._events.flush()
        except Exception:
            if self._first_failure(EVENTS):
                log.exception("writing %s of session %s failed (not logged again)", EVENTS, self.folder.name)
            self._drop_events()  # a broken handle is reopened for the next event

    def _drop_events(self) -> None:
        """Close the open `events.jsonl` handle, if any; a failure counts as one of the file's
        failures (logged once, never raised)."""
        events, self._events = self._events, None
        if events is None:
            return
        try:
            events.close()
        except OSError:
            if self._first_failure(EVENTS):
                log.exception("closing %s of session %s failed (not logged again)", EVENTS, self.folder.name)

    def _write_csv(self, row: list) -> None:
        try:
            path = self.folder / METRICS
            new = not path.exists()
            with path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                if new:
                    writer.writerow(self._columns)
                writer.writerow(row)
        except Exception:
            if self._first_failure(METRICS):
                log.exception("writing %s of session %s failed (not logged again)", METRICS, self.folder.name)

    def _append_transcript(self, text: str) -> None:
        try:
            if not self._md_started:
                text = f"# Session {self.folder.name}\n\n{text}"
            with (self.folder / TRANSCRIPT).open("a", encoding="utf-8", newline="\n") as f:
                f.write(text)
            self._md_started = True
        except Exception:
            if self._first_failure(TRANSCRIPT):
                log.exception("writing %s of session %s failed (not logged again)", TRANSCRIPT, self.folder.name)

    # --- content ------------------------------------------------------------------------------

    @staticmethod
    def _copy(trace: TurnTrace, record: bool) -> TurnTrace:
        """A copy of `trace`; with Record off its words are blanked (the original is not changed)."""
        out = TurnTrace(trace.turn_id, trace.config_id, trace.mode)
        out.events = dict(trace.events)
        out.values = copy.deepcopy(trace.values)
        if not record:
            for key in _TRACE_WORDS:
                if key in out.values:
                    out.values[key] = _blank(out.values[key])
            if "tool_args" in out.values:
                out.values["tool_args"] = _blank(out.values["tool_args"])
            for key in ("pending_call", "dropped_call", "rejected_call"):
                held = out.values.get(key)
                if isinstance(held, dict) and "arguments" in held:
                    out.values[key] = {**held, "arguments": _blank(held["arguments"])}
        return out

    def _block(self, data: dict, result: Any) -> str:
        values = data.get("values", {})
        typed = values.get("typed_text")
        heard = f'- Typed: "{typed}"' if typed else f'- Heard: "{values.get("transcript", "")}"'
        refusal = values.get("refusal")
        rule = values.get("fence_rule")
        # the call the model chose: run, held for a yes, or rejected before holding (unknown contact)
        chosen = values.get("pending_call") or values.get("rejected_call") or {}
        name = values.get("tool_name") or chosen.get("name")
        args = values.get("tool_args") if values.get("tool_name") else chosen.get("arguments")
        if values.get("in_scope") is False or refusal == "out_of_scope":
            decision = "out of scope"
        elif name:
            decision = f"in scope; call `{name}` {json.dumps(args, ensure_ascii=False)}"
        else:
            decision = "in scope; no call"
        lines = [
            f"## {self._clock()} — turn {data['turn_id']}",
            heard,
            f"- Rules: blocked by `{rule}` ({refusal})" if rule else "- Rules: passed",
            f"- Decision: {decision}",
            f"- Action: {self._action(values, result)}",
        ]
        dropped = values.get("dropped_call")
        if values.get("confirmation") == "dropped" and isinstance(dropped, dict):
            shown = ", ".join(
                f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in (dropped.get("arguments") or {}).items()
            )
            lines.append(f"- Held call dropped (no yes heard): {dropped.get('name')}({shown})")
        lines.append(f'- Asid said: "{values.get("spoken_text", "")}"')
        flags = []
        if values.get("barged_in") or values.get("barge_in_playback"):
            flags.append("interrupted")
        if (excluded := excluded_flag(values)) is not None:
            flags.append(f"excluded ({excluded})")
        if flags:
            lines.append(f"- Flags: {', '.join(flags)}")
        return "\n".join(lines) + "\n\n"

    @staticmethod
    def _action(values: dict, result: Any) -> str:
        confirmation = values.get("confirmation")
        if confirmation == "cancelled":
            return "answered no by code, cancelled"
        prefix = "answered yes by code, " if confirmation == "confirmed" else ""
        if "tool_name" in values:
            if values.get("tool_ok"):
                shown = "" if result is None else f", result {json.dumps(result, ensure_ascii=False)}"
                return f"{prefix}ran, ok{shown}"
            return f"{prefix}failed: {values.get('tool_error', 'unknown error')}"
        if "pending_call" in values:
            return "held for a yes"
        if "tool_error" in values:
            return f"failed: {values['tool_error']}"
        return "none"
