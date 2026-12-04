"""Markdown latency report from benchmark traces: one table per config_id x mode."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ova.trace import derive_metrics

# Per-turn latency rows (ms, from `derive_metrics`), in pipeline order.
LATENCY_ROWS = (
    "asr_first_partial_ms",
    "asr_final_ms",
    "llm_ttft_ms",
    "say_first_char_ms",
    "splitter_wait_ms",
    "tts_first_audio_ms",
    "ttfa_ms",
    "v2v_ms",
    "eot_delay_ms",
    "orchestration_ms",
)
VALUE_ROWS = ("llm_prompt_tokens",)  # from trace values, p50 and p95
P50_ONLY_ROWS = ("llm_decode_tps",)  # from trace values, p50 only
IDLE_SPLIT_MS = 2000  # R22
# Turns left out of every row (counted in the table's notes): no agent turn, or not a normal one.
EXCLUDED_FLAGS = (
    "no_turn",
    "error",
    "speak_error",
    "aborted_segment",
    "ignored_during_agent",
    "empty_transcript",
    "barged_in",
    "session_closed",
)

HEADER = """# Latency report

- percentiles: numpy linear interpolation (`numpy.percentile`, default method); one decimal.
- Times in ms; `llm_prompt_tokens` in tokens, `llm_decode_tps` in tokens/s (p50 only).
- n = turns that have the metric. Warm-up turns (`values.warmup`) are excluded.
- Excluded from every row and counted under each table: turns with any of
  {excluded}.
- `llm_prompt_tokens` = prompt tokens llama-server actually processed for the turn's first LLM
  request. llama-server's prompt cache reuses the prefix shared with the previous request, so the
  first request of a run processes the full prompt and later ones only the tokens after the shared
  prefix; TTFT moves with it.
- Turns where the latency filler ("One moment.") was spoken count for `ttfa_ms` (that line is the
  first audio) but not for `splitter_wait_ms` (the filler is not model text).
- Fenced turns (a scripted line, no LLM call) count for the TTS and TTFA rows only.
- `llm_idle_gap_ms` = time since the previous LLM request of the run finished. When both groups
  exist, each table gives the p50 `llm_ttft_ms` for gaps < {split} ms and >= {split} ms: an iGPU
  that idles for a few seconds can answer more slowly (clock ramp-up); this is reported, not
  hidden with a keep-warm request.
- Pacing between turns differs from a live conversation, so idle gaps here are shorter than live
  ones. Audio mode: the next user turn starts a fixed gap (run.json `audio_feed.gap_after_turn_s`)
  after the reply was generated, not after it would have played; a live idle gap is longer by the
  reply's playback time (`agent_audio_ms`, p50 under each audio table). Text mode: turns follow
  each other without a pause.
- Turn classes (confirmation, spec 2026-12-03): `answer` = a recognised yes / no to a proposed
  climate or call action (no LLM call, a scripted line); `proposal` = the turn that asked for the
  confirmation (its first audio is the scripted question); `model_text` = the first spoken line
  is the model's text; `scripted` = any other scripted first line (fences, tool error, filler).
  The main table mixes all classes; the class table splits ttfa / v2v by class.
- `request-to-action (system time)` = proposal ttfa + the answer's v2v (its ttfa in text mode),
  per confirmed action: it excludes the driver hearing the question and reacting.
- Runs with confirmation turns are not comparable with the M1 smoke numbers or the M2 dev check of
  2026-12-03 (climate and call actions then ran in one turn).
- `orchestration_ms` = our own glue between stages: from the final transcript (audio) or the
  injected text (text mode) to the LLM request, first sentence ready -> TTS start, and TTS output
  -> audio handed to the sink.
"""


def _read(path: Path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _run_info(path: Path) -> dict | None:
    run_json = Path(path).parent / "run.json"
    if not run_json.exists():
        return None
    try:
        return json.loads(run_json.read_text(encoding="utf-8"))
    except ValueError:
        return None


_SOURCE = "_source_file"  # set on each row by build_report; not part of the trace format
TurnClass = Literal["answer", "proposal", "model_text", "scripted"]
CLASSES: tuple[TurnClass, ...] = ("model_text", "proposal", "answer", "scripted")


def turn_class(values: dict, events: dict) -> TurnClass:
    if values.get("confirmation") in ("confirmed", "cancelled"):
        return "answer"
    if "pending_call" in values:
        return "proposal"
    if "llm_first_say_char" in events:
        return "model_text"
    return "scripted"


def _pct(values: list[float]) -> tuple[float, float]:
    p50, p95 = np.percentile(np.asarray(values, np.float64), [50, 95])
    return float(p50), float(p95)


def _stat(values: list[float], p95: bool = True) -> dict[str, Any]:
    """p50 / p95 / n of `values` (p95 None when not wanted or when there are no values)."""
    if not values:
        return {"p50": None, "p95": None, "n": 0}
    p50, p95v = _pct(values)
    return {"p50": p50, "p95": p95v if p95 else None, "n": len(values)}


def _f1(x: float | None) -> str:
    return "-" if x is None else f"{x:.1f}"


def _row(name: str, stat: dict[str, Any]) -> str:
    if not stat["n"]:
        return f"| {name} | - | - | 0 |"
    return f"| {name} | {_f1(stat['p50'])} | {_f1(stat['p95'])} | {stat['n']} |"


def _excluded(t: dict) -> str | None:
    v = t.get("values", {})
    return next((f for f in EXCLUDED_FLAGS if v.get(f)), None)


def _runs_line(runs: list[tuple[str, dict]]) -> list[str]:
    out = []
    for name, info in runs:
        parts = [f"repeats {info.get('repeats')}"]
        if info.get("cold_start_s") is not None:
            parts.append(f"cold start {info['cold_start_s']} s")
        rss = info.get("peak_rss_mb") or {}
        if rss:
            parts.append("peak RSS " + ", ".join(
                f"{k} {'n/a' if v is None else f'{v} MB'}" for k, v in rss.items()
            ))
        if not info.get("completed", True):
            parts.append("INCOMPLETE RUN")
        out.append(f"- Run `{name}`: " + "; ".join(parts) + ".")
    return out


def _measure(traces: list[dict]) -> tuple[list[dict], Counter, list[dict], list[dict], list[dict]]:
    """(turns without warm-up, excluded counts, measured turns, their metrics, their values)."""
    turns = [t for t in traces if not t.get("values", {}).get("warmup")]
    excluded = Counter(r for t in turns if (r := _excluded(t)))
    measured = [t for t in turns if _excluded(t) is None]
    return turns, excluded, measured, [derive_metrics(t) for t in measured], [t.get("values", {}) for t in measured]


def latency_stats(traces: list[dict], mode: str) -> dict[str, Any]:
    """The numbers of one latency table (one config x mode) as data; `_table` prints them."""
    turns, excluded, measured, metrics, vals = _measure(traces)
    rows: dict[str, dict[str, Any]] = {}
    for name in LATENCY_ROWS:
        if name == "splitter_wait_ms":  # R14: filler turns excluded
            xs = [m[name] for m, v in zip(metrics, vals) if name in m and not v.get("latency_filler")]
        else:
            xs = [m[name] for m in metrics if name in m]
        rows[name] = _stat(xs)
    for name in VALUE_ROWS:
        rows[name] = _stat([v[name] for v in vals if v.get(name) is not None])
    for name in P50_ONLY_ROWS:
        rows[name] = _stat([v[name] for v in vals if v.get(name) is not None], p95=False)
    classes, r2a = _class_data(measured, metrics, mode)
    return {
        "rows": rows,
        "classes": classes,
        "request_to_action": r2a,
        "turns": len(turns),
        "measured": len(measured),
        "excluded": dict(sorted(excluded.items())),
        "filler": sum(1 for v in vals if v.get("latency_filler")),
        "fenced": sum(1 for v in vals if v.get("fence_rule")),
        "silent": sum(1 for t in measured if "first_audio_out" not in t.get("events", {})),
    }


def _table(key: tuple[str, str], traces: list[dict], runs: list[tuple[str, dict]]) -> list[str]:
    config_id, mode = key
    labels = sorted({i.get("backend_label") for _, i in runs if i.get("backend_label")})
    title = f"## {config_id} - {mode}" + (f" ({', '.join(labels)})" if labels else "")
    _, _, _, metrics, vals = _measure(traces)  # for the notes below the tables
    s = latency_stats(traces, mode)

    lines = [title, "", *_runs_line(runs)]
    lines += ["", "| metric | p50 | p95 | n |", "|---|---:|---:|---:|"]
    lines += [_row(name, stat) for name, stat in s["rows"].items()]

    lines += _class_lines(s["classes"], s["request_to_action"])
    n = s["measured"]
    lines += [
        "",
        f"- Turns: {s['turns']} (measured {n}"
        + "".join(f"; {k}: {c}" for k, c in s["excluded"].items())
        + ").",
        (
            f"- latency filler: {s['filler']} of {n} measured turns; fenced turns: "
            f"{s['fenced']}; no spoken reply: {s['silent']} of {n} (no TTFA)."
        ),
    ]
    short, long_, gaps = [], [], []
    for m, v in zip(metrics, vals):
        gap = v.get("llm_idle_gap_ms")
        if gap is None or "llm_ttft_ms" not in m:
            continue
        gaps.append(gap)
        (short if gap < IDLE_SPLIT_MS else long_).append(m["llm_ttft_ms"])
    if gaps:
        p50, p95 = _pct(gaps)
        lines.append(
            f"- LLM idle gap before the request: p50 {p50:.1f} ms, p95 {p95:.1f} ms "
            f"(n={len(gaps)}; < {IDLE_SPLIT_MS} ms: {len(short)}, >= {IDLE_SPLIT_MS} ms: {len(long_)})."
        )
    if short and long_:
        lines.append(
            f"- llm_ttft_ms p50 by LLM idle gap: < {IDLE_SPLIT_MS} ms: "
            f"{_pct(short)[0]:.1f} ms (n={len(short)}); >= {IDLE_SPLIT_MS} ms: "
            f"{_pct(long_)[0]:.1f} ms (n={len(long_)})."
        )
    if mode == "audio":  # R23
        gaps_s = {i["audio_feed"].get("gap_after_turn_s") for _, i in runs if i.get("audio_feed")}
        gap = f"{gaps_s.pop()} s" if len(gaps_s) == 1 else "a fixed gap"
        audio_ms = [v["agent_audio_ms"] for v in vals if v.get("agent_audio_ms") is not None]
        size = (f"p50 {_pct(audio_ms)[0]:.1f} ms, p95 {_pct(audio_ms)[1]:.1f} ms (n={len(audio_ms)})"
                if audio_ms else "not recorded")
        lines.append(
            f"- Agent reply audio per turn (`agent_audio_ms`): {size}. The next user turn started "
            f"{gap} after the reply was generated, not after it would have played: in a live "
            "conversation the LLM idle gap is longer by about this much."
        )
    lags = [v["feed_max_lag_ms"] for v in vals if v.get("feed_max_lag_ms") is not None]
    if lags:
        p50, p95 = _pct(lags)
        lines.append(
            f"- Audio feed: worst frame lateness per turn p50 {p50:.1f} ms, p95 {p95:.1f} ms "
            "(adds to eot_delay_ms and v2v_ms)."
        )
    return lines


def _class_data(
    measured: list[dict], metrics: list[dict], mode: str
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """TTFA / v2v by turn class (classes present only) and request-to-action."""
    labels = [turn_class(t.get("values", {}), t.get("events", {})) for t in measured]
    classes: dict[str, dict[str, Any]] = {}
    for cls in CLASSES:
        ms = [m for m, c in zip(metrics, labels, strict=True) if c == cls]
        if ms:
            ttfa = _stat([m["ttfa_ms"] for m in ms if "ttfa_ms" in m])
            v2v = _stat([m["v2v_ms"] for m in ms if "v2v_ms" in m])
            classes[cls] = {"ttfa_p50": ttfa["p50"], "ttfa_p95": ttfa["p95"],
                            "v2v_p50": v2v["p50"], "v2v_p95": v2v["p95"], "n": len(ms)}
    proposals: dict[tuple, dict] = {}
    for t, m in zip(measured, metrics, strict=True):
        v = t.get("values", {})
        if "pending_call" in v:
            proposals[(t.get(_SOURCE), v.get("scenario"), v.get("repeat"), v.get("turn_index"))] = m
    r2a = []
    for t, m in zip(measured, metrics, strict=True):
        v = t.get("values", {})
        if v.get("confirmation") != "confirmed" or not isinstance(v.get("turn_index"), int):
            continue
        p = proposals.get((t.get(_SOURCE), v.get("scenario"), v.get("repeat"), v["turn_index"] - 1))
        answer = m.get("ttfa_ms") if mode == "text" else m.get("v2v_ms")  # audio: from the true speech end
        if p is not None and "ttfa_ms" in p and answer is not None:
            r2a.append(p["ttfa_ms"] + answer)
    return classes, _stat(r2a)


def _class_lines(classes: dict[str, dict[str, Any]], r2a: dict[str, Any]) -> list[str]:
    lines = ["", "| class | ttfa p50 | ttfa p95 | v2v p50 | v2v p95 | n |", "|---|---:|---:|---:|---:|---:|"]
    for cls, c in classes.items():
        cells = [_f1(c[k]) for k in ("ttfa_p50", "ttfa_p95", "v2v_p50", "v2v_p95")]
        lines.append(f"| {cls} | {' | '.join(cells)} | {c['n']} |")
    if r2a["n"]:
        line = (f"- request-to-action (system time): p50 {r2a['p50']:.1f} ms, "
                f"p95 {r2a['p95']:.1f} ms (n={r2a['n']})")
    else:
        line = "- request-to-action (system time): n=0"
    lines += ["", line + "; excludes the driver hearing the question and reacting."]
    return lines


def build_report(trace_files: list[Path]) -> str:
    groups: dict[tuple[str, str], list[dict]] = {}
    runs: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    for path in trace_files:
        rows = _read(path)
        info = _run_info(path)
        keys = {(t.get("config_id", "?"), t.get("mode", "?")) for t in rows}
        for t in rows:
            t[_SOURCE] = str(path)  # pairs (proposal, answer) never cross runs
            groups.setdefault((t.get("config_id", "?"), t.get("mode", "?")), []).append(t)
        for key in keys:
            if info is not None:
                runs.setdefault(key, []).append((Path(path).parent.name, info))
    lines = [HEADER.format(excluded=", ".join(f"`{f}`" for f in EXCLUDED_FLAGS), split=IDLE_SPLIT_MS)]
    for key in sorted(groups):
        lines += _table(key, groups[key], runs.get(key, []))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
