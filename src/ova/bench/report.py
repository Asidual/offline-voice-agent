"""Markdown latency report from benchmark traces: one table per config_id x mode."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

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


def _pct(values: list[float]) -> tuple[float, float]:
    p50, p95 = np.percentile(np.asarray(values, np.float64), [50, 95])
    return float(p50), float(p95)


def _row(name: str, values: list[float], p95: bool = True) -> str:
    if not values:
        return f"| {name} | - | - | 0 |"
    p50, p95v = _pct(values)
    return f"| {name} | {p50:.1f} | {f'{p95v:.1f}' if p95 else '-'} | {len(values)} |"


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
            parts.append("peak RSS " + ", ".join(f"{k} {v} MB" for k, v in rss.items()))
        if not info.get("completed", True):
            parts.append("INCOMPLETE RUN")
        out.append(f"- Run `{name}`: " + "; ".join(parts) + ".")
    return out


def _table(key: tuple[str, str], traces: list[dict], runs: list[tuple[str, dict]]) -> list[str]:
    config_id, mode = key
    labels = sorted({i.get("backend_label") for _, i in runs if i.get("backend_label")})
    title = f"## {config_id} - {mode}" + (f" ({', '.join(labels)})" if labels else "")
    turns = [t for t in traces if not t.get("values", {}).get("warmup")]
    excluded = Counter(r for t in turns if (r := _excluded(t)))
    measured = [t for t in turns if _excluded(t) is None]
    metrics = [derive_metrics(t) for t in measured]
    vals = [t.get("values", {}) for t in measured]

    lines = [title, "", *_runs_line(runs)]
    lines += ["", "| metric | p50 | p95 | n |", "|---|---:|---:|---:|"]
    for name in LATENCY_ROWS:
        if name == "splitter_wait_ms":  # R14: filler turns excluded
            xs = [m[name] for m, v in zip(metrics, vals) if name in m and not v.get("latency_filler")]
        else:
            xs = [m[name] for m in metrics if name in m]
        lines.append(_row(name, xs))
    for name in VALUE_ROWS:
        lines.append(_row(name, [v[name] for v in vals if v.get(name) is not None]))
    for name in P50_ONLY_ROWS:
        lines.append(_row(name, [v[name] for v in vals if v.get(name) is not None], p95=False))

    filler = sum(1 for v in vals if v.get("latency_filler"))
    fenced = sum(1 for v in vals if v.get("fence_rule"))
    silent = sum(1 for t in measured if "first_audio_out" not in t.get("events", {}))
    lines += [
        "",
        f"- Turns: {len(turns)} (measured {len(measured)}"
        + "".join(f"; {k}: {n}" for k, n in sorted(excluded.items()))
        + ").",
        (
            f"- latency filler: {filler} of {len(measured)} measured turns; fenced turns: "
            f"{fenced}; no spoken reply: {silent} of {len(measured)} (no TTFA)."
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
    lags = [v["feed_max_lag_ms"] for v in vals if v.get("feed_max_lag_ms") is not None]
    if lags:
        p50, p95 = _pct(lags)
        lines.append(
            f"- Audio feed: worst frame lateness per turn p50 {p50:.1f} ms, p95 {p95:.1f} ms "
            "(adds to eot_delay_ms and v2v_ms)."
        )
    return lines


def build_report(trace_files: list[Path]) -> str:
    groups: dict[tuple[str, str], list[dict]] = {}
    runs: dict[tuple[str, str], list[tuple[str, dict]]] = {}
    for path in trace_files:
        rows = _read(path)
        info = _run_info(path)
        keys = {(t.get("config_id", "?"), t.get("mode", "?")) for t in rows}
        for t in rows:
            groups.setdefault((t.get("config_id", "?"), t.get("mode", "?")), []).append(t)
        for key in keys:
            if info is not None:
                runs.setdefault(key, []).append((Path(path).parent.name, info))
    lines = [HEADER.format(excluded=", ".join(f"`{f}`" for f in EXCLUDED_FLAGS), split=IDLE_SPLIT_MS)]
    for key in sorted(groups):
        lines += _table(key, groups[key], runs.get(key, []))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
