"""Latency per stage split by who wrote a turn's first spoken line (model text or a scripted line).

Usage: uv run python scripts/split_first_line.py "results/<report>/traces/*/traces.jsonl"

Same turns and percentile method as `ova report`: warm-up turns and turns with any of the report's
exclusion flags are left out; numpy linear-interpolation percentiles, one decimal. Only turns that
spoke (`first_audio_out` present) are classified: "model text" if the trace has the
`llm_first_say_char` event (the first spoken audio is the model's `say` text), else "scripted line"
(a fence line before the LLM, or the out-of-scope line after the model set `in_scope` false).
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

from ova.bench.report import EXCLUDED_FLAGS
from ova.trace import derive_metrics

ROWS = (
    "eot_delay_ms",
    "asr_final_ms",
    "llm_ttft_ms",
    "say_first_char_ms",
    "splitter_wait_ms",
    "tts_first_audio_ms",
    "ttfa_ms",
    "v2v_ms",
)
Key = tuple[str, str, str]  # config_id, mode, first-line class


def split_turns(trace_files: list[Path]) -> dict[Key, list[dict[str, float]]]:
    groups: dict[Key, list[dict[str, float]]] = {}
    for path in trace_files:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            v, ev = t.get("values", {}), t.get("events", {})
            if v.get("warmup") or any(v.get(f) for f in EXCLUDED_FLAGS):
                continue
            if "first_audio_out" not in ev:
                continue
            kind = "model text" if "llm_first_say_char" in ev else "scripted line"
            key = (t.get("config_id", "?"), t.get("mode", "?"), kind)
            groups.setdefault(key, []).append(derive_metrics(t))
    return groups


def render(groups: dict[Key, list[dict[str, float]]]) -> str:
    lines = ["| config - mode | first spoken line | metric | p50 | p95 | n |", "|---|---|---|---:|---:|---:|"]
    for (config_id, mode, kind), metrics in sorted(groups.items()):
        for name in ROWS:
            xs = [m[name] for m in metrics if name in m]
            if not xs:
                continue
            p50, p95 = np.percentile(np.asarray(xs, np.float64), [50, 95])
            lines.append(f"| {config_id} - {mode} | {kind} | {name} | {p50:.1f} | {p95:.1f} | {len(xs)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    files = sorted({Path(p) for pattern in argv for p in glob.glob(pattern)})
    if not files:
        print("no trace files match", argv, file=sys.stderr)
        return 2
    sys.stdout.write(render(split_turns(files)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
