"""Saved benchmark runs for the demo's results page (spec 2026-12-04).

A run directory holds `traces.jsonl` and `run.json`. They are found at
`<results>/raw/<group>/<run>/` (git-ignored) and `<results>/<report>/traces/<run>/` (committed next
to a published report). A run present in both places is listed once, from the committed copy;
folders whose name ends in `-discarded` are skipped. A run is scored only when the scenarios and
fences files it ran with (`run.json` `inputs`, sha256) are still today's files, and only on its
non-test turns, as `ova score` does without `--allow-test`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ova.agent.confirm import Confirm
from ova.bench.report import latency_stats
from ova.bench.runinfo import sha256_file
from ova.bench.scenarios import load_scenarios
from ova.bench.score import score_summary, score_traces

log = logging.getLogger(__name__)

NOT_SCORED_NO_INPUTS = "run.json has no input hashes (run predates them)"
NOT_SCORED_CHANGED = "scenarios or fences changed since this run"
NOT_SCORED_MISSING = "scenarios or fences file not found"
NOT_SCORED_SHAPE = "run.json is not in the expected shape"
_DISCARDED = "-discarded"


def _read_traces(path: Path) -> tuple[list[dict], int]:
    """The parseable lines of a traces file, and how many lines were not."""
    rows, skipped = [], 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        if isinstance(row, dict):
            rows.append(row)
        else:
            skipped += 1
    return rows, skipped


def _read_run(path: Path) -> dict | None:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log.warning("unreadable run.json: %s", path)
        return None
    return info if isinstance(info, dict) else None


def _candidates(results_root: Path) -> list[tuple[str, str, Path]]:
    """(id, source, directory) of every run directory, committed copies first."""
    found: list[tuple[str, str, Path]] = []
    if not results_root.is_dir():
        return found
    for report in sorted(results_root.iterdir()):
        if report.name == "raw" or not report.is_dir() or report.name.endswith(_DISCARDED):
            continue
        traces = report / "traces"
        if traces.is_dir():
            found += [(f"{report.name}/{d.name}", "committed", d) for d in sorted(traces.iterdir())]
    raw = results_root / "raw"
    if raw.is_dir():
        for group in sorted(raw.iterdir()):
            if group.is_dir() and not group.name.endswith(_DISCARDED):
                found += [(f"{group.name}/{d.name}", "raw", d) for d in sorted(group.iterdir())]
    return [
        c for c in found
        if c[2].is_dir() and not c[2].name.endswith(_DISCARDED)
        and (c[2] / "traces.jsonl").is_file() and (c[2] / "run.json").is_file()
    ]  # fmt: skip


def _entries(results_root: Path) -> list[tuple[dict[str, Any], Path, dict]]:
    out, seen = [], set()
    for run_id, source, d in _candidates(results_root):
        if d.name in seen:  # the committed copy came first
            continue
        info = _read_run(d / "run.json")
        if info is None:
            continue
        seen.add(d.name)
        traces, _ = _read_traces(d / "traces.jsonl")
        entry = {
            "id": run_id,
            "source": source,
            "config_id": info.get("config_id"),
            "backend_label": info.get("backend_label"),
            "mode": info.get("mode"),
            "repeats": info.get("repeats"),
            "started": info.get("started"),
            "completed": info.get("completed"),
            "measured_turns": sum(1 for t in traces if not t.get("values", {}).get("warmup")),
        }
        out.append((entry, d, info))
    out.sort(key=lambda e: str(e[0]["started"] or ""), reverse=True)
    return out


def list_runs(results_root: Path) -> list[dict[str, Any]]:
    """Every saved run, newest first."""
    return [entry for entry, _, _ in _entries(Path(results_root))]


def _score(info: dict, traces: list[dict], repo_root: Path) -> dict[str, Any]:
    inputs = info.get("inputs")
    if not isinstance(inputs, dict) or not {"scenarios", "fences"} <= set(inputs):
        return {"status": "not_scored", "reason": NOT_SCORED_NO_INPUTS}
    try:
        repeats = int(info.get("repeats") or 1)
    except (TypeError, ValueError):
        repeats = None
    ids = info.get("scenario_ids", [])
    if (repeats is None or not isinstance(ids, list)
            or not all(isinstance(inputs[k], dict) for k in ("scenarios", "fences"))):
        return {"status": "not_scored", "reason": NOT_SCORED_SHAPE}
    paths = {k: repo_root / str(inputs[k].get("path", "")) for k in ("scenarios", "fences")}
    if not all(p.is_file() for p in paths.values()):
        return {"status": "not_scored", "reason": NOT_SCORED_MISSING}
    if any(sha256_file(paths[k]) != inputs[k].get("sha256") for k in paths):
        return {"status": "not_scored", "reason": NOT_SCORED_CHANGED}
    scenarios = load_scenarios(paths["scenarios"])
    by_id = {s.id: s for s in scenarios}
    def is_test(t: dict) -> bool:  # the trace's own field, or today's scenario file
        v = t.get("values", {})
        s = by_id.get(v.get("scenario"))
        return v.get("split") == "test" or (s is not None and s.split == "test")

    kept = [t for t in traces if not is_test(t)]
    expected = {
        (sid, r) for sid in ids
        if sid in by_id and by_id[sid].split != "test" for r in range(repeats)
    }  # fmt: skip
    try:
        scores = score_traces(kept, scenarios, expected, Confirm.from_yaml(paths["fences"]))
    except ValueError as exc:  # a scenario id the file no longer has
        log.warning("cannot score: %s", exc)
        return {"status": "not_scored", "reason": NOT_SCORED_CHANGED}
    return {"status": "scored", "split_note": "test split excluded", "summary": score_summary(scores)}


def run_detail(results_root: Path, repo_root: Path, run_id: str) -> dict[str, Any] | None:
    """One listed run's latency, resources and score; None if `run_id` is not a listed run."""
    match = next(((e, d, i) for e, d, i in _entries(Path(results_root)) if e["id"] == run_id), None)
    if match is None:
        return None
    entry, d, info = match
    traces, skipped = _read_traces(d / "traces.jsonl")
    return {
        "run": entry,
        "skipped_lines": skipped,
        "latency": latency_stats(traces, str(info.get("mode", "?"))),
        "resources": {k: info.get(k) for k in ("cold_start_s", "engines_load_s", "peak_rss_mb")},
        "score": _score(info, traces, Path(repo_root)),
    }
