"""List the failed dev-split turns of a benchmark run: what the scenario expected and what the agent did.

For prompt and data work on the dev split only: test-split scenarios are never printed.

Usage: uv run python scripts/dev_misses.py "results/raw/<run>/*/traces.jsonl" [--scenarios scenarios/suite-en.yaml]
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

from ova.agent.confirm import Confirm
from ova.bench.scenarios import load_scenarios
from ova.bench.score import score_traces


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", help="glob of traces.jsonl files")
    ap.add_argument("--scenarios", default="scenarios/suite-en.yaml")
    ap.add_argument("--fences", default="configs/fences.yaml")
    args = ap.parse_args()

    dev = [s for s in load_scenarios(Path(args.scenarios)) if s.split == "dev"]
    dev_ids = {s.id for s in dev}
    traces = [
        json.loads(line)
        for f in sorted(glob.glob(args.traces))
        for line in Path(f).read_text(encoding="utf-8").splitlines() if line.strip()
    ]  # fmt: skip
    traces = [t for t in traces if t.get("values", {}).get("scenario") in dev_ids]
    by_key = {}
    for t in traces:
        v = t["values"]
        if not v.get("warmup"):
            by_key.setdefault((v["scenario"], v.get("repeat"), v.get("turn_index")), v)
    scores = score_traces(traces, dev, None, Confirm.from_yaml(Path(args.fences)))
    by_id = {s.id: s for s in dev}
    failed = Counter()
    for x in scores:
        bad = [c for c, ok in x.results.items() if not ok]
        if not bad:
            continue
        failed.update(bad)
        turn = by_id[x.scenario].turns[x.turn_index]
        v = by_key.get((x.scenario, x.repeat, x.turn_index), {})
        e = turn.expect
        exp = {k: getattr(e, k) for k in ("call", "pending", "refuse", "state", "mentions_any") if getattr(e, k)}
        print(f"{x.scenario} r{x.repeat} t{x.turn_index} [{', '.join(bad)}]")
        print(f"  user:     {turn.user}")
        print(f"  expected: {exp}")
        print(f"  got:      call={v.get('tool_name')}({json.dumps(v.get('tool_args'))}) refusal={v.get('refusal')}")
        print(f"  said:     {v.get('spoken_text')!r}")
    print("\nfailed criteria:", dict(failed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
