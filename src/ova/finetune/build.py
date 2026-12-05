"""Assemble the training set: replayed, judged and de-duplicated dialogues -> train.jsonl / val.jsonl.

Split by dialogue (never by example), so validation dialogues are unseen in training.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from ova.finetune.dedup import NearDuplicates

VAL_SHARE = 0.05


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(
    dialogues: list[dict], verdicts: list[dict], dups: NearDuplicates, out_dir: Path, seed: int = 0
) -> dict:
    """Write train.jsonl, val.jsonl and stats.json into `out_dir`; returns the stats."""
    by_verdict = {v["id"]: v for v in verdicts}
    dropped: Counter[str] = Counter()
    near: list[dict] = []
    kept: list[dict] = []
    for d in dialogues:
        if d["problems"]:
            dropped["replay or writer problem"] += 1
            continue
        v = by_verdict.get(d["id"])
        if v is None:
            dropped["not judged"] += 1
            continue
        if not v["keep"]:
            dropped["judge"] += 1
            continue
        hits = [(t["driver"], m) for t in d["turns"] if (m := dups.match(t["driver"])) is not None]
        if hits:
            dropped["near-duplicate of a scenario turn"] += 1
            near += [{"id": d["id"], "line": line, "scenario_line": m[0], "score": round(m[1], 3)} for line, m in hits]
            continue
        kept.append(d)
    ids = sorted(d["id"] for d in kept)
    random.Random(seed).shuffle(ids)
    val_ids = set(ids[: math.ceil(len(ids) * VAL_SHARE)])
    out_dir.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "val": 0}
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as ft, (out_dir / "val.jsonl").open("w", encoding="utf-8") as fv:
        for d in sorted(kept, key=lambda d: d["id"]):
            split = "val" if d["id"] in val_ids else "train"
            f = fv if split == "val" else ft
            for e in d["examples"]:
                row = {"id": f"{d['id']}-t{e['turn']}-p{e['pass_n']}", "messages": e["messages"], "target": e["target"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                n[split] += 1
    stats = {
        "dialogues": len(dialogues),
        "kept_dialogues": len(kept),
        "val_dialogues": len(val_ids),
        "dropped": dict(dropped),
        "examples": n,
        "pass2_examples": sum(1 for d in kept for e in d["examples"] if e["pass_n"] == 2),
        "languages": dict(Counter(d["cell"]["lang"] for d in kept)),
        "near_duplicates": near,
        "seed": seed,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats
