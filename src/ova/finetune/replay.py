"""Carry the kept dialogues of an earlier run into a new one, replayed through the current code.

Training examples store the exact messages the model was given, so a prompt change (new status fields, new
scripted lines) makes an older run's examples stale. `replay_records` replays each dialogue the judge kept: the
driver lines and pass-1 replies are the writer's, as stored; a pass-2 answer is the stored one, which is only
valid while the tool result it was built from is the same. A dialogue whose pass two changed (another result,
a pass two that no longer happens or newly happens) or that now fails a deterministic check is written with its
problems and no verdict, so `build` drops it. The judge's verdict travels with the others (the driver lines and
replies it judged are unchanged).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from ova.agent.vehicle import VehicleState
from ova.config import AppConfig
from ova.finetune.jsonl import append_jsonl, load_and_repair
from ova.finetune.render import DialogueTurn, Reply, render_dialogue
from ova.finetune.world import TRIPS_DIR, World, agent_deps

PREFIX = "v1-"
CHANGED = "replay: pass two changed"


def _turns(record: dict) -> list[DialogueTurn]:
    return [
        DialogueTurn(t["driver"], None if t["reply"] is None else Reply(**t["reply"]))
        for t in record["turns"]
    ]


def _world(record: dict) -> World:
    return World(TRIPS_DIR / f"{record['world']['trip']}.yaml", VehicleState(**record["world"]["state"]))


def _stored_pass_two(record: dict) -> dict[int, tuple[dict, str]]:
    """Turn index -> (tool result, pass-2 say) of the original replay."""
    out = {}
    for i, t in enumerate(record.get("transcript", [])):
        if len(t["replies"]) > 1:
            out[i] = (t["tool_result"], t["replies"][1]["say"])
    return out


async def replay_one(record: dict, cfg: AppConfig, count_tokens: Callable[[str], int], prefix: str = PREFIX) -> dict:
    turns = _turns(record)
    stored = _stored_pass_two(record)
    used: set[int] = set()
    changed: list[str] = []
    world = _world(record)
    deps = agent_deps(world, cfg, count_tokens)

    async def pass_two(driver: str, data: dict) -> str:
        i = deps.llm.index  # render_dialogue's scripted LLM: the turn being replayed
        if i not in stored or stored[i][0] != data:
            changed.append(f"turn {i}: {CHANGED}")
            return stored[i][1] if i in stored else "Done."
        used.add(i)
        return stored[i][1]

    try:
        rendered = await render_dialogue(turns, deps, pass_two)
    finally:
        deps.memory.close()
    problems = list(rendered.problems)
    replayed_turns = len(rendered.transcript)
    missing = [i for i in stored if i not in used and i < replayed_turns]
    problems += changed + [f"turn {i}: {CHANGED}" for i in missing]
    return {
        "id": prefix + record["id"],
        "cell": record["cell"],
        "world": record["world"],
        "turns": record["turns"],
        "transcript": rendered.transcript,
        "examples": [asdict(e) for e in rendered.examples],
        "problems": problems,
        "carried_from": prefix.rstrip("-"),
    }


async def replay_records(
    records: list[dict], verdicts: list[dict], cfg: AppConfig, count_tokens: Callable[[str], int], out_dir: Path
) -> dict[str, int]:
    """Replay every record whose last verdict is keep into `out_dir`/dialogues.jsonl (resumable: ids already
    there are skipped); a usable one gets a carried verdict in `out_dir`/verdicts.jsonl. Returns counts."""
    last = {v["id"]: v for v in verdicts}
    kept = [r for r in records if not r.get("problems") and last.get(r["id"], {}).get("keep")]
    out_dir.mkdir(parents=True, exist_ok=True)
    dialogues, verdict_file = out_dir / "dialogues.jsonl", out_dir / "verdicts.jsonl"
    # Repair after a crash: cut lines go, and a usable carried dialogue whose verdict was never written is
    # removed so that it is replayed again (the new run's own dialogues are untouched).
    verdict_ids = {v["id"] for v in load_and_repair(verdict_file)[0]}
    done = {r["id"] for r in load_and_repair(
        dialogues, keep=lambda r: "carried_from" not in r or bool(r["problems"]) or r["id"] in verdict_ids
    )[0]}  # fmt: skip
    counts = {"replayed": 0, "dropped": 0, "skipped": 0}
    for record in kept:
        if PREFIX + record["id"] in done:
            counts["skipped"] += 1
            continue
        new = await replay_one(record, cfg, count_tokens)
        append_jsonl(dialogues, new)
        if new["problems"]:
            counts["dropped"] += 1
            continue
        append_jsonl(verdict_file, {"id": new["id"], "keep": True, "problems": [], "carried_from": new["carried_from"]})
        counts["replayed"] += 1
    return counts
