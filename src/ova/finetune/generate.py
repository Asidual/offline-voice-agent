"""Write and replay training dialogues: one JSON line per dialogue in `<out>/dialogues.jsonl` (resumable)."""

from __future__ import annotations

import asyncio
import json
import logging
import random
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from ova.config import AppConfig, LLMCfg
from ova.engines.llm import LlamaServer
from ova.finetune.jsonl import append_jsonl, load_and_repair
from ova.finetune.plan import Cell
from ova.finetune.render import numbers_problem, render_dialogue
from ova.finetune.world import agent_deps, random_world
from ova.finetune.writer import (
    SAY_SCHEMA,
    ChatClient,
    WriterError,
    dialogue_schema,
    parse_dialogue,
    pass_two_messages,
    writer_messages,
)

log = logging.getLogger(__name__)

WRITER_TEMPERATURE = 0.8
PASS_TWO_TEMPERATURE = 0.6
PASS_TWO_ATTEMPTS = 3


class ExtraArgsServer(LlamaServer):
    """A llama-server with extra command-line flags (e.g. parallel slots)."""

    def __init__(self, cfg: LLMCfg, extra: list[str], log_dir: Path = Path("data/logs")) -> None:
        super().__init__(cfg, log_dir)
        self._extra = extra

    def command(self) -> list[str]:
        return super().command() + self._extra


def server_cfg(model: Path, port: int, ctx: int, binary: Path, n_gpu_layers: int = 99) -> LLMCfg:
    return LLMCfg(
        server_binary=binary, model_path=model, port=port, ctx=ctx, n_gpu_layers=n_gpu_layers,
        temperature=0.0, seed=0, max_tokens=0, first_token_budget_ms=0,
    )  # fmt: skip


async def write_one(
    cell: Cell, cfg: AppConfig, writer: ChatClient, count_tokens: Callable[[str], int]
) -> dict:
    """One dialogue: write it, replay it, return its record (with `problems`, empty when usable)."""
    world = random_world(random.Random(cell.seed))
    record: dict = {
        "id": f"d{cell.index:05d}",
        "cell": asdict(cell),
        "world": {"trip": world.trip_path.stem, "state": asdict(world.state)},
    }
    system, user = writer_messages(cell, world, cfg)
    try:
        raw = await writer.complete(
            [system, user], dialogue_schema(cell.n_turns),
            temperature=WRITER_TEMPERATURE, max_tokens=300 * cell.n_turns + 200, seed=cell.seed,
        )  # fmt: skip
        turns = parse_dialogue(raw, cell.n_turns)
    except WriterError as exc:
        record["problems"] = [f"writer: {exc}"]
        return record
    record["turns"] = [{"driver": t.driver, "reply": None if t.reply is None else asdict(t.reply)} for t in turns]

    async def pass_two(driver: str, data: dict) -> str:
        """The answer built from the tool result; retried (new seed) while it asks a question."""
        say = ""
        for attempt in range(PASS_TWO_ATTEMPTS):
            raw2 = await writer.complete(
                pass_two_messages(driver, data, cell.lang, cfg), SAY_SCHEMA,
                temperature=PASS_TWO_TEMPERATURE, max_tokens=150, seed=cell.seed + attempt,
            )  # fmt: skip
            try:
                say = str(json.loads(raw2)["say"]).strip()
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise WriterError(f"pass two: {exc}") from exc
            if say and "?" not in say and numbers_problem(say, data) is None:
                break
        return say

    deps = agent_deps(world, cfg, count_tokens)
    try:
        rendered = await render_dialogue(turns, deps, pass_two)
    finally:
        deps.memory.close()
    record["transcript"] = rendered.transcript
    record["examples"] = [asdict(e) for e in rendered.examples]
    record["problems"] = rendered.problems
    return record


def failed_on_error(record: dict) -> bool:
    """A dialogue whose writing raised (written with an "error: ..." problem): not a real result."""
    return any(str(p).startswith("error: ") for p in record.get("problems", []))


async def generate(
    cells: list[Cell],
    cfg: AppConfig,
    writer: ChatClient,
    count_tokens: Callable[[str], int],
    out: Path,
    concurrency: int,
) -> dict[str, int]:
    """Write every cell not yet in `out` (resumable); returns counts."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # A cut line or a dialogue that failed on an error (writer or tokenizer down) is removed and written again.
    done = {r["id"] for r in load_and_repair(out, keep=lambda r: not failed_on_error(r))[0]}
    todo = [c for c in cells if f"d{c.index:05d}" not in done]
    sem = asyncio.Semaphore(concurrency)
    counts = {"written": 0, "usable": 0, "problems": 0}

    async def run(cell: Cell) -> None:
        async with sem:
            try:
                record = await write_one(cell, cfg, writer, count_tokens)
            except Exception as exc:  # one bad dialogue never stops the run
                log.exception("dialogue %s failed", cell.index)
                record = {"id": f"d{cell.index:05d}", "cell": asdict(cell), "problems": [f"error: {exc!r}"]}
        append_jsonl(out, record)
        counts["written"] += 1
        counts["problems" if record["problems"] else "usable"] += 1
        if counts["written"] % 10 == 0:
            log.info("%d/%d written, %d usable", counts["written"], len(todo), counts["usable"])

    await asyncio.gather(*(run(c) for c in todo))
    return counts
