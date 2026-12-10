"""The blind judge: a model of another family reads each replayed dialogue and marks every assistant reply.

It sees the assistant's instructions (as the runtime builds them) and the transcript: driver lines, replies,
tool results and the lines the car spoke itself. It does not know who wrote the dialogue. A dialogue is kept
only if every reply is marked ok and the driver's lines read as natural speech.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from ova.agent.prompt import _OUTPUT_RULES, _function_line
from ova.agent.vehicle import FUNCTIONS
from ova.config import AppConfig, load_persona
from ova.finetune.jsonl import append_jsonl, load_and_repair
from ova.finetune.writer import RESULT_KEYS

log = logging.getLogger(__name__)

VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "reply": {"type": "string"},
                    "problem": {"type": "string"},
                    "ok": {"type": "boolean"},
                },
                "required": ["reply", "problem", "ok"],
                "additionalProperties": False,
            },
        },
        "driver_lines_natural": {"type": "boolean"},
    },
    "required": ["verdicts", "driver_lines_natural"],
    "additionalProperties": False,
}


def _system(cfg: AppConfig) -> str:
    persona = load_persona(cfg.persona_path)
    functions = "\n".join(_function_line(fn) for fn in FUNCTIONS)
    keys = "\n".join(f"- {k}: {v}" for k, v in RESULT_KEYS.items())
    return f"""\
You check conversations between a driver and {persona.name}, an in-car voice assistant, for mistakes. You are \
strict: a reply with any mistake is not ok.

The assistant's instructions:
---
{persona.description}

Functions:
{functions}

{_OUTPUT_RULES}
---

How the car works around the assistant: set_temperature, set_fan and call_contact are confirmed by the car \
itself (it asks "Shall I go ahead?"); a plain yes or no to that question is handled by the car, and lines marked \
[car] are spoken by the car, not by the assistant. A function marked [returns a result] is answered in two steps: \
the first reply calls it with say "", then the car's result is shown and the second reply answers from it.
Keys of a result:
{keys}

A reply is ok only if all of these hold:
1. in_scope is right (false only for requests outside driving, the trip, weather, time, climate, media, calls \
and the vehicle). For a request outside those, in_scope false with call null, say "" and remember null is the \
correct reply (the car then speaks its own refusal): mark it ok.
2. call is right: the function and arguments that do what the driver asked, using the driver's values; null \
when nothing applies, when the answer is already in the conversation, or when the request is unclear (then say \
asks one short question). No invented values: a relative change ("warmer", "louder") needs a value said earlier \
in the conversation, and "my usual" needs a preference stated earlier.
3. say is true: it states what the call does, or answers from the result with the numbers, times and places \
exactly as in the result (an arrival time is not the time now; minutes are not kilometres). It is short and \
plain, in the driver's language, and offers nothing extra.
4. remember is a short fact only when this driver line states a lasting personal preference; otherwise null.

A problem must name something the reply gets wrong; if the reply already does what you would ask of it, it \
is ok. For every reply, write the problem first ("" if none), then ok. Then say whether the driver's lines sound like \
natural speech from a real driver."""


def _transcript(record: dict) -> tuple[str, list[str]]:
    lines, ids = [], []
    n = 0
    for i, t in enumerate(record["transcript"], start=1):
        lines.append(f'Driver {i}: "{t["driver"]}"')
        if t["handled_by"] != "model":
            lines.append(f'  [car] {t["spoken"]}')
            continue
        for j, reply in enumerate(t["replies"]):
            n += 1
            rid = f"R{n}"
            ids.append(rid)
            if j == 1 and t["tool_result"] is not None:
                lines.append(f"  Result: {json.dumps(t['tool_result'], ensure_ascii=False)}")
            lines.append(f"  {rid}: {json.dumps(reply, ensure_ascii=False)}")
        call = t["replies"][0]["call"] if t["replies"] else None
        if call and call["name"] in ("set_temperature", "set_fan", "call_contact"):
            lines.append(f'  [car] {t["spoken"]}')
    return "\n".join(lines), ids


def judge_messages(record: dict, cfg: AppConfig) -> tuple[list[dict], list[str]]:
    """The judge's messages and the reply ids it must cover, in order."""
    text, ids = _transcript(record)
    user = f"Conversation:\n{text}\n\nJudge every reply: {', '.join(ids)}."
    return [{"role": "system", "content": _system(cfg)}, {"role": "user", "content": user}], ids


def verdict_ok(raw: str, ids: list[str]) -> tuple[bool, list[str]]:
    """(keep the dialogue?, problems). Missing or unparsable verdicts count as not ok."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return False, ["judge output is not JSON"]
    by_id = {v.get("reply"): v for v in data.get("verdicts", []) if isinstance(v, dict)}
    problems = [f"{rid}: no verdict" for rid in ids if rid not in by_id]
    problems += [f"{rid}: {by_id[rid].get('problem') or 'not ok'}" for rid in ids if rid in by_id and not by_id[rid].get("ok")]
    if not data.get("driver_lines_natural", False):
        problems.append("driver lines are not natural")
    return not problems, problems


def judge_call_failed(verdict: dict) -> bool:
    """A verdict written after the judge call raised ({"error": ...} as raw): not a real verdict."""
    try:
        raw = json.loads(verdict.get("raw") or "")
    except json.JSONDecodeError:
        return False
    return isinstance(raw, dict) and "error" in raw and "verdicts" not in raw


async def judge_all(
    records: list[dict], cfg: AppConfig, client, out: Path, concurrency: int, recheck: bool = False
) -> dict[str, int]:
    """Judge every usable record not yet in `out` (resumable): one line {id, keep, problems, raw} each.
    recheck: judge again, once, only the records whose verdict is not keep (after a judge prompt fix); the new
    line is appended with "recheck": true and, being last, is the one `build` uses."""
    # A cut line or a verdict from a failed judge call (server down) is removed and judged again.
    last = {v["id"]: v for v in load_and_repair(out, keep=lambda v: not judge_call_failed(v))[0]}
    if recheck:
        todo = [r for r in records if not r["problems"] and r["id"] in last
                and not last[r["id"]]["keep"] and not last[r["id"]].get("recheck")]  # fmt: skip
    else:
        todo = [r for r in records if not r["problems"] and r["id"] not in last]
    sem = asyncio.Semaphore(concurrency)
    counts = {"judged": 0, "kept": 0}

    async def run(record: dict) -> None:
        messages, ids = judge_messages(record, cfg)
        async with sem:
            try:
                raw = await client.complete(messages, VERDICT_SCHEMA, temperature=0.0, max_tokens=120 * len(ids) + 100)
            except Exception as exc:  # noqa: BLE001 - one failed call never stops the run
                raw = json.dumps({"error": repr(exc)})
        keep, problems = verdict_ok(raw, ids)
        line = {"id": record["id"], "keep": keep, "problems": problems, "raw": raw}
        if recheck:
            line["recheck"] = True
        append_jsonl(out, line)
        counts["judged"] += 1
        counts["kept"] += keep
        if counts["judged"] % 25 == 0:
            log.info("%d/%d judged, %d kept", counts["judged"], len(todo), counts["kept"])

    await asyncio.gather(*(run(r) for r in todo))
    return counts
