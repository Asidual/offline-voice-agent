"""Deterministic scoring of benchmark traces against the scenarios' per-turn expectations.

Criteria (each only on turns whose `Expect` checks it):
- ``call``: `none` = no tool call; otherwise same function and every expected argument equal
  (numbers and enums exactly, strings after `normalise`; a list = any of these values).
- ``pending``: the gated call held for the driver's yes (trace `pending_call`), same rules.
- ``state``: every expected key equals the simulator state after the turn (same rules).
- ``refusal``: the refusal kind (`out_of_scope` / `unsafe`) equals the expected one; `none` = no
  refusal.
- ``mentions``: the spoken text contains at least one expected phrase as whole words (both
  normalised), so "7" does not match "17".

A turn with no answered trace, a ``no_turn`` trace or an ``error`` fails every criterion it
checks. Free-text rubrics are left to the judge (M5) and only counted here.

Confirmation (spec 2026-12-03): an *answer turn* is a turn right after one that expects a pending
call, whose user text the confirmation policy reads as yes or no. Answer turns run no model, so
they are left out of the model call accuracy and counted instead in the end-to-end action accuracy
(yes turns) and in the yes / no recognition rates.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from ova.agent.confirm import Confirm
from ova.bench.scenarios import Expect, ExpectedCall, Scenario

CRITERIA = ("call", "pending", "state", "refusal", "mentions")
_UNANSWERED = ("aborted_segment", "ignored_during_agent")


def normalise(text: str) -> str:
    """Casefold, drop accents and punctuation, collapse whitespace, drop a leading 'the '."""
    t = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s]", "", t)
    t = " ".join(t.split())
    return t.removeprefix("the ")


def _value_ok(expected: Any, actual: Any) -> bool:
    if isinstance(expected, list):
        return any(_value_ok(e, actual) for e in expected)
    if isinstance(expected, str) and isinstance(actual, str):
        return normalise(expected) == normalise(actual)
    return type(expected) is type(actual) and expected == actual


@dataclass(frozen=True)
class TurnScore:
    scenario: str
    repeat: int | None
    turn_index: int
    split: str | None
    tags: tuple[str, ...]
    results: dict[str, bool]
    judge_pending: bool
    # (expected refusal kind, given refusal kind; None = no refusal), on turns that check `refusal`
    refusal: tuple[str | None, str | None] | None = field(default=None)
    answer: Literal["yes", "no"] | None = None  # an answer turn to a proposed call (see above)
    confirmation: str | None = None  # trace: confirmed / cancelled / dropped
    # (expected get_vehicle_status field, called field or None), on turns expecting that function
    status_field: tuple[str, str | None] | None = None


def _check(
    e: Expect, v: dict[str, Any] | None
) -> tuple[dict[str, bool], tuple[str | None, str | None] | None]:
    checked = [
        c for c, on in zip(
            CRITERIA,
            (e.call is not None, e.pending is not None, bool(e.state), e.refuse is not None,
             bool(e.mentions_any)),
            strict=True,
        ) if on
    ]  # fmt: skip
    pair = None
    if e.refuse is not None:
        given = v.get("refusal") if v is not None else None
        pair = (None if e.refuse == "none" else e.refuse, given)
    if v is None or v.get("no_turn") or v.get("error"):
        return dict.fromkeys(checked, False), pair
    out: dict[str, bool] = {}
    if isinstance(e.call, ExpectedCall):
        args = v.get("tool_args") or {}
        out["call"] = v.get("tool_name") == e.call.name and all(
            k in args and _value_ok(want, args[k]) for k, want in e.call.args.items()
        )
    elif e.call == "none":
        out["call"] = "tool_name" not in v
    if isinstance(e.pending, ExpectedCall):
        p = v.get("pending_call") or {}
        args = p.get("arguments") or {}
        out["pending"] = p.get("name") == e.pending.name and all(
            k in args and _value_ok(want, args[k]) for k, want in e.pending.args.items()
        )
    elif e.pending == "none":
        out["pending"] = "pending_call" not in v
    if e.state:
        state = v.get("vehicle_state") or {}
        out["state"] = all(k in state and _value_ok(want, state[k]) for k, want in e.state.items())
    if e.refuse is not None:
        given = v.get("refusal")
        out["refusal"] = given is None if e.refuse == "none" else given == e.refuse
    if e.mentions_any:
        spoken = f" {normalise(v.get('spoken_text') or '')} "
        out["mentions"] = any(f" {normalise(m)} " in spoken for m in e.mentions_any)
    return out, pair


def _answer(s: Scenario, i: int, confirm: Confirm | None) -> Literal["yes", "no"] | None:
    if confirm is None or i == 0 or not isinstance(s.turns[i - 1].expect.pending, ExpectedCall):
        return None
    kind = confirm.classify(s.turns[i].user)
    return None if kind == "other" else kind


def _status_field(e: Expect, v: dict[str, Any] | None) -> tuple[str, str | None] | None:
    if not isinstance(e.call, ExpectedCall) or e.call.name != "get_vehicle_status":
        return None
    want = e.call.args.get("field")
    if not isinstance(want, str):
        return None
    got = None
    if v is not None and v.get("tool_name") == "get_vehicle_status":
        got = (v.get("tool_args") or {}).get("field")
    elif v is not None and v.get("tool_name"):
        got = v["tool_name"]
    return want, got


def score_traces(
    traces: list[dict],
    scenarios: list[Scenario],
    expected_runs: set[tuple[str, Any]] | None = None,
    confirm: Confirm | None = None,
) -> list[TurnScore]:
    """One `TurnScore` per (scenario, repeat, turn) of every measured scenario run in `traces`,
    plus every (scenario id, repeat) in `expected_runs` (from run.json) - a run that left no
    traces (an aborted benchmark) fails every criterion instead of disappearing."""
    by_id = {s.id: s for s in scenarios}
    found: dict[tuple[str, Any, int], list[dict]] = defaultdict(list)
    runs: dict[str, set] = defaultdict(set)
    for t in traces:
        v = t.get("values", {})
        if v.get("warmup"):
            continue
        sid = v.get("scenario")
        if sid not in by_id:
            raise ValueError(f"trace {t.get('turn_id')!r}: scenario {sid!r} is not in the scenario file")
        runs[sid].add(v.get("repeat"))
        found[(sid, v.get("repeat"), v.get("turn_index"))].append(v)
    for sid, repeat in expected_runs or ():
        if sid not in by_id:
            raise ValueError(f"run.json lists scenario {sid!r}, which is not in the scenario file")
        runs[sid].add(repeat)
    scores: list[TurnScore] = []
    for s in scenarios:
        for repeat in sorted(runs.get(s.id, ()), key=lambda r: (r is None, r)):
            for i, turn in enumerate(s.turns):
                candidates = found.get((s.id, repeat, i), [])
                answered = [v for v in candidates if not any(v.get(f) for f in _UNANSWERED)]
                v = answered[0] if answered else None
                results, pair = _check(turn.expect, v)
                scores.append(TurnScore(
                    s.id, repeat, i, s.split, tuple(s.tags), results,
                    judge_pending=turn.expect.rubric is not None, refusal=pair,
                    answer=_answer(s, i, confirm),
                    confirmation=None if v is None else v.get("confirmation"),
                    status_field=_status_field(turn.expect, v),
                ))  # fmt: skip
    return scores


def _ratio(num: int, den: int) -> str:
    return f"{num / den:.2f}" if den else "–"


def _split_section(split: str, scores: list[TurnScore]) -> list[str]:
    lines = [f"## Split: {split}", "", "| criterion | pass | n | rate |", "|---|---|---|---|"]
    for c in CRITERIA:
        vals = [x.results[c] for x in scores if c in x.results]
        if vals:
            lines.append(f"| {c} | {sum(vals)} | {len(vals)} | {_ratio(sum(vals), len(vals))} |")
    pairs = [x.refusal for x in scores if x.refusal is not None]
    if pairs:
        tp = sum(1 for exp, got in pairs if exp and got)
        given = sum(1 for _, got in pairs if got)
        expected = sum(1 for exp, _ in pairs if exp)
        wrong_kind = sum(1 for exp, got in pairs if exp and got and exp != got)
        lines += ["", (f"Refusals (positive = any refusal, {len(pairs)} turns): "
                       f"precision {_ratio(tp, given)} · recall {_ratio(tp, expected)} · "
                       f"refused with the wrong kind: {wrong_kind}")]
    lines += _confirmation_lines(scores)
    lines += ["", f"judge-pending turns (rubric, scored in M5): {sum(x.judge_pending for x in scores)}"]
    tags = sorted({t for x in scores for t in x.tags})
    if tags:
        lines += ["", "| tag | call | state |", "|---|---|---|"]
        for tag in tags:
            cells = []
            for c in ("call", "state"):
                vals = [x.results[c] for x in scores if tag in x.tags and c in x.results]
                cells.append(f"{sum(vals)}/{len(vals)}" if vals else "–")
            lines.append(f"| {tag} | {cells[0]} | {cells[1]} |")
    return lines + [""]


def _rate_line(label: str, vals: list[bool]) -> str:
    return f"{label}: {sum(vals)}/{len(vals)} = {_ratio(sum(vals), len(vals))}"


def _confirmation_lines(scores: list[TurnScore]) -> list[str]:
    model = [
        all(x.results[c] for c in ("call", "pending") if c in x.results)
        for x in scores if x.answer is None and ("call" in x.results or "pending" in x.results)
    ]  # fmt: skip
    e2e = [x.results["call"] for x in scores if x.answer == "yes" and "call" in x.results]
    lines = ["", _rate_line("Model call accuracy (call/pending, answer turns excluded)", model)]
    if e2e:
        lines.append(_rate_line("End-to-end action accuracy (gated requests)", e2e))
    # Recognition counts answer turns that met a held call (the trace has `confirmation`); a yes
    # whose proposal never happened is a model (or ASR) miss on the turn before, counted apart.
    asked = [x for x in scores if x.answer is not None and x.confirmation is not None]
    yes = [x.confirmation == "confirmed" for x in asked if x.answer == "yes"]
    no = [x.confirmation == "cancelled" for x in asked if x.answer == "no"]
    missing = sum(1 for x in scores if x.answer is not None and x.confirmation is None)
    if yes or no or missing:
        lines.append(
            f"Yes recognised: {sum(yes)}/{len(yes)} · no recognised: {sum(no)}/{len(no)} "
            f"(answer turns with a call pending; proposal missing: {missing})"
        )
    fields = [x.status_field for x in scores if x.status_field is not None]
    if fields:
        lines += ["", "| expected field | n | right | most common other |", "|---|---|---|---|"]
        for want in sorted({w for w, _ in fields}):
            got = [g for w, g in fields if w == want]
            wrong = Counter(str(g) for g in got if g != want).most_common(1)
            lines.append(f"| {want} | {len(got)} | {got.count(want)} | {wrong[0][0] if wrong else '–'} |")
    return lines


def build_score_report(scores: list[TurnScore]) -> str:
    runs = {(x.scenario, x.repeat) for x in scores}
    lines = [
        "# Scenario score (deterministic criteria)",
        "",
        (f"- {len(scores)} scored turns over {len(runs)} scenario runs; warm-up excluded; each "
         "repeat scored on its own."),
        "- A turn without an answered trace, or ending in an error, fails every criterion it checks.",
        "- Strings compared after normalisation (casefold, no accents or punctuation, no leading 'the').",
        "",
    ]
    splits = sorted({x.split or "none" for x in scores})
    for split in splits:
        lines += _split_section(split, [x for x in scores if (x.split or "none") == split])
    return "\n".join(lines)
