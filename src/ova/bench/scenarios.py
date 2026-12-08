"""Benchmark scenarios: scripted conversations with the expected behaviour of every turn.

YAML::

    scenarios:
      - id: en-mem10-02            # required, unique
        split: test                # dev | test; absent for ad-hoc files such as smoke.yaml
        lang: en                   # en (default) | it
        tags: [memory_n10]         # from KNOWN_TAGS; the first one is the primary tag
        initial_state: {temperature_c: 18}   # VehicleState overrides before the first turn
        turns:
          - user: "Set it the way I like it."
            interrupt: false       # true: the runner cuts the agent's reply (simulated barge-in)
            expect:                # every key optional; an absent key is not checked
              call: {name: set_temperature, args: {celsius: 21}}   # or `none`: no call expected
              pending: none        # gated call held for the driver's yes after this turn (same shape)
              refuse: none         # out_of_scope | unsafe | none
              state: {temperature_c: 21}     # subset of VehicleState after the turn
              mentions_any: ["21"] # the spoken text contains at least one of these
              recall_from: 0       # index of the earlier turn this one depends on
              rubric: "…"          # free-text criterion for the judge (M5)

An argument or state value given as a list means "any of these". `call` means "executed this turn": a
gated call (climate, calls; spec 2026-12-03) is proposed with `call: none` + `pending: {...}` and
executed on the next turn ("Yes.") with `call: {...}`. `load_scenarios` raises on
structural errors; `validate_scenarios` lists semantic problems (functions, ranges, fields, tags).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml

from ova.agent.vehicle import VehicleState, validate_arguments

if TYPE_CHECKING:
    from ova.agent.confirm import Confirm
    from ova.agent.trip import Trip

Split = Literal["dev", "test"]
Lang = Literal["en", "it"]
RefuseKind = Literal["out_of_scope", "unsafe", "none"]

KNOWN_TAGS = frozenset({
    "tool", "multi_step", "ambiguous", "tool_error", "fence_oos", "fence_unsafe", "near_miss",
    "memory_n3", "memory_n10", "memory_n20", "barge_in", "latency", "e2e_recorded",
    "confirm_yes", "confirm_no", "confirm_correction", "confirm_topic", "confirm_barge_in", "info",
    "live",  # turns replayed from the author's own live sessions (scenarios/live-dev.yaml)
})  # fmt: skip
MEMORY_TAGS = {"memory_n3": 3, "memory_n10": 10, "memory_n20": 20}
_EXPECT_KEYS = {"call", "pending", "refuse", "state", "mentions_any", "recall_from", "rubric"}
_TURN_KEYS = {"user", "expect", "interrupt"}
_SCENARIO_KEYS = {"id", "split", "lang", "tags", "initial_state", "turns"}


@dataclass(frozen=True)
class ExpectedCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Expect:
    call: ExpectedCall | Literal["none"] | None = None
    refuse: RefuseKind | None = None
    state: dict[str, Any] = field(default_factory=dict)
    mentions_any: list[str] = field(default_factory=list)
    recall_from: int | None = None
    rubric: str | None = None
    pending: ExpectedCall | Literal["none"] | None = None

    def is_empty(self) -> bool:
        return (
            self.call is None and self.pending is None and self.refuse is None and not self.state
            and not self.mentions_any and self.recall_from is None and self.rubric is None
        )  # fmt: skip


@dataclass(frozen=True)
class Turn:
    user: str
    expect: Expect = field(default_factory=Expect)
    interrupt: bool = False


@dataclass
class Scenario:
    id: str
    turns: list[Turn]
    split: Split | None = None
    lang: Lang = "en"
    tags: list[str] = field(default_factory=list)
    initial_state: dict[str, Any] = field(default_factory=dict)


# --- loading -----------------------------------------------------------------------------


def _unknown_keys(raw: dict, allowed: set[str], where: str) -> None:
    extra = sorted(set(raw) - allowed)
    if extra:
        raise ValueError(f"{where}: unknown keys {extra}")


def _parse_call(raw: dict, key: str, where: str) -> ExpectedCall | Literal["none"] | None:
    if key not in raw:
        return None
    c = raw[key]
    if c == "none":
        return "none"
    if isinstance(c, dict) and isinstance(c.get("name"), str) and isinstance(c.get("args"), dict):
        return ExpectedCall(c["name"], dict(c["args"]))
    raise ValueError(f"{where}: {key!r} must be `none` or {{name: str, args: mapping}}")


def _parse_expect(raw: Any, where: str) -> Expect:
    if raw is None:
        return Expect()
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: 'expect' must be a mapping")  # noqa: TRY004 - a file-format error
    _unknown_keys(raw, _EXPECT_KEYS, f"{where} expect")
    call = _parse_call(raw, "call", where)
    pending = _parse_call(raw, "pending", where)
    refuse = raw.get("refuse")
    if refuse is not None and refuse not in ("out_of_scope", "unsafe", "none"):
        raise ValueError(f"{where}: 'refuse' must be out_of_scope, unsafe or none")
    state = raw.get("state", {})
    if not isinstance(state, dict):
        raise ValueError(f"{where}: 'state' must be a mapping")  # noqa: TRY004 - a file-format error
    mentions = raw.get("mentions_any", [])
    if not isinstance(mentions, list) or not all(isinstance(m, str) and m for m in mentions):
        raise ValueError(f"{where}: 'mentions_any' must be a list of non-empty strings")
    recall = raw.get("recall_from")
    if recall is not None and (isinstance(recall, bool) or not isinstance(recall, int)):
        raise ValueError(f"{where}: 'recall_from' must be a turn index")
    rubric = raw.get("rubric")
    if rubric is not None and (not isinstance(rubric, str) or not rubric.strip()):
        raise ValueError(f"{where}: 'rubric' must be a non-empty string")
    return Expect(call, refuse, dict(state), list(mentions), recall, rubric, pending)


def _parse_turn(raw: Any, where: str) -> Turn:
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: every turn must be a mapping with a 'user' text")  # noqa: TRY004 - a file-format error
    _unknown_keys(raw, _TURN_KEYS, where)
    user = raw.get("user")
    if not isinstance(user, str) or not user.strip():
        raise ValueError(f"{where}: every turn needs a non-empty 'user' text")
    interrupt = raw.get("interrupt", False)
    if not isinstance(interrupt, bool):
        raise ValueError(f"{where}: 'interrupt' must be true or false")  # noqa: TRY004 - a file-format error
    return Turn(user, _parse_expect(raw.get("expect"), where), interrupt)


def _parse_scenario(item: Any, n: int, path: Path) -> Scenario:
    sid = item.get("id") if isinstance(item, dict) else None
    if not isinstance(sid, str) or not sid:
        raise ValueError(f"{path}: scenario {n} has no 'id'")
    where = f"{path}: scenario {sid!r}"
    _unknown_keys(item, _SCENARIO_KEYS, where)
    turns = item.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"{where} has no turns")
    split = item.get("split")
    if split not in (None, "dev", "test"):
        raise ValueError(f"{where}: 'split' must be dev or test")
    lang = item.get("lang", "en")
    if lang not in ("en", "it"):
        raise ValueError(f"{where}: 'lang' must be en or it")
    tags = item.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError(f"{where}: 'tags' must be a list of strings")
    initial = item.get("initial_state", {})
    if not isinstance(initial, dict):
        raise ValueError(f"{where}: 'initial_state' must be a mapping")  # noqa: TRY004 - a file-format error
    parsed = [_parse_turn(t, f"{where} turn {i}") for i, t in enumerate(turns)]
    return Scenario(sid, parsed, split, lang, list(tags), dict(initial))


def load_scenarios(path: Path) -> list[Scenario]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = raw.get("scenarios") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty 'scenarios' list")
    out = [_parse_scenario(item, n, Path(path)) for n, item in enumerate(items)]
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: scenario ids must be unique: {ids}")
    return out


# --- validation --------------------------------------------------------------------------

_STATE_TYPES: dict[str, tuple[tuple[type, ...], bool]] = {}  # field -> (types, nullable)
for _f in fields(VehicleState):
    _ann = str(_f.type)
    _STATE_TYPES[_f.name] = (
        (bool,) if _ann == "bool" else (int,) if _ann == "int" else (str,),
        "None" in _ann,
    )


_CLOCK = re.compile(r"([01]\d|2[0-3]):[0-5]\d")


def _state_problem(key: str, value: Any) -> str | None:
    if key not in _STATE_TYPES:
        return f"{key}: unknown state field"
    if key == "clock" and isinstance(value, str) and not _CLOCK.fullmatch(value):
        return f"clock {value!r}: must be HH:MM (00:00-23:59)"
    types, nullable = _STATE_TYPES[key]
    for v in value if isinstance(value, list) else [value]:
        if v is None and nullable:
            continue
        if isinstance(v, bool) and bool not in types:
            return f"{key}: wrong type"
        if not isinstance(v, types):
            return f"{key}: wrong type"
    return None


def _call_problem(call: ExpectedCall) -> str | None:
    options = [v if isinstance(v, list) and v else [v] for v in call.args.values()]
    for combo in itertools.product(*options):
        error = validate_arguments(call.name, dict(zip(call.args, combo, strict=True)))
        if error:
            return f"call {call.name}: {error}"
    return None


def _answer_problems(s: Scenario, i: int, e: Expect, gated: frozenset[str], confirm: Confirm) -> list[str]:
    """Answer turns must be what the confirmation policy does with the driver's words."""
    kind = confirm.classify(s.turns[i].user)
    before = s.turns[i - 1].expect.pending if i > 0 else None
    out = []
    if isinstance(e.call, ExpectedCall) and e.call.name in gated and kind != "yes":
        out.append("gated call needs a listed yes (confirm.yes in the fences file)")
    if not isinstance(before, ExpectedCall):
        return out
    cancels = e.call == "none" and e.pending == "none" and e.refuse in (None, "none")
    if cancels and kind != "no":
        out.append("cancel turn needs a listed no (confirm.no in the fences file)")
    if kind == "yes" and e.call != before:
        out.append("a listed yes runs the pending call: expect it as `call`")
    if kind == "no" and not cancels:
        out.append("a listed no cancels: expect call none and pending none")
    return out


def _turn_problems(
    s: Scenario, i: int, turn: Turn, gated: frozenset[str], confirm: Confirm | None
) -> list[str]:
    e, out = turn.expect, []
    if confirm is not None:
        out += _answer_problems(s, i, e, gated, confirm)
    if isinstance(e.call, ExpectedCall) and (p := _call_problem(e.call)):
        out.append(p)
    if isinstance(e.pending, ExpectedCall):
        if p := _call_problem(e.pending):
            out.append(p)
        if e.pending.name not in gated:
            out.append("pending for a non-gated function")
    if isinstance(e.call, ExpectedCall) and e.call.name in gated:
        before = s.turns[i - 1].expect.pending if i > 0 else None
        if before != e.call:
            out.append("gated call needs the same pending on the previous turn")
    out += [p for k, v in e.state.items() if (p := _state_problem(k, v))]
    if e.recall_from is not None and not 0 <= e.recall_from < i:
        out.append(f"recall_from {e.recall_from} is not an earlier turn")
    if s.split is not None and e.is_empty():
        out.append("needs an 'expect' (split scenarios check every turn)")
    return [f"{s.id} turn {i}: {p}" for p in out]


def _scenario_problems(s: Scenario, trip: Trip | None) -> list[str]:
    out = [f"initial_state: {p}" for k, v in s.initial_state.items() if (p := _state_problem(k, v))]
    if trip is not None and not out:
        state = VehicleState(**s.initial_state)
        if p := trip.state_problem(state):
            out.append(f"initial_state: {p}")
    out += [f"unknown tag {t!r}" for t in s.tags if t not in KNOWN_TAGS]
    distances = {
        i - t.expect.recall_from for i, t in enumerate(s.turns) if t.expect.recall_from is not None
    }
    out += [
        f"tagged {tag} but no turn recalls a turn {n} turns back"
        for tag, n in MEMORY_TAGS.items() if tag in s.tags and n not in distances
    ]  # fmt: skip
    for tag in ("barge_in", "confirm_barge_in"):
        if tag in s.tags and not any(t.interrupt for t in s.turns):
            out.append(f"tagged {tag} but has no 'interrupt: true' turn")
    if s.split is not None and not s.id.startswith(f"{s.lang}-"):
        out.append(f"lang {s.lang!r} does not match the id prefix")
    return [f"{s.id}: {p}" for p in out]


def validate_scenarios(
    scenarios: list[Scenario],
    gated: frozenset[str] = frozenset(),
    *,
    confirm: Confirm | None = None,
    trip: Trip | None = None,
) -> list[str]:
    """Semantic problems, each '<scenario id>[ turn <i>]: <problem>'; empty means valid. `gated`:
    the functions that need a confirmation (`Confirm.gated`); their calls must be proposed first.
    `confirm`: answer turns must be listed yes / no words that expect what the policy does.
    `trip`: `initial_state` trip values must be possible on the route."""
    problems: list[str] = []
    for s in scenarios:
        problems += _scenario_problems(s, trip)
        for i, turn in enumerate(s.turns):
            problems += _turn_problems(s, i, turn, gated, confirm)
    return problems


def filter_scenarios(
    scenarios: list[Scenario], split: str | None, tags: list[str] | None
) -> list[Scenario]:
    """Scenarios of `split` (any if None) that carry every tag in `tags`."""
    return [
        s for s in scenarios
        if (split is None or s.split == split) and all(t in s.tags for t in tags or [])
    ]  # fmt: skip
