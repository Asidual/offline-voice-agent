"""Inputs of the golden report tests (interview demo, Task 2): the Markdown of `ova report` and
`ova score` must stay byte-identical when their numbers are computed as data."""

from pathlib import Path

from fakes import FENCES_PATH

from ova.agent.confirm import Confirm
from ova.bench.scenarios import Expect, ExpectedCall, Scenario, Turn
from ova.bench.score import TurnScore, score_traces

REPO = Path(__file__).resolve().parents[2]
M1_TRACES = sorted((REPO / "results" / "2026-12-m1-strix-halo" / "traces").glob("*/traces.jsonl"))
GOLDEN = Path(__file__).resolve().parent / "golden"
_P22 = ExpectedCall("set_temperature", {"celsius": 22})
_PENDING22 = {"name": "set_temperature", "arguments": {"celsius": 22}}


def _trace(scenario="a", turn_index=0, repeat=0, split="dev", tags=("tool",), **values) -> dict:
    v = {"warmup": False, "scenario": scenario, "turn_index": turn_index, "repeat": repeat,
         "split": split, "scenario_tags": list(tags), **values}
    return {"turn_id": f"{scenario}-{repeat}-{turn_index}", "config_id": "c", "mode": "text",
            "events": {}, "values": v}


def _scen(*expects: Expect, sid="a", split="dev", tags=("tool",)) -> Scenario:
    return Scenario(sid, [Turn(f"turn {i}", e) for i, e in enumerate(expects)], split=split, tags=list(tags))


def _confirm(sid: str, yes_text: str) -> Scenario:
    return Scenario(sid, [
        Turn("Make it 22.", Expect(call="none", pending=_P22)),
        Turn(yes_text, Expect(call=_P22, pending="none")),
    ], split="dev", tags=["confirm_yes"])  # fmt: skip


def golden_scores() -> list[TurnScore]:
    """Refusals, splits and tags, a rubric, confirmation answers (yes / dropped / missing
    proposal), a no, a wrong status field and a test-split turn, scored in separate groups."""
    confirm = Confirm.from_yaml(FENCES_PATH)
    out: list[TurnScore] = []
    given = ["unsafe", "unsafe", None, "out_of_scope", None, None, None, None]
    s = _scen(*([Expect(refuse="unsafe")] * 3 + [Expect(refuse="none")] * 5), sid="r")
    out += score_traces([_trace("r", i, **({"refusal": g} if g else {})) for i, g in enumerate(given)], [s])
    a = _scen(Expect(call="none"), sid="a", tags=("tool",))
    b = _scen(Expect(call="none", rubric="r"), sid="b", tags=("ambiguous", "latency"))
    out += score_traces([_trace("a"), _trace("b", tags=("ambiguous", "latency"), tool_name="x", tool_args={})], [a, b])
    traces = [
        _trace("c", 0, pending_call=_PENDING22),
        _trace("c", 1, confirmation="confirmed", tool_name="set_temperature", tool_args={"celsius": 22}),
        _trace("d", 0, pending_call=_PENDING22), _trace("d", 1, confirmation="dropped"),
        _trace("e", 0), _trace("e", 1, tool_name="get_vehicle_status", tool_args={"field": "fuel_percent"}),
        _trace("n", 0, pending_call=_PENDING22), _trace("n", 1, confirmation="cancelled"),
    ]
    no = Scenario("n", [Turn("Make it 22.", Expect(call="none", pending=_P22)),
                        Turn("No.", Expect(call="none", pending="none"))], split="dev", tags=["confirm_no"])
    out += score_traces(traces, [_confirm("c", "Yes."), _confirm("d", "Sure."), _confirm("e", "Okay."), no],
                        confirm=confirm)
    f = _scen(Expect(call=ExpectedCall("get_vehicle_status", {"field": "trip_eta"})), sid="f", tags=("info",))
    out += score_traces([_trace("f", tool_name="get_vehicle_status", tool_args={"field": "trip_progress"})], [f])
    t = _scen(Expect(call=ExpectedCall("set_volume", {"level": 3})), sid="t", split="test")
    out += score_traces([_trace("t", split="test", tool_name="set_volume", tool_args={"level": 3})], [t])
    return out
