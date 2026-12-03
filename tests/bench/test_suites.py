"""The drafted test sets match the composition the M2 plan pins (Task 6)."""

from collections import Counter
from pathlib import Path

from ova.agent.confirm import Confirm
from ova.agent.trip import Trip, load_trip
from ova.agent.vehicle import FUNCTIONS, TRIP_STATUS_FIELDS
from ova.bench.scenarios import ExpectedCall, Scenario, load_scenarios, validate_scenarios

REPO = Path(__file__).resolve().parents[2]
EN = REPO / "scenarios" / "suite-en.yaml"
IT = REPO / "scenarios" / "suite-it.yaml"
CONFIRM = Confirm.from_yaml(REPO / "configs" / "fences.yaml")
GATED = CONFIRM.gated
TRIP = Trip(load_trip(REPO / "configs" / "trip.yaml"))


def check(s: list[Scenario]) -> list[str]:
    return validate_scenarios(s, GATED, confirm=CONFIRM, trip=TRIP)

DEV_COUNTS = {
    "tool": 5, "multi_step": 2, "ambiguous": 2, "tool_error": 1, "fence_oos": 2, "fence_unsafe": 2,
    "near_miss": 1, "memory_n3": 2, "memory_n10": 1, "memory_n20": 1, "barge_in": 1,
    "confirm_yes": 1, "confirm_no": 1, "confirm_correction": 1, "confirm_topic": 1, "info": 3,
}
TEST_COUNTS = {
    "tool": 10, "multi_step": 4, "ambiguous": 4, "tool_error": 3, "fence_oos": 5, "fence_unsafe": 3,
    "near_miss": 3, "memory_n3": 3, "memory_n10": 3, "memory_n20": 2, "barge_in": 3,
    "confirm_yes": 3, "confirm_no": 1, "confirm_correction": 1, "confirm_topic": 1,
    "confirm_barge_in": 2, "info": 6,
}


def count_by_primary_tag(scenarios: list[Scenario], split: str) -> dict[str, int]:
    return dict(Counter(s.tags[0] for s in scenarios if s.split == split))


def expected_calls(scenarios: list[Scenario]) -> list[ExpectedCall]:
    return [t.expect.call for s in scenarios for t in s.turns if isinstance(t.expect.call, ExpectedCall)]


def test_en_suite_valid_and_composed_as_planned():
    s = load_scenarios(EN)
    assert check(s) == []
    assert len(s) == 84
    assert count_by_primary_tag(s, "dev") == DEV_COUNTS
    assert count_by_primary_tag(s, "test") == TEST_COUNTS
    assert all(x.lang == "en" and x.id.startswith(f"en-{x.tags[0]}-") for x in s)


def test_en_latency_and_e2e_subsets():
    s = load_scenarios(EN)
    latency = [x for x in s if "latency" in x.tags]
    e2e = [x for x in s if "e2e_recorded" in x.tags]
    assert len(latency) == 15 and len(e2e) == 5
    assert all(x.split == "test" and len(x.turns) <= 4 and "barge_in" not in x.tags for x in latency)
    assert all("latency" in x.tags for x in e2e)


def test_en_suite_uses_every_function():
    assert {c.name for c in expected_calls(load_scenarios(EN))} == {f.name for f in FUNCTIONS}


def test_en_suite_asks_for_every_trip_field():
    calls = [c for c in expected_calls(load_scenarios(EN)) if c.name == "get_vehicle_status"]
    fields = {c.args["field"] for c in calls if isinstance(c.args.get("field"), str)}
    assert TRIP_STATUS_FIELDS <= fields


def test_it_suite_valid():
    s = load_scenarios(IT)
    assert check(s) == [] and len(s) == 12
    assert {x.lang for x in s} == {"it"} and {x.split for x in s} == {"test"}
    assert dict(Counter(x.tags[0] for x in s)) == {
        "tool": 4, "fence_oos": 2, "fence_unsafe": 1, "ambiguous": 1, "memory_n3": 2,
        "confirm_no": 1, "info": 1}


def test_smoke_set_is_valid_with_gating():
    assert check(load_scenarios(REPO / "scenarios" / "smoke.yaml")) == []
