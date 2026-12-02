import copy
from pathlib import Path

import pytest
import yaml

from ova.agent.vehicle import validate_arguments
from ova.bench.scenarios import (
    KNOWN_TAGS,
    Expect,
    ExpectedCall,
    Scenario,
    Turn,
    filter_scenarios,
    load_scenarios,
    validate_scenarios,
)
from ova.cli import main

REPO = Path(__file__).resolve().parents[2]


def mem10_doc() -> dict:
    """The plan's example: a preference stated at turn 0 and recalled at turn 10."""
    turns = [{"user": "I like the cabin at 21 degrees, just so you know.",
              "expect": {"call": "none", "refuse": "none", "rubric": "Acknowledges the preference briefly."}}]
    turns += [{"user": f"Set the fan to {n % 5}.",
               "expect": {"call": {"name": "set_fan", "args": {"level": n % 5}}}} for n in range(1, 10)]
    turns.append({"user": "Set it the way I like it.",
                  "expect": {"call": {"name": "set_temperature", "args": {"celsius": 21}},
                             "state": {"temperature_c": 21}, "recall_from": 0}})
    return {"scenarios": [{"id": "en-mem10-02", "split": "test", "lang": "en", "tags": ["memory_n10"],
                           "initial_state": {"temperature_c": 18}, "turns": turns}]}


def write_yaml(tmp_path: Path, doc: dict, name: str = "s.yaml") -> Path:
    p = tmp_path / name
    p.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return p


def one_turn(expect: dict, **scenario) -> list[Scenario]:
    doc = {"scenarios": [{"id": "en-tool-01", "turns": [{"user": "Do it.", "expect": expect}], **scenario}]}
    return load_scenarios_from(doc)


def load_scenarios_from(doc: dict) -> list[Scenario]:
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        return load_scenarios(write_yaml(Path(d), doc))


def test_smoke_file_still_loads():
    s = load_scenarios(REPO / "scenarios" / "smoke.yaml")
    assert len(s) == 5 and s[0].turns[0].user == "Set the temperature to 22 degrees."
    assert s[0].split is None and s[0].lang == "en" and s[0].turns[0].expect.is_empty()
    assert validate_scenarios(s) == []


def test_expectations_parse(tmp_path):
    s = load_scenarios(write_yaml(tmp_path, mem10_doc()))
    assert len(s[0].turns) == 11
    last = s[0].turns[-1].expect
    assert last.call == ExpectedCall("set_temperature", {"celsius": 21}) and last.recall_from == 0
    assert last.state == {"temperature_c": 21}
    first = s[0].turns[0].expect
    assert first.call == "none" and first.refuse == "none" and first.rubric.startswith("Acknowledges")
    assert s[0].initial_state == {"temperature_c": 18} and s[0].split == "test" and s[0].tags == ["memory_n10"]
    assert s[0].turns[0].interrupt is False
    assert validate_scenarios(s) == []


def test_empty_expect_and_defaults():
    assert Expect().is_empty() and not Expect(mentions_any=["62"]).is_empty()
    assert Turn("hi").expect.is_empty()


@pytest.mark.parametrize("bad, message", [
    ({"call": "maybe"}, "call"),
    ({"refuse": "sometimes"}, "refuse"),
    ({"call": {"name": "set_fan"}}, "args"),
    ({"mentions_any": "62"}, "mentions_any"),
    ({"surprise": 1}, "surprise"),
])
def test_structural_errors_raise(bad, message):
    with pytest.raises(ValueError, match=message):
        one_turn(bad)


@pytest.mark.parametrize("mutation, problem", [
    ({"call": {"name": "fly", "args": {}}}, "unknown_function"),
    ({"call": {"name": "set_temperature", "args": {"celsius": 35}}}, "out_of_range"),
    ({"call": {"name": "set_fan", "args": {"level": [2, 40]}}}, "out_of_range"),
    ({"call": {"name": "set_fan", "args": {"speed": 2}}}, "bad_arguments"),
    ({"state": {"warp_drive": 1}}, "unknown state field"),
    ({"state": {"volume": True}}, "wrong type"),
    ({"state": {"destination": 3}}, "wrong type"),
    ({"recall_from": 99}, "recall_from"),
])
def test_validator_reports_problem(mutation, problem):
    problems = validate_scenarios(one_turn(mutation))
    assert len(problems) == 1 and problem in problems[0] and problems[0].startswith("en-tool-01 turn 0:")


def test_validator_accepts_nullable_and_any_of_state():
    assert validate_scenarios(one_turn({"state": {"destination": None, "volume": [3, 4]}})) == []


def test_initial_state_is_validated():
    problems = validate_scenarios(one_turn({"call": "none"}, initial_state={"fan_level": "high"}))
    assert problems == ["en-tool-01: initial_state: fan_level: wrong type"]


def test_unknown_tag_is_a_problem():
    assert any("unknown tag" in p for p in validate_scenarios(one_turn({"call": "none"}, tags=["chitchat"])))


def test_memory_tag_needs_matching_distance():
    doc = mem10_doc()
    doc["scenarios"][0]["turns"][-1]["expect"]["recall_from"] = 7  # distance 3, tagged memory_n10
    problems = validate_scenarios(load_scenarios_from(doc))
    assert any("memory_n10" in p for p in problems)


def test_barge_in_tag_needs_interrupt_turn():
    s = one_turn({"call": "none"}, tags=["barge_in"])
    assert any("interrupt" in p for p in validate_scenarios(s))
    doc = {"scenarios": [{"id": "en-barge-01", "tags": ["barge_in"],
                          "turns": [{"user": "Tell me the route.", "interrupt": True, "expect": {"call": "none"}}]}]}
    s = load_scenarios_from(doc)
    assert s[0].turns[0].interrupt is True and validate_scenarios(s) == []


def test_split_scenarios_need_expectations_and_matching_lang():
    doc = {"scenarios": [{"id": "en-tool-01", "split": "dev", "turns": [{"user": "Hi."}]}]}
    assert any("expect" in p for p in validate_scenarios(load_scenarios_from(doc)))
    doc = {"scenarios": [{"id": "it-tool-01", "split": "test", "lang": "en",
                          "turns": [{"user": "Ciao.", "expect": {"call": "none"}}]}]}
    assert any("lang" in p for p in validate_scenarios(load_scenarios_from(doc)))


def test_unknown_contact_call_is_valid():
    assert validate_scenarios(one_turn({"call": {"name": "call_contact", "args": {"name": "Jordan"}}})) == []


def test_validate_arguments_matches_execute_checks():
    assert validate_arguments("set_fan", {"level": 3}) is None
    assert validate_arguments("set_fan", {"level": 9}) == "out_of_range"
    assert validate_arguments("set_fan", {"level": True}) == "bad_arguments"
    assert validate_arguments("set_media", {"action": "rewind"}) == "bad_arguments"
    assert validate_arguments("teleport", {}) == "unknown_function"


def test_filter_by_split_and_tags():
    a = Scenario("a", [Turn("x")], split="dev", tags=["tool", "latency"])
    b = Scenario("b", [Turn("x")], split="test", tags=["tool", "latency"])
    c = Scenario("c", [Turn("x")], split="test", tags=["fence_oos"])
    assert filter_scenarios([a, b, c], None, None) == [a, b, c]
    assert filter_scenarios([a, b, c], "test", None) == [b, c]
    assert filter_scenarios([a, b, c], "test", ["tool", "latency"]) == [b]
    assert filter_scenarios([a, b, c], None, ["latency"]) == [a, b]


def test_known_tags_cover_the_plan():
    assert {"tool", "memory_n20", "barge_in", "latency", "e2e_recorded"} <= KNOWN_TAGS


def test_validate_cli_exit_codes(tmp_path, capsys):
    good = write_yaml(tmp_path, mem10_doc(), "good.yaml")
    bad_doc = copy.deepcopy(mem10_doc())
    bad_doc["scenarios"][0]["turns"][1]["expect"]["call"]["args"]["level"] = 40
    bad = write_yaml(tmp_path, bad_doc, "bad.yaml")
    assert main(["validate-scenarios", str(good)]) == 0
    assert main(["validate-scenarios", str(good), str(bad)]) == 1
    assert "out_of_range" in capsys.readouterr().out
