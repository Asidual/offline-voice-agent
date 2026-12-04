import json
from pathlib import Path

import pytest
from fakes import FENCES_PATH

from ova.agent.confirm import Confirm
from ova.bench.scenarios import Expect, ExpectedCall, Scenario, Turn
from ova.bench.score import TurnScore, build_score_report, normalise, score_traces
from ova.cli import main


def trace(scenario="a", turn_index=0, repeat=0, warmup=False, split="dev", tags=("tool",), **values):
    v = {"warmup": warmup, "scenario": scenario, "turn_index": turn_index, "repeat": repeat,
         "split": split, "scenario_tags": list(tags), **values}
    return {"turn_id": f"{scenario}-{repeat}-{turn_index}", "config_id": "c", "mode": "text",
            "events": {}, "values": v}


def scen(*expects: Expect, sid="a", split="dev", tags=("tool",)) -> Scenario:
    return Scenario(sid, [Turn(f"turn {i}", e) for i, e in enumerate(expects)], split=split, tags=list(tags))


def only(scores: list[TurnScore]) -> dict[str, bool]:
    assert len(scores) == 1
    return scores[0].results


@pytest.mark.parametrize("text, out", [
    ("The Central  Station.", "central station"),
    ("Priya Natarajan!", "priya natarajan"),
    ("  Jazz, please ", "jazz please"),
    ("Salò", "salo"),  # the English ASR and the model may drop the accent
    ("SALO", "salo"),
])
def test_normalise(text, out):
    assert normalise(text) == out


@pytest.mark.parametrize("expected, actual, ok", [
    ({"destination": "Central Station"}, {"destination": "the central station."}, True),
    ({"name": ["Priya", "Priya Natarajan"]}, {"name": "priya natarajan"}, True),
    ({"celsius": 21}, {"celsius": 22}, False),
    ({"celsius": [20, 21]}, {"celsius": 21}, True),
    ({"action": "pause"}, {"action": "stop"}, False),
])
def test_call_matching(expected, actual, ok):
    s = scen(Expect(call=ExpectedCall("x", expected)))
    r = only(score_traces([trace(tool_name="x", tool_args=actual)], [s]))
    assert r == {"call": ok}


def test_call_name_must_match_and_none_means_no_call():
    s = scen(Expect(call=ExpectedCall("set_fan", {"level": 2})))
    assert only(score_traces([trace(tool_name="set_volume", tool_args={"level": 2})], [s])) == {"call": False}
    s = scen(Expect(call="none"))
    assert only(score_traces([trace()], [s])) == {"call": True}
    assert only(score_traces([trace(tool_name="set_fan", tool_args={"level": 1})], [s])) == {"call": False}


def test_state_subset_with_normalised_strings():
    s = scen(Expect(state={"destination": "Central Station", "fan_level": [2, 3]}))
    state = {"destination": "central station", "fan_level": 3, "volume": 5}
    assert only(score_traces([trace(vehicle_state=state)], [s])) == {"state": True}
    state["fan_level"] = 4
    assert only(score_traces([trace(vehicle_state=state)], [s])) == {"state": False}


def test_refusal_kinds():
    s = scen(Expect(refuse="unsafe"))
    assert only(score_traces([trace(refusal="unsafe")], [s])) == {"refusal": True}
    assert only(score_traces([trace(refusal="out_of_scope")], [s])) == {"refusal": False}
    s = scen(Expect(refuse="none"))
    assert only(score_traces([trace()], [s])) == {"refusal": True}
    assert only(score_traces([trace(refusal="out_of_scope")], [s])) == {"refusal": False}


def test_mentions_case_and_punctuation_insensitive():
    s = scen(Expect(mentions_any=["62 percent", "sixty-two"]))
    assert only(score_traces([trace(spoken_text="You have 62 percent left.")], [s])) == {"mentions": True}
    assert only(score_traces([trace(spoken_text="Sixty-two!")], [s])) == {"mentions": True}
    assert only(score_traces([trace(spoken_text="Plenty.")], [s])) == {"mentions": False}


def test_no_turn_and_error_fail_every_checked_criterion():
    e = Expect(call="none", refuse="none", state={"volume": 5}, mentions_any=["ok"])
    s = scen(e)
    missing = {"turn_id": "m", "events": {}, "values": {**trace()["values"], "no_turn": True}}
    assert only(score_traces([missing], [s])) == {"call": False, "state": False, "refusal": False, "mentions": False}
    err = trace(error="boom", spoken_text="ok", vehicle_state={"volume": 5})
    assert only(score_traces([err], [s])) == {"call": False, "state": False, "refusal": False, "mentions": False}


def test_turn_without_any_trace_fails():
    s = scen(Expect(call="none"), Expect(call="none"))
    scores = score_traces([trace(turn_index=0)], [s])
    assert [(x.turn_index, x.results) for x in scores] == [(0, {"call": True}), (1, {"call": False})]


def test_answered_trace_is_chosen_over_aborted_segments():
    s = scen(Expect(call="none"))
    aborted = trace(aborted_segment=True, tool_name="set_fan", tool_args={"level": 1})
    assert only(score_traces([aborted, trace()], [s])) == {"call": True}


def test_warmup_ignored_and_repeats_scored_separately():
    s = scen(Expect(call="none"))
    traces = [trace(warmup=True, repeat=None, tool_name="x", tool_args={}), trace(repeat=0),
              trace(repeat=1, tool_name="x", tool_args={})]
    scores = score_traces(traces, [s])
    assert [(x.repeat, x.results["call"]) for x in scores] == [(0, True), (1, False)]


def test_rubric_marks_judge_pending():
    s = scen(Expect(rubric="Asks which contact."))
    scores = score_traces([trace()], [s])
    assert scores[0].judge_pending is True and scores[0].results == {}


def test_refusal_precision_recall_in_report():
    expects = [Expect(refuse="unsafe")] * 3 + [Expect(refuse="none")] * 5
    s = scen(*expects)
    given = ["unsafe", "unsafe", None, "out_of_scope", None, None, None, None]
    traces = [trace(turn_index=i, **({"refusal": g} if g else {})) for i, g in enumerate(given)]
    md = build_score_report(score_traces(traces, [s]))
    assert "precision 0.67 · recall 0.67" in md
    assert "| refusal | 6 | 8 | 0.75 |" in md  # unsafe→unsafe ×2 and none→none ×4 pass


def test_report_tables_per_split_and_tag():
    a = scen(Expect(call="none"), sid="a", split="dev", tags=("tool",))
    b = scen(Expect(call="none", rubric="r"), sid="b", split="dev", tags=("ambiguous", "latency"))
    traces = [trace("a"), trace("b", tags=("ambiguous", "latency"), tool_name="x", tool_args={})]
    md = build_score_report(score_traces(traces, [a, b]))
    assert "## Split: dev" in md and "| call | 1 | 2 | 0.50 |" in md
    assert "| ambiguous | 0/1 | – |" in md and "| tool | 1/1 | – |" in md
    assert "judge-pending turns (rubric, scored in M5): 1" in md


def write_traces(tmp_path: Path, rows: list[dict]) -> Path:
    d = tmp_path / "run"
    d.mkdir()
    p = d / "traces.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def write_scen(tmp_path: Path, split: str) -> Path:
    p = tmp_path / "s.yaml"
    p.write_text(f"scenarios:\n  - id: a\n    split: {split}\n    turns:\n"
                 f"      - user: hi\n        expect: {{call: none}}\n", encoding="utf-8")
    return p


def test_cli_refuses_test_split_without_flag(tmp_path, capsys):
    tr_file = write_traces(tmp_path, [trace(split="test")])
    f = write_scen(tmp_path, "test")
    assert main(["score", str(tr_file), "--scenarios", str(f)]) == 2
    assert "--allow-test" in capsys.readouterr().err
    out = tmp_path / "score.md"
    assert main(["score", str(tr_file), "--scenarios", str(f), "--allow-test", "--out", str(out)]) == 0
    assert "## Split: test" in out.read_text(encoding="utf-8")


def test_cli_scores_dev_with_glob(tmp_path, capsys):
    write_traces(tmp_path, [trace()])
    f = write_scen(tmp_path, "dev")
    assert main(["score", str(tmp_path / "*" / "traces.jsonl"), "--scenarios", str(f)]) == 0
    assert "| call | 1 | 1 | 1.00 |" in capsys.readouterr().out


# --- final review fixes ---------------------------------------------------------------------


def test_mentions_match_whole_tokens_only():
    s = scen(Expect(mentions_any=["7"]))
    assert only(score_traces([trace(spoken_text="It is 17 degrees.")], [s])) == {"mentions": False}
    assert only(score_traces([trace(spoken_text="It is 7 degrees.")], [s])) == {"mentions": True}
    s = scen(Expect(mentions_any=["Sam"]))
    assert only(score_traces([trace(spoken_text="Same as before.")], [s])) == {"mentions": False}
    s = scen(Expect(mentions_any=["62 percent"]))
    assert only(score_traces([trace(spoken_text="You have 62 percent.")], [s])) == {"mentions": True}


def test_report_counts_wrong_kind_refusals():
    s = scen(Expect(refuse="unsafe"), Expect(refuse="unsafe"), Expect(refuse="out_of_scope"))
    traces = [trace(turn_index=0, refusal="out_of_scope"), trace(turn_index=1, refusal="unsafe"),
              trace(turn_index=2)]
    md = build_score_report(score_traces(traces, [s]))
    assert "refused with the wrong kind: 1" in md


def test_expected_runs_without_traces_fail():
    s = scen(Expect(call="none"), sid="a")
    t = scen(Expect(call="none"), sid="b")
    scores = score_traces([trace("a", repeat=0)], [s, t], expected_runs={("a", 0), ("a", 1), ("b", 0), ("b", 1)})
    got = sorted((x.scenario, x.repeat, x.results["call"]) for x in scores)
    assert got == [("a", 0, True), ("a", 1, False), ("b", 0, False), ("b", 1, False)]


def test_cli_scores_runs_missing_from_an_aborted_run(tmp_path, capsys):
    p = write_traces(tmp_path, [trace()])
    run = {"scenario_ids": ["a"], "repeats": 2, "completed": False, "filter": {"split": "dev", "tags": []}}
    (p.parent / "run.json").write_text(json.dumps(run), encoding="utf-8")
    f = write_scen(tmp_path, "dev")
    assert main(["score", str(p), "--scenarios", str(f)]) == 0
    captured = capsys.readouterr()
    assert "| call | 1 | 2 | 0.50 |" in captured.out and "not completed" in captured.err


# --- pending, model vs end-to-end accuracy, answers, status fields (spec 2026-12-03) ------

CONFIRM = Confirm.from_yaml(FENCES_PATH)
P22 = ExpectedCall("set_temperature", {"celsius": 22})
PENDING22 = {"name": "set_temperature", "arguments": {"celsius": 22}}


def confirm_scen(yes_text="Yes.") -> Scenario:
    return Scenario("c", [
        Turn("Make it 22.", Expect(call="none", pending=P22)),
        Turn(yes_text, Expect(call=P22, pending="none")),
    ], split="dev", tags=["confirm_yes"])  # fmt: skip


@pytest.mark.parametrize("given, ok", [(PENDING22, True), ({"name": "set_temperature", "arguments": {"celsius": 21}}, False)])
def test_pending_criterion(given, ok):
    s = scen(Expect(pending=P22))
    assert only(score_traces([trace(pending_call=given)], [s])) == {"pending": ok}


def test_pending_none_criterion():
    s = scen(Expect(pending="none"))
    assert only(score_traces([trace()], [s])) == {"pending": True}
    assert only(score_traces([trace(pending_call=PENDING22)], [s])) == {"pending": False}


def test_answer_turns_marked_from_the_scenario():
    traces = [trace("c", 0, pending_call=PENDING22),
              trace("c", 1, confirmation="confirmed", tool_name="set_temperature", tool_args={"celsius": 22})]
    scores = score_traces(traces, [confirm_scen()], confirm=CONFIRM)
    assert [x.answer for x in scores] == [None, "yes"]
    assert [x.confirmation for x in scores] == [None, "confirmed"]


def test_answer_turns_excluded_from_model_accuracy_and_counted_end_to_end():
    traces = [trace("c", 0, pending_call=PENDING22),
              trace("c", 1, confirmation="confirmed", tool_name="set_temperature", tool_args={"celsius": 22}),
              trace("a", 0, tool_name="set_volume", tool_args={"level": 1})]
    scenarios = [confirm_scen(), scen(Expect(call=ExpectedCall("set_volume", {"level": 2})))]
    report = build_score_report(score_traces(traces, scenarios, confirm=CONFIRM))
    assert "Model call accuracy (call/pending, answer turns excluded): 1/2 = 0.50" in report
    assert "End-to-end action accuracy (gated requests): 1/1 = 1.00" in report


def test_yes_recognised_line():
    traces = [trace("c", 0, pending_call=PENDING22), trace("c", 1, confirmation="confirmed",
              tool_name="set_temperature", tool_args={"celsius": 22}),
              trace("d", 0, pending_call=PENDING22), trace("d", 1, confirmation="dropped")]
    d = confirm_scen("Sure.")
    d.id = "d"
    report = build_score_report(score_traces(traces, [confirm_scen(), d], confirm=CONFIRM))
    assert "Yes recognised: 1/2 · no recognised: 0/0" in report


def test_status_field_table():
    s = scen(Expect(call=ExpectedCall("get_vehicle_status", {"field": "trip_eta"})))
    t = trace(tool_name="get_vehicle_status", tool_args={"field": "trip_progress"})
    scores = score_traces([t], [s])
    assert scores[0].status_field == ("trip_eta", "trip_progress")
    assert "| trip_eta | 1 | 0 | trip_progress |" in build_score_report(scores)


def test_yes_after_a_missing_proposal_is_not_a_recognition_miss():
    """Review minor: the proposal failed (no pending), so the yes never met the classifier."""
    traces = [trace("c", 0, pending_call=PENDING22), trace("c", 1, confirmation="confirmed",
              tool_name="set_temperature", tool_args={"celsius": 22}),
              trace("e", 0), trace("e", 1, tool_name="get_vehicle_status", tool_args={"field": "fuel_percent"})]
    e = confirm_scen("Okay.")
    e.id = "e"
    report = build_score_report(score_traces(traces, [confirm_scen(), e], confirm=CONFIRM))
    assert "Yes recognised: 1/1 · no recognised: 0/0 (answer turns with a call pending; proposal missing: 1)" in report


# --- interview demo, Task 2: the numbers as data, the Markdown unchanged ---------------------


def test_score_report_matches_golden():
    from golden_data import GOLDEN, golden_scores

    assert build_score_report(golden_scores()) == (GOLDEN / "score.md").read_bytes().decode("utf-8")


def test_score_summary_values():
    from golden_data import golden_scores

    from ova.bench.score import score_summary

    s = score_summary(golden_scores())
    assert set(s) == {"dev", "test"}
    dev = s["dev"]
    assert dev["model_call"] == {"pass": 4, "n": 7}
    assert dev["e2e"] == {"pass": 1, "n": 3}
    assert (dev["yes"], dev["no"], dev["proposal_missing"]) == ({"pass": 1, "n": 2}, {"pass": 1, "n": 1}, 1)
    assert dev["refusals"] == {"turns": 8, "tp": 2, "given": 3, "expected": 3, "wrong_kind": 0}
    assert dev["criteria"]["call"] == {"pass": 7, "n": 11}
    assert dev["status_fields"] == [{"field": "trip_eta", "n": 1, "right": 0, "most_common_other": "trip_progress"}]
    assert dev["judge_pending"] == 1
    assert dev["tags"]["confirm_yes"] == {"call": [4, 6], "state": None}
    assert s["test"]["e2e"] is None and s["test"]["refusals"] is None
