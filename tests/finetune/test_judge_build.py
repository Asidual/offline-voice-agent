import json
from pathlib import Path

from ova.config import load_config
from ova.finetune.build import build, read_jsonl
from ova.finetune.dedup import NearDuplicates, reference_lines
from ova.finetune.judge import judge_messages, verdict_ok

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "default.yaml")

FUEL = {"name": "get_vehicle_status", "arguments": {"field": "fuel_percent"}}
TEMP = {"name": "set_temperature", "arguments": {"celsius": 22}}


def rep(call=None, say="", remember=None):
    return {"in_scope": True, "call": call, "say": say, "remember": remember}


def record(rid="d00000", problems=(), lines=("How much fuel is left?", "Set it to 22.", "Yes.")):
    transcript = [
        {"driver": lines[0], "handled_by": "model", "replies": [rep(FUEL), rep(None, "It's 40 percent.")],
         "tool_result": {"fuel_percent": 40}, "spoken": "It's 40 percent."},
        {"driver": lines[1], "handled_by": "model", "replies": [rep(TEMP, "Setting 22 degrees.")],
         "tool_result": None, "spoken": "I'll set the temperature to 22 degrees. Shall I go ahead?"},
        {"driver": lines[2], "handled_by": "confirmation", "replies": [], "tool_result": None,
         "spoken": "Done, 22 degrees."},
    ]  # fmt: skip
    examples = [
        {"turn": 0, "pass_n": 1, "messages": [{"role": "user", "content": lines[0]}], "target": "t0"},
        {"turn": 0, "pass_n": 2, "messages": [{"role": "tool", "content": "{}"}], "target": "t0b"},
        {"turn": 1, "pass_n": 1, "messages": [{"role": "user", "content": lines[1]}], "target": "t1"},
    ]
    return {
        "id": rid, "cell": {"lang": "en"}, "problems": list(problems), "transcript": transcript,
        "turns": [{"driver": x} for x in lines], "examples": examples,
    }  # fmt: skip


def test_judge_sees_every_reply_the_result_and_the_car_lines():
    messages, ids = judge_messages(record(), CFG)
    user = messages[1]["content"]
    assert ids == ["R1", "R2", "R3"]
    assert user.index("Result: {\"fuel_percent\": 40}") < user.index("R2:")
    assert "[car] I'll set the temperature to 22 degrees. Shall I go ahead?" in user
    assert "[car] Done, 22 degrees." in user
    assert "set_temperature" in messages[0]["content"]


def verdicts(*oks, natural=True):
    return json.dumps({
        "verdicts": [{"reply": f"R{i + 1}", "problem": "" if ok else "wrong field", "ok": ok} for i, ok in enumerate(oks)],
        "driver_lines_natural": natural,
    })  # fmt: skip


def test_verdict_ok_needs_every_reply_ok_and_natural_lines():
    ids = ["R1", "R2"]
    assert verdict_ok(verdicts(True, True), ids) == (True, [])
    keep, problems = verdict_ok(verdicts(True, False), ids)
    assert not keep and problems == ["R2: wrong field"]
    assert not verdict_ok(verdicts(True), ids)[0]
    assert not verdict_ok(verdicts(True, True, natural=False), ids)[0]
    assert not verdict_ok("{not json", ids)[0]


def test_near_duplicates_catch_copies_and_light_edits_only():
    dups = NearDuplicates(["What's the range left?", "Play some jazz for me."])
    assert dups.match("what's the range left") is not None
    assert dups.match("What's the range left now?") is not None
    assert dups.match("How far can this tank take me?") is None


def test_reference_lines_cover_every_suite_turn():
    lines = reference_lines(sorted((ROOT / "scenarios").glob("suite-*.yaml")))
    assert len(lines) > 150


def test_build_keeps_only_clean_judged_unique_dialogues(tmp_path):
    dialogues = [
        record("d00000"),
        record("d00001", problems=["turn 1: say is empty"]),
        record("d00002"),
        record("d00003", lines=("Play some jazz for me.", "Set it to 22.", "Yes.")),
        record("d00004"),
    ]
    judged = [
        {"id": "d00000", "keep": True}, {"id": "d00002", "keep": False},
        {"id": "d00003", "keep": True}, {"id": "d00004", "keep": True},
    ]  # fmt: skip
    stats = build(dialogues, judged, NearDuplicates(["Play some jazz for me."]), tmp_path)
    assert stats["kept_dialogues"] == 2
    assert stats["dropped"] == {"replay or writer problem": 1, "judge": 1, "near-duplicate of a scenario turn": 1}
    assert stats["near_duplicates"][0]["id"] == "d00003"
    rows = read_jsonl(tmp_path / "train.jsonl") + read_jsonl(tmp_path / "val.jsonl")
    assert len(rows) == 6 and {r["id"][:6] for r in rows} == {"d00000", "d00004"}
    assert len(read_jsonl(tmp_path / "val.jsonl")) == 3  # one whole dialogue, never split across files
    assert rows[0]["messages"] and rows[0]["target"]


class _FakeJudge:
    def __init__(self, raw: str) -> None:
        self.raw, self.calls = raw, 0

    async def complete(self, messages, schema, temperature, max_tokens):
        self.calls += 1
        return self.raw


def test_recheck_judges_only_rejected_dialogues_once_and_build_uses_the_last_verdict(tmp_path):
    import asyncio

    from ova.finetune.judge import judge_all

    out = tmp_path / "verdicts.jsonl"
    out.write_text(
        json.dumps({"id": "d00000", "keep": True, "problems": [], "raw": ""}) + "\n"
        + json.dumps({"id": "d00001", "keep": False, "problems": ["R3: x"], "raw": ""}) + "\n",
        encoding="utf-8",
    )  # fmt: skip
    judge = _FakeJudge(verdicts(True, True, True))
    records = [record("d00000"), record("d00001")]
    counts = asyncio.run(judge_all(records, CFG, judge, out, concurrency=2, recheck=True))
    assert counts == {"judged": 1, "kept": 1} and judge.calls == 1
    asyncio.run(judge_all(records, CFG, judge, out, concurrency=2, recheck=True))
    assert judge.calls == 1  # already rechecked: never judged a third time
    stats = build(records, read_jsonl(out), NearDuplicates([]), tmp_path / "ds")
    assert stats["kept_dialogues"] == 2


def test_judge_is_told_that_an_empty_refusal_is_the_right_form():
    system = judge_messages(record(), CFG)[0][0]["content"]
    assert "in_scope false with call null, say \"\" and remember null is the correct reply" in system
