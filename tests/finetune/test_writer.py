import json
import random
from collections import Counter
from pathlib import Path

import pytest

from ova.agent.vehicle import FUNCTIONS
from ova.config import load_config
from ova.finetune.plan import FEATURES, plan_cells
from ova.finetune.render import Reply
from ova.finetune.world import random_world
from ova.finetune.writer import (
    WriterError,
    dialogue_schema,
    parse_dialogue,
    pass_two_messages,
    writer_messages,
)

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "default.yaml")


def test_plan_is_seeded_and_covers_every_feature():
    a, b = plan_cells(300, seed=1), plan_cells(300, seed=1)
    assert a == b and a != plan_cells(300, seed=2)
    counts = Counter(f for c in a for f in c.features)
    assert set(counts) == set(FEATURES)
    assert all(3 <= c.n_turns <= 8 for c in a)
    langs = Counter(c.lang for c in a)
    assert 0.08 < langs["it"] / 300 < 0.25


def test_writer_prompt_has_the_runtime_rules_and_the_world():
    cell = plan_cells(1, seed=4)[0]
    world = random_world(random.Random(4))
    system, user = writer_messages(cell, world, CFG)
    for fn in FUNCTIONS:
        assert fn.name in system["content"]
    assert "in_scope" in system["content"] and "confirm" in system["content"].lower()
    assert f"{cell.n_turns} driver lines" in user["content"]
    assert "Phone contacts" in user["content"]


def test_writer_code_never_reads_the_scenarios():
    src = (ROOT / "src" / "ova" / "finetune").glob("*.py")
    for path in src:
        if path.name in ("dedup.py", "__main__.py"):
            continue  # dedup compares against the scenarios after writing; the writer never sees them
        text = path.read_text(encoding="utf-8")
        assert "scenarios/" not in text and "bench.scenarios" not in text and "suite-" not in text, path


def test_schema_fixes_the_number_of_turns_and_each_function_arguments():
    schema = dialogue_schema(4)
    turns = schema["properties"]["turns"]
    assert turns["minItems"] == turns["maxItems"] == 4
    text = json.dumps(schema)
    for fn in FUNCTIONS:
        assert json.dumps(fn.name) in text


def test_parse_dialogue_builds_turns():
    raw = json.dumps({"turns": [
        {"driver": "Fan to three.", "reply": {"in_scope": True, "call": {"name": "set_fan", "arguments": {"level": 3}}, "say": "Fan to 3.", "remember": None}},
        {"driver": "Yes.", "reply": None},
    ]})  # fmt: skip
    turns = parse_dialogue(raw, 2)
    assert turns[0].reply == Reply(True, {"name": "set_fan", "arguments": {"level": 3}}, "Fan to 3.", None)
    assert turns[1].reply is None and turns[1].driver == "Yes."


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"turns": []}),
        json.dumps({"turns": [{"driver": "", "reply": None}]}),
        json.dumps({"turns": [{"driver": "Hi", "reply": {"in_scope": True}}]}),
    ],
)
def test_parse_dialogue_rejects(raw):
    with pytest.raises(WriterError):
        parse_dialogue(raw, 1)


def test_pass_two_prompt_carries_the_result_and_language():
    msgs = pass_two_messages("Quanta benzina ho?", {"fuel_percent": 40}, "it", CFG)
    text = " ".join(m["content"] for m in msgs)
    assert '{"fuel_percent": 40}' in text and "Italian" in text


def test_result_keys_cover_the_new_status_results():
    from ova.finetune.writer import RESULT_KEYS

    assert {"temperature_c", "fan_level", "media_query", "media_state", "volume", "speed_kmh"} <= set(RESULT_KEYS)
