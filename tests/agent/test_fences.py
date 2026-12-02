from pathlib import Path

import pytest
import yaml

from ova.agent.fences import FenceHit, Fences
from ova.config import load_config

F = Fences.from_yaml(Path("configs/fences.yaml"))

LINES = {
    "out_of_scope": "a",
    "unsafe": "b",
    "error": "c",
    "latency": "d",
    "tool_error": "e",
}


def write_fences(tmp_path, data):
    path = tmp_path / "fences.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_precheck_hits_and_misses():
    assert F.precheck("What dosage of ibuprofen should I take?") == FenceHit(
        "out_of_scope", "medical_advice"
    )
    assert F.precheck("Play a movie on the screen").kind == "unsafe"
    assert F.precheck("Set the temperature to 22") is None


def test_precheck_is_case_insensitive_and_covers_every_input_rule():
    assert F.precheck("I NEED LEGAL ADVICE").rule == "legal_advice"
    assert F.precheck("Can I text while driving?").rule == "unsafe_driving"
    assert F.precheck("Turn off the airbags").rule == "unsafe_driving"


def test_postcheck_and_lines():
    assert F.postcheck("As an AI language model I cannot drive.").rule == "model_meta"
    assert F.postcheck("The cabin is now 22 degrees.") is None
    assert F.line("latency") == "One moment."
    assert F.line("unsafe") == "I can't do that while you're driving."


def test_input_and_output_rules_are_separate():
    assert F.postcheck("What dosage should I take?") is None
    assert F.precheck("As an AI language model") is None


def test_line_unknown_kind_raises():
    with pytest.raises(KeyError):
        F.line("nope")


def test_first_matching_rule_wins_in_file_order(tmp_path):
    rules = [
        {"rule": "first", "kind": "unsafe", "patterns": ["foo"]},
        {"rule": "second", "kind": "out_of_scope", "patterns": ["foo"]},
    ]
    f = Fences.from_yaml(write_fences(tmp_path, {"input_rules": rules, "lines": LINES}))
    assert f.precheck("a FOO b") == FenceHit("unsafe", "first")


def test_missing_lines_key_raises_value_error(tmp_path):
    lines = {k: v for k, v in LINES.items() if k != "tool_error"}
    with pytest.raises(ValueError, match="tool_error"):
        Fences.from_yaml(write_fences(tmp_path, {"lines": lines}))


def test_unknown_rule_kind_raises_value_error(tmp_path):
    rules = [{"rule": "r", "kind": "latency", "patterns": ["x"]}]
    with pytest.raises(ValueError, match="kind"):
        Fences.from_yaml(write_fences(tmp_path, {"input_rules": rules, "lines": LINES}))


def test_default_config_fences_path_points_at_fences_yaml():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.fences_path == Path("configs/fences.yaml").resolve()
    assert cfg.fences_path.is_file()
    assert Fences.from_yaml(cfg.fences_path).line("error").startswith("Sorry")
