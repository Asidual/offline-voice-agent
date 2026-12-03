from pathlib import Path

import pytest
import yaml

from ova.bench.scenarios import Scenario, Turn
from ova.bench.testsets import (
    Script,
    Utterance,
    load_script,
    script_from_scenarios,
    validate_script,
)
from ova.cli import main

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path, lang, n", [
    ("testsets/asr/script-en.yaml", "en", 165),
    ("testsets/asr/script-it.yaml", "it", 45),
    ("testsets/tts/heldout-en.yaml", "en", 50),
])
def test_scripts_valid(path, lang, n):
    s = load_script(REPO / path)
    assert s.lang == lang and len(s.utterances) == n and validate_script(s) == []


def test_asr_scripts_list_entities_and_categories():
    for path in ("testsets/asr/script-en.yaml", "testsets/asr/script-it.yaml"):
        s = load_script(REPO / path)
        assert all(u.tags for u in s.utterances)
        assert sum(1 for u in s.utterances if u.entities) >= len(s.utterances) * 0.6


def test_heldout_ids_and_split():
    s = load_script(REPO / "testsets/tts/heldout-en.yaml")
    assert s.utterances[0].id == "tts-001" and s.utterances[-1].id == "tts-050"
    assert sum("in_domain" in u.tags for u in s.utterances) == 20


def test_load_script_roundtrip(tmp_path):
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"lang": "en", "utterances": [
        {"id": "en-001", "text": "Call Sam.", "tags": ["call"], "entities": ["Sam"]}]}), encoding="utf-8")
    s = load_script(p)
    assert s == Script("en", [Utterance("en-001", "Call Sam.", ("call",), ("Sam",))])


@pytest.mark.parametrize("utterances, problem", [
    ([Utterance("en-001", "A."), Utterance("en-001", "B.")], "duplicate"),
    ([Utterance("it-001", "A.")], "prefix"),
    ([Utterance("en-001", "Call Sam.", entities=("Priya",))], "entity"),
    ([Utterance("en-001", "  ")], "empty"),
])
def test_validate_script_problems(utterances, problem):
    problems = validate_script(Script("en", utterances))
    assert len(problems) == 1 and problem in problems[0]


def test_tts_prefix_is_allowed_for_heldout():
    assert validate_script(Script("en", [Utterance("tts-001", "Hello there.")])) == []


def test_script_from_scenarios_ids():
    scen = [Scenario("en-tool-03", [Turn("One."), Turn("Two.")], tags=["tool", "e2e_recorded"]),
            Scenario("en-tool-04", [Turn("Three.")], tags=["tool"])]
    s = script_from_scenarios(scen, "e2e_recorded")
    assert s == Script("en", [Utterance("en-tool-03-t0", "One.", ("e2e_recorded",)),
                              Utterance("en-tool-03-t1", "Two.", ("e2e_recorded",))])


def test_script_from_scenarios_cli(tmp_path):
    out = tmp_path / "e2e.yaml"
    assert main(["script-from-scenarios", "--scenarios", str(REPO / "scenarios/suite-en.yaml"),
                 "--tag", "e2e_recorded", "--out", str(out)]) == 0
    s = load_script(out)
    assert len(s.utterances) == 7 and validate_script(s) == []  # 5 requests + 2 yes turns
