"""`ova serve` checks its inputs before it starts llama-server (cockpit Task 6)."""

import logging
from pathlib import Path

import pytest

from ova import cli
from ova.config import load_config

REPO = Path(__file__).resolve().parents[1]
CFG = load_config(REPO / "configs" / "default.yaml")
COLUMNS = REPO / "configs" / "session_metrics.yaml"


def test_good_inputs_give_the_columns():
    assert cli._check_serve_inputs(CFG, COLUMNS)[:2] == ["turn_id", "time"]


def test_unknown_column_is_reported(tmp_path, caplog):
    bad = tmp_path / "cols.yaml"
    bad.write_text("columns: [turn_id, nonsense_ms]\n", encoding="utf-8")
    with caplog.at_level(logging.ERROR, logger="ova"):
        assert cli._check_serve_inputs(CFG, bad) is None
    assert "nonsense_ms" in caplog.text


def test_start_place_off_the_route_is_reported(caplog):
    cfg = CFG.model_copy(update={"trip_live": True, "trip_start_place": "Atlantis"})
    with caplog.at_level(logging.ERROR, logger="ova"):
        assert cli._check_serve_inputs(cfg, COLUMNS) is None
    assert "Atlantis" in caplog.text


@pytest.mark.parametrize("update", [{"trip_start_place": "Atlantis", "trip_live": True}])
def test_serve_exits_2_before_starting_llama(monkeypatch, update):
    monkeypatch.setattr(cli, "load_config", lambda path: CFG.model_copy(update=update))
    started = []
    monkeypatch.setattr("ova.engines.llm.LlamaServer", lambda *a, **k: started.append(1))
    assert cli.serve(REPO / "configs" / "default.yaml") == 2
    assert started == []
