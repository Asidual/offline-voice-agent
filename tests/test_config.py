from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ova.config import load_config, load_persona


def test_default_config_loads_and_resolves_paths():
    cfg = load_config(Path("configs/default.yaml"))
    assert cfg.vad.end_of_turn_silence_ms == 500 and cfg.session.barge_in_min_speech_ms == 300
    assert cfg.memory.history_budget_tokens == 256 and cfg.llm.first_token_budget_ms == 1500
    assert cfg.persona_path.is_absolute()


def test_default_config_values_and_relative_paths_resolve_to_config_dir():
    path = Path("configs/default.yaml")
    cfg = load_config(path)
    base = path.resolve().parent
    assert cfg.asr.partial_interval_ms == 400 and cfg.memory.facts_budget_tokens == 256
    assert (cfg.llm.temperature, cfg.llm.seed, cfg.llm.max_tokens, cfg.llm.ctx) == (0.2, 42, 200, 4096)
    assert (cfg.splitter.first_min_chars, cfg.splitter.max_chars) == (25, 200)
    assert (cfg.server.host, cfg.server.port, cfg.llm.port) == ("127.0.0.1", 8765, 8080)
    assert cfg.persona_path == (base / "persona.yaml").resolve()
    assert cfg.llm.model_path.is_absolute() and cfg.vad.model_path.is_absolute()
    assert cfg.memory.enabled and cfg.vad.min_speech_ms == 250 and cfg.vad.threshold == 0.5


def test_persona_is_drafted():
    cfg = load_config(Path("configs/default.yaml"))
    p = load_persona(cfg.persona_path)
    assert p.name != "Assistant" and p.description
    assert len(p.description.split()) <= 60


def test_missing_required_key_is_rejected(tmp_path):
    raw = yaml.safe_load(Path("configs/default.yaml").read_text())
    del raw["llm"]["port"]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError):
        load_config(p)


def test_default_config_points_at_fetched_audio_models_and_user_voices():
    path = Path("configs/default.yaml")
    cfg = load_config(path)
    root = path.resolve().parent.parent
    assert cfg.vad.model_path == root / "models" / "vad" / "silero_vad.onnx"
    assert cfg.asr.model_dir == root / "models" / "asr" / "moonshine"
    assert cfg.tts.model_dir == root / "models" / "tts" / "piper"
    assert cfg.tts_user is not None
    assert cfg.tts_user.model_dir == root / "models" / "tts" / "piper-users"


def _with(tmp_path, **top):
    raw = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    raw.update(top)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return load_config(p)


def test_demo_trip_defaults():
    for name in ("default", "demo-base"):
        cfg = load_config(Path(f"configs/{name}.yaml"))
        assert (cfg.trip_time_scale, cfg.trip_start_place, cfg.trip_start_clock) == (4, "Salò", "21:00")


def test_navigation_confirmation_only_in_the_demo_configs():
    for name in ("default", "demo-base"):
        assert load_config(Path(f"configs/{name}.yaml")).confirm_navigation is True
    assert load_config(Path("configs/finetune/ft-v1.yaml")).confirm_navigation is False


def test_trip_time_scale_must_be_positive(tmp_path):
    assert _with(tmp_path, trip_time_scale=2.5).trip_time_scale == 2.5
    with pytest.raises(ValidationError):
        _with(tmp_path, trip_time_scale=0)


def test_trip_start_clock_must_be_hhmm(tmp_path):
    assert _with(tmp_path, trip_start_clock="09:05").trip_start_clock == "09:05"
    with pytest.raises(ValidationError):
        _with(tmp_path, trip_start_clock="9pm")
    with pytest.raises(ValidationError):
        _with(tmp_path, trip_start_clock="24:00")
