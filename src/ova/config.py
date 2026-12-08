"""Typed application configuration loaded from YAML; relative paths resolve against the file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AudioCfg(_Cfg):
    sample_rate: int = 16000  # internal audio: 16 kHz mono float32
    frame_ms: int = 20  # 20 ms = 320 samples

    @property
    def frame_samples(self) -> int:
        return self.sample_rate * self.frame_ms // 1000


class VADCfg(_Cfg):
    model_path: Path
    end_of_turn_silence_ms: int
    min_speech_ms: int = 250
    threshold: float = 0.5


class ASRCfg(_Cfg):
    model_dir: Path
    partial_interval_ms: int


class LLMCfg(_Cfg):
    server_binary: Path
    model_path: Path
    port: int
    ctx: int
    n_gpu_layers: int
    # llama-server `-dev`: comma-separated devices to offload to; "none" = CPU only. Unset = all
    # devices. `n_gpu_layers: 0` alone still lets a GPU build run large prompt batches on the GPU.
    device: str | None = None
    temperature: float
    seed: int
    max_tokens: int
    first_token_budget_ms: int


class TTSCfg(_Cfg):
    model_dir: Path
    speaker_id: int = 0
    speed: float = 1.0


class MemoryCfg(_Cfg):
    enabled: bool = True
    db_path: Path
    history_budget_tokens: int
    facts_budget_tokens: int


class SplitterCfg(_Cfg):
    first_min_chars: int
    max_chars: int


class SessionCfg(_Cfg):
    barge_in_min_speech_ms: int


class ServerCfg(_Cfg):
    host: str
    port: int


class AppConfig(_Cfg):
    config_id: str
    backend_label: str
    audio: AudioCfg = AudioCfg()
    vad: VADCfg
    asr: ASRCfg
    llm: LLMCfg
    tts: TTSCfg
    tts_user: TTSCfg | None = None  # simulated-user voices (bench harness only)
    memory: MemoryCfg
    splitter: SplitterCfg
    session: SessionCfg
    server: ServerCfg
    fences_path: Path
    persona_path: Path
    trip_path: Path
    # Demo only: the trip follows the system clock and advances in real time (ova.agent.trip).
    # Benchmarks refuse it, so their runs stay reproducible.
    trip_live: bool = False
    # Live demo only: the trip runs `trip_time_scale` times faster than real time, starts at a place on
    # the route (default: the route start) and at a simulated clock time HH:MM today (default: now).
    trip_time_scale: float = Field(default=1.0, gt=0)
    trip_start_place: str | None = None
    trip_start_clock: str | None = Field(default=None, pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    # Live demo only: every `navigate_to` is held for the driver's yes, like climate and calls.
    # Benchmarks refuse it: the scorer reads the gated functions from the fences file.
    confirm_navigation: bool = False


class Persona(_Cfg):
    name: str
    description: str


# Config keys (section, key) whose values are filesystem paths; section None = top level.
_PATH_KEYS: tuple[tuple[str | None, str], ...] = (
    ("vad", "model_path"),
    ("asr", "model_dir"),
    ("llm", "server_binary"),
    ("llm", "model_path"),
    ("tts", "model_dir"),
    ("tts_user", "model_dir"),
    ("memory", "db_path"),
    (None, "fences_path"),
    (None, "persona_path"),
    (None, "trip_path"),
)


def _resolve(raw: dict[str, Any], base: Path) -> None:
    for section, key in _PATH_KEYS:
        holder = raw if section is None else raw.get(section)
        if isinstance(holder, dict) and isinstance(holder.get(key), str):
            holder[key] = str((base / holder[key]).resolve())


def load_config(path: Path) -> AppConfig:
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _resolve(raw, path.parent)
    return AppConfig.model_validate(raw)


def load_persona(path: Path) -> Persona:
    return Persona.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
