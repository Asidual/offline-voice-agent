"""What the demo's system panel shows: models, hardware, software and key settings (spec 2026-12-04).

Computed once when `ova serve` starts, from the same sources as a benchmark's `run.json`
(`ova.bench.runinfo`), so the panel and the saved runs describe the machine the same way.
"""

from __future__ import annotations

import re
from typing import Any

from ova.bench.runinfo import host_info, llama_info, model_files, software_info
from ova.config import AppConfig

# Config field -> what the panel calls it; the server binary and the simulated-user voices are
# not models of the agent.
ROLES = {
    "llm.model_path": "LLM",
    "vad.model_path": "VAD",
    "asr.model_dir": "ASR",
    "tts.model_dir": "TTS (agent voice)",
}
_QUANT = re.compile(r"(?i)(q\d_k_[a-z]+|q\d_\d|q\d_k|bf16|f16|int8)")


def _quant(*names: str) -> str | None:
    for name in names:
        m = _QUANT.search(name or "")
        if m:
            return m.group(1).lower()
    return None


def build_system_info(
    cfg: AppConfig,
    llama_command: list[str] | None,
    llm_startup_s: float | None,
    engines_load_s: float | None,
) -> dict[str, Any]:
    unavailable: dict[str, str] = {}
    files, missing = model_files(cfg)
    unavailable.update(missing)
    models = []
    for f in files.get("files") or []:
        role = ROLES.get(f.get("used_as", ""))
        if role is None:
            continue
        models.append({
            "role": role,
            "file": f.get("path"),
            "asset": f.get("asset"),
            "quant": _quant(str(f.get("path")), str(f.get("asset")), str(f.get("url"))),
            "licence": f.get("licence"),
        })  # fmt: skip
    models.sort(key=lambda m: list(ROLES.values()).index(m["role"]))
    host, missing = host_info()
    unavailable.update(missing)
    software, missing = software_info()
    unavailable.update(missing)
    llama, missing = llama_info(cfg, llama_command)
    unavailable.update(missing)
    return {
        "config_id": cfg.config_id,
        "backend_label": cfg.backend_label,
        "models": models,
        "host": host,
        "software": software,
        "llama_cpp": {"tag": llama.get("tag"), "version_output": llama.get("version_output")},
        "settings": {
            "end_of_turn_silence_ms": cfg.vad.end_of_turn_silence_ms,
            "min_speech_ms": cfg.vad.min_speech_ms,
            "ctx": cfg.llm.ctx,
            "temperature": cfg.llm.temperature,
            "max_tokens": cfg.llm.max_tokens,
            "n_gpu_layers": cfg.llm.n_gpu_layers,
            "first_token_budget_ms": cfg.llm.first_token_budget_ms,
        },
        "llm_startup_s": llm_startup_s,
        "engines_load_s": engines_load_s,
        "unavailable": unavailable,
    }
