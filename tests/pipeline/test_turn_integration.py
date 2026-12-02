"""Agent turn with the real llama-server + Qwen3 (TTS faked). Run with `uv run pytest --run-models`."""

from pathlib import Path

import pytest
from fakes import RecordingSink, make_deps, tr

from ova.config import load_config
from ova.engines.llm import LlamaClient, LlamaServer
from ova.pipeline.turn import run_agent_turn

pytestmark = pytest.mark.models


@pytest.fixture(scope="module")
def llm_cfg():
    return load_config(Path("configs/default.yaml")).llm


@pytest.fixture(scope="module")
def server(llm_cfg):
    for what, path in (("llama-server binary", llm_cfg.server_binary), ("LLM model", llm_cfg.model_path)):
        if not path.is_file():
            pytest.fail(
                f"{what} missing: {path}. Run `uv run python scripts/fetch_models.py` first.",
                pytrace=False,
            )
    with LlamaServer(llm_cfg) as srv:
        yield srv


async def _turn(llm_cfg, text: str):
    client = LlamaClient(f"http://127.0.0.1:{llm_cfg.port}", llm_cfg)
    deps = make_deps([], llm=client, first_token_budget_ms=llm_cfg.first_token_budget_ms)
    trace = tr()
    try:
        result = await run_agent_turn(deps, text, RecordingSink(), trace)
    finally:
        await client.aclose()
    print(f"\n{text!r} -> spoken={result.spoken} output={result.output}")
    print(f"values={trace.values}")
    return deps, result, trace


async def test_set_temperature_turn(server, llm_cfg):
    deps, result, trace = await _turn(llm_cfg, "Set the temperature to 22 degrees.")
    assert deps.vehicle.temperature_c == 22 and trace.values["tool_ok"] is True
    assert result.spoken and all(s.strip() for s in result.spoken)
    assert result.spoken != [deps.fences.line("error")]


async def test_fuel_question_uses_second_pass(server, llm_cfg):
    _deps, result, trace = await _turn(llm_cfg, "How much fuel do I have left?")
    assert trace.values["tool_name"] == "get_vehicle_status" and trace.values["llm_passes"] == 2
    assert "62" in " ".join(result.spoken)
