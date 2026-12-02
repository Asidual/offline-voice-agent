"""Real llama-server + real model. Run with `uv run pytest --run-models`."""

import json
from pathlib import Path

import pytest

from ova.agent.grammar import ToolCall, build_gbnf, parse_output
from ova.agent.vehicle import FUNCTIONS
from ova.config import load_config
from ova.engines.llm import LlamaClient, LlamaServer, LLMDone, TextDelta

pytestmark = pytest.mark.models


def _system_prompt() -> str:
    """Minimal stand-in for the real prompt (built in a later task)."""
    intro = (
        "You are an in-car voice assistant. Answer with one JSON object with the keys "
        "in_scope, call, say, remember, in this order."
    )
    rule = (
        "When the user asks for something a function can do, put the function in `call` as "
        '{"name": <function>, "arguments": {<parameter>: <value>}}, and set `say` to a short '
        "confirmation. Use null for `call` only when no function applies."
    )
    lines = [intro, rule, "Available functions:"]
    for fn in FUNCTIONS:
        params = ", ".join(p.name for p in fn.params)
        lines.append(f"- {fn.name}({params}): {fn.description}")
    return "\n".join(lines)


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
        print(f"\nllama-server startup: {srv.startup_s:.2f} s (pid {srv.pid})")
        yield srv


async def test_grammar_constrained_tool_call(server, llm_cfg):
    client = LlamaClient(f"http://127.0.0.1:{llm_cfg.port}", llm_cfg)
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": "Set the temperature to 22 degrees."},
    ]
    try:
        events = [e async for e in client.stream(messages, build_gbnf(FUNCTIONS))]
    finally:
        await client.aclose()
    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    done = events[-1]
    assert isinstance(done, LLMDone)
    print(f"reply: {text}")
    print(f"timings: {done}")
    assert text.startswith('{"in_scope":')
    output = parse_output(text)
    assert output.call == ToolCall("set_temperature", {"celsius": 22})
    assert done.gen_tokens > 0 and done.prompt_tokens > 0 and done.decode_tps > 0
    json.loads(text)  # compact JSON, nothing before or after


def test_count_tokens(server, llm_cfg):
    client = LlamaClient(f"http://127.0.0.1:{llm_cfg.port}", llm_cfg)
    assert client.count_tokens("hello world") > 0
