"""Interview demo, Task 5: the system panel's data and the live process resources."""

import os

import pytest
from fastapi.testclient import TestClient
from test_ws import BASE, CONFIG, Factory

from ova.config import load_config
from ova.server import sysinfo
from ova.server.app import create_app


@pytest.fixture(autouse=True)
def fast_host(monkeypatch):
    monkeypatch.setattr(sysinfo, "host_info", lambda: ({"cpu": "test-cpu"}, {}))
    monkeypatch.setattr(sysinfo, "software_info", lambda: ({"python": "3.12"}, {}))


def test_system_info_models_and_quant():
    info = sysinfo.build_system_info(load_config(CONFIG), None, None, 1.5)
    assert [m["role"] for m in info["models"]] == ["LLM", "VAD", "ASR", "TTS (agent voice)"]
    llm = info["models"][0]
    # The demo runs LoRA v1, built locally: found in the manifest's `built` section, not `assets`.
    assert llm["quant"] == "q4_k_m" and llm["licence"] == "Apache-2.0"
    assert llm["asset"] == "qwen3-1.7b-lora-v1-q4_k_m"
    assert info["models"][2]["quant"] == "int8"  # from the asset URL's archive name
    assert info["host"] == {"cpu": "test-cpu"} and info["engines_load_s"] == 1.5
    assert info["settings"]["end_of_turn_silence_ms"] == 500 and info["settings"]["ctx"] == 4096
    assert "llama_cpp" in info["unavailable"]


def client(**kw) -> TestClient:
    return TestClient(create_app(load_config(CONFIG), Factory(), **kw), base_url=BASE)


def test_api_info_includes_system():
    with client(system_info={"config_id": "x"}) as c:
        info = c.get("/api/info").json()
    assert info["backend_label"] == "vulkan-igpu" and info["end_of_turn_silence_ms"] == 500
    assert info["system"] == {"config_id": "x"}


def test_api_resources_shape():
    with client(llm_pid=os.getpid()) as c:
        c.get("/api/resources")
        r = c.get("/api/resources").json()
    for block in (r["agent"], r["llm"]):
        assert isinstance(block["cpu_percent"], float) and block["rss_mb"] > 0
    assert r["gpu"] == "not measured"
    with client() as c:
        assert c.get("/api/resources").json()["llm"] is None
