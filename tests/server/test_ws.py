import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeASR, FakeVAD, J, make_deps
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ova.config import load_config
from ova.engines.vad import VADEvent
from ova.server.app import BUSY_CLOSE_CODE, create_app

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"
DISCLOSURE = "Hi, I'm Assistant, an AI assistant. My voice is synthetic."


class Factory:
    """deps_factory over fakes; keeps what it built so tests can inspect it."""

    def __init__(self, outputs=(), texts=("",), vad_script=None, **dep_kw) -> None:
        self.outputs, self.texts, self.vad_script, self.dep_kw = outputs, texts, vad_script, dep_kw
        self.built: list[tuple] = []

    def __call__(self):
        deps = make_deps(list(self.outputs), **self.dep_kw)
        vad, asr = FakeVAD(self.vad_script or {}), FakeASR(list(self.texts))
        self.built.append((deps, vad, asr))
        return deps, vad, asr


def client(factory: Factory) -> TestClient:
    return TestClient(create_app(load_config(CONFIG), factory))


def wait_until(cond, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError("condition not met in time")
        time.sleep(0.01)


def memory_closed(memory) -> bool:
    try:
        memory.context()
    except RuntimeError as exc:
        return "closed" in str(exc)
    except sqlite3.ProgrammingError:  # still open (and owned by the server's thread)
        return False
    return False


def hello(ws, rate: int = 48000) -> None:
    ws.send_json({"type": "hello", "sample_rate": rate})
    assert ws.receive_json() == {"type": "audio_format", "sample_rate": 22050}
    assert ws.receive_json() == {"type": "disclosure", "text": DISCLOSURE}
    assert len(ws.receive_bytes()) == 2205 * 4  # FakeTTS: 0.1 s of Float32 at 22050 Hz


def test_ws_handshake_disclosure_and_audio_in():
    factory = Factory()
    with client(factory) as c:
        with c.websocket_connect("/ws") as ws:
            hello(ws)
            ws.send_bytes(np.zeros(48000, "<f4").tobytes())  # 1 s at 48 kHz
            ws.send_json({"type": "playback", "playing": False})
            _, vad, _ = factory.built[0]
            wait_until(lambda: vad.frames_seen == 50)  # resampled to 16 kHz, 20 ms frames
        page = c.get("/")
    assert page.status_code == 200 and "AI-generated voice" in page.text


def test_audio_turn_over_ws():
    say = "Setting the temperature to 22 degrees."
    factory = Factory(
        [J(call=("set_temperature", {"celsius": 22}), say=say)], ["set the temperature to 22"],
        {0: [VADEvent("speech_start")], 40: [VADEvent("end_of_turn")]},
    )
    with client(factory) as c, c.websocket_connect("/ws") as ws:
        hello(ws, 16000)
        ws.send_bytes(np.zeros(50 * 320, "<f4").tobytes())
        events = []
        while not events or events[-1]["type"] != "metrics":
            msg = ws.receive()
            if msg.get("text") is not None:
                events.append(json.loads(msg["text"]))
    events = [e for e in events if e["type"] != "partial"]  # partials depend on decode timing
    kinds = [e["type"] for e in events]
    assert kinds == ["transcript", "tool_call", "say", "metrics"]
    assert events[1] == {"type": "tool_call", "name": "set_temperature", "arguments": {"celsius": 22}, "ok": True}
    assert events[3]["backend"] == "vulkan-igpu" and "ttfa_ms" in events[3]["metrics"]


def test_second_client_is_rejected_while_one_is_connected():
    factory = Factory()
    with client(factory) as c:
        with c.websocket_connect("/ws") as ws1:
            hello(ws1)
            with c.websocket_connect("/ws") as ws2, pytest.raises(WebSocketDisconnect) as exc:
                ws2.receive_json()
            assert exc.value.code == BUSY_CLOSE_CODE and "one client" in exc.value.reason
        with c.websocket_connect("/ws") as ws3:  # the slot is free again after ws1 left
            hello(ws3)


def test_disconnect_closes_session_and_stops_the_turn():
    factory = Factory(
        [J(say="This answer should never be spoken.")], ["hello"],
        {0: [VADEvent("speech_start")], 40: [VADEvent("end_of_turn")]}, first_token_delay_s=0.3,
    )
    with client(factory) as c:
        with c.websocket_connect("/ws") as ws:
            hello(ws, 16000)
            ws.send_bytes(np.zeros(50 * 320, "<f4").tobytes())
            while (ev := ws.receive_json())["type"] == "partial":
                pass
            assert ev == {"type": "transcript", "text": "hello"}
        deps, _, _ = factory.built[0]
        wait_until(lambda: memory_closed(deps.memory))
        time.sleep(0.4)  # past the LLM's first token
        assert deps.tts.texts == [DISCLOSURE]  # the reply was never synthesized


def test_first_message_must_be_hello():
    with client(Factory()) as c, c.websocket_connect("/ws") as ws:
        ws.send_bytes(np.zeros(320, "<f4").tobytes())
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1008


def test_no_external_urls_in_static_client():
    with client(Factory()) as c:
        for path in ("/", "/app.js", "/mic-worklet.js", "/player-worklet.js", "/style.css"):
            r = c.get(path)
            assert r.status_code == 200, path
            assert "http://" not in r.text and "https://" not in r.text, path
        assert c.get("/docs").status_code == 404  # no Swagger UI (it loads from a CDN)
        assert "default-src 'self'" in c.get("/").headers["content-security-policy"]
