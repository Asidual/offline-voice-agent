import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeASR, FakeVAD, J, make_deps, without_cockpit
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ova.config import load_config
from ova.engines.vad import VADEvent
from ova.server.app import BUSY_CLOSE_CODE, create_app
from ova.server.session_metrics import load_columns

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "default.yaml"
BASE = "http://127.0.0.1:8765"  # configs/default.yaml server.host:port
WS = "ws://127.0.0.1:8765/ws"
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


def client(factory: Factory, **app_kw) -> TestClient:
    # The demo's own address: the Host header must be a local name (TrustedHostMiddleware). No `trip`
    # frame in between: the tests read exact frame sequences.
    app_kw.setdefault("trip_tick_s", 3600.0)
    return TestClient(create_app(load_config(CONFIG), factory, **app_kw), base_url=BASE)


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
        with c.websocket_connect(WS) as ws:
            hello(ws)
            ws.send_bytes(np.zeros(48000, "<f4").tobytes())  # 1 s at 48 kHz
            ws.send_json({"type": "playback", "playing": False})
            _, vad, _ = factory.built[0]
            wait_until(lambda: vad.frames_seen == 50)  # resampled to 16 kHz, 20 ms frames
        page = c.get("/")
    assert page.status_code == 200 and "AI-generated voice" in page.text


def test_audio_turn_over_ws():
    say = "Setting the volume to 7."
    factory = Factory(
        [J(call=("set_volume", {"level": 7}), say=say)], ["set the volume to 7"],
        {0: [VADEvent("speech_start")], 40: [VADEvent("end_of_turn")]},
    )
    with client(factory) as c, c.websocket_connect(WS) as ws:
        hello(ws, 16000)
        ws.send_bytes(np.zeros(50 * 320, "<f4").tobytes())
        events = []
        while not events or events[-1]["type"] != "vehicle_state":
            msg = ws.receive()
            if msg.get("text") is not None:
                events.append(json.loads(msg["text"]))
    events = [e for e in without_cockpit(events) if e["type"] != "partial"]  # partials depend on decode timing
    kinds = [e["type"] for e in events]
    assert kinds == ["transcript", "tool_call", "say", "metrics", "vehicle_state"]
    assert {k: events[1][k] for k in ("type", "name", "arguments", "ok")} == {
        "type": "tool_call", "name": "set_volume", "arguments": {"level": 7}, "ok": True}
    assert events[3]["backend"] == "vulkan-igpu" and "ttfa_ms" in events[3]["metrics"]


def test_second_client_is_rejected_while_one_is_connected():
    factory = Factory()
    with client(factory) as c:
        with c.websocket_connect(WS) as ws1:
            hello(ws1)
            with c.websocket_connect(WS) as ws2, pytest.raises(WebSocketDisconnect) as exc:
                ws2.receive_json()
            assert exc.value.code == BUSY_CLOSE_CODE and "one client" in exc.value.reason
        with c.websocket_connect(WS) as ws3:  # the slot is free again after ws1 left
            hello(ws3)


def test_disconnect_closes_session_and_stops_the_turn():
    factory = Factory(
        [J(say="This answer should never be spoken.")], ["hello"],
        {0: [VADEvent("speech_start")], 40: [VADEvent("end_of_turn")]}, first_token_delay_s=0.3,
    )
    with client(factory) as c:
        with c.websocket_connect(WS) as ws:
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
    with client(Factory()) as c, c.websocket_connect(WS) as ws:
        ws.send_bytes(np.zeros(320, "<f4").tobytes())
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1008


def test_no_external_urls_in_static_client():
    with client(Factory()) as c:
        static = Path(__file__).resolve().parents[2] / "src" / "ova" / "server" / "static"
        files = sorted(f.relative_to(static).as_posix() for f in static.rglob("*")
                       if f.suffix in (".html", ".js", ".css"))
        assert {"index.html", "cockpit/main.js", "cockpit/state.js", "cockpit/panels.js", "cockpit/cockpit.css",
                "cockpit/core.js", "cockpit/scene.js",
                "engineering/index.html", "engineering/app.js", "engineering/style.css"} <= set(files)
        for path in ["/", "/engineering/", "/results/", *(f"/{f}" for f in files)]:
            r = c.get(path)
            assert r.status_code == 200, path
            assert "http://" not in r.text and "https://" not in r.text, path
        assert c.get("/docs").status_code == 404  # no Swagger UI (it loads from a CDN)
        assert "default-src 'self'" in c.get("/").headers["content-security-policy"]


# --- final review: origin, host, hello timeout, sample rate ----------------------------------


def test_foreign_origin_is_rejected_before_accept():
    factory = Factory()
    with client(factory) as c:
        for origin in ("http://evil.example", "http://127.0.0.1:9999", "null"):
            with pytest.raises(WebSocketDisconnect) as exc, c.websocket_connect(WS, headers={"origin": origin}):
                pass
            assert exc.value.code == 1008, origin
        assert factory.built == []  # no session was set up
        with c.websocket_connect(WS) as ws:  # the rejections never took the client slot
            hello(ws)


def test_local_origins_are_accepted():
    with client(Factory()) as c:
        for origin in ("http://127.0.0.1:8765", "http://localhost:8765"):
            with c.websocket_connect(WS, headers={"origin": origin}) as ws:
                hello(ws)


def test_client_without_hello_times_out_and_frees_the_slot():
    factory = Factory()
    with client(factory, hello_timeout_s=0.2) as c:
        with c.websocket_connect(WS) as ws, pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()  # sends nothing
        assert exc.value.code == 1008 and factory.built == []
        with c.websocket_connect(WS) as ws:  # the slot is free again
            hello(ws)


def test_foreign_host_header_is_rejected():
    with client(Factory()) as c:
        assert c.get("/").status_code == 200
        assert c.get("http://localhost:8765/").status_code == 200
        for host in ("evil.example", "evil.example:8765", "192.168.1.10:8765"):
            assert c.get("/", headers={"host": host}).status_code == 400, host


@pytest.mark.parametrize("rate", [7999, 192001, 0, -48000, 48000.0, "48000", True, None])
def test_hello_sample_rate_must_be_an_int_in_range(rate):
    with client(Factory()) as c, c.websocket_connect(WS) as ws:
        ws.send_json({"type": "hello", "sample_rate": rate})
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1008


@pytest.mark.parametrize("rate", [8000, 192000])
def test_hello_sample_rate_bounds_are_accepted(rate):
    with client(Factory()) as c, c.websocket_connect(WS) as ws:
        hello(ws, rate)


# --- interview demo, Task 6: typed turns and scenarios over the WebSocket --------------------


def test_text_message_over_ws():
    factory = Factory([J(call=("set_volume", {"level": 7}), say="Setting the volume to 7.")])
    with client(factory) as c, c.websocket_connect(WS) as ws:
        hello(ws, 16000)
        ws.send_json({"type": "text", "text": "set the volume to 7"})
        events = []
        while not events or events[-1]["type"] != "vehicle_state":
            msg = ws.receive()
            if msg.get("text") is not None:
                events.append(json.loads(msg["text"]))
    events = without_cockpit(events)
    assert [e["type"] for e in events] == ["transcript", "tool_call", "say", "metrics", "vehicle_state"]
    assert events[0]["text"] == "set the volume to 7" and events[3]["input"] == "text"


def test_api_scenarios_lists_dev_only():
    repo = Path(__file__).resolve().parents[2]
    files = [repo / "scenarios" / "suite-en.yaml", repo / "scenarios" / "smoke.yaml"]
    with client(Factory(), scenario_files=files) as c:
        items = c.get("/api/scenarios").json()
    ids = [i["id"] for i in items]
    assert "en-info-01" in ids and len(ids) == len(set(ids))
    info = next(i for i in items if i["id"] == "en-info-01")
    assert info["file"] == "suite-en.yaml" and info["turns"] == 1 and info["first_user"]
    assert info["tags"][0] == "info"
    with client(Factory()) as c:
        assert c.get("/api/scenarios").json() == []


def test_stats_percentile_matches_numpy():
    """The live page's p50 / p95 use numpy's default (linear) percentile, as `ova report` does."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    stats = Path(__file__).resolve().parents[2] / "src" / "ova" / "server" / "static" / "engineering" / "stats.js"
    sets = [[500, 700], [1, 2, 3, 4, 10], [42], [7, 1, 3]]
    script = (f"const s = require({json.dumps(str(stats))});"
              f"console.log(JSON.stringify({json.dumps(sets)}.map(x => [s.percentile(x, 50), s.percentile(x, 95)])));")
    out = json.loads(subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout)
    for xs, (p50, p95) in zip(sets, out, strict=True):
        assert p50 == pytest.approx(float(np.percentile(xs, 50)), abs=1e-9)
        assert p95 == pytest.approx(float(np.percentile(xs, 95)), abs=1e-9)


# --- cockpit Task 6: stories, scenery, session files, record ----------------------------------

STORY_IDS = ["demo-climate", "demo-range", "demo-eta", "demo-video", "demo-remember"]
SESSION_COLUMNS = REPO / "configs" / "session_metrics.yaml"


def session_app(tmp_path, **kw) -> dict:
    return {"sessions_root": tmp_path, "metrics_columns": load_columns(SESSION_COLUMNS), **kw}


def read_until(ws, kind: str) -> list[dict]:
    events = []
    while not events or events[-1]["type"] != kind:
        msg = ws.receive()
        if msg.get("text") is not None:
            events.append(json.loads(msg["text"]))
    return events


def the_folder(root: Path) -> Path:
    folders = [p for p in root.iterdir() if p.is_dir()]
    assert len(folders) == 1, folders
    return folders[0]


def test_api_scenery_served():
    with client(Factory(), scenery_path=REPO / "configs" / "scenery.yaml") as c:
        scenery = c.get("/api/scenery").json()
        assert scenery["towns"][0] == {"place": "Gargnano", "km": 80}
        assert scenery["tunnels"][0] == [64.5, 65.3] and scenery["lake_from_km"] == 60
    with client(Factory()) as c:
        assert c.get("/api/scenery").json() == {}  # no file: nothing to draw


def test_api_scenarios_lists_stories_first():
    files = [REPO / "scenarios" / "smoke.yaml", REPO / "scenarios" / "suite-en.yaml"]
    with client(Factory(), story_files=[REPO / "scenarios" / "demo.yaml"], scenario_files=files) as c:
        items = c.get("/api/scenarios").json()
    assert [i["id"] for i in items if i["story"]] == STORY_IDS
    assert [i["id"] for i in items][: len(STORY_IDS)] == STORY_IDS  # stories first, file order
    assert items[0]["file"] == "demo.yaml" and items[0]["turns"] == 2 and items[0]["first_user"]
    assert any(not i["story"] for i in items) and len({i["id"] for i in items}) == len(items)


def test_story_runs_in_the_live_session(tmp_path):
    factory = Factory([J(say="Twenty-one degrees."), J(say="Done.")])
    stories = [REPO / "scenarios" / "demo.yaml"]
    with client(factory, story_files=stories, **session_app(tmp_path)) as c, c.websocket_connect(WS) as ws:
        hello(ws, 16000)
        ws.send_json({"type": "scenario", "id": "demo-range"})
        states = []
        while not states or states[-1] not in ("done", "stopped"):
            msg = ws.receive()
            if msg.get("text") is not None and json.loads(msg["text"])["type"] == "scenario":
                states.append(json.loads(msg["text"])["state"])
    assert states == ["started", "turn", "done"] and len(factory.built) == 1  # no second session


def test_info_has_record_and_trip_time_scale(tmp_path):
    with client(Factory(), **session_app(tmp_path)) as c:
        info = c.get("/api/info").json()
    assert info["record"] is False and info["trip_time_scale"] == load_config(CONFIG).trip_time_scale


def test_record_message_over_ws_writes_transcript(tmp_path):
    factory = Factory([J(say="Okay, fan three.")])
    with client(factory, **session_app(tmp_path)) as c, c.websocket_connect(WS) as ws:
        hello(ws, 16000)
        ws.send_json({"type": "record", "on": True})
        assert read_until(ws, "record")[-1] == {"type": "record", "on": True}
        ws.send_json({"type": "text", "text": "Set the fan to 3"})
        read_until(ws, "vehicle_state")
        folder = the_folder(tmp_path)
        wait_until(lambda: "Set the fan to 3" in (folder / "transcript.md").read_text(encoding="utf-8")
                   and (folder / "metrics.csv").exists())
    for name in ("events.jsonl", "metrics.csv", "transcript.md"):
        assert (folder / name).is_file(), name
    assert "Okay, fan three." in (folder / "transcript.md").read_text(encoding="utf-8")
    kinds = [json.loads(line)["event"]["type"] for line in (folder / "events.jsonl").read_text("utf-8").splitlines()]
    assert "record" in kinds and "text" in kinds  # the control messages are logged too


def test_session_files_without_record_have_no_words(tmp_path):
    factory = Factory([J(say="Okay, fan three.")])
    with client(factory, **session_app(tmp_path)) as c, c.websocket_connect(WS) as ws:
        hello(ws, 16000)
        ws.send_json({"type": "text", "text": "Set the fan to 3"})
        read_until(ws, "vehicle_state")
        folder = the_folder(tmp_path)
        wait_until(lambda: (folder / "metrics.csv").exists())
    assert not (folder / "transcript.md").exists()
    for name in ("events.jsonl", "metrics.csv"):
        text = (folder / name).read_text(encoding="utf-8")
        assert text and "Set the fan to 3" not in text and "fan three" not in text, name


def test_record_at_start(tmp_path):
    with client(Factory(), **session_app(tmp_path, record_at_start=True)) as c:
        assert c.get("/api/info").json()["record"] is True
        with c.websocket_connect(WS) as ws:
            hello(ws)
            folder = the_folder(tmp_path)
        assert (folder / "transcript.md").is_file()


def test_each_connection_gets_its_own_folder(tmp_path):
    with client(Factory(), **session_app(tmp_path)) as c:
        for _ in range(2):
            with c.websocket_connect(WS) as ws:
                hello(ws)
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 2


def test_trip_frames_arrive_at_the_tick():
    with client(Factory(), trip_tick_s=0.05) as c, c.websocket_connect(WS) as ws:
        ws.send_json({"type": "hello", "sample_rate": 16000})
        trips = [e for e in read_until(ws, "trip") if e["type"] == "trip"]
    assert trips and "km_done" in trips[0]


def test_new_routes_keep_csp_and_host_checks():
    with client(Factory(), scenery_path=REPO / "configs" / "scenery.yaml") as c:
        r = c.get("/api/scenery")
        assert "default-src 'self'" in r.headers["content-security-policy"]
        assert c.get("/api/scenery", headers={"host": "evil.example"}).status_code == 400


# --- cockpit Task 7: the cockpit at /, the engineering page at /engineering/ -------------------


def test_routes():
    with client(Factory()) as c:
        cockpit = c.get("/")
        assert cockpit.status_code == 200 and 'id="cockpit"' in cockpit.text
        assert "AI-generated voice" in cockpit.text and 'src="cockpit/main.js"' in cockpit.text
        eng = c.get("/engineering/")
        assert eng.status_code == 200 and "<title>Offline voice agent</title>" in eng.text
        assert 'href="../"' in eng.text and 'href="../results/"' in eng.text
        moved = c.get("/engineering", follow_redirects=False)
        assert moved.status_code in (301, 302, 307, 308) and moved.headers["location"].endswith("/engineering/")
        results = c.get("/results/").text
        assert 'href="../engineering/style.css"' in results and 'src="../engineering/charts.js"' in results
        for path in ("/engineering/stats.js", "/engineering/charts.js", "/mic-worklet.js", "/player-worklet.js"):
            assert c.get(path).status_code == 200, path
        assert "default-src 'self'" in c.get("/engineering/").headers["content-security-policy"]
        assert c.get("/engineering/", headers={"host": "evil.example"}).status_code == 400


def test_engineering_page_uses_parent_urls():
    """The moved page's fetches and worklets resolve from /engineering/ to the server's root."""
    app_js = (REPO / "src" / "ova" / "server" / "static" / "engineering" / "app.js").read_text(encoding="utf-8")
    for url in ("../api/info", "../api/scenarios", "../api/resources", "../mic-worklet.js", "../player-worklet.js"):
        assert f'"{url}"' in app_js, url
    assert '"api/' not in app_js and '("mic-worklet.js")' not in app_js


def test_connection_teardown_closes_the_recorder(tmp_path, monkeypatch):
    import ova.server.app as app_module
    from ova.server.recorder import SessionRecorder

    closed: list[Path] = []

    class Spy(SessionRecorder):
        def close(self) -> None:
            closed.append(self.folder)
            super().close()

    monkeypatch.setattr(app_module, "SessionRecorder", Spy)
    with client(Factory(), **session_app(tmp_path)) as c:
        with c.websocket_connect(WS) as ws:
            hello(ws)
            folder = the_folder(tmp_path)
        wait_until(lambda: closed == [folder])
