"""Localhost web demo: the static browser client at `/` and one voice session per WebSocket at `/ws`.

WebSocket protocol
------------------
client -> server
  - first message, within `HELLO_TIMEOUT_S`: JSON ``{"type":"hello","sample_rate":<int>}`` (the
    microphone's rate, an int in [8000, 192000]); anything else first, or nothing in time, closes
    the socket with code 1008.
  - binary frames: Float32 little-endian mono PCM at that rate (the browser sends 20 ms blocks).
  - JSON ``{"type":"playback","playing":<bool>}`` whenever the client's player starts or stops
    playing agent audio. After it flushes its queue on ``stop_audio`` the client must send
    ``{"type":"playback","playing":false}``; otherwise the session keeps treating the agent as
    active and drops short user segments.
  - JSON ``{"type":"text","text":"..."}``: a typed turn (1-500 characters), echoed back as a
    ``transcript``; refused with a ``notice`` while a turn or a scenario runs.
  - JSON ``{"type":"scenario","id":"..."}`` / ``{"type":"scenario_stop"}``: run one of the
    scenarios of ``GET /api/scenarios`` (fixed trip, its initial state, turns typed one after the
    other) / stop it after the current turn (see ``ova.server.demo``). An id of ``GET
    /api/scenarios`` with ``story`` true is a demo story: it runs in the live session, from the
    drive's current state, instead of a fresh session with a fixed trip.
  - JSON ``{"type":"record","on":<bool>}``: switch Record on or off for this connection (words reach
    ``transcript.md`` and the session files only while it is on); the server answers with a ``record``
    event. A non-bool ``on`` is ignored.
  - JSON ``{"type":"trip_restart"}``: restart the live trip from its start place (refused with a
    ``notice`` while a scenario or story runs).
  - every JSON message the client sends is also logged in the session's ``events.jsonl``
    (``dir`` "in"; the text of a typed turn only while Record is on). Audio frames are not.
server -> client
  - JSON ``{"type":"audio_format","sample_rate":<int>}`` right after hello: the rate of the
    agent's audio (the TTS voice's rate).
  - binary frames: Float32 little-endian mono PCM at that rate (one frame per spoken sentence).
  - JSON events from the session and the agent turn: ``disclosure`` (``text``), ``partial``
    (``text``: the words so far while the user speaks), ``transcript`` (``text``: what was heard,
    or a typed or scripted turn's text), ``say`` (``text``: a sentence whose audio frame follows),
    ``stop_audio`` (flush playback now), ``metrics`` (``turn_id``, ``metrics`` = latencies,
    ``backend``, ``input`` text / voice, per-turn ``timeline``, ``llm`` numbers, ``tool``
    ``{name, ok}`` or null, ``turn_class``, ``excluded`` = the flag that keeps the turn out of
    `ova report`, or null; only for a turn that reached the agent), ``vehicle_state`` (``state``,
    ``trip``; right after ``metrics``); from the demo connection: ``scenario`` (``id``, ``state``
    started / turn / done / stopped, ``of`` = its number of turns, ``index`` on ``turn``) and
    ``notice`` (``text``: a refused request).
  - cockpit events of a turn (every one carries ``turn_id`` and ``t_ms``, ms since the turn's origin,
    null before the origin is marked):
    - ``rules`` ``{stage, hit}``: the fences' verdict; ``stage`` "pre" (the user's text, before the
      model) or "post" (a spoken sentence), ``hit`` null or ``{rule, kind}``. The ``t_ms`` of a
      "post" event is when that rule fired.
    - ``context`` ``{pass, facts, history_turns}``: what went into the prompt of LLM pass ``pass``
      (1 or 2): the memory facts (strings) and the number of earlier turns in the history.
    - ``llm_delta`` ``{pass, i, text}``: piece ``i`` (from 1) of the model's output as it streams.
    - ``llm_done`` ``{pass, gen_tokens, decode_tps, header_at}``: the pass ended; ``header_at`` is the
      ``i`` of the delta that completed ``in_scope`` and ``call``, or null.
    - ``tool_call`` ``{name, arguments, ok, result, pass}``: a function ran; ``result`` is its returned
      data, or ``{"error": ...}`` when ``ok`` is false; ``pass`` is the LLM pass that produced the
      call, null when the driver's "yes" ran it (no model pass did).
    - ``pending_call`` ``{name, arguments}``: a gated call held until the driver's yes.
    - ``answer`` ``{answer, call}``: the code's reading of the driver's reply to a held call,
      ``answer`` "yes" | "no" | "dropped" (any other reply, or a rule hit: the held call is dropped,
      sent before the model runs; once the turn's reply has been spoken the agent says that the call
      did not run, unless the turn was interrupted or holds a new call), ``call`` ``{name, arguments}``.
    - ``sentence`` ``{index, text, stage}``: sentence ``index`` (from 0) of the turn's speech, sent
      twice: ``stage`` "tts" when it goes to the TTS, then "sent" once its audio reached the client.
    - ``memory_saved`` ``{fact}``: a fact stored by "remember", after the turn's speech.
  - ``vad`` ``{"speech": <bool>}``: the voice activity detector's state, when it changes.
  - ``trip``: ``{"type":"trip", **Trip.snapshot}`` (from, to, km_done, km_total, clock, eta,
    speed_kmh, time_scale, fixed, position_km, heading), every ``trip_tick_s`` (1 s) from the
    current session; during a scenario that is the scenario's fixed trip.
  - ``record`` ``{"on": <bool>}``: the answer to a ``record`` message (the state now in force).

HTTP (JSON): ``/api/info`` (with the system panel's data, ``record``: whether a new connection starts
with Record on, and ``trip_time_scale``), ``/api/resources``, ``/api/scenarios`` (demo stories first,
in file order, each entry with ``story`` true/false), ``/api/scenery`` (``configs/scenery.yaml``, the
windshield's towns and tunnels; ``{}`` without the file), ``/api/runs`` and ``/api/runs/{group}/{run}``
(saved benchmark runs, ``ova.server.results``).

Session files: with ``sessions_root`` set, each connection gets a folder ``<root>/<YYYYMMDD-HHMMSS>``
(``ova.server.recorder``) with ``events.jsonl``, ``metrics.csv`` and, while Record is on,
``transcript.md``. The turn traces go to the global trace writer through the recorder, with their
words blanked while Record is off.

One client at a time: the LLM (one llama-server) is a single shared resource, so in M1 a second
connection while one is open is accepted and immediately closed with code 1013 and a reason.
The engines are shared; each connection gets its own Session, VAD, memory session and vehicle.
On disconnect the session is closed: a running turn is cancelled and its output revoked, so no
more of its audio is sent (a synthesis already running in its worker thread finishes, unsent).

Everything is served from this process on 127.0.0.1; the client loads nothing from elsewhere
(enforced in the browser by a ``default-src 'self'`` Content-Security-Policy). Other web pages
open in the same browser cannot use the demo: requests whose Host header is not a local name
(127.0.0.1, localhost, `server.host`) get HTTP 400 (DNS rebinding), and a `/ws` handshake whose
Origin header is not this server's own origin is refused with code 1008 before it is accepted. A
handshake without an Origin header (non-browser clients such as `scripts/e2e_ws_check.py`) is
allowed.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from pathlib import Path

import numpy as np
import psutil
import yaml
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.websockets import WebSocketDisconnect

from ova.audio import resample
from ova.bench.scenarios import Scenario
from ova.config import AppConfig
from ova.runtime import DepsFactory
from ova.server.demo import DemoConnection, demo_scenarios
from ova.server.recorder import SessionRecorder
from ova.server.results import list_runs, run_detail
from ova.server.session_metrics import load_columns
from ova.trace import TraceWriter

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
BUSY_CLOSE_CODE = 1013  # "try again later"
BUSY_REASON = "busy: this M1 demo serves one client at a time"
POLICY_CLOSE_CODE = 1008
HELLO_TIMEOUT_S = 5.0
MIN_SAMPLE_RATE, MAX_SAMPLE_RATE = 8_000, 192_000
LOCAL_HOSTS = ("127.0.0.1", "localhost")
DEFAULT_COLUMNS_FILE = Path(__file__).resolve().parents[3] / "configs" / "session_metrics.yaml"


class WebSocketSink:
    """AudioSink over the WebSocket. Sends are serialised; after the socket is gone they are
    dropped (the receive loop notices the disconnect and closes the session)."""

    def __init__(self, ws: WebSocket, sample_rate: int) -> None:
        self._ws = ws
        self.sample_rate = sample_rate
        self._lock = asyncio.Lock()
        self.closed = False

    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        x = resample(np.asarray(samples, np.float32), sample_rate, self.sample_rate)
        await self._send({"type": "websocket.send", "bytes": x.astype("<f4").tobytes()})

    async def send_event(self, event: dict) -> None:
        await self._send({"type": "websocket.send", "text": json.dumps(event)})

    async def _send(self, message: dict) -> None:
        if self.closed:
            return
        async with self._lock:
            try:
                await self._ws.send(message)
            except (WebSocketDisconnect, RuntimeError, OSError):
                self.closed = True


class ProcessResources:
    """CPU and memory of this process and of llama-server for the system panel. CPU % is the
    share of all logical cores since the previous sample (the first sample reads 0.0). GPU use is
    not readable portably on Windows, so it is reported as not measured."""

    def __init__(self, llm_pid: int | None) -> None:
        self._cores = psutil.cpu_count() or 1
        self._agent = psutil.Process()
        self._llm_pid = llm_pid
        self._llm: psutil.Process | None = None

    def _one(self, proc: psutil.Process) -> dict[str, float]:
        cpu = proc.cpu_percent(None) / self._cores
        return {"cpu_percent": round(cpu, 1), "rss_mb": round(proc.memory_info().rss / 2**20, 1)}

    def sample(self) -> dict:
        llm = None
        if self._llm_pid is not None:
            try:
                if self._llm is None:
                    self._llm = psutil.Process(self._llm_pid)
                llm = self._one(self._llm)
            except psutil.Error:
                self._llm = None
        return {"agent": self._one(self._agent), "llm": llm, "gpu": "not measured"}


def _parse_hello(message: dict) -> int | None:
    """The sample rate from a hello message, or None if `message` is not a valid hello."""
    try:
        hello = json.loads(message.get("text") or "")
    except ValueError:
        return None
    if not isinstance(hello, dict) or hello.get("type") != "hello":
        return None
    rate = hello.get("sample_rate")
    return rate if type(rate) is int and MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE else None


def create_app(
    cfg: AppConfig,
    deps_factory: DepsFactory,
    trace_writer: TraceWriter | None = None,
    lifespan: Callable[[FastAPI], AbstractAsyncContextManager[None]] | None = None,
    hello_timeout_s: float = HELLO_TIMEOUT_S,
    results_root: Path | None = None,
    repo_root: Path | None = None,
    system_info: dict | None = None,
    llm_pid: int | None = None,
    scenario_files: list[Path] | None = None,
    story_files: list[Path] | None = None,
    sessions_root: Path | None = None,
    metrics_columns: list[str] | None = None,
    record_at_start: bool = False,
    scenery_path: Path | None = None,
    trip_tick_s: float = 1.0,
) -> FastAPI:
    # No Swagger/ReDoc pages: they load their assets from a CDN.
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    hosts = list(dict.fromkeys((*LOCAL_HOSTS, cfg.server.host)))
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts, www_redirect=False)
    origins = {f"http://{h}:{cfg.server.port}" for h in hosts}
    busy = False

    @app.middleware("http")
    async def content_security_policy(request: Request, call_next):
        response = await call_next(request)
        host = request.headers.get("host", f"{cfg.server.host}:{cfg.server.port}")
        response.headers["Content-Security-Policy"] = (
            f"default-src 'self'; connect-src 'self' ws://{host}"
        )
        return response

    @app.get("/api/info")
    async def info() -> dict:
        return {
            "backend_label": cfg.backend_label,
            "end_of_turn_silence_ms": cfg.vad.end_of_turn_silence_ms,
            "record": record_at_start,
            "trip_time_scale": cfg.trip_time_scale,
            "system": system_info,
        }

    resources = ProcessResources(llm_pid)
    story_catalogue = demo_scenarios(story_files or [])
    stories = {sid: s for sid, (_, s) in story_catalogue.items()}
    # A story id wins over a scenario with the same id (DemoConnection runs the story).
    catalogue = {sid: v for sid, v in demo_scenarios(scenario_files or []).items() if sid not in stories}
    scenarios = {sid: s for sid, (_, s) in catalogue.items()}
    listing = [(sid, v, True) for sid, v in story_catalogue.items()] + [(sid, v, False) for sid, v in catalogue.items()]

    @app.get("/api/scenarios")
    async def scenario_list() -> list[dict]:
        return [
            {"id": sid, "file": file, "tags": list(s.tags), "turns": len(s.turns), "story": story,
             "first_user": s.turns[0].user if s.turns else ""}
            for sid, (file, s), story in listing
        ]  # fmt: skip

    scenery = _load_scenery(scenery_path)

    @app.get("/api/scenery")
    async def scenery_data() -> dict:
        return scenery

    @app.get("/api/resources")
    async def process_resources() -> dict:
        return await asyncio.to_thread(resources.sample)

    @app.get("/api/runs")
    async def runs() -> list[dict]:
        return [] if results_root is None else await asyncio.to_thread(list_runs, results_root)

    @app.get("/api/runs/{group}/{run}")
    async def run(group: str, run: str) -> dict:
        detail = None
        if results_root is not None:
            root = repo_root if repo_root is not None else results_root.parent
            # The id is only compared with the listed runs; it never becomes a path.
            detail = await asyncio.to_thread(run_detail, results_root, root, f"{group}/{run}")
        if detail is None:
            raise HTTPException(status_code=404, detail="no such run")
        return detail

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        nonlocal busy
        origin = ws.headers.get("origin")
        if origin is not None and origin not in origins:  # another web page in the browser
            log.warning("refused a /ws handshake from origin %.80s", origin)
            await ws.close(POLICY_CLOSE_CODE)
            return
        await ws.accept()
        if busy:
            await ws.close(BUSY_CLOSE_CODE, BUSY_REASON)
            return
        busy = True
        try:
            await _serve_client(
                ws, cfg, deps_factory, trace_writer, hello_timeout_s, scenarios, stories,
                sessions_root, metrics_columns, record_at_start, trip_tick_s,
            )
        finally:
            busy = False

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def _load_scenery(path: Path | None) -> dict:
    """The windshield scenery (display only) as a dict; `{}` without a file or when it is unreadable."""
    if path is None:
        return {}
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        log.exception("reading the scenery file %s failed", path)
        return {}
    return data if isinstance(data, dict) else {}


async def _serve_client(
    ws: WebSocket,
    cfg: AppConfig,
    deps_factory: DepsFactory,
    trace_writer: TraceWriter | None,
    hello_timeout_s: float,
    scenarios: dict[str, Scenario],
    stories: dict[str, Scenario] | None = None,
    sessions_root: Path | None = None,
    metrics_columns: list[str] | None = None,
    record_at_start: bool = False,
    trip_tick_s: float = 1.0,
) -> None:
    try:
        first = await asyncio.wait_for(ws.receive(), hello_timeout_s)
    except TimeoutError:  # the caller's `finally` frees the client slot
        await ws.close(POLICY_CLOSE_CODE, f"no hello within {hello_timeout_s:g} s")
        return
    if first["type"] == "websocket.disconnect":
        return
    in_rate = _parse_hello(first)
    if in_rate is None:
        await ws.close(POLICY_CLOSE_CODE, 'expected {"type":"hello","sample_rate":<int>} first')
        return
    sink = WebSocketSink(ws, 0)  # the rate is the agent voice's, known once the session exists
    recorder = None
    if sessions_root is not None:
        columns = metrics_columns if metrics_columns is not None else load_columns(DEFAULT_COLUMNS_FILE)
        recorder = SessionRecorder(sessions_root, columns, record_at_start, trace_writer)
        recorder.log_control({"type": "hello", "sample_rate": in_rate})
        log.info("session folder: %s (record %s)", recorder.folder, "on" if recorder.record else "off")
    out = recorder.wrap(sink) if recorder else sink  # every event also goes to events.jsonl
    conn = DemoConnection(
        cfg, deps_factory, out, recorder or trace_writer, scenarios, stories,
        recorder=recorder, trip_tick_s=trip_tick_s,
    )
    try:
        sink.sample_rate = await conn.open()
        await out.send_event({"type": "audio_format", "sample_rate": sink.sample_rate})
        await conn.disclose()
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                data = message["bytes"]
                if len(data) % 4:
                    log.warning("dropped a binary frame of %d bytes (not Float32)", len(data))
                    continue
                await conn.push_audio(np.frombuffer(data, "<f4"), in_rate)
            else:
                await _on_text(conn, message.get("text") or "", recorder)
    except WebSocketDisconnect:
        pass
    finally:
        sink.closed = True
        try:
            # Its own task, so that it completes even if this handler is being cancelled.
            await asyncio.shield(asyncio.ensure_future(conn.close()))
        finally:
            if recorder is not None:
                recorder.close()  # after the session: its last events are logged first


async def _on_text(conn: DemoConnection, text: str, recorder: SessionRecorder | None = None) -> None:
    try:
        msg = json.loads(text)
    except ValueError:
        log.warning("ignored a non-JSON text frame")
        return
    kind = msg.get("type") if isinstance(msg, dict) else None
    if recorder is not None and isinstance(msg, dict):
        recorder.log_control(msg)
    if kind == "playback" and isinstance(msg.get("playing"), bool):
        conn.set_client_playing(msg["playing"])
    elif kind == "text":
        await conn.on_text(msg.get("text"))
    elif kind == "scenario":
        await conn.on_scenario(msg.get("id"))
    elif kind == "scenario_stop":
        conn.on_scenario_stop()
    elif kind == "record":
        await conn.on_record(msg.get("on"))
    elif kind == "trip_restart":
        await conn.on_trip_restart()
    else:
        log.warning("ignored client message %.80s", text)
