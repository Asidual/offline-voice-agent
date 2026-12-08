"""End-to-end check of the localhost demo with the real models (M1 Task 11, ruling R18).

It documents how M1's web demo was verified without a human at the microphone:

1. starts `ova serve` as a subprocess (real llama-server + Qwen3, Silero VAD, Moonshine, Piper)
   and waits until it answers;
2. fetches the pages and their static files (the cockpit at `/`, the engineering view at
   `/engineering/`): `/` must contain `AI-generated voice` and no file
   may reference an http(s) URL outside 127.0.0.1 / localhost;
3. connects to `/ws` as the browser would (hello at 48 kHz, 20 ms Float32 blocks streamed at
   real-time pace, silence between utterances) and emulates the browser's player (it reports
   `playback` true/false from the duration of the audio it receives, and flushes on
   `stop_audio`). User speech is synthesised with the simulated-user voice (`tts_user`, Piper
   LibriTTS-R). Checks:
   (a) "Set the temperature to 22 degrees." -> pending_call set_temperature {"celsius": 22} and
       the spoken confirmation question, no tool_call yet; then "Yes." -> tool_call
       set_temperature {"celsius": 22} ok, and agent audio received (spec 2026-12-03);
   (b) "How much fuel do I have left?" -> a spoken line (say) mentioning 62;
   (c) a long request, then the user speaks again while the reply is playing -> stop_audio
       arrives within BARGE_IN_BOUND_MS (600 ms) of the second utterance's speech onset (the
       first of 3 consecutive 10 ms windows above -40 dBFS RMS, see `speech_onset_ms`; the time
       from the clip's first sample is printed too), and no audio of the interrupted turn
       arrives after it;
   (t) interview demo: a typed turn ("What time is it?") is echoed as a transcript and its
       metrics carry input "text" and a timeline ending at first_audio_out, then vehicle_state;
   (s) interview demo: the dev scenario en-info-01 runs with the fixed trip (events started,
       turn 0, done) and the reply mentions 62 (km left);
   (e) cockpit events: the typed turn (t) also produced `rules`, `context`, `llm_delta`, `llm_done`
       and `sentence` events and, within a few seconds, a `trip` frame (spec 2026-12-08);
   (y) cockpit story: `demo-eta` runs in the live session (events started, turn 0, done) and its
       `tool_call` carries a `result`;
   (f) session files: the newest folder of data/sessions/ made by this run has `events.jsonl`
       (with a typed turn's `in` message and the `tool_call`) and `metrics.csv` (header and one row
       per turn), no `transcript.md` (Record is off), and none of the typed words in either file;
   (d) psutil: the ova server process tree (python + llama-server) has no connection to a
       non-loopback address;
4. stops the server with Ctrl+Break and checks that llama-server is gone (no orphan).

Usage: uv run python scripts/e2e_ws_check.py [--config configs/default.yaml]
Exit code 0 when every check passes. Server output goes to data/logs/e2e-serve-<stamp>.log.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import re
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import psutil
from websockets.asyncio.client import connect

from ova.audio import resample
from ova.config import load_config
from ova.engines.tts import PiperTTS

MIC_RATE = 48000  # what a browser AudioContext typically runs at
BLOCK = MIC_RATE * 20 // 1000  # 20 ms
TURN_TIMEOUT_S = 60.0
# Task 11 Step 5(c) asks for playback to stop "within ~0.5 s"; this bound adds tolerance. It is
# measured from the barge-in clip's speech onset: the synthetic voice starts each clip with
# ~80-140 ms of near-silence, which is not user speech (R20).
BARGE_IN_BOUND_MS = 600
# Speech onset: the first of ONSET_MIN_WINDOWS consecutive 10 ms windows above -40 dBFS RMS. The
# LibriTTS-R voice's noise floor at clip start is about -40 to -60 dBFS and single windows cross
# -40 dBFS (e.g. -37 dB at 10 ms, then -41/-55) well before the speech, which rises to about
# -30 dBFS; requiring 30 ms above the level skips those isolated windows.
ONSET_WINDOW_MS = 10
ONSET_DBFS = -40.0
ONSET_MIN_WINDOWS = 3
URL_RE = re.compile(r"""https?://[^\s"'<>)`]+""")
STATIC_PATHS = (
    "/", "/cockpit/main.js", "/cockpit/state.js", "/cockpit/panels.js", "/cockpit/cockpit.css",
    "/cockpit/core.js", "/cockpit/scene.js", "/cockpit/timeline.js",
    "/mic-worklet.js", "/player-worklet.js",
    "/engineering/", "/engineering/app.js", "/engineering/style.css", "/engineering/stats.js",
    "/engineering/charts.js",
)

UTT_A = "Set the temperature to 22 degrees."
UTT_A_YES = "Yes."
UTT_B = "How much fuel do I have left?"
UTT_C_LONG = "Tell me the full status of the car: the fuel, the range, the temperature and the music."
UTT_C_BARGE = "Stop, that's enough, thank you."


UTT_TYPED = "What time is it?"
STORY_ID = "demo-eta"  # "When do we get to Riva del Garda?": a tool call with a result
COCKPIT_TURN_EVENTS = ("rules", "context", "llm_delta", "llm_done", "sentence")
SESSIONS_DIR = Path("data/sessions")  # where `ova serve` writes the session folders
SCENARIO_ID = "en-info-01"  # one turn, fixed trip: 62 km left


def now() -> float:
    return time.perf_counter()


class Results:
    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(ok for _, ok, _ in self.checks)


class BrowserEmulator:
    """Plays the browser's role on one WebSocket: mic stream out, events and audio in."""

    def __init__(self, ws) -> None:
        self.ws = ws
        self.events: list[tuple[float, dict]] = []
        self.audio: list[tuple[float, int]] = []  # (receive time, samples)
        self.out_rate: int | None = None
        self._send_lock = asyncio.Lock()
        self._speech: deque[np.ndarray] = deque()
        # (index of the first block, onset future, end future, number of blocks) per utterance
        self._marks: list[tuple[int, asyncio.Future, asyncio.Future, int]] = []
        self._sent_blocks = 0  # blocks taken for sending (counted before the send's await)
        self.playing = False
        self._play_end = 0.0

    async def send(self, data) -> None:
        async with self._send_lock:
            await self.ws.send(data)

    # --- microphone: continuous 20 ms blocks on an absolute schedule -----------------------

    def say(self, samples_48k: np.ndarray) -> tuple[asyncio.Future, asyncio.Future]:
        """Queue an utterance; returns futures for its onset and end (send times)."""
        loop = asyncio.get_running_loop()
        onset, end = loop.create_future(), loop.create_future()
        n = -(-len(samples_48k) // BLOCK)
        padded = np.zeros(n * BLOCK, np.float32)
        padded[: len(samples_48k)] = samples_48k
        first_index = self._queued_until()
        for i in range(n):
            self._speech.append(padded[i * BLOCK : (i + 1) * BLOCK])
        self._marks.append((first_index, onset, end, n))
        return onset, end

    def _queued_until(self) -> int:
        return self._sent_blocks + len(self._speech)

    async def mic_loop(self) -> None:
        silence = np.zeros(BLOCK, np.float32)
        t0, k = now(), 0
        while True:
            due = t0 + k * 0.020
            delay = due - now()
            if delay > 0:
                await asyncio.sleep(delay)
            block = self._speech.popleft() if self._speech else silence
            index = self._sent_blocks
            self._sent_blocks += 1
            await self.send(block.astype("<f4").tobytes())
            t = now()
            for first, onset, end, n in list(self._marks):
                if index == first and not onset.done():
                    onset.set_result(t)
                if index == first + n - 1:
                    end.set_result(t)
                    self._marks.remove((first, onset, end, n))
            k += 1

    # --- server messages and the emulated player -----------------------------------------

    async def reader(self) -> None:
        async for msg in self.ws:
            t = now()
            if isinstance(msg, bytes):
                n = len(msg) // 4
                self.audio.append((t, n))
                await self._play(n / (self.out_rate or 22050))
                continue
            ev = json.loads(msg)
            self.events.append((t, ev))
            if ev["type"] == "audio_format":
                self.out_rate = ev["sample_rate"]
            elif ev["type"] == "stop_audio":  # flush, then report playing=false (protocol)
                self.playing = False
                self._play_end = t
                await self.send(json.dumps({"type": "playback", "playing": False}))

    async def _play(self, seconds: float) -> None:
        t = now()
        self._play_end = max(self._play_end, t) + seconds
        if not self.playing:
            self.playing = True
            await self.send(json.dumps({"type": "playback", "playing": True}))

    async def player_loop(self) -> None:
        while True:
            await asyncio.sleep(0.01)
            if self.playing and now() >= self._play_end:
                self.playing = False
                await self.send(json.dumps({"type": "playback", "playing": False}))

    # --- helpers ------------------------------------------------------------------------

    async def wait_event(self, kind: str, after: float, timeout_s: float = TURN_TIMEOUT_S):
        deadline = now() + timeout_s
        while now() < deadline:
            for t, ev in self.events:
                if t >= after and ev["type"] == kind:
                    return t, ev
            await asyncio.sleep(0.01)
        raise TimeoutError(f"no {kind!r} event within {timeout_s:.0f} s")

    async def wait_audio(self, after: float, timeout_s: float = TURN_TIMEOUT_S) -> float:
        deadline = now() + timeout_s
        while now() < deadline:
            for t, _ in self.audio:
                if t >= after:
                    return t
            await asyncio.sleep(0.01)
        raise TimeoutError(f"no audio within {timeout_s:.0f} s")

    async def wait_player_idle(self, settle_s: float = 0.3) -> None:
        while self.playing:
            await asyncio.sleep(0.02)
        await asyncio.sleep(settle_s)

    def events_between(self, t0: float, t1: float = float("inf")) -> list[dict]:
        return [ev for t, ev in self.events if t0 <= t < t1]

    def audio_seconds_between(self, t0: float, t1: float = float("inf")) -> float:
        return sum(n for t, n in self.audio if t0 <= t < t1) / (self.out_rate or 22050)


# --- server process --------------------------------------------------------------------


def start_server(cfg_path: Path, log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    with log_path.open("wb") as log:
        return subprocess.Popen(
            [sys.executable, "-m", "ova.cli", "serve", "--config", str(cfg_path)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
        )  # fmt: skip


def wait_healthy(proc: subprocess.Popen, base: str, timeout_s: float = 300) -> float:
    t0 = now()
    while now() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"ova serve exited early with code {proc.returncode}")
        try:
            if httpx.get(f"{base}/api/info", timeout=1.0, trust_env=False).status_code == 200:
                return now() - t0
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise TimeoutError("ova serve did not answer in time")


def process_tree(pid: int) -> list[psutil.Process]:
    root = psutil.Process(pid)
    return [root, *root.children(recursive=True)]


def _loopback(ip: str) -> bool:
    return ipaddress.ip_address(ip.split("%")[0]).is_loopback


def check_loopback_only(pid: int) -> tuple[bool, str]:
    names, bad, n = [], [], 0
    for p in process_tree(pid):
        try:
            conns = p.net_connections(kind="inet")
            names.append(f"{p.name()}({p.pid})")
        except psutil.Error:
            continue
        for c in conns:
            n += 1
            for addr in (c.laddr, c.raddr):
                if addr and not _loopback(addr.ip) and not ipaddress.ip_address(addr.ip).is_unspecified:
                    bad.append(f"{p.name()}: {c.laddr} -> {c.raddr} {c.status}")
            if c.laddr and ipaddress.ip_address(c.laddr.ip).is_unspecified:
                bad.append(f"{p.name()}: listening on all interfaces {c.laddr}")
    has_llama = any("llama-server" in s for s in names)
    detail = f"{n} sockets in {', '.join(names)}; non-loopback: {bad or 'none'}"
    return has_llama and not bad, detail


def stop_server(proc: subprocess.Popen, llama_pids: list[int], llama_port: int) -> tuple[bool, str]:
    t0 = now()
    if sys.platform == "win32":
        proc.send_signal(signal.CTRL_BREAK_EVENT)
    else:
        proc.send_signal(signal.SIGINT)
    try:
        code = proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        for p in reversed(process_tree(proc.pid)):
            p.kill()
        return False, "ova serve did not exit within 30 s (killed)"
    took = now() - t0
    time.sleep(0.5)
    alive = [pid for pid in llama_pids if psutil.pid_exists(pid)]
    port_busy = any(c.laddr and c.laddr.port == llama_port and c.status == psutil.CONN_LISTEN
                    for c in psutil.net_connections(kind="inet"))
    ok = not alive and not port_busy
    return ok, (f"exit code {code} after {took:.1f} s; llama-server alive: {alive or 'no'}; "
                f"port {llama_port} still listening: {port_busy}")


# --- checks ----------------------------------------------------------------------------


def check_static(base: str, res: Results) -> None:
    allowed = re.compile(r"^https?://(127\.0\.0\.1|localhost)([:/]|$)")
    external, texts = [], {}
    for path in STATIC_PATHS:
        r = httpx.get(base + path, timeout=5.0, trust_env=False)
        texts[path] = r.text
        if r.status_code != 200:
            external.append(f"{path}: HTTP {r.status_code}")
        external += [f"{path}: {u}" for u in URL_RE.findall(r.text) if not allowed.match(u)]
    csp = httpx.get(base + "/", timeout=5.0, trust_env=False).headers.get("content-security-policy", "")
    res.add("page: AI-generated voice badge", "AI-generated voice" in texts["/"], "GET / contains it"
            if "AI-generated voice" in texts["/"] else "missing")
    res.add("page: no external URLs", not external,
            f"{len(STATIC_PATHS)} files checked; external: {external or 'none'}; CSP: {csp!r}")


async def run_turn(b: BrowserEmulator, voice, text: str):
    """Say `text`, wait for the turn's metrics; returns (onset, end, metrics time, metrics)."""
    onset_f, end_f = b.say(voice(text))
    onset = await onset_f
    end = await end_f
    t_m, m = await b.wait_event("metrics", after=onset)
    return onset, end, t_m, m


def summarize_turn(b: BrowserEmulator, onset: float, t_end: float, label: str) -> dict:
    evs = b.events_between(onset, t_end + 1e-6)
    first_audio = next((t for t, _ in b.audio if t >= onset), None)
    return {
        "label": label,
        "transcript": [e["text"] for e in evs if e["type"] == "transcript"],
        "tool_calls": [e for e in evs if e["type"] == "tool_call"],
        "pending_calls": [e for e in evs if e["type"] == "pending_call"],
        "say": [e["text"] for e in evs if e["type"] == "say"],
        "audio_s": round(b.audio_seconds_between(onset, t_end + 1e-6), 2),
        "first_audio_after_onset_ms": None if first_audio is None else round((first_audio - onset) * 1000),
    }


async def conversation(base_ws: str, voice, res: Results, numbers: dict) -> None:
    async with connect(f"{base_ws}/ws", max_size=None, proxy=None) as ws:
        b = BrowserEmulator(ws)
        await b.send(json.dumps({"type": "hello", "sample_rate": MIC_RATE}))
        tasks = [asyncio.create_task(f()) for f in (b.reader, b.mic_loop, b.player_loop)]
        try:
            _, fmt = await b.wait_event("audio_format", 0.0, 30)
            await b.wait_event("disclosure", 0.0, 30)
            await b.wait_audio(0.0, 30)
            await b.wait_player_idle()
            numbers["audio_format"] = fmt

            # (a) temperature: confirmation question, then "Yes." runs it
            onset, end, t_m, m = await run_turn(b, voice, UTT_A)
            turn = summarize_turn(b, onset, t_m, "a")
            first_audio = next(t for t, _ in b.audio if t >= onset)
            turn["client_speech_end_to_first_audio_ms"] = round((first_audio - end) * 1000)
            turn["metrics"] = m["metrics"]
            numbers["a"] = turn
            pend = turn["pending_calls"]
            ok = (len(pend) == 1 and pend[0]["name"] == "set_temperature"
                  and pend[0]["arguments"] == {"celsius": 22} and not turn["tool_calls"]
                  and turn["audio_s"] > 0)
            res.add("(a) temperature question", ok, f"transcript={turn['transcript']} "
                    f"pending={pend} tool_calls={turn['tool_calls']} say={turn['say']}")
            await b.wait_player_idle()
            onset, end, t_m, m = await run_turn(b, voice, UTT_A_YES)
            turn = summarize_turn(b, onset, t_m, "a-yes")
            turn["metrics"] = m["metrics"]
            numbers["a_yes"] = turn
            calls = turn["tool_calls"]
            ok = (len(calls) == 1 and calls[0]["name"] == "set_temperature"
                  and calls[0]["arguments"] == {"celsius": 22} and calls[0]["ok"] is True
                  and turn["audio_s"] > 0)
            res.add("(a) temperature after yes", ok, f"transcript={turn['transcript']} "
                    f"tool_calls={calls} say={turn['say']} audio={turn['audio_s']} s")
            await b.wait_player_idle()

            # (b) fuel
            onset, end, t_m, m = await run_turn(b, voice, UTT_B)
            turn = summarize_turn(b, onset, t_m, "b")
            first_audio = next(t for t, _ in b.audio if t >= onset)
            turn["client_speech_end_to_first_audio_ms"] = round((first_audio - end) * 1000)
            turn["metrics"] = m["metrics"]
            numbers["b"] = turn
            ok = any("62" in s for s in turn["say"]) and turn["audio_s"] > 0
            res.add("(b) fuel 62", ok, f"transcript={turn['transcript']} "
                    f"tool_calls={turn['tool_calls']} say={turn['say']}")
            await b.wait_player_idle()

            # (c) barge-in while the long reply is playing
            onset_f, _ = b.say(voice(UTT_C_LONG))
            onset1 = await onset_f
            t_audio = await b.wait_audio(onset1)
            await asyncio.sleep(0.3)  # the reply has started playing
            playing_at_barge = b.playing
            queued_audio_s = b.audio_seconds_between(onset1)
            onset2_f, end2_f = b.say(voice(UTT_C_BARGE))
            onset2 = await onset2_f
            t_stop, _ = await b.wait_event("stop_audio", onset2, 10)
            await end2_f
            t_tr, _ = await b.wait_event("transcript", t_stop)  # the barge-in utterance's turn
            t_m2, _ = await b.wait_event("metrics", t_tr)
            stray = [n for t, n in b.audio if t_stop <= t < t_tr]
            long_turn = summarize_turn(b, onset1, t_stop, "c-long")
            next_turn = summarize_turn(b, t_tr, t_m2, "c-next")
            clip_ms = (t_stop - onset2) * 1000  # from the clip's first sample
            speech_onset = speech_onset_ms(voice(UTT_C_BARGE))
            barge_ms = clip_ms - speech_onset  # from the first audible window (the gated value)
            numbers["c"] = {
                "long_turn": long_turn,
                "reply_audio_received_before_barge_s": round(queued_audio_s, 2),
                "first_reply_audio_after_onset_ms": round((t_audio - onset1) * 1000),
                "client_playing_when_barge_in_started": playing_at_barge,
                "clip_start_to_stop_audio_ms": round(clip_ms),
                "speech_onset_to_stop_audio_ms": round(barge_ms),
                "barge_clip_speech_onset_ms": speech_onset,
                "onset_ns": round(onset2 * 1e9),
                "stop_audio_received_ns": round(t_stop * 1e9),
                "stray_audio_frames_after_stop": len(stray),
                "next_turn": next_turn,
            }
            ok = playing_at_barge and not stray and barge_ms <= BARGE_IN_BOUND_MS
            res.add("(c) barge-in", ok,
                    f"stop_audio {barge_ms:.0f} ms after the second utterance's speech onset "
                    f"(bound <= {BARGE_IN_BOUND_MS} ms; {clip_ms:.0f} ms from the clip's first "
                    f"sample, speech onset at {speech_onset} ms in the clip); "
                    f"client was playing: {playing_at_barge}; reply audio received before the "
                    f"barge-in: {queued_audio_s:.1f} s; stray audio frames after stop_audio: "
                    f"{len(stray)}; next turn transcript={next_turn['transcript']}")
            await b.wait_player_idle()

            # (t) a typed turn (interview demo): transcript echo, metrics with a timeline, vehicle
            t0 = now()
            await b.send(json.dumps({"type": "text", "text": UTT_TYPED}))
            t_tr, tr = await b.wait_event("transcript", t0)
            t_m, m = await b.wait_event("metrics", t_tr)
            _, veh = await b.wait_event("vehicle_state", t_m)
            says = [ev["text"] for ev in b.events_between(t_tr, t_m) if ev["type"] == "say"]
            numbers["typed"] = {"say": says, "metrics": m["metrics"], "timeline": m.get("timeline"),
                                "llm": m.get("llm"), "turn_class": m.get("turn_class")}
            ok = (tr["text"] == UTT_TYPED and m.get("input") == "text" and bool(m.get("timeline"))
                  and "first_audio_out" in m["timeline"] and bool(says) and "state" in veh)
            res.add("(t) typed turn", ok, f"say={says} input={m.get('input')} "
                    f"timeline events={len(m.get('timeline') or {})} class={m.get('turn_class')}")
            window = b.events_between(t0)
            missing = [k for k in COCKPIT_TURN_EVENTS if not any(e["type"] == k for e in window)]
            try:
                await b.wait_event("trip", t0, 5)  # the ticker sends one every second
            except TimeoutError:
                missing.append("trip")
            res.add("(e) cockpit events on a typed turn", not missing,
                    f"missing: {missing or 'none'}; seen: {sorted({e['type'] for e in window})}")
            await b.wait_player_idle()

            # (s) a dev scenario with the fixed trip: "How many kilometres are left?" -> 62
            t0 = now()
            await b.send(json.dumps({"type": "scenario", "id": SCENARIO_ID}))
            await b.wait_event("scenario", t0, 10)
            t_end = None
            deadline = now() + 90
            while t_end is None and now() < deadline:
                done = [(t, ev) for t, ev in b.events if t >= t0 and ev["type"] == "scenario"
                        and ev["state"] in ("done", "stopped")]
                t_end = done[0][0] if done else None
                await asyncio.sleep(0.05)
            scen = [ev for ev in b.events_between(t0) if ev["type"] == "scenario"]
            says = [ev["text"] for ev in b.events_between(t0) if ev["type"] == "say"]
            states = [(ev["state"], ev.get("index")) for ev in scen]
            numbers["scenario"] = {"events": states, "say": says}
            ok = (states == [("started", None), ("turn", 0), ("done", None)]
                  and any("62" in s for s in says))
            res.add("(s) scenario", ok, f"{SCENARIO_ID}: events={states} say={says}")
            await b.wait_player_idle()

            # (y) a demo story: runs in the live session; its tool call carries a result
            t0 = now()
            await b.send(json.dumps({"type": "scenario", "id": STORY_ID}))
            await b.wait_event("scenario", t0, 10)
            deadline = now() + 90
            while now() < deadline and not any(
                ev["type"] == "scenario" and ev["state"] in ("done", "stopped")
                for ev in b.events_between(t0)
            ):
                await asyncio.sleep(0.05)
            story = [ev for ev in b.events_between(t0) if ev["type"] == "scenario"]
            states = [(ev["state"], ev.get("index")) for ev in story]
            calls = [ev for ev in b.events_between(t0) if ev["type"] == "tool_call"]
            numbers["story"] = {"events": states, "tool_calls": calls}
            ok = (states == [("started", None), ("turn", 0), ("done", None)]
                  and any(c.get("result") is not None for c in calls))
            res.add("(y) story", ok, f"{STORY_ID}: events={states} tool_calls={calls}")
            await b.wait_player_idle()
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def newest_session_folder(after: float) -> Path | None:
    folders = [p for p in SESSIONS_DIR.glob("*") if p.is_dir() and p.stat().st_mtime >= after]
    return max(folders, key=lambda p: p.stat().st_mtime, default=None)


def check_session_files(after: float, res: Results) -> None:
    """(f) The session folder of this run: events log and metrics CSV, no words (Record is off)."""
    folder = newest_session_folder(after)
    if folder is None:
        res.add("(f) session files", False, f"no new folder in {SESSIONS_DIR}")
        return
    events_file, metrics_file = folder / "events.jsonl", folder / "metrics.csv"
    if not (events_file.is_file() and metrics_file.is_file()):
        res.add("(f) session files", False, f"{folder}: events.jsonl or metrics.csv is missing")
        return
    lines = [json.loads(line) for line in events_file.read_text(encoding="utf-8").splitlines()]
    kinds = {(r["dir"], r["event"].get("type")) for r in lines}
    rows = metrics_file.read_text(encoding="utf-8").splitlines()
    leaked = [n for n in ("events.jsonl", "metrics.csv")
              if UTT_TYPED in (folder / n).read_text(encoding="utf-8")]
    ok = (("in", "text") in kinds and ("out", "tool_call") in kinds and ("out", "trip") in kinds
          and len(rows) >= 2 and not (folder / "transcript.md").exists() and not leaked)
    res.add("(f) session files", ok, f"{folder}: {len(lines)} events, {len(rows) - 1} metrics rows, "
            f"transcript.md: {'present' if (folder / 'transcript.md').exists() else 'absent'}; "
            f"typed words in: {leaked or 'none'}")


def newest_trace(after: float) -> Path | None:
    files = [p for p in Path("data/traces").glob("serve-*.jsonl") if p.stat().st_mtime >= after]
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def speech_onset_ms(x: np.ndarray) -> int:
    """Start of the first run of ONSET_MIN_WINDOWS consecutive ONSET_WINDOW_MS windows whose RMS
    exceeds ONSET_DBFS (re full scale 1.0), in ms from the clip's first sample; the clip length
    if there is none."""
    n = MIC_RATE * ONSET_WINDOW_MS // 1000
    level = 10 ** (ONSET_DBFS / 20)
    run = 0
    for k, i in enumerate(range(0, len(x) - n + 1, n)):
        loud = np.sqrt(np.mean(np.square(x[i : i + n], dtype=np.float64))) > level
        run = run + 1 if loud else 0
        if run == ONSET_MIN_WINDOWS:
            return (k - ONSET_MIN_WINDOWS + 1) * ONSET_WINDOW_MS
    return len(x) * 1000 // MIC_RATE


def barge_timeline(rows: list[dict], numbers: dict) -> dict | None:
    """Split (c)'s speech onset -> stop_audio time using the server trace of the barge-in segment.
    perf_counter is system-wide on Windows, so client and server timestamps compare."""
    c = numbers.get("c")
    if c is None:
        return None
    onset_ns = c["onset_ns"] + c["barge_clip_speech_onset_ms"] * 1_000_000  # speech onset
    # (c)'s barge-in is the first one after the second utterance's onset; an earlier one can come
    # from the user's own continuation after a pause in the long request.
    row = next((r for r in rows if r["events"].get("barge_in", 0) > onset_ns), None)
    if row is None:
        return None
    ev = row["events"]
    out = {
        "speech_onset_in_clip": c["barge_clip_speech_onset_ms"],
        "onset_to_first_counted_speech": round((ev["barge_speech_onset"] - onset_ns) / 1e6),
        "first_counted_speech_to_barge_in": round((ev["barge_in"] - ev["barge_speech_onset"]) / 1e6),
        "barge_in_to_stop_audio_received": round((c["stop_audio_received_ns"] - ev["barge_in"]) / 1e6),
    }
    if "user_speech_start" in ev:  # for reference: when the VAD's turn detector saw it
        out["onset_to_vad_speech_start"] = round((ev["user_speech_start"] - onset_ns) / 1e6)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    base = f"http://{cfg.server.host}:{cfg.server.port}"
    res, numbers = Results(), {}

    print("synthesising the user's utterances (simulated-user voice) ...", flush=True)
    user_tts = PiperTTS(cfg.tts_user)
    clips = {  # synthesised up front, so nothing blocks the emulated browser while it streams
        text: resample(user_tts.synthesize(text), user_tts.sample_rate, MIC_RATE)
        for text in (UTT_A, UTT_A_YES, UTT_B, UTT_C_LONG, UTT_C_BARGE)
    }
    voice = clips.__getitem__
    numbers["speech_onset_in_clip_ms"] = {t: speech_onset_ms(x) for t, x in clips.items()}

    started_wall = time.time()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path("data/logs") / f"e2e-serve-{stamp}.log"
    print(f"starting ova serve (log: {log_path}) ...", flush=True)
    proc = start_server(args.config, log_path)
    llama_pids: list[int] = []
    try:
        startup = wait_healthy(proc, base)
        numbers["serve_startup_s"] = round(startup, 1)
        llama_pids = [p.pid for p in process_tree(proc.pid) if "llama-server" in p.name()]
        print(f"ova serve answered after {startup:.1f} s; llama-server pids {llama_pids}", flush=True)
        check_static(base, res)
        try:
            asyncio.run(conversation(base.replace("http://", "ws://"), voice, res, numbers))
        except Exception as exc:  # noqa: BLE001 - recorded as a failed check; (d) and shutdown still run
            res.add("conversation", False, repr(exc))
        check_session_files(started_wall, res)
        ok, detail = check_loopback_only(proc.pid)
        res.add("(d) loopback only", ok, detail)
    finally:
        if proc.poll() is None:
            ok, detail = stop_server(proc, llama_pids, cfg.llm.port)
            res.add("shutdown: no orphan llama-server", ok, detail)
    trace = newest_trace(started_wall)
    if trace is not None:
        rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        numbers["server_traces"] = [
            {"turn_id": r["turn_id"], "values": {k: v for k, v in r["values"].items()
                                                 if k in ("transcript", "tool_name", "tool_ok",
                                                          "barged_in", "barge_in_playback",
                                                          "llm_passes", "latency_filler",
                                                          "ignored_during_agent", "error")}}
            for r in rows
        ]
        numbers["trace_file"] = str(trace)
        numbers["c_server_timeline_ms"] = barge_timeline(rows, numbers)
    print("\nnumbers:\n" + json.dumps(numbers, indent=2), flush=True)
    print(f"\n{'ALL CHECKS PASSED' if res.ok else 'SOME CHECKS FAILED'}", flush=True)
    return 0 if res.ok else 1


if __name__ == "__main__":
    sys.exit(main())
