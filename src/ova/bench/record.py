"""Console recorder for the author's test-set recordings (`ova record`).

For each utterance of a script without a recording: show it, Enter starts, Enter stops, then a
quick check of the take (clipped / too quiet / too short) and a choice: keep, redo, skip, quit.
A kept take is written to ``<file>.part`` and renamed, so an interrupted session never leaves a
half-written file; re-running the command resumes at the first missing utterance.

Layouts:
- ``flat``: ``<out>/<id>.wav``, 48 kHz mono PCM_24 (ASR sets, TTS held-out set).
- ``user_turns``: ids ``<scenario>-t<turn>`` (from `ova script-from-scenarios`) become
  ``<out>/<scenario>/<turn>.wav`` (16 kHz PCM_16) + ``<turn>.json`` with ``speech_end_s`` and the
  text - the layout `ova bench --mode audio --user-turns` reads (as `ova synth-user-turns` writes).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import soundfile as sf

from ova.audio import SAMPLE_RATE, resample
from ova.bench.testsets import Script, Utterance

Layout = Literal["flat", "user_turns"]
Choice = Literal["keep", "redo", "skip", "quit"]

CLIP_PEAK = 0.999
QUIET_DBFS = -45.0
MIN_DURATION_S = 0.4
END_FRAME_MS = 20
END_BELOW_PEAK_DB = 35.0
END_MIN_FRAMES = 3  # a loud run must last 60 ms: a key click or a short bump does not count
_TURN_ID = re.compile(r"^(?P<scenario>.+)-t(?P<turn>\d+)$")


class Recorder(Protocol):
    sample_rate: int
    device_name: str

    def start(self) -> None: ...

    def stop(self) -> np.ndarray: ...


class RecordUI(Protocol):
    def show(self, utterance: Utterance, n: int, total: int) -> None: ...

    def wait_enter(self, prompt: str) -> bool: ...  # False = quit

    def choose(self, check: TakeCheck) -> Choice: ...


@dataclass
class TakeCheck:
    peak: float
    rms_dbfs: float
    duration_s: float
    problems: list[str] = field(default_factory=list)


def check_take(x: np.ndarray, sr: int) -> TakeCheck:
    x = np.asarray(x, np.float64)
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    rms = float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0
    rms_dbfs = 20 * np.log10(rms) if rms > 0 else -np.inf
    duration = len(x) / sr
    problems = []
    if peak >= CLIP_PEAK:
        problems.append("clipped")
    if rms_dbfs < QUIET_DBFS:
        problems.append("too quiet")
    if duration < MIN_DURATION_S:
        problems.append("too short")
    return TakeCheck(round(peak, 4), round(float(rms_dbfs), 1), duration, problems)


def estimate_speech_end(x: np.ndarray, sr: int) -> float:
    """End of the last run of `END_MIN_FRAMES` consecutive 20 ms frames whose RMS is within 35 dB
    of the loudest frame (seconds). Relative to the take's own peak, so a microphone's noise floor
    does not count; the minimum run keeps the Enter click that stops the take from counting."""
    n = sr * END_FRAME_MS // 1000
    frames = len(x) // n
    if frames == 0:
        raise ValueError("take shorter than one frame")
    rms = np.sqrt(np.mean(np.square(np.asarray(x[: frames * n], np.float64).reshape(frames, n)), 1))
    loud = rms >= rms.max() * 10 ** (-END_BELOW_PEAK_DB / 20)
    run, end = 0, None
    for k, is_loud in enumerate(loud):
        run = run + 1 if is_loud else 0
        if run >= END_MIN_FRAMES:
            end = k + 1
    if end is None:
        raise ValueError("no speech found in the take")
    return end * END_FRAME_MS / 1000


def _target(out_dir: Path, utterance_id: str, layout: Layout) -> Path:
    if layout == "flat":
        return out_dir / f"{utterance_id}.wav"
    m = _TURN_ID.match(utterance_id)
    if m is None:
        raise ValueError(f"{utterance_id!r} is not a '<scenario>-t<turn>' id (user_turns layout)")
    return out_dir / m["scenario"] / f"{m['turn']}.wav"


def _write_atomic(path: Path, x: np.ndarray, sr: int, subtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    sf.write(part, x, sr, subtype=subtype, format="WAV")
    part.replace(path)


def _save(take: np.ndarray, sr: int, u: Utterance, path: Path, layout: Layout) -> None:
    if layout == "flat":
        _write_atomic(path, take, sr, "PCM_24")
        return
    x16 = resample(np.asarray(take, np.float32), sr, SAMPLE_RATE)
    meta = {"speech_end_s": estimate_speech_end(x16, SAMPLE_RATE), "text": u.text, "source": "recorded"}
    meta_path = path.with_suffix(".json")
    part = meta_path.with_name(meta_path.name + ".part")
    path.parent.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(meta) + "\n", encoding="utf-8")
    part.replace(meta_path)
    _write_atomic(path, x16, SAMPLE_RATE, "PCM_16")  # the WAV last: it marks the turn as done


def record_script(
    script: Script, out_dir: Path, recorder: Recorder, ui: RecordUI, layout: Layout = "flat"
) -> None:
    """Record every utterance that has no recording yet (see the module docstring)."""
    out_dir = Path(out_dir)
    todo = [u for u in script.utterances if not _target(out_dir, u.id, layout).exists()]
    for n, u in enumerate(todo, 1):
        ui.show(u, n, len(todo))
        while True:
            if not ui.wait_enter("Enter: start recording (q: quit)"):
                return
            recorder.start()
            try:
                go_on = ui.wait_enter("Recording... Enter: stop")
            finally:
                take = recorder.stop()
            if not go_on:
                return
            choice = ui.choose(check_take(take, recorder.sample_rate))
            if choice == "quit":
                return
            if choice == "redo":
                continue
            if choice == "keep":
                _save(take, recorder.sample_rate, u, _target(out_dir, u.id, layout), layout)
            break


def _portable(path: Path) -> str:
    """The path relative to the working directory (the repo), never a local absolute path: the
    manifest is committed."""
    try:
        return Path(path).resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return Path(path).name


def write_manifest(
    script: Script, out_dir: Path, manifest_path: Path, session: dict[str, Any],
    layout: Layout = "flat",
) -> dict:
    """sha256, duration, sample rate and take check of every recording; ids still missing."""
    files: dict[str, dict] = {}
    missing: list[str] = []
    for u in script.utterances:
        path = _target(Path(out_dir), u.id, layout)
        if not path.exists():
            missing.append(u.id)
            continue
        x, sr = sf.read(path, dtype="float32", always_2d=False)
        check = check_take(x, sr)
        files[u.id] = {
            "path": _portable(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "duration_s": round(len(x) / sr, 3),
            "sample_rate": sr,
            "peak": check.peak,
            "rms_dbfs": check.rms_dbfs,
            "problems": check.problems,
        }
    manifest = {"session": session, "files": files, "missing": missing}
    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# --- real device and console ----------------------------------------------------------------


class SoundDeviceRecorder:
    """Microphone capture through PortAudio (`sounddevice`), mono float32."""

    def __init__(self, sample_rate: int = 48000, device: int | str | None = None) -> None:
        import sounddevice as sd

        self._sd = sd
        self.sample_rate = sample_rate
        self.device = device
        self.device_name = str(sd.query_devices(device, "input")["name"])
        self._blocks: list[np.ndarray] = []
        self._stream = None

    def start(self) -> None:
        self._blocks = []

        def callback(indata, frames, time, status) -> None:
            self._blocks.append(indata[:, 0].copy())

        self._stream = self._sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32", device=self.device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, np.float32)


class ConsoleUI:
    def show(self, utterance: Utterance, n: int, total: int) -> None:
        print(f"\n[{n}/{total}] {utterance.id}\n    {utterance.text}\n")

    def wait_enter(self, prompt: str) -> bool:
        return input(f"{prompt} ").strip().lower() != "q"

    def choose(self, check: TakeCheck) -> Choice:
        warn = f"  WARNING: {', '.join(check.problems)}" if check.problems else ""
        print(f"  {check.duration_s:.1f} s, peak {check.peak:.2f}, RMS {check.rms_dbfs} dBFS{warn}")
        answers: dict[str, Choice] = {"": "keep", "r": "redo", "s": "skip", "q": "quit"}
        while True:
            a = input("  Enter: keep · r: redo · s: skip · q: quit ").strip().lower()
            if a in answers:
                return answers[a]
