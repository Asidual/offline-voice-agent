"""Rebuild the agent's voice track of a recorded demo session from its events.jsonl.

For a screen recording that captured the microphone but not the agent's audio. Each sentence the server sent
to the browser is synthesised again with the config's Piper voice and placed where the browser played it: the
first sentence of a reply at the browser's playback start, later ones back to back (or at their send time plus
the reply's playback delay, if they arrived after the previous one ended). A video that uses the track must say
that the agent's voice is re-synthesised (docs/SETUP.md, "Recording the demo video").

Usage:
  uv run python scripts/rebuild_agent_voice.py --session data/sessions/<id> --config configs/default.yaml \
      --video-start 2026-12-10T11:48:23 --offset 1.1 --duration 194 --out agent.wav

--video-start is the wall-clock time of the video's first frame (OBS names the file after it); --offset is
how many seconds the session clock runs ahead of that (check one user turn: speech onset in the video against
its `vad` event in events.jsonl).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Reply:
    turn_id: str
    play_start: float  # video seconds
    play_stop: float
    sentences: list[tuple[float, str]]  # (sent at, video seconds; text)


def replies(events: list[dict], video_start: datetime, offset: float) -> list[Reply]:
    """Pair each turn's sentences (stage 'sent') with the browser's next playback start and stop."""

    def vt(e: dict) -> float:
        return (datetime.fromisoformat(e["t"]) - video_start).total_seconds() - offset

    turns: dict[str, list[tuple[float, str]]] = {}
    for e in events:
        ev = e["event"]
        if ev.get("type") == "sentence" and ev.get("stage") == "sent":
            turns.setdefault(ev["turn_id"], []).append((vt(e), ev["text"]))
    plays = [(vt(e), bool(e["event"]["playing"])) for e in events if e["event"].get("type") == "playback"]
    out = []
    for turn_id, sentences in turns.items():
        first = sentences[0][0]
        start = next((t for t, playing in plays if playing and t >= first - 0.05), None)
        if start is None:
            continue
        stop = next((t for t, playing in plays if not playing and t > start), start)
        out.append(Reply(turn_id, start, stop, sentences))
    return out


def place(reply: Reply, durations: list[float]) -> list[float]:
    """Start time of each sentence: back to back from the playback start, never before it reached the browser."""
    delay = reply.play_start - reply.sentences[0][0]
    pos, starts = reply.play_start, []
    for (sent_at, _), dur in zip(reply.sentences, durations, strict=True):
        pos = max(pos, sent_at + delay)
        starts.append(pos)
        pos += dur
    return starts


def main() -> int:
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    from ova.config import load_config
    from ova.engines.tts import PiperTTS

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--video-start", required=True, help="wall-clock time of the video's first frame (ISO)")
    ap.add_argument("--offset", type=float, default=0.0)
    ap.add_argument("--duration", type=float, required=True, help="video length in seconds")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lines = (args.session / "events.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines if line.strip()]
    tts = PiperTTS(load_config(args.config).tts)
    track = np.zeros(int(args.duration * args.rate), dtype=np.float32)
    for reply in replies(events, datetime.fromisoformat(args.video_start), args.offset):
        audio = [
            resample_poly(tts.synthesize(text), args.rate, tts.sample_rate).astype(np.float32)
            for _, text in reply.sentences
        ]
        starts = place(reply, [len(a) / args.rate for a in audio])
        for a, s in zip(audio, starts, strict=True):
            i = int(s * args.rate)
            if 0 <= i < len(track):
                seg = a[: len(track) - i]
                track[i : i + len(seg)] += seg
        synth = starts[-1] + len(audio[-1]) / args.rate - reply.play_start
        print(
            f"{reply.turn_id}: at {reply.play_start:7.2f} s, synthesised {synth:5.2f} s, "
            f"browser played {reply.play_stop - reply.play_start:5.2f} s"
        )
    peak = float(np.abs(track).max()) or 1.0
    sf.write(args.out, track * (10 ** (-3 / 20) / peak), args.rate)  # peak at -3 dBFS
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
