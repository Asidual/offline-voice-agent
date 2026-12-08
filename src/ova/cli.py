"""`ova` command line: `serve` (localhost web demo), `synth-user-turns`, `bench`, `report`."""

from __future__ import annotations

import argparse
import asyncio
import glob
import ipaddress
import logging
import signal
import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

from ova.config import load_config

log = logging.getLogger("ova")

TRACE_DIR = Path("data/traces")


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check_serve_inputs(cfg, columns_file: Path) -> list[str] | None:
    """The session metrics columns, or None after logging what is wrong with the columns file or the
    config's trip start place (checked before llama-server starts)."""
    from ova.agent.trip import Trip, load_trip
    from ova.server.session_metrics import load_columns

    try:
        columns = load_columns(columns_file)
    except (OSError, ValueError) as exc:
        log.error("session metrics: %s", exc)
        return None
    if cfg.trip_live and cfg.trip_start_place is not None:
        try:
            Trip(load_trip(cfg.trip_path), live=True, start_place=cfg.trip_start_place)
        except ValueError as exc:
            log.error("config %s: %s", cfg.config_id, exc)
            return None
    return columns


def serve(config_path: Path, record: bool = False) -> int:
    """Start llama-server, load the engines once, serve the demo until Ctrl+C (or Ctrl+Break).
    `record`: new sessions start with Record on (the cockpit's switch can still change it)."""
    import uvicorn
    from fastapi import FastAPI

    from ova.bench.runinfo import REPO_ROOT
    from ova.engines.llm import LlamaServer
    from ova.runtime import Runtime
    from ova.server.app import create_app
    from ova.server.sysinfo import build_system_info
    from ova.trace import TraceWriter

    cfg = load_config(config_path)
    if not _is_loopback(cfg.server.host):
        log.error("server.host must be a loopback address (the runtime is offline): %s", cfg.server.host)
        return 2
    columns = _check_serve_inputs(cfg, REPO_ROOT / "configs" / "session_metrics.yaml")
    if columns is None:
        return 2
    if sys.platform == "win32":
        # uvicorn re-raises the shutdown signal once it has stopped; for Ctrl+Break the default
        # action would end the process before the `finally` below runs.
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    llama = LlamaServer(cfg.llm)
    try:
        log.info("starting llama-server (%s)", cfg.llm.model_path.name)
        startup_s = llama.start()
        log.info("llama-server pid %d healthy after %.1f s; log: %s", llama.pid, startup_s, llama.log_path)
        t0 = time.perf_counter()
        runtime = Runtime(cfg)
        engines_load_s = round(time.perf_counter() - t0, 2)
        system_info = build_system_info(cfg, llama.command(), round(startup_s, 2), engines_load_s)

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            try:
                yield
            finally:  # graceful shutdown: before uvicorn returns
                await runtime.aclose()
                llama.stop()
                log.info("llama-server stopped")

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        writer = TraceWriter(TRACE_DIR / f"serve-{stamp}.jsonl")
        app = create_app(
            cfg, runtime.session_deps, trace_writer=writer, lifespan=lifespan,
            results_root=REPO_ROOT / "results", repo_root=REPO_ROOT,
            system_info=system_info, llm_pid=llama.pid,
            scenario_files=[REPO_ROOT / "scenarios" / "suite-en.yaml", REPO_ROOT / "scenarios" / "smoke.yaml"],
            story_files=[REPO_ROOT / "scenarios" / "demo.yaml"],
            sessions_root=REPO_ROOT / "data" / "sessions", metrics_columns=columns,
            record_at_start=record, scenery_path=REPO_ROOT / "configs" / "scenery.yaml",
        )
        log.info("demo at http://%s:%d (traces: %s; session files: %s)",
                 cfg.server.host, cfg.server.port, writer.path, REPO_ROOT / "data" / "sessions")
        uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")
    except KeyboardInterrupt:
        pass
    finally:
        llama.stop()  # no-op if the lifespan already stopped it
    return 0


def synth_user_turns_cmd(config_path: Path, scenarios_path: Path, out: Path, speakers: str) -> int:
    """Synthesise every scenario turn with the simulated-user voice (`tts_user`)."""
    from ova.bench.scenarios import load_scenarios
    from ova.bench.synth_turns import synth_user_turns
    from ova.engines.tts import PiperTTS

    cfg = load_config(config_path)
    if cfg.tts_user is None:
        log.error("%s has no tts_user voice", config_path)
        return 2
    try:
        speaker_ids = [int(x) for x in speakers.split(",") if x.strip()]
    except ValueError:
        log.error("--speakers must be comma-separated integers: %r", speakers)
        return 2
    paths = synth_user_turns(load_scenarios(scenarios_path), PiperTTS(cfg.tts_user), out, speaker_ids)
    log.info("wrote %d user turns to %s", len(paths), out)
    return 0


def bench_cmd(args: argparse.Namespace) -> int:
    from ova.bench.runner import run_bench

    traces = asyncio.run(
        run_bench(args.config, args.scenarios, args.mode, args.repeats, args.out,
                  user_turns_dir=args.user_turns, split=args.split, tags=args.tag)
    )  # fmt: skip
    log.info("traces: %s (run.json next to it)", traces)
    return 0


def _expand(patterns: list[str]) -> list[Path]:
    """Expand glob patterns ourselves (PowerShell passes them through unexpanded)."""
    out: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else [pattern]
        out += [Path(m) for m in matches]
    return out


def report_cmd(patterns: list[str], out: Path | None) -> int:
    from ova.bench.report import build_report

    files = _expand(patterns)
    missing = [f for f in files if not f.is_file()]
    if not files or missing:
        log.error("no trace files: %s", ", ".join(map(str, missing or patterns)))
        return 2
    md = build_report(files)
    if out is None:
        sys.stdout.write(md)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        log.info("report written to %s (%d trace files)", out, len(files))
    return 0


def score_cmd(
    patterns: list[str], scenarios: Path, out: Path | None, allow_test: bool, fences: Path
) -> int:
    import json

    from ova.agent.confirm import Confirm
    from ova.bench.scenarios import load_scenarios
    from ova.bench.score import build_score_report, score_traces

    files = _expand(patterns)
    missing = [f for f in files if not f.is_file()]
    if not files or missing:
        log.error("no trace files: %s", ", ".join(map(str, missing or patterns)))
        return 2
    traces = [
        json.loads(line)
        for f in files
        for line in f.read_text(encoding="utf-8").splitlines() if line.strip()
    ]  # fmt: skip
    measured = [t for t in traces if not t.get("values", {}).get("warmup")]
    if not allow_test and any(t.get("values", {}).get("split") == "test" for t in measured):
        print("these traces include the TEST split: scores on it are for reporting only, never "
              "for choices; pass --allow-test to score them anyway", file=sys.stderr)
        return 2
    expected_runs: set = set()
    for f in files:
        run_json = f.parent / "run.json"
        if not run_json.is_file():
            continue
        run = json.loads(run_json.read_text(encoding="utf-8"))
        if not run.get("completed", True):
            print(f"{run_json}: run not completed; its missing scenario runs count as failed",
                  file=sys.stderr)
        expected_runs |= {(sid, r) for sid in run.get("scenario_ids", [])
                          for r in range(int(run.get("repeats", 1)))}
    try:
        scores = score_traces(traces, load_scenarios(scenarios), expected_runs, Confirm.from_yaml(fences))
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    md = build_score_report(scores)
    if out is None:
        sys.stdout.write(md)
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        log.info("score written to %s (%d trace files)", out, len(files))
    return 0


def script_from_scenarios_cmd(scenarios: Path, tag: str, out: Path) -> int:
    from ova.bench.scenarios import load_scenarios
    from ova.bench.testsets import dump_script, script_from_scenarios

    script = script_from_scenarios(load_scenarios(scenarios), tag)
    dump_script(script, out)
    log.info("%d utterances written to %s", len(script.utterances), out)
    return 0


def record_cmd(args: argparse.Namespace) -> int:
    from datetime import datetime

    from ova.bench.record import ConsoleUI, SoundDeviceRecorder, record_script, write_manifest
    from ova.bench.testsets import load_script

    if args.list_devices:
        import sounddevice as sd

        print(sd.query_devices())
        return 0
    if args.script is None or args.out is None:
        log.error("--script and --out are required (or --list-devices)")
        return 2
    script = load_script(args.script)
    recorder = SoundDeviceRecorder(device=args.device)
    print(f"Microphone: {recorder.device_name} at {recorder.sample_rate} Hz")
    try:
        record_script(script, args.out, recorder, ConsoleUI(), layout=args.layout)
    except KeyboardInterrupt:
        print()
        print("Stopped; kept takes are saved, re-run to continue.")
    finally:
        if args.manifest is not None:
            session = {
                "script": args.script.as_posix(),
                "layout": args.layout,
                "device": recorder.device_name,
                "sample_rate": recorder.sample_rate,
                "date": datetime.now().astimezone().isoformat(timespec="seconds"),
                "notes": args.notes,
            }
            m = write_manifest(script, args.out, args.manifest, session, layout=args.layout)
            print(f"Manifest {args.manifest}: {len(m['files'])} recorded, {len(m['missing'])} missing")
    return 0


def make_noisy_cmd(config: Path, recordings: Path, out: Path) -> int:
    from ova.bench.noise import load_noise_config, make_noisy

    cfg = load_noise_config(config)
    if not cfg.noise_file.is_file():
        log.error("noise file %s not found; fetch the %r asset first", cfg.noise_file, cfg.noise_asset)
        return 2
    make_noisy(recordings, cfg.noise_file, cfg.snr_db, cfg.seed, out)
    log.info("noisy versions at %s dB SNR written under %s", cfg.snr_db, out)
    return 0


def freeze_cmd(args: argparse.Namespace) -> int:
    from ova.bench.freeze import check_freeze, write_freeze

    root = Path.cwd()
    if args.write:
        if not args.date:
            log.error("--write needs --date YYYY-MM-DD (the day of the author's sign-off)")
            return 2
        paths = [p.as_posix() for p in _expand(args.write)]
        out = write_freeze(root, paths, args.date)
        print(f"{out}: {len(paths)} files frozen")
        return 0
    problems = check_freeze(root, include_data=args.data)
    for p in problems:
        print(p)
    if not problems:
        print("frozen files unchanged")
    return 1 if problems else 0


def validate_scenarios_cmd(files: list[Path], fences: Path, trip_path: Path) -> int:
    from ova.agent.confirm import Confirm
    from ova.agent.trip import Trip, load_trip
    from ova.bench.scenarios import load_scenarios, validate_scenarios

    confirm, trip = Confirm.from_yaml(fences), Trip(load_trip(trip_path))
    bad = 0
    for f in files:
        try:
            problems = validate_scenarios(load_scenarios(f), confirm.gated, confirm=confirm, trip=trip)
        except (OSError, ValueError) as exc:
            problems = [str(exc)]
        for p in problems:
            print(f"{f}: {p}")
        bad += len(problems)
        if not problems:
            print(f"{f}: ok")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ova", description="Offline on-device voice agent.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_serve = sub.add_parser("serve", help="run the localhost web demo")
    p_serve.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    p_serve.add_argument("--record", action="store_true",
                         help="new sessions start with Record on (words go to transcript.md)")

    p_synth = sub.add_parser("synth-user-turns", help="synthesise the simulated user's turns")
    p_synth.add_argument("--scenarios", type=Path, required=True)
    p_synth.add_argument("--out", type=Path, required=True)
    p_synth.add_argument("--config", type=Path, default=Path("configs/default.yaml"),
                         help="config whose tts_user voice speaks the turns")
    p_synth.add_argument("--speakers", default="0,1,2,3,4",
                         help="comma-separated speaker ids, cycled per scenario (default 0,1,2,3,4)")

    p_bench = sub.add_parser("bench", help="run the benchmark (one config, one mode)")
    p_bench.add_argument("--config", type=Path, required=True)
    p_bench.add_argument("--scenarios", type=Path, required=True)
    p_bench.add_argument("--mode", choices=("text", "audio"), required=True)
    p_bench.add_argument("--repeats", type=int, default=3)
    p_bench.add_argument("--out", type=Path, required=True,
                         help="parent directory; the run goes to <out>/<config_id>-<mode>-<time>/")
    p_bench.add_argument("--split", choices=("dev", "test"), default=None,
                         help="only scenarios of this split (tune on dev only)")
    p_bench.add_argument("--tag", action="append", default=None,
                         help="only scenarios carrying this tag (repeatable: all must match)")
    p_bench.add_argument("--user-turns", type=Path, default=None,
                         help="audio mode: synthesised turns (default data/user_turns/<scenarios stem>)")

    p_report = sub.add_parser("report", help="markdown latency report from traces.jsonl files")
    p_report.add_argument("traces", nargs="+", help="traces.jsonl files or glob patterns")
    p_report.add_argument("--out", type=Path, default=None, help="write here instead of stdout")

    p_score = sub.add_parser("score", help="score traces against the scenarios' expectations")
    p_score.add_argument("traces", nargs="+", help="traces.jsonl files or glob patterns")
    p_score.add_argument("--scenarios", type=Path, required=True)
    p_score.add_argument("--out", type=Path, default=None, help="write here instead of stdout")
    p_score.add_argument("--allow-test", action="store_true",
                         help="also score test-split traces (reporting only)")
    p_score.add_argument("--fences", type=Path, default=Path("configs/fences.yaml"),
                         help="fences file whose confirm yes/no lists mark the answer turns")

    p_sfs = sub.add_parser("script-from-scenarios",
                           help="read-aloud script of the user turns of the scenarios with a tag")
    p_sfs.add_argument("--scenarios", type=Path, required=True)
    p_sfs.add_argument("--tag", required=True)
    p_sfs.add_argument("--out", type=Path, required=True)

    p_rec = sub.add_parser("record", help="record a read-aloud script with the microphone")
    p_rec.add_argument("--script", type=Path, default=None)
    p_rec.add_argument("--out", type=Path, default=None)
    p_rec.add_argument("--layout", choices=("flat", "user_turns"), default="flat")
    p_rec.add_argument("--device", default=None, type=lambda v: int(v) if v.isdigit() else v,
                       help="input device index or name (default: the system's default input)")
    p_rec.add_argument("--manifest", type=Path, default=None,
                       help="write sha256/duration/checks of the recordings here when done")
    p_rec.add_argument("--notes", default="", help="room, microphone, distance - kept in the manifest")
    p_rec.add_argument("--list-devices", action="store_true")

    p_noisy = sub.add_parser("make-noisy", help="mix cabin noise into recordings at fixed SNRs")
    p_noisy.add_argument("--config", type=Path, default=Path("testsets/asr/noise.yaml"))
    p_noisy.add_argument("--in", dest="recordings", type=Path, required=True)
    p_noisy.add_argument("--out", type=Path, required=True)

    p_freeze = sub.add_parser("freeze", help="write or check testsets/FREEZE.json")
    p_freeze.add_argument("--write", nargs="+", default=None, help="files or globs to freeze")
    p_freeze.add_argument("--date", default=None, help="sign-off date for --write")
    p_freeze.add_argument("--check", action="store_true", help="check the frozen files (default)")
    p_freeze.add_argument("--data", action="store_true", help="also check the files under data/")

    p_val = sub.add_parser("validate-scenarios", help="check scenario files (functions, ranges, tags)")
    p_val.add_argument("files", nargs="+", type=Path)
    p_val.add_argument("--fences", type=Path, default=Path("configs/fences.yaml"),
                       help="fences file: confirm.gated functions are proposed first; answers use its yes/no lists")
    p_val.add_argument("--trip", type=Path, default=Path("configs/trip.yaml"),
                       help="trip file the scenarios' initial trip values must fit")

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per LLM request otherwise
    if args.command == "serve":
        return serve(args.config, args.record)
    if args.command == "synth-user-turns":
        return synth_user_turns_cmd(args.config, args.scenarios, args.out, args.speakers)
    if args.command == "bench":
        return bench_cmd(args)
    if args.command == "report":
        return report_cmd(args.traces, args.out)
    if args.command == "score":
        return score_cmd(args.traces, args.scenarios, args.out, args.allow_test, args.fences)
    if args.command == "script-from-scenarios":
        return script_from_scenarios_cmd(args.scenarios, args.tag, args.out)
    if args.command == "record":
        return record_cmd(args)
    if args.command == "make-noisy":
        return make_noisy_cmd(args.config, args.recordings, args.out)
    if args.command == "freeze":
        return freeze_cmd(args)
    if args.command == "validate-scenarios":
        return validate_scenarios_cmd(args.files, args.fences, args.trip)
    return 2


if __name__ == "__main__":
    sys.exit(main())
