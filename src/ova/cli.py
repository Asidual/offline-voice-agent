"""`ova` command line. `ova serve` runs the localhost web demo."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import signal
import sys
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


def serve(config_path: Path) -> int:
    """Start llama-server, load the engines once, serve the demo until Ctrl+C (or Ctrl+Break)."""
    import uvicorn
    from fastapi import FastAPI

    from ova.engines.llm import LlamaServer
    from ova.runtime import Runtime
    from ova.server.app import create_app
    from ova.trace import TraceWriter

    cfg = load_config(config_path)
    if not _is_loopback(cfg.server.host):
        log.error("server.host must be a loopback address (the runtime is offline): %s", cfg.server.host)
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
        runtime = Runtime(cfg)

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
        app = create_app(cfg, runtime.session_deps, trace_writer=writer, lifespan=lifespan)
        log.info("demo at http://%s:%d (traces: %s)", cfg.server.host, cfg.server.port, writer.path)
        uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, log_level="info")
    except KeyboardInterrupt:
        pass
    finally:
        llama.stop()  # no-op if the lifespan already stopped it
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ova", description="Offline on-device voice agent.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_serve = sub.add_parser("serve", help="run the localhost web demo")
    p_serve.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per LLM request otherwise
    if args.command == "serve":
        return serve(args.config)
    return 2


if __name__ == "__main__":
    sys.exit(main())
