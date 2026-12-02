"""LLM engine: async streaming client and process manager for llama.cpp's `llama-server`.

Everything stays on 127.0.0.1: the server is always started with ``--host 127.0.0.1`` and the
client is only ever pointed at it. Every HTTP client here is built with ``trust_env=False``, so a
proxy from the environment or the Windows registry never sees that traffic.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import httpx

from ova.config import LLMCfg

_LOCALHOST = "127.0.0.1"
_LOG_TAIL_LINES = 40


class LlamaError(RuntimeError):
    """llama-server failed to start, exited early, or answered with an error."""


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class LLMDone:
    """End of a stream. A field is None when llama-server did not report it (no `timings`)."""

    prompt_tokens: int | None
    gen_tokens: int | None
    prefill_tps: float | None
    decode_tps: float | None


class LlamaClient:
    """Streams chat completions from a running llama-server, constrained by a GBNF grammar."""

    def __init__(
        self, base_url: str, cfg: LLMCfg, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._cfg = cfg
        timeout = httpx.Timeout(60.0, connect=5.0)
        self._http = httpx.AsyncClient(
            base_url=base_url, transport=transport, timeout=timeout, trust_env=False
        )
        self._sync = httpx.Client(base_url=base_url, timeout=timeout, trust_env=False)

    async def stream(
        self, messages: list[dict], grammar: str
    ) -> AsyncIterator[TextDelta | LLMDone]:
        payload = {
            "messages": messages,
            "stream": True,
            "grammar": grammar,
            "temperature": self._cfg.temperature,
            "seed": self._cfg.seed,
            "max_tokens": self._cfg.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        timings: dict[str, Any] = {}
        async with self._http.stream("POST", "/v1/chat/completions", json=payload) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                raise LlamaError(f"llama-server returned HTTP {resp.status_code}: {body}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                timings = chunk.get("timings") or timings
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if text:
                        yield TextDelta(text)
        def num(key: str, cast: type) -> Any:
            return cast(timings[key]) if timings.get(key) is not None else None

        yield LLMDone(
            prompt_tokens=num("prompt_n", int),
            gen_tokens=num("predicted_n", int),
            prefill_tps=num("prompt_per_second", float),
            decode_tps=num("predicted_per_second", float),
        )

    def count_tokens(self, text: str) -> int:
        resp = self._sync.post("/tokenize", json={"content": text})
        if resp.status_code != 200:
            raise LlamaError(f"llama-server /tokenize returned HTTP {resp.status_code}: {resp.text}")
        return len(resp.json()["tokens"])

    async def aclose(self) -> None:
        await self._http.aclose()
        self._sync.close()


class LlamaServer:
    """Starts and stops a local llama-server process. Use as a context manager."""

    def __init__(self, cfg: LLMCfg, log_dir: Path = Path("data/logs")) -> None:
        self._cfg = cfg
        self._log_dir = Path(log_dir)
        self._proc: subprocess.Popen | None = None
        self._log_path: Path | None = None
        self._pid = 0
        self.startup_s = 0.0

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def log_path(self) -> Path | None:
        return self._log_path

    def command(self) -> list[str]:
        c = self._cfg
        cmd = [
            str(c.server_binary),
            "-m", str(c.model_path),
            "--port", str(c.port),
            "-c", str(c.ctx),
            "-ngl", str(c.n_gpu_layers),
            "--host", _LOCALHOST,
        ]  # fmt: skip
        if c.device is not None:
            cmd += ["-dev", c.device]
        return cmd

    def start(self, timeout_s: float = 120) -> float:
        """Launch the server and wait for GET /health == 200. Returns the startup seconds."""
        if self._proc is not None:
            raise LlamaError("llama-server already started")
        if self._port_in_use():
            raise LlamaError(
                f"port {self._cfg.port} on {_LOCALHOST} is already in use (maybe a leftover "
                "llama-server from an earlier run); stop that process or change llm.port"
            )
        self._log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self._log_path = self._log_dir / f"llama-server-{stamp}.log"
        t0 = time.perf_counter()
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            with self._log_path.open("wb") as log:  # the child keeps its own inherited handle
                self._proc = subprocess.Popen(
                    self.command(),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
        except OSError as exc:
            raise LlamaError(f"cannot launch {self._cfg.server_binary}: {exc}") from exc
        self._pid = self._proc.pid
        health = f"http://{_LOCALHOST}:{self._cfg.port}/health"
        try:
            while True:
                code = self._proc.poll()
                if code is not None:
                    raise LlamaError(
                        f"llama-server exited early (code {code}); see {self._log_path}\n"
                        f"{self._log_tail()}"
                    )
                if self._health_ok(health):
                    code = self._proc.poll()
                    if code is not None:  # something else answered; ours is already gone
                        raise LlamaError(
                            f"llama-server exited early (code {code}) while /health answered; "
                            f"another process may own port {self._cfg.port}; see "
                            f"{self._log_path}\n{self._log_tail()}"
                        )
                    break
                if time.perf_counter() - t0 > timeout_s:
                    raise LlamaError(
                        f"llama-server did not become healthy within {timeout_s:.0f} s; "
                        f"see {self._log_path}\n{self._log_tail()}"
                    )
                time.sleep(0.2)
        except BaseException:
            self.stop()
            raise
        self.startup_s = time.perf_counter() - t0
        return self.startup_s

    def _port_in_use(self) -> bool:
        # Binding fails instantly if any process listens there (connect() to a closed port
        # can take seconds on Windows).
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((_LOCALHOST, self._cfg.port))
            except OSError:
                return True
            return False

    @staticmethod
    def _health_ok(url: str) -> bool:
        try:
            return httpx.get(url, timeout=1.0, trust_env=False).status_code == 200
        except httpx.HTTPError:
            return False

    def _log_tail(self) -> str:
        if self._log_path is None or not self._log_path.exists():
            return "(no log)"
        text = self._log_path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-_LOG_TAIL_LINES:])

    def stop(self) -> None:
        """Terminate the server (kill if it does not exit promptly). Safe to call repeatedly."""
        proc, self._proc = self._proc, None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()
