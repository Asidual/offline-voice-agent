"""Serialised ASR decodes for a session (R12): one decode at a time, partials never queue."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)


class Transcriber(Protocol):
    def transcribe(self, samples: np.ndarray) -> str: ...


class SerialDecoder:
    """Runs the blocking `transcribe` in a worker thread under one asyncio.Lock.

    A final decode waits for any decode in flight; a partial is skipped while any decode runs or
    waits to run.
    """

    def __init__(self, asr: Transcriber) -> None:
        self._asr = asr
        self._lock = asyncio.Lock()
        self.partial_task: asyncio.Task | None = None

    async def decode(self, samples: np.ndarray) -> str:
        async with self._lock:
            job = asyncio.ensure_future(asyncio.to_thread(self._asr.transcribe, samples))
            job.add_done_callback(lambda f: f.cancelled() or f.exception())  # never unretrieved
            try:
                return await asyncio.shield(job)
            finally:
                if not job.done():  # we were cancelled: keep the lock until the thread is free
                    await asyncio.wait({job})

    def try_partial(
        self, samples: np.ndarray, on_text: Callable[[str], Awaitable[None]]
    ) -> bool:
        """Start a partial decode unless one is pending or the lock is held; True if started."""
        if self._lock.locked() or (self.partial_task is not None and not self.partial_task.done()):
            return False
        self.partial_task = asyncio.create_task(self._partial(samples, on_text))
        return True

    async def _partial(
        self, samples: np.ndarray, on_text: Callable[[str], Awaitable[None]]
    ) -> None:
        try:
            text = await self.decode(samples)
        except Exception:  # a failed partial never affects the turn
            log.exception("partial decode failed")
            return
        if text:
            await on_text(text)
