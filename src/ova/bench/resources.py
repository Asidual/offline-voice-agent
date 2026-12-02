"""Peak resident memory of the benchmarked processes, sampled with psutil.

RSS is the working set on Windows. It is sampled every `interval_ms`, so a peak shorter than
that can be missed. Memory a GPU driver maps for a process (e.g. model weights uploaded to an
iGPU) is not necessarily part of it.
"""

from __future__ import annotations

import asyncio
import contextlib

import psutil

MB = 1024 * 1024


class ResourceSampler:
    def __init__(self, pids: dict[str, int], interval_ms: int = 100) -> None:
        self._pids = dict(pids)
        self._interval_s = interval_ms / 1000
        self._peak: dict[str, int] = {}
        self._procs: dict[str, psutil.Process] = {}
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        for name, pid in self._pids.items():
            with contextlib.suppress(psutil.Error):
                self._procs[name] = psutil.Process(pid)
        self._sample()
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> dict[str, float | None]:
        """Peak RSS in MB per name; None for a process that was never sampled."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        self._sample()
        return {
            name: round(self._peak[name] / MB, 1) if name in self._peak else None
            for name in self._pids
        }

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._interval_s)
            self._sample()

    def _sample(self) -> None:
        for name, proc in self._procs.items():
            try:
                rss = proc.memory_info().rss
            except psutil.Error:  # exited
                continue
            if rss > self._peak.get(name, 0):
                self._peak[name] = rss
