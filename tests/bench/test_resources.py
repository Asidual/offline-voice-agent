import asyncio
import os

from ova.bench.resources import ResourceSampler


async def test_sampler_reports_peak_rss_per_process_name():
    sampler = ResourceSampler({"me": os.getpid(), "gone": 2**31 - 1}, interval_ms=10)
    await sampler.start()
    await asyncio.sleep(0.05)
    peaks = await sampler.stop()
    assert peaks["me"] > 10  # MB; a Python process with numpy loaded
    assert peaks["gone"] is None  # never sampled: recorded as missing, not as 0
