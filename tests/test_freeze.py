"""Frozen test sets (M2) must not change without a new freeze signed off by the author."""

from pathlib import Path

import pytest

from ova.bench.freeze import FREEZE_FILE, check_freeze

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (REPO / FREEZE_FILE).exists(), reason="test sets not frozen yet (M2 Task 10)")
def test_frozen_files_unchanged():
    problems = check_freeze(REPO, include_data=False)
    assert problems == [], "frozen test-set files changed: " + "; ".join(problems)
