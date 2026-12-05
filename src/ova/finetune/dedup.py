"""Near-duplicate check of the training dialogues against every scenario turn (dev and test, all suites).

Character 5-gram Jaccard similarity on normalised text catches copies and light edits. No embedding model is
used (none is approved), so paraphrases are not caught; the writer never sees the scenarios, which keeps them
unlikely. A dialogue with any driver line at or above the threshold is dropped.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ova.bench.scenarios import load_scenarios

THRESHOLD = 0.6
N = 5


def normalise(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).casefold()
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def grams(text: str, n: int = N) -> frozenset[str]:
    t = normalise(text)
    if len(t) <= n:
        return frozenset({t})
    return frozenset(t[i : i + n] for i in range(len(t) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def reference_lines(scenario_files: list[Path]) -> list[str]:
    return sorted({t.user for f in scenario_files for s in load_scenarios(f) for t in s.turns})


class NearDuplicates:
    def __init__(self, reference: list[str], threshold: float = THRESHOLD) -> None:
        self._ref = [(line, grams(line)) for line in reference]
        self._threshold = threshold

    def match(self, line: str) -> tuple[str, float] | None:
        """The most similar reference line at or above the threshold, or None."""
        g = grams(line)
        best = max(((ref, jaccard(g, rg)) for ref, rg in self._ref), key=lambda x: x[1], default=None)
        return best if best is not None and best[1] >= self._threshold else None
