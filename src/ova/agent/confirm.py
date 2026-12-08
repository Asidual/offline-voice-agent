"""Confirmation before climate and call actions (spec 2026-12-03, approach A: code-gated).

The `confirm:` section of the fences file names the gated functions, the yes and no word lists and
the templated lines. A gated call is never executed on the turn that asks for it: the agent speaks
`question(call)` and holds the call; on the next answered turn `classify` decides. Only a whole
utterance that is a listed yes (or no) counts, so "no, 21" or "yes, and louder" are `other`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from ova.agent.grammar import ToolCall
from ova.agent.vehicle import FUNCTIONS

Answer = Literal["yes", "no", "other"]

# Words dropped from both ends of an answer before matching ("Yes please." -> "yes").
_FILLERS = frozenset({"please", "thanks", "thank", "you", "um", "uh", "er", "oh", "grazie"})
# Per gated function: the line-key stem of its question, done and dropped lines.
_STEMS = {"set_temperature": "temperature", "set_fan": "fan", "call_contact": "call"}
# Arguments each templated line is formatted with (question, done and dropped lines), for validation.
_SAMPLE_ARGS: dict[str, dict] = {
    "temperature": {"celsius": 22}, "fan": {"level": 3}, "fan_off": {"level": 0},
    "call": {"name": "Sam Okafor"},
}  # fmt: skip
_LINE_KEYS = (
    "confirm_temperature", "confirm_fan", "confirm_fan_off", "confirm_call",
    "done_temperature", "done_fan", "done_fan_off", "done_call",
    "dropped_temperature", "dropped_fan", "dropped_fan_off", "dropped_call", "cancelled", "who_to_call",
)  # fmt: skip
_TEMPLATED = ("confirm", "done", "dropped")  # line-key prefixes formatted with the call's arguments


def normalise_answer(text: str) -> str:
    """Casefold, drop apostrophes, other punctuation to spaces, strip filler words at both ends."""
    t = re.sub(r"['’]", "", text.casefold())
    words = re.sub(r"[^\w\s]", " ", t).split()
    while words and words[0] in _FILLERS:
        words.pop(0)
    while words and words[-1] in _FILLERS:
        words.pop()
    return " ".join(words)


@dataclass(frozen=True)
class Confirm:
    gated: frozenset[str]
    yes: frozenset[str]
    no: frozenset[str]
    lines: dict[str, str]

    @classmethod
    def from_yaml(cls, path: Path) -> Confirm:
        raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("confirm") or {}
        gated = frozenset(raw.get("gated") or [])
        known = {f.name for f in FUNCTIONS}
        for name in sorted(gated):
            if name not in known:
                raise ValueError(f"{path}: confirm.gated: unknown function {name!r}")
            if name not in _STEMS:
                raise ValueError(f"{path}: confirm.gated: no confirmation lines for {name!r}")
        for key in ("yes", "no"):
            words = raw.get(key)
            if not isinstance(words, list) or not words or not all(isinstance(w, str) for w in words):
                raise ValueError(
                    f"{path}: confirm.{key} must be a non-empty list of strings "
                    "(quote yes / no in YAML, or they are read as booleans)"
                )
        lines = raw.get("lines") or {}
        missing = [k for k in _LINE_KEYS if k not in lines]
        if missing:
            raise ValueError(f"{path}: confirm.lines: missing {', '.join(missing)}")
        for key in _LINE_KEYS:  # every placeholder must be one the line is formatted with
            prefix, _, stem = key.partition("_")
            args = _SAMPLE_ARGS.get(stem, {}) if prefix in _TEMPLATED else {}
            try:
                str(lines[key]).format(**args)
            except (KeyError, IndexError, ValueError) as exc:
                raise ValueError(f"{path}: confirm.lines.{key}: bad placeholder {exc}") from None
        return cls(
            gated,
            frozenset(normalise_answer(w) for w in raw["yes"]),
            frozenset(normalise_answer(w) for w in raw["no"]),
            {k: str(lines[k]) for k in _LINE_KEYS},
        )

    def classify(self, text: str) -> Answer:
        t = normalise_answer(text)
        if t and t in self.yes:
            return "yes"
        if t and t in self.no:
            return "no"
        return "other"

    def _line(self, prefix: str, call: ToolCall) -> str:
        key = f"{prefix}_{_STEMS[call.name]}"
        if call.name == "set_fan" and call.arguments.get("level") == 0:
            key += "_off"
        return self.lines[key].format(**call.arguments)

    def question(self, call: ToolCall) -> str:
        return self._line("confirm", call)

    def done(self, call: ToolCall) -> str:
        return self._line("done", call)

    def dropped(self, call: ToolCall) -> str:
        """Said after the reply of a turn that dropped `call` (neither yes nor no, or a rule hit)."""
        return self._line("dropped", call)

    def line(self, key: Literal["cancelled", "who_to_call"]) -> str:
        return self.lines[key]
