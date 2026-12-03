"""Author-defined guardrails: transcript pre-check, spoken-sentence post-check, scripted lines."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

RuleKind = Literal["out_of_scope", "unsafe"]
LineKind = Literal["out_of_scope", "unsafe", "error", "latency", "tool_error", "no_trip"]

_RULE_KINDS = ("out_of_scope", "unsafe")
_LINE_KINDS = ("out_of_scope", "unsafe", "error", "latency", "tool_error", "no_trip")


@dataclass(frozen=True)
class FenceHit:
    kind: RuleKind
    rule: str


@dataclass(frozen=True)
class _Rule:
    hit: FenceHit
    patterns: tuple[re.Pattern[str], ...]


def _compile_rules(raw: list[dict] | None, section: str) -> tuple[_Rule, ...]:
    rules = []
    for item in raw or []:
        name, kind = item["rule"], item["kind"]
        if kind not in _RULE_KINDS:
            raise ValueError(f"{section}: rule {name!r} has unknown kind {kind!r}")
        patterns = tuple(re.compile(p, re.IGNORECASE) for p in item["patterns"])
        rules.append(_Rule(FenceHit(kind, name), patterns))
    return tuple(rules)


def _first_hit(rules: tuple[_Rule, ...], text: str) -> FenceHit | None:
    for rule in rules:
        if any(p.search(text) for p in rule.patterns):
            return rule.hit
    return None


class Fences:
    def __init__(
        self,
        input_rules: tuple[_Rule, ...],
        output_rules: tuple[_Rule, ...],
        lines: dict[str, str],
    ) -> None:
        self._input_rules = input_rules
        self._output_rules = output_rules
        self._lines = lines

    @classmethod
    def from_yaml(cls, path: Path) -> Fences:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        lines = raw.get("lines") or {}
        missing = [k for k in _LINE_KINDS if k not in lines]
        if missing:
            raise ValueError(f"fences file {path}: missing lines: {', '.join(missing)}")
        return cls(
            _compile_rules(raw.get("input_rules"), "input_rules"),
            _compile_rules(raw.get("output_rules"), "output_rules"),
            {k: str(lines[k]) for k in _LINE_KINDS},
        )

    def precheck(self, user_text: str) -> FenceHit | None:
        """Hit on the user's transcript: skip the LLM and speak `line(hit.kind)`."""
        return _first_hit(self._input_rules, user_text)

    def postcheck(self, sentence: str) -> FenceHit | None:
        """Hit on one sentence about to be spoken."""
        return _first_hit(self._output_rules, sentence)

    def line(self, kind: LineKind) -> str:
        return self._lines[kind]
