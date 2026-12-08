"""Confirmation before climate and call actions (spec 2026-12-03, approach A: code-gated).

The `confirm:` section of the fences file names the gated functions, the yes and no word lists and
the templated lines. A gated call is never executed on the turn that asks for it: the agent speaks
`question(call)` and holds the call; on the next answered turn `classify` decides. Only a whole
utterance that is a listed yes (or no) counts, so "no, 21" or "yes, and louder" are `other`.
"""

from __future__ import annotations

import re
import string
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml

from ova.agent.grammar import ToolCall
from ova.agent.vehicle import CONTACTS, FUNCTIONS

Answer = Literal["yes", "no", "other"]

# Words dropped from both ends of an answer before matching ("Yes please." -> "yes").
_FILLERS = frozenset({"please", "thanks", "thank", "you", "um", "uh", "er", "oh", "grazie"})
# Per gated function: the line-key stem of its question, done and dropped lines.
_STEMS = {"set_temperature": "temperature", "set_fan": "fan", "call_contact": "call", "navigate_to": "navigate"}
# Arguments each templated line is formatted with (question, done and dropped lines), for validation.
_SAMPLE_ARGS: dict[str, dict] = {
    "temperature": {"celsius": 22}, "fan": {"level": 3}, "fan_off": {"level": 0},
    "call": {"name": "Sam Okafor"}, "navigate": {"destination": "Riva del Garda"},
}  # fmt: skip
_LINE_KEYS = (
    "confirm_temperature", "confirm_fan", "confirm_fan_off", "confirm_call", "confirm_navigate",
    "done_temperature", "done_fan", "done_fan_off", "done_call", "done_navigate",
    "dropped_temperature", "dropped_fan", "dropped_fan_off", "dropped_call", "dropped_navigate",
    "cancelled", "who_to_call", "unknown_contact",
)  # fmt: skip
_TEMPLATED = ("confirm", "done", "dropped")  # line-key prefixes formatted with the call's arguments


_LISTED = 4  # contacts read out by name when a name is unknown; the rest are counted
_VAGUE_NAMES = frozenset({"him", "her", "them", "someone", "somebody", "anyone", "anybody"})
_MAX_NAME_CHARS = 40
_END_PUNCTUATION = ".,;:!?\"'’‘“”()"


def _contact_list(contacts: Sequence[str] = CONTACTS) -> str:
    """The first contacts by first name, as spoken: "Alex, Sam, Priya or Home", or with more than four,
    "Alex, Sam, Priya, Home and 8 others"."""
    names = [c.split()[0] for c in contacts]
    if len(names) > _LISTED:
        rest = len(names) - _LISTED
        return f"{', '.join(names[:_LISTED])} and {rest} other{'s' if rest > 1 else ''}"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


def _usable_name(name: object) -> str | None:
    """The name to repeat back, or None for a missing, blank, too long or vague one ("him").
    Punctuation at the ends is dropped ("Marco." -> "Marco") and a leading "my" becomes "your"."""
    if not isinstance(name, str):
        return None
    stripped = name.strip().strip(_END_PUNCTUATION).strip()
    if not stripped or len(stripped) > _MAX_NAME_CHARS or stripped.casefold() in _VAGUE_NAMES:
        return None
    if stripped.casefold().startswith("my "):
        stripped = "your " + stripped[3:].lstrip()
    return stripped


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
    # The dropped lines as patterns over `normalise_answer` text; a placeholder matches any words.
    _dropped_res: tuple[re.Pattern[str], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        patterns = []
        for key in _LINE_KEYS:
            if key.startswith("dropped_"):
                parts = [normalise_answer(lit) for lit, *_ in string.Formatter().parse(self.lines[key])]
                patterns.append(re.compile(r"\s*(.+?)\s*".join(re.escape(p) for p in parts).strip()))
        object.__setattr__(self, "_dropped_res", tuple(patterns))

    @classmethod
    def from_yaml(cls, path: Path, extra_gated: Iterable[str] = ()) -> Confirm:
        """The `confirm:` section of `path`; `extra_gated` adds functions to `confirm.gated` (the live
        demo's `confirm_navigation` adds `navigate_to`), checked like the file's own."""
        raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("confirm") or {}
        gated = frozenset(raw.get("gated") or []) | frozenset(extra_gated)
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
            if key == "who_to_call":
                args = {"contacts": _contact_list()}
            elif key == "unknown_contact":
                args = {"name": "Marco"}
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

    def is_dropped_line(self, sentence: str) -> bool:
        """Whether `sentence` is any dropped line once normalised ("I haven't called anyone." is
        `dropped_call`): the model copies it from the history on turns where nothing was held."""
        t = normalise_answer(sentence)
        return bool(t) and any(p.fullmatch(t) for p in self._dropped_res)

    def line(self, key: Literal["cancelled"]) -> str:
        return self.lines[key]

    def who_to_call(self, name: object = None) -> str:
        """Said when a call names no known contact; `{contacts}` lists who can be called. A usable `name`
        (what the model passed) is repeated first; it is a format value, so braces in it stay literal."""
        who = self.lines["who_to_call"].format(contacts=_contact_list())
        usable = _usable_name(name)
        return who if usable is None else f"{self.lines['unknown_contact'].format(name=usable)} {who}"
