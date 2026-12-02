"""Read-aloud scripts: the ASR utterance sets, the TTS held-out sentences, recorded user turns.

YAML::

    lang: en
    utterances:
      - id: en-001                 # unique; prefixed with the language (or `tts-` for TTS sets)
        text: "Take me to 14 Larkspur Avenue."
        tags: [destination, number]
        entities: ["14", "Larkspur Avenue"]   # names and numbers, each a substring of `text`

`entities` feed the entity error rate in M3.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

from ova.bench.scenarios import Scenario


@dataclass(frozen=True)
class Utterance:
    id: str
    text: str
    tags: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()


@dataclass(frozen=True)
class Script:
    lang: Literal["en", "it"]
    utterances: list[Utterance]


def load_script(path: Path) -> Script:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("lang") not in ("en", "it"):
        raise ValueError(f"{path}: expected 'lang: en|it' and an 'utterances' list")
    items = raw.get("utterances")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected a non-empty 'utterances' list")
    out = []
    for n, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(
            item.get("text"), str
        ):
            raise ValueError(f"{path}: utterance {n} needs a string 'id' and 'text'")  # noqa: TRY004
        tags, entities = item.get("tags", []), item.get("entities", [])
        if not all(isinstance(x, str) for x in [*tags, *entities]):
            raise ValueError(f"{path}: utterance {item['id']!r}: tags and entities must be strings")
        out.append(Utterance(item["id"], item["text"], tuple(tags), tuple(entities)))
    return Script(raw["lang"], out)


def dump_script(script: Script, path: Path) -> None:
    data = {
        "lang": script.lang,
        "utterances": [
            {"id": u.id, "text": u.text, "tags": list(u.tags), "entities": list(u.entities)}
            for u in script.utterances
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8"
    )


def validate_script(script: Script) -> list[str]:
    """Problems, each '<id>: <problem>'; empty means valid."""
    problems: list[str] = []
    counts = Counter(u.id for u in script.utterances)
    problems += [f"{i}: duplicate id" for i, n in counts.items() if n > 1]
    for u in script.utterances:
        if not u.id.startswith((f"{script.lang}-", "tts-")):
            problems.append(f"{u.id}: id lacks the '{script.lang}-' prefix")
        if not u.text.strip():
            problems.append(f"{u.id}: empty text")
        problems += [f"{u.id}: entity {e!r} not in the text" for e in u.entities if e not in u.text]
    return problems


def script_from_scenarios(scenarios: list[Scenario], tag: str) -> Script:
    """One utterance per user turn of the scenarios tagged `tag`; id `<scenario id>-t<turn>`."""
    chosen = [s for s in scenarios if tag in s.tags]
    if not chosen:
        raise ValueError(f"no scenario is tagged {tag!r}")
    langs = {s.lang for s in chosen}
    if len(langs) != 1:
        raise ValueError(f"scenarios tagged {tag!r} mix languages: {sorted(langs)}")
    utterances = [
        Utterance(f"{s.id}-t{i}", t.user, (tag,)) for s in chosen for i, t in enumerate(s.turns)
    ]
    return Script(langs.pop(), utterances)
