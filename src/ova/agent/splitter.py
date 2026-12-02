"""Streaming sentence splitter: cuts the spoken reply into chunks for the TTS."""

from __future__ import annotations

_TERMINATORS = ".!?"
_CLAUSE_MARKS = ",;:"
_DASH = "—"
_OPENERS = "\"'([{«“‘"
_CLOSERS = "\"')]}»”’"
_ABBREVIATIONS = frozenset(
    {"mr.", "mrs.", "ms.", "dr.", "st.", "ave.", "rd.", "e.g.", "i.e.", "approx.", "vs."}
)


class SentenceSplitter:
    """Feed streamed text; get back finished chunks (stripped, never empty).

    A sentence ends at `.`, `!` or `?` (plus closing quotes/brackets) followed by whitespace, so the
    decision waits for the next character. Abbreviations and numbers such as `5.5` never split.
    Until the first chunk of an utterance has been emitted, a clause boundary (`,` `;` `:` or ` —`
    followed by whitespace) also ends a chunk once it is at least `first_min_chars` long, so the first
    audio starts early. A buffer longer than `max_chars` is split at its last space. `flush()` returns
    the remainder and starts a new utterance.
    """

    def __init__(self, first_min_chars: int = 25, max_chars: int = 200) -> None:
        self._first_min_chars = first_min_chars
        self._max_chars = max_chars
        self._buf = ""
        self._emitted = False

    def feed(self, text: str) -> list[str]:
        out: list[str] = []
        for char in text:
            self._push(char, out)
        return out

    def flush(self) -> list[str]:
        out: list[str] = []
        self._emit(self._buf, out)
        self._buf = ""
        self._emitted = False
        return out

    def _push(self, char: str, out: list[str]) -> None:
        if char.isspace():
            if not self._buf:
                return  # drop leading whitespace
            body = self._buf
            self._buf += char
            if _ends_sentence(body) or self._ends_early_clause(body):
                self._emit(self._buf, out)
                self._buf = ""
                return
        else:
            self._buf += char
        if len(self._buf) > self._max_chars:
            self._split_oversized(out)

    def _ends_early_clause(self, body: str) -> bool:
        if self._emitted or len(body) < self._first_min_chars:
            return False
        return body[-1] in _CLAUSE_MARKS or body.endswith(" " + _DASH)

    def _split_oversized(self, out: list[str]) -> None:
        cut = self._buf.rfind(" ", 0, self._max_chars + 1)
        if cut <= 0:
            cut = self._max_chars  # one unbroken word: hard split
        self._emit(self._buf[:cut], out)
        self._buf = self._buf[cut:].lstrip()

    def _emit(self, text: str, out: list[str]) -> None:
        chunk = text.strip()
        if chunk:
            out.append(chunk)
            self._emitted = True


def _ends_sentence(body: str) -> bool:
    """True if `body` (text before a whitespace char) ends in a real sentence terminator."""
    core = body.rstrip(_CLOSERS)
    if not core or core[-1] not in _TERMINATORS:
        return False
    if core[-1] == ".":
        word = core.rsplit(None, 1)[-1].lstrip(_OPENERS).lower()
        if word in _ABBREVIATIONS:
            return False
    return True
