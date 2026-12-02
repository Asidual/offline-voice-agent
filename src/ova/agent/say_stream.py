"""Incremental extraction of the `say` string from the model's streamed JSON reply."""

from __future__ import annotations

# The grammar is compact (no whitespace) and every quote inside an earlier string value is
# escaped, so this raw sequence can only be the real `say` key.
_MARKER = ',"say":"'
_SIMPLE_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_HEX = "0123456789abcdefABCDEF"


class SayStreamParser:
    """Feed streamed text chunks; get back the newly decoded characters of the `say` value."""

    def __init__(self) -> None:
        self.done = False
        self._seeking = True
        self._tail = ""  # last chars seen while looking for the marker
        self._escape: str | None = None  # text after a backslash, while incomplete
        self._high_surrogate: str | None = None  # waiting for its low half

    def feed(self, chunk: str) -> str:
        if self.done:
            return ""
        if self._seeking:
            buf = self._tail + chunk
            at = buf.find(_MARKER)
            if at < 0:
                self._tail = buf[-(len(_MARKER) - 1) :]
                return ""
            self._seeking = False
            self._tail = ""
            chunk = buf[at + len(_MARKER) :]
        out: list[str] = []
        for ch in chunk:
            if self._escape is not None:
                self._feed_escape(ch, out)
            elif ch == "\\":
                self._escape = ""
            elif ch == '"':
                self._flush_high(out)
                self.done = True
                break
            else:
                self._flush_high(out)
                out.append(ch)
        return "".join(out)

    def _feed_escape(self, ch: str, out: list[str]) -> None:
        esc = (self._escape or "") + ch
        if esc[0] != "u":
            self._escape = None
            self._flush_high(out)
            out.append(_SIMPLE_ESCAPES.get(esc, esc))
            return
        if len(esc) < 5:  # "u" + 4 hex digits
            self._escape = esc
            return
        self._escape = None
        digits = esc[1:]
        if not all(c in _HEX for c in digits):
            self._flush_high(out)
            out.append("�")
            return
        code = int(digits, 16)
        if 0xD800 <= code < 0xDC00:
            self._flush_high(out)
            self._high_surrogate = chr(code)
        elif 0xDC00 <= code < 0xE000 and self._high_surrogate is not None:
            high = ord(self._high_surrogate)
            self._high_surrogate = None
            out.append(chr(0x10000 + ((high - 0xD800) << 10) + (code - 0xDC00)))
        else:
            self._flush_high(out)
            out.append(chr(code) if not 0xDC00 <= code < 0xE000 else "�")

    def _flush_high(self, out: list[str]) -> None:
        """A high surrogate that never got its low half becomes U+FFFD."""
        if self._high_surrogate is not None:
            out.append("�")
            self._high_surrogate = None
