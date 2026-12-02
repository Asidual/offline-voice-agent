"""GBNF output grammar for llama.cpp and parsing of the model's compact JSON reply.

The model answers with one compact JSON object (no whitespace), keys always in this order:
``{"in_scope":<bool>,"call":<call|null>,"say":<string>,"remember":<string|null>}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ova.agent.vehicle import FunctionSpec, Param

# Shared rules. `char` follows llama.cpp's own json.gbnf: no raw control characters, and the
# JSON escapes \" \\ \/ \b \f \n \r \t \uXXXX.
_COMMON_RULES = [
    'boolean ::= "true" | "false"',
    r'integer ::= "-"? ("0" | [1-9] [0-9]{0,2})',
    r'string ::= "\"" char* "\""',
    r'char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})',
    'call-or-null ::= call | "null"',
    'string-or-null ::= string | "null"',
]


def _literal(json_text: str) -> str:
    """Quote `json_text` as a GBNF string literal."""
    return '"' + json_text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _dashed(name: str) -> str:
    return name.replace("_", "-")


def _enum_rule_name(fn: FunctionSpec, param: Param) -> str:
    return f"arg-{_dashed(fn.name)}-{_dashed(param.name)}"


def _param_ref(fn: FunctionSpec, param: Param) -> str:
    if param.type == "integer":
        return "integer"
    if param.type == "enum":
        return _enum_rule_name(fn, param)
    return "string"


def _sequence(items: list[tuple[str, str]]) -> str:
    """Join ("lit", json_text) / ("ref", rule_name) items, merging adjacent literals."""
    parts: list[str] = []
    pending = ""
    for kind, value in items:
        if kind == "lit":
            pending += value
            continue
        if pending:
            parts.append(_literal(pending))
            pending = ""
        parts.append(value)
    if pending:
        parts.append(_literal(pending))
    return " ".join(parts)


def _call_rule(fn: FunctionSpec) -> str:
    items = [("lit", '{"name":' + json.dumps(fn.name) + ',"arguments":{')]
    for i, param in enumerate(fn.params):
        items.append(("lit", ("," if i else "") + json.dumps(param.name) + ":"))
        items.append(("ref", _param_ref(fn, param)))
    items.append(("lit", "}}"))
    return f"call-{_dashed(fn.name)} ::= " + _sequence(items)


def build_gbnf(functions: list[FunctionSpec]) -> str:
    """Return the GBNF grammar (root rule first) constraining the model's whole reply."""
    root = _sequence(
        [
            ("lit", '{"in_scope":'),
            ("ref", "boolean"),
            ("lit", ',"call":'),
            ("ref", "call-or-null"),
            ("lit", ',"say":'),
            ("ref", "string"),
            ("lit", ',"remember":'),
            ("ref", "string-or-null"),
            ("lit", "}"),
        ]
    )
    lines = [f"root ::= {root}"]
    lines.append("call ::= " + " | ".join(f"call-{_dashed(f.name)}" for f in functions))
    for fn in functions:
        lines.append(_call_rule(fn))
        for param in fn.params:
            if param.type == "enum":
                alternatives = " | ".join(_literal(json.dumps(v)) for v in param.enum or [])
                lines.append(f"{_enum_rule_name(fn, param)} ::= {alternatives}")
    lines.extend(_COMMON_RULES)
    return "\n".join(lines) + "\n"


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class AgentOutput:
    in_scope: bool
    call: ToolCall | None
    say: str
    remember: str | None


def _require(data: dict[str, Any], key: str, types: tuple[type, ...]) -> Any:
    if key not in data:
        raise ValueError(f"missing key {key!r}")
    value = data[key]
    if not isinstance(value, types):
        raise ValueError(f"key {key!r} has wrong type {type(value).__name__}")  # noqa: TRY004
    return value


def parse_output(text: str) -> AgentOutput:
    """Parse the model's JSON reply. Raises ValueError on malformed input or wrong shape."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"malformed JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("output is not a JSON object")  # noqa: TRY004
    in_scope = _require(data, "in_scope", (bool,))
    raw_call = _require(data, "call", (dict, type(None)))
    say = _require(data, "say", (str,))
    remember = _require(data, "remember", (str, type(None)))
    call = None
    if raw_call is not None:
        call = ToolCall(
            name=_require(raw_call, "name", (str,)),
            arguments=_require(raw_call, "arguments", (dict,)),
        )
    return AgentOutput(in_scope=in_scope, call=call, say=say, remember=remember)
