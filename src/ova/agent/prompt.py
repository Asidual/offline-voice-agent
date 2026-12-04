"""Chat messages for one turn: system prompt (persona, functions, facts, output rules) + history."""

from __future__ import annotations

import json

from ova.agent.memory import MemoryContext
from ova.agent.vehicle import FunctionSpec, Param
from ova.config import Persona

_OUTPUT_RULES = """\
Reply with exactly one compact JSON object (no spaces or line breaks outside strings), keys in \
this order: {"in_scope":<true|false>,"call":<call or null>,"say":"<text>","remember":<text or null>}
- in_scope: true for anything about driving, navigation, the current trip (progress, arrival \
time), the weather here or at the destination, the time, climate, media, phone calls or the \
vehicle; false for everything else, and then call is null and say is "".
- call: whenever the driver asks for something one of the functions can do, call it as \
{"name":"<function>","arguments":{"<parameter>":<value>}} with every parameter of that function, \
using the driver's values as given. Use null only when no function applies.
- say: what you speak to the driver: one or two short plain sentences, no lists or markdown. \
Confirm what the call does. say is "" only when you call a function marked [returns a result]: \
you do not know the result yet, it comes back in a tool message, and then you answer with call \
null and say built from the result.
- remember: null in almost every reply. Only when the driver states a lasting personal \
preference put it as a short fact (e.g. "Prefers 21 degrees"); never a request, a value or a \
vehicle status.

Examples:
Driver: Volume to 6, please.
{"in_scope":true,"call":{"name":"set_volume","arguments":{"level":6}},"say":"Volume set to \
6.","remember":null}
Driver: How cold is it outside?
{"in_scope":true,"call":{"name":"get_vehicle_status","arguments":{"field":"outside_temp_c"}},\
"say":"","remember":null}
Tool: {"outside_temp_c": 7}
{"in_scope":true,"call":null,"say":"It is 7 degrees outside.","remember":null}
Driver: How far can I get on this tank?
{"in_scope":true,"call":{"name":"get_vehicle_status","arguments":{"field":"range_km"}},\
"say":"","remember":null}
Driver: How far is it still?
{"in_scope":true,"call":{"name":"get_vehicle_status","arguments":{"field":"trip_progress"}},\
"say":"","remember":null}
Tool: {"last_waypoint":"Salò","road":"Gardesana Occidentale","km_done":85,"km_left":25}
{"in_scope":true,"call":null,"say":"We're past Salò, 25 kilometres to go.","remember":null}
Assistant: I'll set the temperature to 22 degrees. Shall I go ahead?
Driver: No, 21.
{"in_scope":true,"call":{"name":"set_temperature","arguments":{"celsius":21}},"say":"Setting 21 \
degrees.","remember":null}
Driver: Tell me a joke about cats.
{"in_scope":false,"call":null,"say":"","remember":null}"""


def _param_text(p: Param) -> str:
    if p.type == "enum" and p.help:
        values = "; ".join(f"{json.dumps(v)} = {p.help[v]}" for v in p.enum or [])
        return f"{p.name}: one of {values}"
    if p.type == "enum":
        return f"{p.name}: one of " + " | ".join(json.dumps(v) for v in p.enum or [])
    if p.type == "integer" and p.minimum is not None and p.maximum is not None:
        return f"{p.name}: integer {p.minimum}-{p.maximum}"
    return f"{p.name}: {p.type}"


def _function_line(fn: FunctionSpec) -> str:
    params = ", ".join(_param_text(p) for p in fn.params)
    suffix = " [returns a result]" if fn.needs_result else ""
    return f"- {fn.name}({params}): {fn.description}{suffix}"


def build_messages(
    persona: Persona, functions: list[FunctionSpec], mem: MemoryContext, user_text: str
) -> list[dict]:
    """One system message, then the remembered history, then the driver's message."""
    intro = (
        f"You are {persona.name}, an in-car voice assistant. {persona.description} "
        "You talk to the driver by voice, so keep answers short."
    )
    parts = [
        intro,
        "Functions:\n" + "\n".join(_function_line(fn) for fn in functions),
    ]
    if mem.facts_text:
        parts.append("Known facts about the driver:\n" + mem.facts_text)
    parts.append(_OUTPUT_RULES)
    return [
        {"role": "system", "content": "\n\n".join(parts)},
        *mem.history,
        {"role": "user", "content": user_text},
    ]
