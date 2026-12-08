"""The data writer: a local open-weight model (served by llama-server) writes training dialogues.

It is given the assistant's own instructions (persona, function lines and output rules, exactly as the runtime
builds them), how the car handles confirmations and result calls, one `Cell` (what to include) and the `World`
(what the car is doing). It never sees the benchmark suites. Its output is JSON constrained by a schema, so every
call names a real function with well-typed arguments; `render_dialogue` then checks the rest.
"""

from __future__ import annotations

import json

import httpx

from ova.agent.confirm import Confirm
from ova.agent.prompt import _OUTPUT_RULES, _function_line
from ova.agent.vehicle import FUNCTIONS, Param
from ova.config import AppConfig, load_persona
from ova.finetune.plan import FEATURES, Cell
from ova.finetune.render import DialogueTurn, Reply
from ova.finetune.world import World, describe

LANGS = {"en": "English", "it": "Italian"}


class WriterError(ValueError):
    pass


def _system(cfg: AppConfig) -> str:
    persona = load_persona(cfg.persona_path)
    confirm = Confirm.from_yaml(cfg.fences_path)
    functions = "\n".join(_function_line(fn) for fn in FUNCTIONS)
    gated = ", ".join(sorted(confirm.gated))
    yes = ", ".join(f'"{w}"' for w in sorted(confirm.yes))
    no = ", ".join(f'"{w}"' for w in sorted(confirm.no))
    return f"""You write training dialogues for {persona.name}, an in-car voice assistant. A dialogue is a short conversation during a drive: what the driver says, as a speech recogniser transcribes it, and for each driver line the exact JSON reply the assistant gives.

The assistant's own instructions (it follows them exactly):
---
{persona.description}

Functions:
{functions}

{_OUTPUT_RULES}
---

How the car works around the assistant:
- Confirmation: {gated} never run straight away. For such a request the assistant simply calls the function (with a say that states the action, as for any call); the car itself then asks the driver to confirm. If the driver's next line is exactly one of these yes phrases: {yes} or one of these no phrases: {no} (capitalisation, punctuation and a "please" or "thanks" do not matter), the car handles it and the assistant's reply to that line is not used. Any other next line drops the question and goes to the assistant: a longer no ("no, don't do it") gets call null and a short acknowledgement; a change (a different value or person) gets the new call.
- Every driver line has a reply. On a yes line the reply repeats the call it confirms (same call, same say); on a no line it is call null with a short acknowledgement.
- A function marked [returns a result] works in two steps: the reply calls it with say "", then the car reads the value and the assistant answers from it. You write only the first step.
- The assistant knows no vehicle, trip, weather or time values unless it calls get_vehicle_status, and it cannot read the current temperature, fan level or volume at all. It knows everything said earlier in this conversation, and the facts it remembered.

Rules the replies must keep (common mistakes):
- The assistant never asks for a confirmation itself, and never offers extra services or asks follow-up questions; it asks one short question only when a request is unclear, and then makes no call.
- One request per driver line (never two questions or two commands in one line): the assistant makes at most one call per reply.
- say is "" only for a function marked [returns a result] or when in_scope is false; a stated preference gets a short acknowledgement.
- remember is a short fact only in the reply to the line where the driver states a lasting personal preference ("I always like it at 21" -> "Prefers 21 degrees"); it is null in every other reply, including later ones.
- "Warmer", "louder", "turn it down" change a value said earlier in the conversation (temperature by 1 degree, fan or volume by 1 level); with no such value the assistant asks which value the driver wants.
- A question about the current trip (how far, when we arrive, the weather there) is get_vehicle_status, never navigate_to; navigate_to is only for a new destination. If the destination was said earlier in the conversation, "where am I going?" is answered from the conversation without a call.
- Pause, resume, skip, previous, stop are set_media; play_media is only for something new to play.

Write natural, varied driver lines: spoken language, at most two sentences, no emojis, no stage directions, no names of real brands or services. Vary the wording; never reuse the example sentences of the instructions. Every reply follows the instructions above exactly. Output only the JSON object."""


def writer_messages(cell: Cell, world: World, cfg: AppConfig) -> tuple[dict, dict]:
    include = "\n".join(f"- {FEATURES[f]}" for f in cell.features)
    user = f"""\
Write one dialogue.
Language: {LANGS[cell.lang]}: every driver line and every say is in {LANGS[cell.lang]}.
Exactly {cell.n_turns} driver lines.
Driver style: {cell.style}.
Include:
{include}

The car right now:
{describe(world)}"""
    return {"role": "system", "content": _system(cfg)}, {"role": "user", "content": user}


# What each key of a get_vehicle_status result means (the writer must not misread an arrival time as the time).
RESULT_KEYS = {
    "fuel_percent": "fuel level in percent", "range_km": "km the car can still drive on the fuel left",
    "outside_temp_c": "outside temperature, degrees Celsius", "tire_pressure_ok": "true when the tyre pressure is fine",
    "time": "the time now", "destination": "where the trip goes", "eta": "the arrival time at the destination",
    "minutes_left": "minutes until arrival", "km_left": "km still to drive to the destination",
    "km_done": "km driven since this trip started", "last_waypoint": "the last place the car passed",
    "road": "the road the car is on", "place": "the place this weather is for",
    "at": "the time this forecast is for (the arrival time)", "sky": "the sky", "temp_c": "temperature, degrees Celsius",
    "temperature_c": "cabin temperature setting, degrees Celsius", "fan_level": "fan level, 0 is off",
    "media_query": "what was asked to play", "media_state": "playing, paused or stopped",
    "volume": "volume level, 0-10", "speed_kmh": "speed now, km/h",
}  # fmt: skip


def pass_two_messages(driver: str, data: dict, lang: str, cfg: AppConfig) -> list[dict]:
    persona = load_persona(cfg.persona_path)
    system = f"You are {persona.name}, an in-car voice assistant. {persona.description}"
    keys = "\n".join(f"- {k}: {RESULT_KEYS.get(k, k)}" for k in data)
    user = f"""The driver said: "{driver}"
The car's reading for this question: {json.dumps(data)}
What the keys mean:
{keys}
Write what you say back to the driver, in {LANGS[lang]}: one or two short plain spoken sentences that answer exactly what the driver asked, built only from this reading. Never ask a question or offer anything; no lists, no markdown. Output JSON: {{"say": "..."}}"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _param_schema(p: Param) -> dict:
    if p.type == "enum":
        return {"enum": list(p.enum or [])}
    return {"type": p.type}


def _reply_schema() -> dict:
    calls = [
        {
            "type": "object",
            "properties": {
                "name": {"const": fn.name},
                "arguments": {
                    "type": "object",
                    "properties": {p.name: _param_schema(p) for p in fn.params},
                    "required": [p.name for p in fn.params],
                    "additionalProperties": False,
                },
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for fn in FUNCTIONS
    ]
    return {
        "type": "object",
        "properties": {
            "in_scope": {"type": "boolean"},
            "call": {"anyOf": [{"type": "null"}, *calls]},
            "say": {"type": "string"},
            "remember": {"anyOf": [{"type": "null"}, {"type": "string"}]},
        },
        "required": ["in_scope", "call", "say", "remember"],
        "additionalProperties": False,
    }


def dialogue_schema(n_turns: int) -> dict:
    turn = {
        "type": "object",
        "properties": {"driver": {"type": "string"}, "reply": _reply_schema()},
        "required": ["driver", "reply"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"turns": {"type": "array", "items": turn, "minItems": n_turns, "maxItems": n_turns}},
        "required": ["turns"],
        "additionalProperties": False,
    }


SAY_SCHEMA = {
    "type": "object",
    "properties": {"say": {"type": "string"}},
    "required": ["say"],
    "additionalProperties": False,
}


def parse_dialogue(raw: str, n_turns: int) -> list[DialogueTurn]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise WriterError(f"not JSON: {exc}") from exc
    turns = data.get("turns") if isinstance(data, dict) else None
    if not isinstance(turns, list) or len(turns) != n_turns:
        raise WriterError(f"expected {n_turns} turns")
    out = []
    for t in turns:
        driver, reply = t.get("driver"), t.get("reply")
        if not isinstance(driver, str) or not driver.strip():
            raise WriterError("empty driver line")
        if reply is None:
            out.append(DialogueTurn(driver.strip(), None))
            continue
        if not isinstance(reply, dict) or set(reply) != {"in_scope", "call", "say", "remember"}:
            raise WriterError(f"bad reply {reply!r}")
        call = reply["call"]
        if call is not None and not (isinstance(call, dict) and isinstance(call.get("arguments"), dict)):
            raise WriterError(f"bad call {call!r}")
        if not isinstance(reply["say"], str) or not isinstance(reply["in_scope"], bool):
            raise WriterError(f"bad reply {reply!r}")
        remember = reply["remember"]
        if remember is not None and not isinstance(remember, str):
            raise WriterError(f"bad remember {remember!r}")
        out.append(DialogueTurn(driver.strip(), Reply(reply["in_scope"], call, reply["say"].strip(), remember)))
    return out


class ChatClient:
    """OpenAI-compatible chat completions against a local llama-server, JSON-schema constrained."""

    def __init__(self, base_url: str, timeout_s: float = 900) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout_s, trust_env=False)

    async def complete(
        self, messages: list[dict], schema: dict, *, temperature: float, max_tokens: int, seed: int | None = None
    ) -> str:
        body = {
            "messages": messages,
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if seed is not None:
            body["seed"] = seed
        resp = await self._http.post("/v1/chat/completions", json=body)
        if resp.status_code != 200:
            raise WriterError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        choice = resp.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise WriterError("output cut at max_tokens")
        return choice["message"]["content"]

    async def aclose(self) -> None:
        await self._http.aclose()
