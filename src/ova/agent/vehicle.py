"""Simulated vehicle: function specs (source of the GBNF grammar) and a tool executor."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ova.agent.trip import Trip


@dataclass(frozen=True)
class Param:
    name: str
    type: Literal["string", "integer", "enum"]
    enum: list[str] | None = None
    minimum: int | None = None
    maximum: int | None = None
    # What each enum value means, shown next to it in the prompt (the grammar uses `enum` only).
    help: dict[str, str] | None = None


@dataclass(frozen=True)
class FunctionSpec:
    name: str
    description: str
    params: list[Param]
    needs_result: bool = False


STATUS_FIELDS = [
    "fuel_percent", "range_km", "outside_temp_c", "tire_pressure_ok",
    "local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination",
    "climate", "media", "speed_kmh",
]  # fmt: skip
STATUS_HELP = {
    "fuel_percent": "fuel level in percent",
    "range_km": "the range: km the car can still drive on the fuel left",
    "outside_temp_c": "temperature outside",
    "tire_pressure_ok": "tyre pressure check",
    "local_time": "the time now",
    "trip_progress": "the trip so far: km driven and km still to go to the destination",
    "trip_eta": "arrival time at the destination",
    "weather_here": "the weather here",
    "weather_destination": "the weather at the destination",
    "climate": "the cabin temperature setting and the fan level",
    "media": "what is playing, whether it is playing or paused, and the volume",
    "speed_kmh": "how fast the car is going, km/h",
}
# Read through the trip simulator (`ova.agent.trip`); `speed_kmh` too when there is a trip (0 without
# one); `climate` and `media` group several state values; the others are plain state values.
TRIP_STATUS_FIELDS = frozenset(
    {"local_time", "trip_progress", "trip_eta", "weather_here", "weather_destination"}
)

FUNCTIONS: list[FunctionSpec] = [
    FunctionSpec("navigate_to", "Start navigation to a new destination the driver asks for (not for questions about the current one).",
                 [Param("destination", "string")]),
    FunctionSpec("set_temperature", "Set the cabin temperature in degrees Celsius.",
                 [Param("celsius", "integer", minimum=16, maximum=28)]),
    FunctionSpec("set_fan", "Set the fan level (0 is off).",
                 [Param("level", "integer", minimum=0, maximum=5)]),
    FunctionSpec("play_media", "Start new music or a podcast: a song, artist, genre, playlist or show to search for.",
                 [Param("query", "string")]),
    FunctionSpec("set_media", "Control what is already playing: pause, resume, skip to the next or previous track, stop.",
                 [Param("action", "enum", enum=["pause", "resume", "next", "previous", "stop"])]),
    FunctionSpec("set_volume", "Set the media volume.",
                 [Param("level", "integer", minimum=0, maximum=10)]),
    FunctionSpec("call_contact", "Call a contact by name.", [Param("name", "string")]),
    FunctionSpec("get_vehicle_status", "Read one vehicle, trip, weather or time value.",
                 [Param("field", "enum", enum=STATUS_FIELDS, help=STATUS_HELP)], needs_result=True),
]

# The phone book. The first four are read out when a name is unknown. Never add a first name or surname
# the frozen scenarios or ASR scripts expect to be unknown (Jordan, Robin, Ellis, ...; tests/agent/test_vehicle.py).
CONTACTS = [
    "Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home", "Office", "Emma Clarke",
    "Daniel Brooks", "Lucy Bennett", "Oliver Grant", "Hannah Price", "Nina Foster", "Luca Bianchi",
]


@dataclass
class VehicleState:
    temperature_c: int = 20
    fan_level: int = 2
    media_query: str | None = None
    media_state: str = "stopped"
    volume: int = 5
    destination: str | None = None
    active_call: str | None = None
    fuel_percent: int = 62
    range_km: int = 410
    outside_temp_c: int = 7
    tire_pressure_ok: bool = True
    clock: str = "14:30"  # simulated local time, HH:MM (the demo's live mode uses the system clock)
    trip_from_km: int = 0  # route km mark where the current trip started (ova.agent.trip)
    trip_km_done: int = 0


@dataclass
class ToolResult:
    ok: bool
    data: dict = field(default_factory=dict)
    error: str | None = None


def _err(code: str) -> ToolResult:
    return ToolResult(ok=False, data={}, error=code)


def _validate(spec: FunctionSpec, arguments: dict) -> str | None:
    """Return an error code (`bad_arguments` / `out_of_range`) or None if valid."""
    if not isinstance(arguments, dict):
        return "bad_arguments"
    expected = {p.name for p in spec.params}
    if set(arguments) != expected:
        return "bad_arguments"
    out_of_range = False
    for p in spec.params:
        value = arguments[p.name]
        if p.type == "string":
            if not isinstance(value, str):
                return "bad_arguments"
        elif p.type == "enum":
            if value not in (p.enum or []):
                return "bad_arguments"
        else:  # integer; bool is an int subclass but not a valid level
            if isinstance(value, bool) or not isinstance(value, int):
                return "bad_arguments"
            if (p.minimum is not None and value < p.minimum) or (
                p.maximum is not None and value > p.maximum
            ):
                out_of_range = True
    return "out_of_range" if out_of_range else None


def _set(state: VehicleState, **updates: Any) -> ToolResult:
    for key, value in updates.items():
        setattr(state, key, value)
    return ToolResult(ok=True, data=dict(updates))


def _navigate_to(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, destination=a["destination"])


def _set_temperature(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, temperature_c=a["celsius"])


def _set_fan(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, fan_level=a["level"])


def _play_media(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, media_query=a["query"], media_state="playing")


_MEDIA_STATE = {
    "pause": "paused",
    "resume": "playing",
    "next": "playing",
    "previous": "playing",
    "stop": "stopped",
}


def _set_media(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, media_state=_MEDIA_STATE[a["action"]])


def _set_volume(state: VehicleState, a: dict) -> ToolResult:
    return _set(state, volume=a["level"])


def _resolve_contact(name: str) -> str | None:
    """The contact a spoken name means (full name, first name or surname, any case; a leading "the" or
    "my" is ignored, so "the office" is Office), or None.
    A first name or surname shared by several contacts means none of them."""
    wanted = name.strip().casefold()
    for article in ("the ", "my "):
        if wanted.startswith(article) and wanted[len(article):].strip():
            wanted = wanted[len(article):].strip()
            break
    found = [c for c in CONTACTS if wanted in (c.casefold(), c.split()[0].casefold(), c.split()[-1].casefold())]
    return found[0] if len(found) == 1 else None


def _call_contact(state: VehicleState, a: dict) -> ToolResult:
    contact = _resolve_contact(a["name"])
    return _err("unknown_contact") if contact is None else _set(state, active_call=contact)


def _get_vehicle_status(state: VehicleState, a: dict) -> ToolResult:
    field = a["field"]
    if field == "climate":
        return ToolResult(ok=True, data={"temperature_c": state.temperature_c, "fan_level": state.fan_level})
    if field == "media":
        data = {"media_query": state.media_query, "media_state": state.media_state, "volume": state.volume}
        return ToolResult(ok=True, data=data)
    if field == "speed_kmh":  # no trip simulator: the car is not going anywhere
        return ToolResult(ok=True, data={"speed_kmh": 0})
    return ToolResult(ok=True, data={field: getattr(state, field)})


_HANDLERS: dict[str, Callable[[VehicleState, dict], ToolResult]] = {
    "navigate_to": _navigate_to,
    "set_temperature": _set_temperature,
    "set_fan": _set_fan,
    "play_media": _play_media,
    "set_media": _set_media,
    "set_volume": _set_volume,
    "call_contact": _call_contact,
    "get_vehicle_status": _get_vehicle_status,
}
_SPECS = {f.name: f for f in FUNCTIONS}


def validate_arguments(name: str, arguments: dict) -> str | None:
    """The checks `execute` applies before touching the state: `unknown_function`,
    `bad_arguments`, `out_of_range`, or None. (`unknown_contact` needs the call itself.)"""
    spec = _SPECS.get(name)
    if spec is None:
        return "unknown_function"
    return _validate(spec, arguments)


def prepare_call(name: str, arguments: dict) -> tuple[dict | None, str | None]:
    """Check a call without running it: (arguments to run it with, None) or (None, error code).
    A contact name is resolved to the full contact, so a confirmation names who will be called."""
    error = validate_arguments(name, arguments)
    if error:
        return None, error
    if name == "call_contact":
        contact = _resolve_contact(arguments["name"])
        return (None, "unknown_contact") if contact is None else ({"name": contact}, None)
    return dict(arguments), None


def execute(
    state: VehicleState, name: str, arguments: dict, trip: Trip | None = None
) -> ToolResult:
    """Run a tool call against the simulator. On any error the state is left unchanged.
    `trip` simulates the route, clock and weather: `navigate_to` starts a new trip through it, and
    the trip, weather and time fields of `get_vehicle_status` need it (`unavailable` without)."""
    error = validate_arguments(name, arguments)
    if error:
        return _err(error)
    if name == "navigate_to" and trip is not None:
        return trip.navigate(state, arguments["destination"])
    if name == "get_vehicle_status" and arguments["field"] in TRIP_STATUS_FIELDS:
        return _err("unavailable") if trip is None else trip.read(state, arguments["field"])
    if name == "get_vehicle_status" and arguments["field"] == "speed_kmh" and trip is not None:
        return trip.read(state, "speed_kmh")
    return _HANDLERS[name](state, arguments)
