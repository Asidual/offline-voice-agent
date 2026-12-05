"""A random simulated car for one training dialogue: vehicle state, route and trip.

Training uses its own routes (`configs/finetune/trips/`), never the Lake Garda route of the scenario suites,
and random values, so pass-2 answers are read from the tool result instead of being memorised.
"""

from __future__ import annotations

import random
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ova.agent.confirm import Confirm
from ova.agent.fences import Fences
from ova.agent.grammar import build_gbnf
from ova.agent.memory import Memory
from ova.agent.trip import Trip, load_trip
from ova.agent.vehicle import CONTACTS, FUNCTIONS, VehicleState
from ova.config import AppConfig, load_persona
from ova.pipeline.turn import AgentDeps

TRIPS_DIR = Path(__file__).resolve().parents[3] / "configs" / "finetune" / "trips"
MEDIA = ["jazz", "classical music", "80s rock", "a history podcast", "lo-fi beats", "the news", "an audiobook"]


@dataclass(frozen=True)
class World:
    trip_path: Path
    state: VehicleState = field(compare=True)


def random_world(rng: random.Random, trips_dir: Path = TRIPS_DIR) -> World:
    path = rng.choice(sorted(trips_dir.glob("*.yaml")))
    route = load_trip(path).route
    s = VehicleState(
        temperature_c=rng.randint(17, 25),
        fan_level=rng.randint(0, 5),
        volume=rng.randint(0, 10),
        fuel_percent=rng.randint(4, 98),
        outside_temp_c=rng.randint(-4, 31),
        tire_pressure_ok=rng.random() > 0.15,
        clock=f"{rng.randint(6, 22):02d}:{rng.randrange(0, 60, 5):02d}",
    )
    s.range_km = round(s.fuel_percent * rng.uniform(5.5, 8.0))
    if rng.random() < 0.4:
        s.media_query, s.media_state = rng.choice(MEDIA), rng.choice(["playing", "playing", "paused"])
    if rng.random() < 0.65:
        start, dest = rng.sample(range(len(route)), 2)
        s.trip_from_km, s.destination = route[start].km, route[dest].place
        s.trip_km_done = rng.randint(0, abs(route[dest].km - route[start].km) - 1)
    else:
        s.trip_from_km = route[rng.randrange(len(route))].km
    return World(path, s)


def describe(world: World) -> str:
    """What the writer may know about the car: places, trip, media, contacts; never the status values."""
    s, route = world.state, load_trip(world.trip_path).route
    lines = [f"Places on this road (the driver may name them): {', '.join(w.place for w in route)}."]
    if s.destination:
        lines.append(f"Navigation is running: the driver is on the way to {s.destination}.")
    else:
        lines.append("No destination is set.")
    if s.media_query:
        lines.append(f"Media: {s.media_query} is {s.media_state}.")
    else:
        lines.append("Nothing is playing.")
    lines.append(f"Phone contacts: {', '.join(CONTACTS)}.")
    return "\n".join(lines)


def agent_deps(world: World, cfg: AppConfig, count_tokens: Callable[[str], int]) -> AgentDeps:
    """Fresh dependencies for one dialogue, as the runtime builds them from `cfg` (persona, fences, memory
    budgets, splitter), with in-memory history and a silent TTS; the LLM is set by the replay."""
    memory_cfg = cfg.memory.model_copy(update={"db_path": ":memory:"})
    fences_path = cfg.fences_path
    return AgentDeps(
        llm=None,  # type: ignore[arg-type]  # replaced by render_dialogue
        tts=_SilentTTS(),
        fences=Fences.from_yaml(fences_path),
        memory=Memory(":memory:", uuid.uuid4().hex, memory_cfg, count_tokens),
        vehicle=world.state,
        functions=FUNCTIONS,
        persona=load_persona(cfg.persona_path),
        grammar=build_gbnf(FUNCTIONS),
        splitter_cfg=cfg.splitter,
        first_token_budget_ms=10**9,
        trip=Trip(load_trip(world.trip_path)),
        confirm=Confirm.from_yaml(fences_path),
    )


class _SilentTTS:
    sample_rate = 16000

    def synthesize(self, text: str) -> np.ndarray:
        return np.zeros(160, dtype=np.float32)
