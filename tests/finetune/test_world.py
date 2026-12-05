import random
from pathlib import Path

from ova.agent.trip import Trip, load_trip
from ova.finetune.world import TRIPS_DIR, describe, random_world

ROOT = Path(__file__).resolve().parents[2]


def test_same_seed_same_world():
    a, b = random_world(random.Random(7)), random_world(random.Random(7))
    assert a == b


def test_worlds_are_valid_trip_states_and_vary():
    worlds = [random_world(random.Random(seed)) for seed in range(200)]
    for w in worlds:
        assert Trip(load_trip(w.trip_path)).state_problem(w.state) is None
        assert 0 <= w.state.volume <= 10 and 0 <= w.state.fan_level <= 5
    assert len({w.trip_path for w in worlds}) == 3
    assert {w.state.destination is None for w in worlds} == {True, False}
    assert len({w.state.fuel_percent for w in worlds}) > 30


def test_training_routes_avoid_the_scenario_route():
    scenario_places = {w.place for w in load_trip(ROOT / "configs" / "trip.yaml").route}
    for path in TRIPS_DIR.glob("*.yaml"):
        assert not scenario_places & {w.place for w in load_trip(path).route}


def test_describe_tells_the_writer_the_trip_but_no_status_values():
    w = next(w for s in range(50) if (w := random_world(random.Random(s))).state.destination)
    text = describe(w)
    assert w.state.destination in text
    assert str(w.state.range_km) not in text and f"{w.state.fuel_percent}%" not in text


async def test_agent_deps_use_the_runtime_config():
    from ova.config import load_config
    from ova.finetune.render import DialogueTurn, Reply, render_dialogue
    from ova.finetune.world import agent_deps

    cfg = load_config(ROOT / "configs" / "default.yaml")
    w = random_world(random.Random(3))
    deps = agent_deps(w, cfg, lambda s: len(s.split()))
    reply = Reply(True, {"name": "set_fan", "arguments": {"level": 1}}, "Fan to 1.", None)
    out = await render_dialogue([DialogueTurn("Fan down to one.", reply)], deps, None)
    assert out.problems == []
    assert out.examples[0].messages[0]["content"].startswith("You are Asid,")
