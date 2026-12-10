import json
from dataclasses import asdict
from pathlib import Path

from ova.agent.vehicle import VehicleState
from ova.config import load_config
from ova.finetune.render import DialogueTurn, Reply, render_dialogue
from ova.finetune.replay import replay_records
from ova.finetune.world import TRIPS_DIR, World, agent_deps

ROOT = Path(__file__).resolve().parents[2]
CFG = load_config(ROOT / "configs" / "bench" / "strix-igpu.yaml")
TRIP = min(TRIPS_DIR.glob("*.yaml"))
STATE = VehicleState(fuel_percent=40, range_km=250, temperature_c=20, fan_level=1)


def _count(text: str) -> int:
    return len(text.split())


def _turns() -> list[DialogueTurn]:
    return [
        DialogueTurn("How much fuel do I have?", Reply(True, {"name": "get_vehicle_status", "arguments": {
            "field": "fuel_percent"}}, "", None)),
        DialogueTurn("Set the fan to three.", Reply(True, {"name": "set_fan", "arguments": {"level": 3}},
                                                    "Fan to three.", None)),
        DialogueTurn("Yes.", None),
    ]


async def _v1_record(rid: str) -> dict:
    """A record as `generate` wrote it for v1 (rendered by the real code, like the v1 run)."""
    world = World(TRIP, VehicleState(**asdict(STATE)))
    deps = agent_deps(world, CFG, _count)

    async def pass_two(driver: str, data: dict) -> str:
        return "You have 40 percent fuel."

    rendered = await render_dialogue(_turns(), deps, pass_two)
    deps.memory.close()
    return {
        "id": rid,
        "cell": {"index": 2, "features": ["status"], "n_turns": 3, "lang": "en", "style": "terse", "seed": 1},
        "world": {"trip": TRIP.stem, "state": asdict(STATE)},
        "turns": [{"driver": t.driver, "reply": None if t.reply is None else asdict(t.reply)} for t in _turns()],
        "transcript": rendered.transcript,
        "examples": [asdict(e) for e in rendered.examples],
        "problems": rendered.problems,
    }


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def test_replay_carries_a_kept_dialogue_with_the_current_prompt(tmp_path):
    rec = await _v1_record("d00002")
    counts = await replay_records([rec], [{"id": "d00002", "keep": True, "problems": []}], CFG, _count, tmp_path)
    out = _read(tmp_path / "dialogues.jsonl")
    assert [r["id"] for r in out] == ["v1-d00002"] and out[0]["problems"] == []
    assert "speed_kmh" in out[0]["examples"][0]["messages"][0]["content"]
    assert [e["pass_n"] for e in out[0]["examples"]] == [1, 2, 1]
    verdicts = _read(tmp_path / "verdicts.jsonl")
    assert len(verdicts) == 1
    assert {k: verdicts[0][k] for k in ("id", "keep", "carried_from")} == {
        "id": "v1-d00002", "keep": True, "carried_from": "v1"}
    assert counts == {"replayed": 1, "dropped": 0, "skipped": 0}


async def test_replay_drops_a_dialogue_whose_tool_result_changed(tmp_path):
    rec = await _v1_record("d00003")
    rec["transcript"][0]["tool_result"] = {"fuel_percent": 55}
    counts = await replay_records([rec], [{"id": "d00003", "keep": True, "problems": []}], CFG, _count, tmp_path)
    out = _read(tmp_path / "dialogues.jsonl")
    assert len(out) == 1 and any("pass two changed" in p for p in out[0]["problems"])
    assert _read(tmp_path / "verdicts.jsonl") == []
    assert counts["dropped"] == 1 and counts["replayed"] == 0


async def test_replay_drops_a_dialogue_whose_pass_two_no_longer_happens(tmp_path):
    rec = await _v1_record("d00005")
    rec["turns"][0]["reply"] = {"in_scope": True, "call": None, "say": "Let me check.", "remember": None}
    counts = await replay_records([rec], [{"id": "d00005", "keep": True, "problems": []}], CFG, _count, tmp_path)
    assert counts["dropped"] == 1
    assert any("pass two changed" in p for p in _read(tmp_path / "dialogues.jsonl")[0]["problems"])


async def test_replay_skips_rejected_and_already_replayed_ids(tmp_path):
    kept, rejected = await _v1_record("d00002"), await _v1_record("d00004")
    verdicts = [{"id": "d00002", "keep": True, "problems": []}, {"id": "d00004", "keep": False, "problems": ["x"]}]
    first = await replay_records([kept, rejected], verdicts, CFG, _count, tmp_path)
    second = await replay_records([kept, rejected], verdicts, CFG, _count, tmp_path)
    assert [r["id"] for r in _read(tmp_path / "dialogues.jsonl")] == ["v1-d00002"]
    assert [v["id"] for v in _read(tmp_path / "verdicts.jsonl")] == ["v1-d00002"]
    assert first["replayed"] == 1 and second == {"replayed": 0, "dropped": 0, "skipped": 1}


async def test_replay_redoes_a_carried_dialogue_whose_verdict_was_never_written(tmp_path):
    kept = await _v1_record("d00002")
    verdicts = [{"id": "d00002", "keep": True, "problems": []}]
    await replay_records([kept], verdicts, CFG, _count, tmp_path)
    (tmp_path / "verdicts.jsonl").write_text("", encoding="utf-8")  # crash between the two appends
    with (tmp_path / "dialogues.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"id": "d00009", "problems": []}) + "\n")  # the new run's own dialogue stays
    again = await replay_records([kept], verdicts, CFG, _count, tmp_path)
    assert again["replayed"] == 1
    assert [r["id"] for r in _read(tmp_path / "dialogues.jsonl")] == ["d00009", "v1-d00002"]
    assert [v["id"] for v in _read(tmp_path / "verdicts.jsonl")] == ["v1-d00002"]
