import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "split_first_line", Path(__file__).resolve().parent.parent / "scripts" / "split_first_line.py"
)
split = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(split)

MS = 1_000_000


def _trace(ttfa_ms: int, model: bool, **values) -> dict:
    ev = {"vad_end_of_turn": 0, "user_speech_end_true": -600 * MS, "first_audio_out": ttfa_ms * MS}
    if model:
        ev |= {"llm_request": 10 * MS, "llm_first_say_char": 200 * MS}
    return {"config_id": "c", "mode": "audio", "events": ev, "values": values}


def test_classifies_by_first_say_char_and_skips_warmup_excluded_and_silent(tmp_path):
    rows = [
        _trace(400, True),
        _trace(500, True),
        _trace(300, False, fence_rule="medical_advice"),
        _trace(9999, True, warmup=True),
        _trace(8888, True, error=True),
        {"config_id": "c", "mode": "audio", "events": {"llm_request": 0}, "values": {}},
    ]
    path = tmp_path / "traces.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    groups = split.split_turns([path])

    model = groups[("c", "audio", "model text")]
    scripted = groups[("c", "audio", "scripted line")]
    assert sorted(m["ttfa_ms"] for m in model) == [400.0, 500.0]
    assert [m["ttfa_ms"] for m in scripted] == [300.0]
    assert [m["v2v_ms"] for m in scripted] == [900.0]


def test_markdown_rows_use_report_percentiles(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text(
        "\n".join(json.dumps(_trace(t, True)) for t in (300, 400, 500)) + "\n", encoding="utf-8"
    )
    text = split.render(split.split_turns([path]))
    assert "| c - audio | model text | ttfa_ms | 400.0 | 490.0 | 3 |" in text
