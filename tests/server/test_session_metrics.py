"""Cockpit Task 4: the metrics.csv column catalogue (`ova.server.session_metrics`)."""

import csv
import io
from pathlib import Path

import pytest

from ova.server.session_metrics import CATALOGUE, csv_row, load_columns
from ova.trace import TIMELINE_EVENTS, derive_metrics

REPO = Path(__file__).resolve().parent.parent.parent
MS = 1_000_000


def trace_dict(values: dict | None = None, events: dict | None = None, turn_id: str = "t1") -> dict:
    return {"turn_id": turn_id, "config_id": "c", "mode": "text", "events": events or {}, "values": values or {}}


def trace_with_typed(text: str) -> dict:
    return trace_dict({"typed_text": text})


def test_load_columns_refuses_unknown_names(tmp_path):
    (tmp_path / "c.yaml").write_text("columns: [turn_id, nope, v2v_ms, also_nope]")
    with pytest.raises(ValueError, match="nope.*also_nope"):
        load_columns(tmp_path / "c.yaml")


def test_load_columns_refuses_a_file_without_a_list(tmp_path):
    (tmp_path / "c.yaml").write_text("columns: turn_id")
    with pytest.raises(ValueError, match="columns"):
        load_columns(tmp_path / "c.yaml")


def test_default_columns_file_is_the_catalogue_without_the_bench_only_columns():
    bench_only = {"eot_delay_ms", "v2v_ms"}  # need a known end of speech: always empty live
    assert load_columns(REPO / "configs/session_metrics.yaml") == [n for n in CATALOGUE if n not in bench_only]


def test_catalogue_names_and_text_flags():
    names = list(CATALOGUE)
    assert names[:5] == ["turn_id", "time", "input", "turn_class", "excluded"]
    assert {n for n, c in CATALOGUE.items() if c.text} == {
        "call_args", "tool_result", "remember", "user_text", "reply_text",
    }
    for key in derive_metrics({"events": {}}) or ("v2v_ms", "ttfa_ms", "orchestration_ms"):
        assert key in names
    assert all(f"tl_{e}" in names for e in TIMELINE_EVENTS)


def test_text_columns_blank_when_not_recording():
    row = csv_row(trace_with_typed("Hi"), {}, ["turn_id", "user_text"], record=False)
    assert row == ["t1", ""]


def test_text_columns_filled_when_recording():
    t = trace_dict(
        {"typed_text": "Hi", "transcript": "heard", "spoken_text": "Hello", "tool_name": "navigate_to",
         "tool_args": {"destination": "Riva"}, "remember": "likes tea"}
    )
    cols = ["user_text", "reply_text", "call_name", "call_args", "tool_result", "remember"]
    row = csv_row(t, {"tool_result": {"destination": "Riva"}}, cols, record=True)
    assert row == ["Hi", "Hello", "navigate_to", '{"destination": "Riva"}', '{"destination": "Riva"}', "likes tea"]
    assert csv_row(t, {}, cols, record=False) == ["", "", "navigate_to", "", "", ""]


def test_user_text_falls_back_to_the_transcript():
    t = trace_dict({"transcript": "heard"})
    assert csv_row(t, {}, ["user_text"], record=True) == ["heard"]


def test_numbers_and_labels():
    events = {"text_injected": 10 * MS, "first_audio_out": 510 * MS, "llm_first_say_char": 100 * MS}
    values = {"llm_passes": 2, "llm_prompt_tokens": 90, "llm_gen_tokens": 12, "llm_decode_tps": 40.5,
              "llm_pass2_gen_tokens": 7, "llm_pass2_decode_tps": 38.0, "fence_rule": "unsafe_driving",
              "refusal": "unsafe", "barged_in": True}
    t = trace_dict(values, events)
    cols = ["input", "turn_class", "excluded", "rules_hit", "refusal", "in_scope", "llm_passes", "prompt_tokens",
            "gen_tokens", "decode_tps", "pass2_gen_tokens", "pass2_decode_tps", "ttfa_ms", "tl_first_audio_out",
            "tl_asr_final", "gated", "answer", "tool_ok"]
    row = dict(zip(cols, csv_row(t, {}, cols, record=True), strict=True))
    assert row["input"] == "text" and row["turn_class"] == "model_text" and row["excluded"] == "barged_in"
    assert (row["rules_hit"], row["refusal"], row["in_scope"]) == ("unsafe_driving", "unsafe", True)
    assert [row[k] for k in ("llm_passes", "prompt_tokens", "gen_tokens", "decode_tps")] == [2, 90, 12, 40.5]
    assert (row["pass2_gen_tokens"], row["pass2_decode_tps"]) == (7, 38.0)
    assert row["ttfa_ms"] == 500.0 and row["tl_first_audio_out"] == 500.0
    assert row["tl_asr_final"] == "" and row["gated"] is False and row["answer"] == "" and row["tool_ok"] == ""


def test_gated_answer_and_out_of_scope():
    t = trace_dict({"pending_call": {"name": "set_temperature", "arguments": {"celsius": 21}}})
    assert csv_row(t, {}, ["gated", "call_name", "call_args"], record=True) == [
        True, "set_temperature", '{"celsius": 21}'
    ]
    t = trace_dict({"confirmation": "confirmed", "tool_name": "set_temperature", "tool_ok": True})
    assert csv_row(t, {}, ["answer", "gated", "tool_ok"], record=False) == ["confirmed", False, True]
    t = trace_dict({"in_scope": False, "refusal": "out_of_scope"})
    assert csv_row(t, {}, ["in_scope"], record=False) == [False]


def test_csv_row_unknown_column_is_an_error():
    with pytest.raises(KeyError):
        csv_row(trace_dict(), {}, ["nope"], record=True)


def test_csv_quotes_commas_quotes_and_newlines():
    text = 'Say "hi", then\nstop'
    row = csv_row(trace_with_typed(text), {}, ["turn_id", "user_text"], record=True)
    buf = io.StringIO(newline="")
    csv.writer(buf).writerow(row)
    assert list(csv.reader(io.StringIO(buf.getvalue(), newline=""))) == [["t1", text]]
