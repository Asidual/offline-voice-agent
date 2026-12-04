import json
from pathlib import Path

from ova.bench.report import build_report, turn_class

MS = 1_000_000


def trace(ttfa: float, warmup: bool = False, config_id: str = "cfg", mode: str = "text",
          events: dict | None = None, **values) -> dict:
    ev = {"text_injected": 0, "first_audio_out": int(ttfa * MS)}
    ev.update(events or {})
    return {"turn_id": "x", "config_id": config_id, "mode": mode, "events": ev,
            "values": {"warmup": warmup, **values}}


def write_jsonl(dir_: Path, rows: list[dict], name: str = "traces.jsonl") -> Path:
    path = dir_ / name
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def row(md: str, metric: str) -> str:
    return next(line for line in md.splitlines() if line.startswith(f"| {metric} |"))


# --- brief test -----------------------------------------------------------------------------


def test_report_percentiles_exclude_warmup(tmp_path):
    rows = [trace(ttfa=v) for v in (100, 200, 300, 400, 500)] + [trace(ttfa=9999, warmup=True)]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert "| ttfa_ms | 300.0 | 480.0 |" in md and "9999" not in md


# --- structure ------------------------------------------------------------------------------


def test_header_states_percentile_method_and_prompt_cache():
    md = build_report([])
    assert "percentiles: numpy linear interpolation" in md
    assert "llm_prompt_tokens" in md and "prompt cach" in md  # R14


def test_one_table_per_config_and_mode_with_all_rows(tmp_path):
    rows = [trace(100, config_id="a", mode="text"), trace(200, config_id="a", mode="audio"),
            trace(300, config_id="b", mode="text")]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert md.count("| metric | p50 | p95 | n |") == 3
    for metric in ("asr_first_partial_ms", "asr_final_ms", "llm_ttft_ms", "say_first_char_ms",
                   "tts_first_audio_ms", "ttfa_ms", "v2v_ms", "eot_delay_ms", "orchestration_ms",
                   "llm_decode_tps"):
        assert md.count(f"| {metric} |") == 3, metric
    assert "| asr_final_ms | - | - | 0 |" in md  # text mode has no ASR


def test_backend_label_from_run_json_next_to_traces(tmp_path):
    path = write_jsonl(tmp_path, [trace(100, config_id="strix-cpu-q4")])
    run = {"config_id": "strix-cpu-q4", "backend_label": "Strix Halo CPU · Q4", "mode": "text",
           "repeats": 3, "cold_start_s": 2.5, "peak_rss_mb": {"ova": 400.0, "llama-server": 1500.0}}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    md = build_report([path])
    assert "Strix Halo CPU · Q4" in md and "cold start 2.5 s" in md


def test_decode_tps_row_is_p50_only(tmp_path):
    rows = [trace(100, llm_decode_tps=v) for v in (40.0, 50.0, 60.0)]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert row(md, "llm_decode_tps") == "| llm_decode_tps | 50.0 | - | 3 |"


# --- rulings and exclusions -----------------------------------------------------------------


def test_filler_turns_counted_and_excluded_from_splitter_wait(tmp_path):  # R14
    say = {"llm_first_say_char": 100 * MS, "first_sentence_ready": 150 * MS}
    filler = {"llm_first_say_char": 1600 * MS, "first_sentence_ready": 1500 * MS}
    rows = [trace(200, events=say), trace(210, events=say),
            trace(1600, events=filler, latency_filler=True)]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert row(md, "splitter_wait_ms") == "| splitter_wait_ms | 50.0 | 50.0 | 2 |"
    assert row(md, "ttfa_ms").endswith("| 3 |")  # the filler turn still counts for TTFA
    assert "latency filler: 1 of 3" in md


def test_idle_gap_ttft_split_when_both_groups_exist(tmp_path):  # R22
    def llm(ttft, gap=None):
        extra = {} if gap is None else {"llm_idle_gap_ms": gap}
        return trace(500, events={"llm_request": 0, "llm_first_token": ttft * MS}, **extra)

    rows = [llm(900), llm(100, 300.0), llm(120, 500.0), llm(950, 4000.0), llm(1000, 6000.0)]
    md = build_report([write_jsonl(tmp_path, rows)])
    split = "- llm_ttft_ms p50 by LLM idle gap"
    line = next(ln for ln in md.splitlines() if ln.startswith(split))
    assert "110.0 ms (n=2)" in line and "975.0 ms (n=2)" in line

    only_short = [llm(100, 300.0), llm(120, 500.0)]
    md = build_report([write_jsonl(tmp_path, only_short, "short.jsonl")])
    assert not any(ln.startswith(split) for ln in md.splitlines())
    assert "- LLM idle gap before the request: p50 400.0 ms" in md  # the regime is still stated


def test_error_and_missing_turns_are_counted_not_measured(tmp_path):
    rows = [trace(100), trace(200), trace(5, error="LlamaError('down')"),
            {"turn_id": "m", "config_id": "cfg", "mode": "text", "events": {},
             "values": {"warmup": False, "no_turn": True}}]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert row(md, "ttfa_ms") == "| ttfa_ms | 150.0 | 195.0 | 2 |"
    assert "error: 1" in md
    assert "no_turn: 1" in md


def test_trace_files_of_the_same_group_are_pooled(tmp_path):
    a = write_jsonl(tmp_path, [trace(100), trace(200)], "a.jsonl")
    b = write_jsonl(tmp_path, [trace(300)], "b.jsonl")
    md = build_report([a, b])
    assert row(md, "ttfa_ms").startswith("| ttfa_ms | 200.0 |") and md.count("| metric |") == 1


def test_turns_without_spoken_reply_are_counted(tmp_path):
    silent = {"turn_id": "s", "config_id": "cfg", "mode": "text",
              "events": {"text_injected": 0, "llm_request": MS}, "values": {"warmup": False}}
    md = build_report([write_jsonl(tmp_path, [trace(100), silent])])
    assert "no spoken reply: 1 of 2" in md
    assert row(md, "ttfa_ms").endswith("| 1 |")


def test_report_cli_expands_globs_itself(tmp_path):  # PowerShell passes patterns unexpanded
    from ova.cli import main

    for run in ("r1", "r2"):
        (tmp_path / run).mkdir()
        write_jsonl(tmp_path / run, [trace(100), trace(300)])
    out = tmp_path / "report.md"
    assert main(["report", str(tmp_path / "*" / "traces.jsonl"), "--out", str(out)]) == 0
    assert row(out.read_text(encoding="utf-8"), "ttfa_ms").endswith("| 4 |")
    assert main(["report", str(tmp_path / "none" / "*.jsonl")]) == 2


def test_unknown_llm_timings_are_skipped_not_zero(tmp_path):
    rows = [trace(100, llm_decode_tps=50.0, llm_prompt_tokens=40),
            trace(100, llm_decode_tps=None, llm_prompt_tokens=None), trace(100)]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert row(md, "llm_decode_tps") == "| llm_decode_tps | 50.0 | - | 1 |"
    assert row(md, "llm_prompt_tokens").endswith("| 1 |")


def test_audio_tables_disclose_the_turn_gap_and_reply_length(tmp_path):  # R23
    rows = [trace(100, mode="audio", agent_audio_ms=v) for v in (1000, 2000, 3000)]
    path = write_jsonl(tmp_path, rows)
    run = {"config_id": "cfg", "backend_label": "b", "mode": "audio", "repeats": 1,
           "audio_feed": {"gap_after_turn_s": 0.5}}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    md = build_report([path])
    assert "after the reply was generated, not after it would have played" in md  # header
    line = next(ln for ln in md.splitlines() if ln.startswith("- Agent reply audio"))
    assert "p50 2000.0 ms" in line and "0.5 s after" in line


def test_missing_peak_rss_prints_n_a(tmp_path):
    path = write_jsonl(tmp_path, [trace(100)])
    run = {"config_id": "cfg", "mode": "text", "repeats": 1,
           "peak_rss_mb": {"ova": 600.0, "llama-server": None}}
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    md = build_report([path])
    assert "llama-server n/a" in md and "None" not in md


# --- turn classes and request-to-action (spec 2026-12-03) ---------------------------------


def test_turn_class():
    assert turn_class({"confirmation": "confirmed"}, {}) == "answer"
    assert turn_class({"confirmation": "cancelled"}, {}) == "answer"
    assert turn_class({"confirmation": "dropped", "pending_call": {"name": "x"}}, {}) == "proposal"
    assert turn_class({}, {"llm_first_say_char": 1}) == "model_text"
    assert turn_class({"fence_rule": "medical"}, {}) == "scripted"


def pair(proposal_ttfa: float, answer_ttfa: float, scenario="s", repeat=0) -> list[dict]:
    p = {"name": "set_temperature", "arguments": {"celsius": 22}}
    return [
        trace(proposal_ttfa, scenario=scenario, repeat=repeat, turn_index=0, pending_call=p),
        trace(answer_ttfa, scenario=scenario, repeat=repeat, turn_index=1, confirmation="confirmed"),
    ]


def test_class_table_and_request_to_action(tmp_path):
    rows = pair(400, 900) + [trace(700, scenario="m", repeat=0, turn_index=0, events={"llm_first_say_char": 1})]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert row(md, "answer") == "| answer | 900.0 | 900.0 | - | - | 1 |"
    assert row(md, "proposal") == "| proposal | 400.0 | 400.0 | - | - | 1 |"
    assert row(md, "model_text") == "| model_text | 700.0 | 700.0 | - | - | 1 |"
    assert "request-to-action (system time): p50 1300.0 ms, p95 1300.0 ms (n=1)" in md
    assert "excludes the driver hearing the question and reacting" in md


def test_answer_without_its_proposal_is_left_out_of_request_to_action(tmp_path):
    rows = pair(400, 900)[1:]
    md = build_report([write_jsonl(tmp_path, rows)])
    assert "request-to-action (system time): n=0" in md


def test_header_says_confirmation_runs_are_not_comparable():
    assert "not comparable with the M1 smoke numbers" in build_report([])


def test_request_to_action_pairs_within_one_run(tmp_path):
    """Review minor: two runs of one config in one report, both repeat 0, keep their own pairs."""
    a = write_jsonl(tmp_path, pair(400, 900), "a.jsonl")  # 1300
    b = write_jsonl(tmp_path, pair(100, 200), "b.jsonl")  # 300
    assert "request-to-action (system time): p50 800.0 ms, p95 1250.0 ms (n=2)" in build_report([a, b])


def test_request_to_action_in_audio_mode_needs_the_answer_v2v(tmp_path):
    rows = [{**r, "mode": "audio"} for r in pair(400, 900)]  # no user_speech_end_true: no v2v
    assert "request-to-action (system time): n=0" in build_report([write_jsonl(tmp_path, rows)])


# --- interview demo, Task 2: the numbers as data, the Markdown unchanged ---------------------


def test_report_matches_golden():
    from golden_data import GOLDEN, M1_TRACES

    from ova.bench.report import build_report

    assert build_report(M1_TRACES) == (GOLDEN / "report-m1.md").read_bytes().decode("utf-8")


def _demo_trace(ttfa_ms: float, decode_tps: float) -> dict:
    ms = 1_000_000
    events = {"text_injected": 0, "llm_request": 3 * ms, "llm_first_token": 300 * ms,
              "llm_first_say_char": 350 * ms, "first_sentence_ready": 400 * ms,
              "tts_start": 401 * ms, "tts_first_audio": 490 * ms, "first_audio_out": int(ttfa_ms * ms)}
    return {"turn_id": "x", "config_id": "c", "mode": "text", "events": events,
            "values": {"llm_decode_tps": decode_tps, "llm_prompt_tokens": 900}}


def test_latency_stats_values():
    from ova.bench.report import latency_stats

    s = latency_stats([_demo_trace(500, 90), _demo_trace(700, 100)], "text")
    assert s["rows"]["ttfa_ms"] == {"p50": 600.0, "p95": 690.0, "n": 2}
    assert s["rows"]["llm_decode_tps"] == {"p50": 95.0, "p95": None, "n": 2}
    assert s["rows"]["v2v_ms"] == {"p50": None, "p95": None, "n": 0}
    assert s["classes"]["model_text"]["n"] == 2 and s["classes"]["model_text"]["ttfa_p50"] == 600.0
    assert (s["turns"], s["measured"], s["excluded"]) == (2, 2, {})
    assert s["request_to_action"] == {"p50": None, "p95": None, "n": 0}
