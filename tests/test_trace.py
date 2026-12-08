import time

from ova.trace import TraceWriter, TurnTrace, derive_metrics


def test_derive_metrics_audio_turn():
    t = {"events": {
        "user_speech_end_true": 0, "vad_end_of_turn": 500_000_000, "asr_final": 620_000_000,
        "llm_request": 625_000_000, "llm_first_token": 800_000_000, "llm_first_say_char": 850_000_000,
        "first_sentence_ready": 950_000_000, "tts_start": 952_000_000, "tts_first_audio": 1_050_000_000,
        "first_audio_out": 1_055_000_000}, "values": {}}
    m = derive_metrics(t)
    assert m["eot_delay_ms"] == 500 and m["asr_final_ms"] == 120
    assert m["llm_ttft_ms"] == 175 and m["say_first_char_ms"] == 225
    assert m["splitter_wait_ms"] == 100 and m["tts_first_audio_ms"] == 98
    assert m["ttfa_ms"] == 555 and m["v2v_ms"] == 1055
    assert m["orchestration_ms"] == 5 + 2 + 5   # (llm_request-asr_final)+(tts_start-first_sentence_ready)+(first_audio_out-tts_first_audio)


def test_derive_metrics_text_turn_uses_text_injected():
    t = {"events": {"text_injected": 0, "llm_request": 1_000_000, "first_sentence_ready": 300_000_000,
                    "tts_start": 300_000_000, "tts_first_audio": 400_000_000, "first_audio_out": 401_000_000}, "values": {}}
    m = derive_metrics(t)
    assert m["ttfa_ms"] == 401 and "v2v_ms" not in m and "asr_final_ms" not in m


def test_mark_first_wins_and_writer_appends(tmp_path):
    tr = TurnTrace("t1", "cfg", "audio"); tr.mark("x", 1); tr.mark("x", 2)
    assert tr.to_dict()["events"]["x"] == 1
    w = TraceWriter(tmp_path / "r.jsonl"); w.write(tr); w.write(tr)
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 2


def test_derive_metrics_optional_stages_and_empty_trace():
    t = {"events": {"user_speech_start": 10_000_000, "asr_first_partial": 260_000_000,
                    "tool_start": 100_000_000, "tool_done": 103_000_000}, "values": {}}
    m = derive_metrics(t)
    assert m == {"asr_first_partial_ms": 250, "tool_ms": 3}
    assert derive_metrics({"events": {}, "values": {}}) == {}


def test_trace_set_and_default_timestamp(tmp_path):
    tr = TurnTrace("t2", "cfg", "text")
    tr.set("tool", "set_temperature")
    tr.mark("a")
    d = tr.to_dict()
    assert d["values"] == {"tool": "set_temperature"} and isinstance(d["events"]["a"], int)
    assert (d["turn_id"], d["config_id"], d["mode"]) == ("t2", "cfg", "text")


def test_orchestration_counts_text_mode_glue_before_the_llm_request():
    # text_injected -> llm_request holds the same glue as asr_final -> llm_request in audio mode
    # (fences pre-check, memory context with /tokenize calls, prompt building).
    t = {"events": {"text_injected": 0, "llm_request": 7_000_000, "first_sentence_ready": 300_000_000,
                    "tts_start": 302_000_000, "tts_first_audio": 400_000_000, "first_audio_out": 401_000_000},
         "values": {}}
    assert derive_metrics(t)["orchestration_ms"] == 7 + 2 + 1


def test_orchestration_never_counts_both_start_points():
    ev = {"vad_end_of_turn": 0, "asr_final": 100_000_000, "llm_request": 105_000_000}
    m = derive_metrics({"events": {**ev, "text_injected": 0}, "values": {}})
    assert m["orchestration_ms"] == 5  # from asr_final only


# --- interview demo, Task 4: per-turn timeline -----------------------------------------------


def test_turn_timeline_from_text_origin():
    from ova.trace import turn_timeline

    ms = 1_000_000
    t = {"events": {"user_speech_start": -500 * ms, "text_injected": 0, "llm_request": 3 * ms,
                    "llm_first_token": 600 * ms, "first_audio_out": 1100 * ms}}
    assert turn_timeline(t) == {"text_injected": 0.0, "llm_request": 3.0, "llm_first_token": 600.0,
                                "first_audio_out": 1100.0}


def test_turn_timeline_without_origin_is_empty():
    from ova.trace import turn_timeline

    assert turn_timeline({"events": {"llm_request": 5}}) == {}


def test_ms_since_origin():
    t = TurnTrace("t1", "cfg", "text")
    assert t.ms_since_origin() is None
    t.mark("text_injected")
    assert t.ms_since_origin() >= 0
    # the audio origin wins over the injected text
    t2 = TurnTrace("t2", "cfg", "audio")
    t2.mark("text_injected", 0)
    t2.mark("vad_end_of_turn", time.perf_counter_ns() - 50_000_000)
    assert 49 <= t2.ms_since_origin() < 1000
