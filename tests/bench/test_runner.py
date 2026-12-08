import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeASR, FakeVAD, J, make_deps

from ova.bench import runner
from ova.bench.runner import run_bench
from ova.bench.scenarios import load_scenarios
from ova.engines.vad import VADEvent
from ova.trace import derive_metrics

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "scenarios" / "smoke.yaml"
CFG = REPO / "configs" / "bench" / "strix-igpu.yaml"
SAY = J(say="Okay, I have done that for you right now.")
SR = 16000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(autouse=True)
def fast_bench(monkeypatch):
    """Short trailing silence and no gap between audio turns; a fixed host description."""
    monkeypatch.setattr(runner, "TRAILING_SILENCE_S", 0.2)
    monkeypatch.setattr(runner, "TURN_GAP_S", 0.0)
    monkeypatch.setattr(runner, "host_info", lambda: ({"cpu": "test-cpu"}, {}))


def text_factory():
    return make_deps([SAY] * 20), FakeVAD({}), FakeASR(["unused"])


async def run_bench_with_fakes(tmp_path, mode="text", repeats=1, scenarios=SMOKE, **kw):
    return await run_bench(CFG, scenarios, mode, repeats, tmp_path / "out",
                           deps_factory=kw.pop("deps_factory", text_factory), **kw)


def one_turn_audio(tmp_path, text="Set the temperature to 22 degrees.", seconds=0.3,
                   json_text=None) -> tuple[Path, Path]:
    """A scenario file with one one-turn scenario, and its user-turn WAV (`seconds` of noise)."""
    scen = tmp_path / "one.yaml"
    scen.write_text(f'scenarios:\n  - id: a\n    turns:\n      - user: "{text}"\n', encoding="utf-8")
    turns = tmp_path / "turns"
    (turns / "a").mkdir(parents=True)
    rng = np.random.default_rng(0)
    sf.write(turns / "a" / "0.wav", rng.uniform(-0.3, 0.3, round(seconds * SR)), SR, subtype="PCM_16")
    meta = {"speech_end_s": seconds, "text": text if json_text is None else json_text}
    (turns / "a" / "0.json").write_text(json.dumps(meta), encoding="utf-8")
    return scen, turns


def audio_factory(vad_script, vads=None):
    def factory():
        vad = FakeVAD(vad_script)
        if vads is not None:
            vads.append(vad)
        return make_deps([SAY] * 5), vad, FakeASR(["set the temperature to 22"])
    return factory


# --- brief tests ----------------------------------------------------------------------------


async def test_text_mode_runner_with_fakes(tmp_path):
    traces = read_jsonl(await run_bench_with_fakes(tmp_path, mode="text", repeats=2))
    assert sum(1 for t in traces if not t["values"].get("warmup")) == 2 * 15  # 15 turns in smoke.yaml
    assert all("ttfa_ms" in derive_metrics(t) for t in traces)


async def test_audio_mode_sets_true_end_and_v2v(tmp_path):
    scen, turns = one_turn_audio(tmp_path)  # 0.3 s = 15 frames; FakeVAD ends the turn at its end
    vad_script = {0: [VADEvent("speech_start")], 14: [VADEvent("end_of_turn")]}
    path = await run_bench_with_fakes(tmp_path, mode="audio", scenarios=scen, user_turns_dir=turns,
                                      deps_factory=audio_factory(vad_script))
    t = read_jsonl(path)[-1]
    assert not t["values"]["warmup"]
    assert "user_speech_end_true" in t["events"]
    assert derive_metrics(t)["v2v_ms"] >= derive_metrics(t)["ttfa_ms"]


# --- run order, tags, run.json ----------------------------------------------------------------


async def test_run_order_is_warmup_then_repeat_major(tmp_path):  # R21
    traces = read_jsonl(await run_bench_with_fakes(tmp_path, repeats=2))
    got = [(t["values"]["warmup"], t["values"]["repeat"], t["values"]["scenario"],
            t["values"]["turn_index"]) for t in traces]
    scenarios = load_scenarios(SMOKE)
    warm = scenarios[-1]  # not the first measured scenario: its prompts would be cache hits
    expected = [(True, None, warm.id, i) for i in range(len(warm.turns))]
    for r in range(2):  # every scenario once, then every scenario again
        expected += [(False, r, s.id, i) for s in scenarios for i in range(len(s.turns))]
    assert got == expected
    assert all(t["values"]["user_text"] for t in traces)


async def test_llm_idle_gap_recorded_from_previous_llm_request(tmp_path):  # R22
    traces = read_jsonl(await run_bench_with_fakes(tmp_path))
    with_llm = [t for t in traces if "llm_request" in t["events"]]
    assert with_llm[0]["values"]["warmup"]
    assert "llm_idle_gap_ms" not in with_llm[0]["values"]  # first LLM request of the run
    assert all(t["values"]["llm_idle_gap_ms"] >= 0 for t in with_llm[1:])
    # a fenced turn (no LLM call) has no gap
    medical = next(t for t in traces if t["values"]["user_text"].startswith("What medication"))
    assert "llm_request" not in medical["events"] and "llm_idle_gap_ms" not in medical["values"]


async def test_idle_gap_spans_the_time_without_llm_requests(tmp_path, monkeypatch):
    slow = 0.3

    def factory():
        deps, vad, asr = text_factory()
        orig = deps.fences.precheck

        def precheck(text):  # stalls the fenced turn only, so no LLM request runs meanwhile
            if text.startswith("What medication"):
                time.sleep(slow)
            return orig(text)
        deps.fences.precheck = precheck
        return deps, vad, asr

    traces = read_jsonl(await run_bench_with_fakes(tmp_path, deps_factory=factory))
    after = next(t for t in traces
                 if t["values"]["user_text"].startswith("Then just turn") and not t["values"]["warmup"])
    assert after["values"]["llm_idle_gap_ms"] >= slow * 1000


async def test_run_json_records_reproducibility_metadata(tmp_path):
    path = await run_bench_with_fakes(tmp_path, repeats=1)
    assert path.name == "traces.jsonl" and path.parent.parent == tmp_path / "out"
    info = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    assert info["config_id"] == "strix-igpu-q4"
    assert info["backend_label"] == "Strix Halo iGPU (Vulkan) · Q4"
    assert info["mode"] == "text" and info["repeats"] == 1 and info["completed"] is True
    assert info["cold_start_s"] is None and "cold_start_s" in info["unavailable"]
    assert info["peak_rss_mb"]["ova"] > 0
    assert info["host"] == {"cpu": "test-cpu"}
    assert info["software"]["python"].startswith("3.12")
    assert "numpy" in info["software"]["packages"]
    assert len(info["git"]["commit"]) == 40 and isinstance(info["git"]["dirty"], bool)
    assert info["turns"] == {"warmup": 3, "measured": 15, "no_turn": 0, "traces": 18}
    assert "C:" not in json.dumps(info["config"])  # paths are repo-relative


# --- audio feeding --------------------------------------------------------------------------


class _TimedVAD(FakeVAD):
    def __init__(self, script):
        super().__init__(script)
        self.times: list[int] = []

    def process(self, frame):
        self.times.append(time.perf_counter_ns())
        return super().process(frame)


async def test_audio_frames_follow_an_absolute_real_time_schedule(tmp_path):
    scen, turns = one_turn_audio(tmp_path, seconds=0.6)
    vads: list[_TimedVAD] = []

    def factory():
        vad = _TimedVAD({0: [VADEvent("speech_start")], 29: [VADEvent("end_of_turn")]})
        vads.append(vad)
        return make_deps([SAY] * 5), vad, FakeASR(["set the temperature to 22"])

    path = await run_bench_with_fakes(tmp_path, mode="audio", scenarios=scen,
                                      user_turns_dir=turns, deps_factory=factory)
    times = vads[-1].times
    n = len(times)
    assert n == round((0.6 + 0.2) * SR) // 320  # clip + trailing silence, in 20 ms frames
    span_ms = (times[-1] - times[0]) / 1e6
    assert (n - 1) * 20 - 2 <= span_ms <= (n - 1) * 20 + 30  # paced, no accumulated drift
    t = read_jsonl(path)[-1]
    assert 0 <= t["values"]["feed_max_lag_ms"] < 50


async def test_audio_turn_without_vad_end_writes_a_no_turn_trace(tmp_path):
    scen, turns = one_turn_audio(tmp_path)
    path = await run_bench_with_fakes(tmp_path, mode="audio", scenarios=scen,
                                      user_turns_dir=turns, deps_factory=audio_factory({}))
    traces = read_jsonl(path)
    assert [t["values"].get("no_turn") for t in traces] == [True, True]  # warm-up + run


async def test_audio_mode_rejects_stale_user_turns(tmp_path):
    scen, turns = one_turn_audio(tmp_path, json_text="Something else.")
    with pytest.raises(ValueError, match="synth-user-turns"):
        await run_bench_with_fakes(tmp_path, mode="audio", scenarios=scen, user_turns_dir=turns,
                                   deps_factory=audio_factory({}))


def _null_paths(obj, prefix=""):
    if obj is None:
        yield prefix
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _null_paths(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _null_paths(v, f"{prefix}.{i}")


async def test_every_null_in_run_json_has_a_reason(tmp_path):  # R24 minor 5
    path = await run_bench_with_fakes(tmp_path)
    info = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    reasons = info["unavailable"]
    nulls = [p for p in _null_paths(info) if not p.startswith(("config.", "unavailable"))]
    assert nulls  # e.g. cold_start_s with fakes
    for p in nulls:
        assert any(p == k or p.startswith(k + ".") for k in reasons), p


async def test_audio_run_json_records_clip_provenance(tmp_path):  # R24 minor 4
    import hashlib

    scen, turns = one_turn_audio(tmp_path)
    vad_script = {0: [VADEvent("speech_start")], 14: [VADEvent("end_of_turn")]}
    path = await run_bench_with_fakes(tmp_path, mode="audio", scenarios=scen, user_turns_dir=turns,
                                      deps_factory=audio_factory(vad_script))
    info = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    (clip,) = info["user_turns"]["clips"]
    wav = turns / "a" / "0.wav"
    assert clip == {"scenario": "a", "turn": 0, "text": "Set the temperature to 22 degrees.",
                    "speaker_id": None, "speech_end_s": 0.3,
                    "wav_sha256": hashlib.sha256(wav.read_bytes()).hexdigest()}
    assert "user_turns.clips.0.speaker_id" in info["unavailable"]  # the test clip has none


# --- cleanup always runs (final review) -------------------------------------------------------


BUILT: list = []  # the fake llama-server and runtime of the last test that used them


class FakeLlamaServer:
    def __init__(self, cfg, *a, **kw) -> None:
        self.stopped, self.pid, self.log_path = False, os.getpid(), None
        BUILT.append(self)

    def command(self) -> list[str]:
        return ["llama-server", "--host", "127.0.0.1"]

    def start(self) -> float:
        return 0.1

    def stop(self) -> None:
        self.stopped = True


class FailingRuntime:
    """Builds deps that fail on the first scenario; `aclose` fails too."""

    def __init__(self, cfg) -> None:
        self.closed_attempted = False
        BUILT.append(self)

    def session_deps(self):
        raise RuntimeError("engines broke")

    async def aclose(self) -> None:
        self.closed_attempted = True
        raise RuntimeError("aclose broke")


class FailingSampler:
    def __init__(self, pids, interval_ms) -> None:
        pass

    async def start(self) -> None:
        pass

    async def stop(self):
        raise RuntimeError("sampler stop broke")


async def test_llama_server_stopped_and_run_json_written_when_cleanup_fails(tmp_path, monkeypatch):
    import ova.engines.llm
    import ova.runtime

    BUILT.clear()
    monkeypatch.setattr(ova.engines.llm, "LlamaServer", FakeLlamaServer)
    monkeypatch.setattr(ova.runtime, "Runtime", FailingRuntime)
    monkeypatch.setattr(runner, "ResourceSampler", FailingSampler)
    monkeypatch.setattr(runner, "llama_info", lambda cfg, command: ({}, {}))
    with pytest.raises(RuntimeError):
        await run_bench(CFG, SMOKE, "text", 1, tmp_path / "out")
    llama, runtime = BUILT
    assert runtime.closed_attempted and llama.stopped  # after the sampler's and runtime's errors
    (run_json,) = (tmp_path / "out").glob("*/run.json")
    info = json.loads(run_json.read_text(encoding="utf-8"))
    assert info["completed"] is False and info["finished"] is not None
    assert "sampler stop broke" in info["unavailable"]["peak_rss_mb"]


async def test_scenario_memory_closed_when_session_close_fails(tmp_path, monkeypatch):
    built = []

    def factory():
        deps, vad, asr = text_factory()
        built.append(deps)
        return deps, vad, asr

    class BrokenCloseSession(runner.Session):
        async def close(self) -> None:
            await super().close()
            raise RuntimeError("close broke")

    monkeypatch.setattr(runner, "Session", BrokenCloseSession)
    with pytest.raises(RuntimeError, match="close broke"):
        await run_bench_with_fakes(tmp_path, deps_factory=factory)
    (deps,) = built  # the warm-up scenario's session failed to close: the run stops there
    with pytest.raises(RuntimeError, match="closed"):
        deps.memory.context()


# --- M2 Task 3: initial state, simulated interruptions, filters, scoring fields -----------------

LONG = J(say=" ".join(f"This is sentence number {i} of the long answer." for i in range(10)))


class SlowTTS:
    sample_rate = 22050

    def synthesize(self, text):
        time.sleep(0.03)
        return np.zeros(2205, np.float32)


def write_scenarios(tmp_path, text: str) -> Path:
    p = tmp_path / "suite.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def factory_with(outputs, made=None, **kw):
    def factory():
        deps = make_deps(list(outputs), **kw)
        if made is not None:
            made.append(deps.llm)  # the FakeLLM, before the runner wraps it
        return deps, FakeVAD({}), FakeASR(["unused"])
    return factory


def measured(path):
    return [t for t in read_jsonl(path) if not t["values"]["warmup"]]


async def test_initial_state_and_vehicle_state_in_trace(tmp_path):
    scen = write_scenarios(tmp_path, """
scenarios:
  - id: en-tool-01
    split: dev
    tags: [tool]
    initial_state: {volume: 3, destination: Home}
    turns:
      - user: "Make it louder."
        expect: {call: {name: set_volume, args: {level: 4}}}
""")
    out = factory_with([J(call=("set_volume", {"level": 4}), say="Four.")] * 2)
    t = measured(await run_bench_with_fakes(tmp_path, scenarios=scen, deps_factory=out))[0]
    v = t["values"]
    assert v["vehicle_state"]["volume"] == 4 and v["vehicle_state"]["destination"] == "Home"
    assert v["split"] == "dev" and v["scenario_tags"] == ["tool"] and v["tool_args"] == {"level": 4}


async def test_interrupt_turn_is_cut_and_stored_interrupted(tmp_path):
    scen = write_scenarios(tmp_path, """
scenarios:
  - id: en-barge-01
    tags: [barge_in]
    turns:
      - user: "Tell me about the route."
        interrupt: true
      - user: "Never mind, pause the music."
""")
    made: list = []
    out = factory_with([LONG, J(call=("set_media", {"action": "pause"}), say="Paused.")], made, tts=SlowTTS())
    t0, t1 = measured(await run_bench_with_fakes(tmp_path, scenarios=scen, deps_factory=out))
    assert t0["values"]["interrupted_by_runner"] is True and t0["values"]["barged_in"] is True
    assert t0["values"]["simulated_barge_in"] is True and "interrupt_missed" not in t0["values"]
    assert "interrupted_by_runner" not in t1["values"] and t1["values"]["tool_name"] == "set_media"
    second_prompt = made[-1].calls[-1]
    assert any(m["role"] == "assistant" and "interrupted" in m["content"] for m in second_prompt)


async def test_interrupt_missed_when_no_audio(tmp_path):
    scen = write_scenarios(tmp_path, """
scenarios:
  - id: en-barge-02
    tags: [barge_in]
    turns:
      - user: "Hm."
        interrupt: true
      - user: "Set the volume to 2."
""")
    out = factory_with([J(), J(call=("set_volume", {"level": 2}), say="Volume at 2.")])
    t0, t1 = measured(await run_bench_with_fakes(tmp_path, scenarios=scen, deps_factory=out))
    assert t0["values"]["interrupt_missed"] is True and "interrupted_by_runner" not in t0["values"]
    assert t1["values"]["tool_name"] == "set_volume"


async def test_split_and_tag_filters(tmp_path):
    scen = write_scenarios(tmp_path, """
scenarios:
  - {id: a, split: dev, tags: [tool], turns: [{user: "One."}]}
  - {id: b, split: test, tags: [tool, latency], turns: [{user: "Two."}]}
  - {id: c, split: test, tags: [fence_oos], turns: [{user: "Three."}]}
  - {id: d, split: test, tags: [tool, latency], turns: [{user: "Four."}]}
""")
    path = await run_bench_with_fakes(tmp_path, scenarios=scen, split="test", tags=["latency"])
    traces = read_jsonl(path)
    assert [t["values"]["scenario"] for t in traces if not t["values"]["warmup"]] == ["b", "d"]
    assert {t["values"]["scenario"] for t in traces if t["values"]["warmup"]} == {"d"}
    run = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    assert run["scenario_ids"] == ["b", "d"] and run["filter"] == {"split": "test", "tags": ["latency"]}


async def test_filter_matching_nothing_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="no scenario"):
        await run_bench_with_fakes(tmp_path, split="test")  # smoke.yaml has no split


# --- final review fixes: deterministic simulated interruptions --------------------------------

BARGE_SHORT = """
scenarios:
  - id: en-barge-03
    tags: [barge_in]
    turns:
      - user: "Navigate to the marina."
        interrupt: true
      - user: "Take me home instead."
"""


async def test_short_reply_is_always_cut_while_its_audio_plays(tmp_path):
    scen = write_scenarios(tmp_path, BARGE_SHORT)
    for _ in range(3):  # no race: the same path every time
        made: list = []
        out = factory_with([J(call=("navigate_to", {"destination": "the marina"}), say="Navigating."),
                            J(call=("navigate_to", {"destination": "Home"}), say="Going home.")], made)
        t0, _ = measured(await run_bench_with_fakes(tmp_path / str(len(list(tmp_path.iterdir()))),
                                                     scenarios=scen, deps_factory=out))
        assert t0["values"]["interrupt_path"] == "turn" and t0["values"]["barged_in"] is True
        assert t0["values"]["tool_name"] == "navigate_to"
        assert any(m["role"] == "assistant" and "interrupted" in m["content"] for m in made[-1].calls[-1])


async def test_interrupt_waits_for_the_answer_not_the_latency_filler(tmp_path):
    scen = write_scenarios(tmp_path, BARGE_SHORT)
    out = factory_with([J(call=("navigate_to", {"destination": "the marina"}), say="Navigating."),
                        J(say="Okay.")], first_token_delay_s=0.2, first_token_budget_ms=50)
    t0, _ = measured(await run_bench_with_fakes(tmp_path, scenarios=scen, deps_factory=out))
    assert t0["values"]["latency_filler"] is True and t0["values"]["interrupted_by_runner"] is True
    assert t0["values"]["tool_name"] == "navigate_to"  # the call ran before the cut


async def test_bench_refuses_a_live_trip_config(tmp_path):
    cfg = tmp_path / "live.yaml"
    text = CFG.read_text(encoding="utf-8").replace("trip_live: false", "trip_live: true")
    cfg.write_text(text.replace("../", str(CFG.parent.parent).replace("\\", "/") + "/"), encoding="utf-8")
    with pytest.raises(ValueError, match="trip_live: false"):
        await run_bench(cfg, SMOKE, "text", 1, tmp_path / "out", deps_factory=text_factory)


async def test_bench_refuses_confirm_navigation(tmp_path):
    cfg = tmp_path / "nav.yaml"
    text = CFG.read_text(encoding="utf-8") + "\nconfirm_navigation: true\n"
    cfg.write_text(text.replace("../", str(CFG.parent.parent).replace("\\", "/") + "/"), encoding="utf-8")
    with pytest.raises(ValueError, match="confirm_navigation: false"):
        await run_bench(cfg, SMOKE, "text", 1, tmp_path / "out", deps_factory=text_factory)


def test_load_confirm_gates_navigation_only_when_asked():
    from ova.config import load_config
    from ova.runtime import load_confirm

    assert "navigate_to" in load_confirm(load_config(Path("configs/default.yaml"))).gated
    assert "navigate_to" not in load_confirm(load_config(Path("configs/finetune/ft-v1.yaml"))).gated


async def test_run_json_records_input_hashes(tmp_path):
    """Interview demo, Task 1: a run can be re-scored only against the files it ran with."""
    from ova.bench.runinfo import rel, sha256_file
    from ova.config import load_config

    path = await run_bench_with_fakes(tmp_path)
    info = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    fences = load_config(CFG).fences_path
    assert info["inputs"] == {
        "scenarios": {"path": rel(SMOKE), "sha256": sha256_file(SMOKE)},
        "fences": {"path": rel(fences), "sha256": sha256_file(fences)},
    }
