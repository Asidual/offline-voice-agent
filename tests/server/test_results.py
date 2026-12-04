"""Interview demo, Task 3: saved benchmark runs over JSON (`ova.server.results`)."""

import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_ws import BASE, CONFIG, Factory

from ova.bench.runinfo import sha256_file
from ova.config import load_config
from ova.server.app import create_app
from ova.server.results import list_runs, run_detail

REPO = Path(__file__).resolve().parents[2]
MS = 1_000_000
SCENARIOS = """scenarios:
  - id: d1
    split: dev
    tags: [tool]
    turns:
      - user: "Set the volume to 7."
        expect:
          call: {name: set_volume, args: {level: 7}}
  - id: t1
    split: test
    tags: [tool]
    turns:
      - user: "Set the volume to 3."
        expect:
          call: {name: set_volume, args: {level: 3}}
"""


def _trace(sid: str, split: str, level: int, ttfa_ms: float = 600) -> dict:
    return {
        "turn_id": f"{sid}-0", "config_id": "strix-igpu-q4", "mode": "text",
        "events": {"text_injected": 0, "llm_request": 2 * MS, "llm_first_token": 300 * MS,
                   "llm_first_say_char": 350 * MS, "first_audio_out": int(ttfa_ms * MS)},
        "values": {"warmup": False, "scenario": sid, "repeat": 0, "turn_index": 0, "split": split,
                   "scenario_tags": ["tool"], "tool_name": "set_volume", "tool_args": {"level": level}},
    }  # fmt: skip


def make_run(root: Path, rel: str, traces: list[dict], inputs: bool = True, **info) -> Path:
    """A run directory `root/rel` with traces.jsonl and run.json (inputs hashed from `root`)."""
    d = root / rel
    d.mkdir(parents=True)
    (d / "traces.jsonl").write_text("".join(json.dumps(t) + "\n" for t in traces), encoding="utf-8")
    run = {"config_id": "strix-igpu-q4", "backend_label": "iGPU", "mode": "text", "repeats": 1,
           "started": "2026-12-04T10:00:00+01:00", "completed": True,
           "scenario_ids": ["d1", "t1"], "cold_start_s": 2.5, "engines_load_s": 1.5,
           "peak_rss_mb": {"agent": 900}, **info}
    if inputs:
        run["inputs"] = {
            "scenarios": {"path": "scen.yaml", "sha256": sha256_file(root / "scen.yaml")},
            "fences": {"path": "fences.yaml", "sha256": sha256_file(root / "fences.yaml")},
        }
    (d / "run.json").write_text(json.dumps(run), encoding="utf-8")
    return d


def tree(tmp_path: Path) -> Path:
    """A repository-like root: results/, scen.yaml, fences.yaml."""
    (tmp_path / "scen.yaml").write_text(SCENARIOS, encoding="utf-8")
    shutil.copy(REPO / "configs" / "fences.yaml", tmp_path / "fences.yaml")
    (tmp_path / "results").mkdir()
    return tmp_path


def test_list_runs_finds_raw_and_committed_and_dedups(tmp_path):
    root = tree(tmp_path)
    traces = [_trace("d1", "dev", 7)]
    make_run(root, "results/raw/g1/strix-igpu-q4-text-1", traces)
    make_run(root, "results/rep/traces/strix-igpu-q4-text-1", traces)
    make_run(root, "results/raw/g2/strix-cpu-q4-text-2", traces, started="2026-12-05T10:00:00+01:00")
    runs = list_runs(root / "results")
    assert [r["id"] for r in runs] == ["g2/strix-cpu-q4-text-2", "rep/strix-igpu-q4-text-1"]
    assert runs[1]["source"] == "committed" and runs[0]["source"] == "raw"
    assert runs[0]["measured_turns"] == 1 and runs[0]["backend_label"] == "iGPU"


def test_list_runs_skips_discarded(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/m1-discarded/r1", [_trace("d1", "dev", 7)])
    make_run(root, "results/rep/traces-discarded/r2", [_trace("d1", "dev", 7)])
    assert list_runs(root / "results") == []


def test_run_detail_scores_when_inputs_match(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)])
    d = run_detail(root / "results", root, "g/r1")
    assert d["score"]["status"] == "scored"
    assert d["score"]["summary"]["dev"]["model_call"] == {"pass": 1, "n": 1}
    assert d["latency"]["rows"]["ttfa_ms"]["p50"] == 600.0
    assert d["resources"] == {"cold_start_s": 2.5, "engines_load_s": 1.5, "peak_rss_mb": {"agent": 900}}

    (root / "scen.yaml").write_text(SCENARIOS + "\n# changed\n", encoding="utf-8")
    d = run_detail(root / "results", root, "g/r1")
    assert d["score"] == {"status": "not_scored", "reason": "scenarios or fences changed since this run"}


def test_run_detail_without_inputs_is_not_scored(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)], inputs=False)
    d = run_detail(root / "results", root, "g/r1")
    assert d["score"] == {"status": "not_scored", "reason": "run.json has no input hashes (run predates them)"}


def test_run_detail_with_missing_input_file_is_not_scored(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)])
    (root / "fences.yaml").unlink()
    d = run_detail(root / "results", root, "g/r1")
    assert d["score"] == {"status": "not_scored", "reason": "scenarios or fences file not found"}


def test_run_detail_excludes_test_split(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7), _trace("t1", "test", 3)])
    d = run_detail(root / "results", root, "g/r1")
    assert set(d["score"]["summary"]) == {"dev"}
    assert d["score"]["summary"]["dev"]["model_call"] == {"pass": 1, "n": 1}
    assert d["score"]["split_note"] == "test split excluded"


def client(root: Path) -> TestClient:
    app = create_app(load_config(CONFIG), Factory(), results_root=root / "results", repo_root=root)
    return TestClient(app, base_url=BASE)


def test_run_detail_rejects_unlisted_ids(tmp_path):
    root = tree(tmp_path)
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)])
    assert run_detail(root / "results", root, "../r1") is None
    assert run_detail(root / "results", root, "raw/g") is None
    with client(root) as c:
        assert c.get("/api/runs/g/r1").status_code == 200
        for bad in ("/api/runs/g/nope", "/api/runs/..%2F..%2Fetc/passwd", "/api/runs/raw/g"):
            assert c.get(bad).status_code == 404, bad


def test_broken_run_files_do_not_break_the_page(tmp_path):
    root = tree(tmp_path)
    d = make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)])
    with (d / "traces.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"turn_id": "cut')
    bad = make_run(root, "results/raw/g/r2", [_trace("d1", "dev", 7)])
    (bad / "run.json").write_text("{not json", encoding="utf-8")
    with client(root) as c:
        runs = c.get("/api/runs")
        assert runs.status_code == 200 and [r["id"] for r in runs.json()] == ["g/r1"]
        detail = c.get("/api/runs/g/r1")
        assert detail.status_code == 200 and detail.json()["skipped_lines"] == 1


def test_results_routes_need_a_local_host(tmp_path):
    root = tree(tmp_path)
    with client(root) as c:
        assert c.get("/api/runs", headers={"host": "evil.example"}).status_code == 400


def test_results_page_served(tmp_path):
    root = tree(tmp_path)
    with client(root) as c:
        r = c.get("/results/")
    assert r.status_code == 200 and "results.js" in r.text
    assert "default-src 'self'" in r.headers["content-security-policy"]


def test_test_split_also_taken_from_the_scenario_file(tmp_path):
    root = tree(tmp_path)
    t1 = _trace("t1", "test", 3)
    del t1["values"]["split"]  # an older trace without the field
    make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7), t1])
    d = run_detail(root / "results", root, "g/r1")
    assert set(d["score"]["summary"]) == {"dev"}
    assert d["score"]["summary"]["dev"]["model_call"] == {"pass": 1, "n": 1}


@pytest.mark.parametrize("bad", [
    {"inputs": {"scenarios": "scen.yaml", "fences": "fences.yaml"}},
    {"repeats": "x"},
    {"scenario_ids": None},
])  # fmt: skip
def test_oddly_shaped_run_json_is_not_scored(tmp_path, bad):
    root = tree(tmp_path)
    d = make_run(root, "results/raw/g/r1", [_trace("d1", "dev", 7)])
    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    (d / "run.json").write_text(json.dumps({**run, **bad}), encoding="utf-8")
    with client(root) as c:
        r = c.get("/api/runs/g/r1")
    assert r.status_code == 200
    assert r.json()["score"] == {"status": "not_scored", "reason": "run.json is not in the expected shape"}
