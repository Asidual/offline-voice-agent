import json

from ova.finetune.jsonl import append_jsonl, load_and_repair


def test_append_writes_one_line_per_record(tmp_path):
    path = tmp_path / "x.jsonl"
    append_jsonl(path, {"id": "a"})
    append_jsonl(path, {"id": "b"})
    assert path.read_text(encoding="utf-8") == '{"id": "a"}\n{"id": "b"}\n'


def test_load_missing_file_is_empty(tmp_path):
    assert load_and_repair(tmp_path / "none.jsonl") == ([], 0)


def test_a_line_cut_by_a_power_loss_is_removed_so_appends_stay_valid(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"id": "a"}\n{"id": "b", "pro', encoding="utf-8")
    records, dropped = load_and_repair(path)
    assert [r["id"] for r in records] == ["a"] and dropped == 1
    append_jsonl(path, {"id": "c"})
    assert [json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines()] == ["a", "c"]


def test_nul_bytes_left_by_a_crash_are_removed(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes(b'{"id": "a"}\n\x00\x00\x00\x00\n{"id": "b"}\n')
    records, dropped = load_and_repair(path)
    assert [r["id"] for r in records] == ["a", "b"] and dropped == 1
    assert b"\x00" not in path.read_bytes()


def test_records_the_caller_rejects_are_removed_so_they_run_again(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"id": "a", "err": false}\n{"id": "b", "err": true}\n', encoding="utf-8")
    records, dropped = load_and_repair(path, keep=lambda r: not r["err"])
    assert [r["id"] for r in records] == ["a"] and dropped == 1
    assert load_and_repair(path) == ([{"id": "a", "err": False}], 0)


def test_a_clean_file_is_not_rewritten(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"id": "a"}\n', encoding="utf-8")
    before = path.stat().st_mtime_ns
    assert load_and_repair(path) == ([{"id": "a"}], 0)
    assert path.stat().st_mtime_ns == before


def test_generate_resume_rewrites_dialogues_that_failed_on_an_error(tmp_path, monkeypatch):
    import asyncio

    from ova.finetune import generate as gen
    from ova.finetune.plan import plan_cells

    cells = plan_cells(3, seed=1)
    out = tmp_path / "dialogues.jsonl"
    out.write_text(
        json.dumps({"id": "d00000", "problems": []}) + "\n"
        + json.dumps({"id": "d00001", "problems": ["error: ConnectError()"]}) + "\n"
        + '{"id": "d00002", "proble',
        encoding="utf-8",
    )  # fmt: skip
    written = []

    async def fake_write_one(cell, cfg, writer, count_tokens):
        written.append(cell.index)
        return {"id": f"d{cell.index:05d}", "problems": []}

    monkeypatch.setattr(gen, "write_one", fake_write_one)
    counts = asyncio.run(gen.generate(cells, None, None, len, out, concurrency=2))
    assert sorted(written) == [1, 2] and counts["usable"] == 2
    ids = [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == ["d00000", "d00001", "d00002"]


def test_judge_resume_judges_again_a_verdict_from_a_failed_call(tmp_path):
    import asyncio

    from test_judge_build import CFG, _FakeJudge, record, verdicts

    from ova.finetune.judge import judge_all, judge_call_failed

    out = tmp_path / "verdicts.jsonl"
    failed = {"id": "d00001", "keep": False, "problems": ["judge output is not JSON"],
              "raw": json.dumps({"error": "ConnectError()"})}  # fmt: skip
    assert judge_call_failed(failed)
    out.write_text(json.dumps({"id": "d00000", "keep": True, "problems": [], "raw": "{}"}) + "\n"
                   + json.dumps(failed) + "\n", encoding="utf-8")  # fmt: skip
    judge = _FakeJudge(verdicts(True, True, True))
    counts = asyncio.run(judge_all([record("d00000"), record("d00001")], CFG, judge, out, concurrency=2))
    assert judge.calls == 1 and counts == {"judged": 1, "kept": 1}
    assert [json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()] == ["d00000", "d00001"]
