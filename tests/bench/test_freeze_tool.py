import json

from ova.bench.freeze import check_freeze, write_freeze


def test_freeze_check_reports_changed_and_missing(tmp_path):
    (tmp_path / "scenarios").mkdir()
    a, b = tmp_path / "scenarios" / "a.yaml", tmp_path / "scenarios" / "b.yaml"
    a.write_text("one\n", encoding="utf-8"); b.write_text("two\n", encoding="utf-8")
    write_freeze(tmp_path, ["scenarios/a.yaml", "scenarios/b.yaml"], "2026-12-03")
    data = json.loads((tmp_path / "testsets" / "FREEZE.json").read_text(encoding="utf-8"))
    assert data["frozen_on"] == "2026-12-03" and set(data["files"]) == {"scenarios/a.yaml", "scenarios/b.yaml"}
    assert check_freeze(tmp_path, include_data=False) == []
    a.write_text("one \n", encoding="utf-8")
    b.unlink()
    assert check_freeze(tmp_path, include_data=False) == ["changed: scenarios/a.yaml", "missing: scenarios/b.yaml"]


def test_freeze_check_skips_data_without_flag(tmp_path):
    (tmp_path / "data" / "rec").mkdir(parents=True)
    w = tmp_path / "data" / "rec" / "en-001.wav"
    w.write_bytes(b"RIFF")
    write_freeze(tmp_path, ["data/rec/en-001.wav"], "2026-12-03")
    w.unlink()
    assert check_freeze(tmp_path, include_data=False) == []
    assert check_freeze(tmp_path, include_data=True) == ["missing: data/rec/en-001.wav"]


def test_no_freeze_file_means_nothing_to_check(tmp_path):
    assert check_freeze(tmp_path, include_data=True) == []


def test_text_files_hash_the_same_with_crlf(tmp_path):
    (tmp_path / "scenarios").mkdir()
    f = tmp_path / "scenarios" / "a.yaml"
    f.write_bytes(b"one\ntwo\n")
    write_freeze(tmp_path, ["scenarios/a.yaml"], "2026-12-03")
    f.write_bytes(b"one\r\ntwo\r\n")  # git checkout with core.autocrlf=true
    assert check_freeze(tmp_path, include_data=False) == []


def test_freeze_cli_write_and_check(tmp_path, monkeypatch, capsys):
    from ova.cli import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "scenarios").mkdir()
    (tmp_path / "scenarios" / "a.yaml").write_text("one\n", encoding="utf-8")
    assert main(["freeze", "--write", "scenarios/a.yaml", "--date", "2026-12-03"]) == 0
    assert main(["freeze", "--check"]) == 0
    (tmp_path / "scenarios" / "a.yaml").write_text("two\n", encoding="utf-8")
    assert main(["freeze", "--check", "--data"]) == 1
    assert "changed: scenarios/a.yaml" in capsys.readouterr().out
