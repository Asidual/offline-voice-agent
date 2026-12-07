import importlib.util
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "fetch_models", Path(__file__).resolve().parent.parent / "scripts" / "fetch_models.py"
)
fm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fm)

MANIFEST = """\
# header comment
assets:
  - name: first
    url: http://example.invalid/a.zip
    sha256: ""
    dest: bin/first
    licence: MIT
    extract: zip
  - name: second
    url: http://example.invalid/b.gguf
    sha256: ""
    dest: models/b.gguf
    licence: Apache-2.0
    extract: none
"""


def test_record_sha256_fills_only_the_named_entry_and_keeps_comments(tmp_path):
    path = tmp_path / "manifest.yaml"
    path.write_text(MANIFEST, encoding="utf-8")
    fm.record_sha256(path, "second", "ab" * 32)
    entries = fm.load_manifest(path)
    assert entries[0]["sha256"] == "" and entries[1]["sha256"] == "ab" * 32
    assert path.read_text(encoding="utf-8").startswith("# header comment")


def test_load_manifest_rejects_incomplete_entry(tmp_path):
    path = tmp_path / "manifest.yaml"
    path.write_text("assets:\n  - name: x\n    url: u\n", encoding="utf-8")
    with pytest.raises(ValueError, match="lacks"):
        fm.load_manifest(path)


def test_repo_manifest_is_valid():
    names = [e["name"] for e in fm.load_manifest()]
    assert "llama-cpp-vulkan-win" in names and "qwen3-1.7b-q4_k_m" in names


def test_fetch_verifies_hash_and_extracts(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "ROOT", tmp_path)
    archive = tmp_path / "src.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("llama-server.exe", "binary")
    good = fm.sha256_of(archive)

    def fake_download(url, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read_bytes())
        return good

    monkeypatch.setattr(fm, "download", fake_download)
    entry = {
        "name": "x", "url": "u", "sha256": good, "dest": "bin/x", "licence": "MIT",
        "extract": "zip",
    }  # fmt: skip
    fm.fetch(entry, record=False)
    assert (tmp_path / "bin" / "x" / "llama-server.exe").read_text() == "binary"
    assert fm.is_present(entry)

    bad = dict(entry, sha256="00" * 32, dest="bin/y")
    with pytest.raises(SystemExit, match="mismatch"):
        fm.fetch(bad, record=False)
    assert not (tmp_path / "bin" / "y").exists()


def test_extract_strip_top_drops_the_archive_root_directory(tmp_path):
    import io
    import tarfile

    archive = tmp_path / "pkg.tar.bz2"
    with tarfile.open(archive, "w:bz2") as t:
        for name, data in (("pkg/model.onnx", b"m"), ("pkg/sub/tokens.txt", b"t")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    fm.extract(archive, "tar.bz2", tmp_path / "out", strip_top=True)
    assert (tmp_path / "out" / "model.onnx").read_bytes() == b"m"
    assert (tmp_path / "out" / "sub" / "tokens.txt").read_bytes() == b"t"
    fm.extract(archive, "tar.bz2", tmp_path / "out2")
    assert (tmp_path / "out2" / "pkg" / "model.onnx").exists()


def test_built_entries_are_never_fetched(tmp_path):
    """Locally built models (manifest `built:` section) have no URL: fetch_models ignores them."""
    path = tmp_path / "manifest.yaml"
    path.write_text(
        MANIFEST
        + "built:\n  - name: local\n    sha256: abc\n    dest: models/local.gguf\n"
        + "    licence: MIT\n    recipe: scripts/train_lora.py\n",
        encoding="utf-8",
    )
    assert [e["name"] for e in fm.load_manifest(path)] == ["first", "second"]
