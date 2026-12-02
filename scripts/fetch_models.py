"""Download, verify and unpack the assets listed in models/manifest.yaml.

Usage: uv run python scripts/fetch_models.py [--only NAME] [--record]

--record writes the computed sha256 into the manifest for entries whose sha256 is empty
(first fetch of a new asset). Without it, an empty sha256 is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import httpx
import yaml

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "models" / "manifest.yaml"
EXTRACTORS = ("zip", "tar.bz2", "none")
REQUIRED_KEYS = {"name", "url", "sha256", "dest", "licence", "extract"}
REPORT_EVERY = 100 << 20  # print download progress every 100 MiB


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(path: Path = MANIFEST) -> list[dict]:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["assets"]
    for e in entries:
        missing = REQUIRED_KEYS - set(e)
        if missing:
            raise ValueError(f"manifest entry {e.get('name')!r} lacks {sorted(missing)}")
        if e["extract"] not in EXTRACTORS:
            raise ValueError(f"{e['name']}: extract must be one of {EXTRACTORS}")
    return entries


def record_sha256(path: Path, name: str, digest: str) -> None:
    """Fill `sha256: ""` of entry `name` in place, keeping the file's comments and layout."""
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf'(- name: {re.escape(name)}\n(?:(?!\n  - name:).)*?\n    sha256: )""', re.DOTALL
    )
    new, n = pattern.subn(rf'\g<1>"{digest}"', text, count=1)
    if n != 1:
        raise RuntimeError(f"could not record sha256 for {name} in {path}")
    path.write_text(new, encoding="utf-8", newline="\n")


def download(url: str, target: Path) -> str:
    """Stream `url` to `target`; return its sha256."""
    target.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = next_report = 0
        with target.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if total and done >= next_report:
                    print(f"  {done / 1e6:8.1f} / {total / 1e6:.1f} MB", flush=True)
                    next_report = done + REPORT_EVERY
    return h.hexdigest()


def extract(archive: Path, kind: str, dest: Path, strip_top: bool = False) -> None:
    """Unpack `archive` into `dest`; `strip_top` drops the archive's root directory (tar.bz2)."""
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
    else:
        with tarfile.open(archive, "r:bz2") as t:
            members = t.getmembers()
            if strip_top:
                kept = []
                for m in members:
                    parts = PurePosixPath(m.name).parts[1:]
                    if parts:
                        m.name = "/".join(parts)
                        kept.append(m)
                members = kept
            t.extractall(dest, members=members, filter="data")


def target_path(entry: dict) -> Path:
    dest = (ROOT / entry["dest"]).resolve()
    if ROOT not in dest.parents:
        raise SystemExit(f"{entry['name']}: dest {entry['dest']!r} is outside the repository")
    return dest


def marker(entry: dict) -> Path:
    return target_path(entry) / ".fetched-sha256"


def is_present(entry: dict) -> bool:
    expected = entry["sha256"]
    if not expected:
        return False
    if entry["extract"] == "none":
        dest = target_path(entry)
        return dest.is_file() and sha256_of(dest) == expected
    return marker(entry).is_file() and marker(entry).read_text(encoding="utf-8").strip() == expected


def fetch(entry: dict, record: bool) -> None:
    name, dest = entry["name"], target_path(entry)
    if not entry["sha256"] and not record:
        raise SystemExit(f"{name}: sha256 is empty in the manifest; rerun with --record")
    if is_present(entry):
        print(f"{name}: already present and verified")
        return
    print(f"{name}: downloading {entry['url']}")
    if entry["extract"] == "none":
        tmp = dest.with_name(dest.name + ".part")
    else:
        tmp = ROOT / "bin" / ".downloads" / f"{name}.part"
    digest = download(entry["url"], tmp)
    if entry["sha256"] and digest != entry["sha256"]:
        tmp.unlink()
        raise SystemExit(f"{name}: sha256 mismatch (expected {entry['sha256']}, got {digest})")
    if entry["extract"] == "none":
        tmp.replace(dest)
    else:
        if dest.exists():
            shutil.rmtree(dest)
        extract(tmp, entry["extract"], dest, entry.get("strip_top", False))
        tmp.unlink()
        marker(entry).write_text(digest + "\n", encoding="utf-8")
    if not entry["sha256"]:
        record_sha256(MANIFEST, name, digest)
        entry["sha256"] = digest
        print(f"{name}: recorded sha256 {digest}")
    print(f"{name}: ok -> {dest}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="fetch only the asset with this name")
    ap.add_argument("--record", action="store_true", help="record sha256 where it is empty")
    args = ap.parse_args(argv)
    entries = load_manifest()
    if args.only:
        entries = [e for e in entries if e["name"] == args.only]
        if not entries:
            print(f"no manifest entry named {args.only!r}", file=sys.stderr)
            return 2
    for e in entries:
        fetch(e, args.record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
