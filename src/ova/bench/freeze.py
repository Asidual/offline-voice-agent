"""Frozen test sets: `testsets/FREEZE.json` pins the sha256 of every frozen file.

Text files (YAML, JSON, Markdown) are hashed with CRLF normalised to LF, so a Windows checkout
with ``core.autocrlf`` gives the same hash; any other change, even whitespace, does not. Paths
under ``data/`` (the git-ignored recordings) are checked only on request, since another checkout
may not have them. A new freeze needs the author's sign-off; the previous list stays in git.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

FREEZE_FILE = Path("testsets") / "FREEZE.json"
TEXT_SUFFIXES = {".yaml", ".yml", ".json", ".md", ".txt"}


def file_sha256(path: Path) -> str:
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() in TEXT_SUFFIXES:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_freeze(root: Path, paths: list[str], date: str) -> Path:
    """Hash `paths` (relative to `root`, forward slashes) into `root/testsets/FREEZE.json`."""
    root = Path(root)
    files = {Path(p).as_posix(): file_sha256(root / p) for p in sorted(paths)}
    out = root / FREEZE_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    data = {"frozen_on": date, "signed_off_by": "author", "files": files}
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return out


def check_freeze(root: Path, include_data: bool) -> list[str]:
    """'changed: <path>' / 'missing: <path>' for every frozen file that no longer matches."""
    root = Path(root)
    freeze = root / FREEZE_FILE
    if not freeze.exists():
        return []
    files: dict[str, str] = json.loads(freeze.read_text(encoding="utf-8"))["files"]
    problems = []
    for rel, digest in sorted(files.items()):
        if rel.startswith("data/") and not include_data:
            continue
        path = root / rel
        if not path.exists():
            problems.append(f"missing: {rel}")
        elif file_sha256(path) != digest:
            problems.append(f"changed: {rel}")
    return problems
