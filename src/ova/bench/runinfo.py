"""Reproducibility metadata for a benchmark run (`run.json`): software versions, git state, host
hardware, llama.cpp build and launch arguments, model files with their sha256.

Every collector returns ``(values, unavailable)``: a field that cannot be determined is null in
`values` and its reason is in `unavailable` - nothing is guessed. Paths inside the repository are
written relative to it.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil
import yaml

from ova.config import AppConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "models" / "manifest.yaml"
PACKAGES = ("sherpa-onnx", "sherpa-onnx-core", "onnxruntime", "numpy", "scipy", "httpx", "psutil")
# Config fields that point at fetched assets (dotted name -> path).
_ASSET_FIELDS = (
    "llm.server_binary",
    "llm.model_path",
    "vad.model_path",
    "asr.model_dir",
    "tts.model_dir",
    "tts_user.model_dir",
)
_TIMEOUT_S = 30

Info = tuple[dict[str, Any], dict[str, str]]


def rel(path: str | Path) -> str:
    """`path` relative to the repository (POSIX separators) when it lies inside it."""
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _run(cmd: list[str]) -> str:
    out = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=_TIMEOUT_S, cwd=REPO_ROOT, check=True,
    )  # fmt: skip
    return out.stdout + out.stderr


def git_info() -> Info:
    try:
        commit = _run(["git", "rev-parse", "HEAD"]).strip()
        status = _run(["git", "status", "--porcelain"])  # untracked, non-ignored files count
    except (OSError, subprocess.SubprocessError) as exc:
        return {"commit": None, "dirty": None}, {"git": f"git failed: {exc!r}"}
    return {"commit": commit, "dirty": bool(status.strip())}, {}


def software_info() -> Info:
    packages: dict[str, str | None] = {}
    unavailable: dict[str, str] = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
            reason = "not installed as a Python package"
            if name == "onnxruntime":
                reason += " (sherpa-onnx-core ships its own onnxruntime library)"
            unavailable[f"software.packages.{name}"] = reason
    info = {
        "python": platform.python_version(),
        "packages": packages,
        "onnx_threads_per_engine": _onnx_threads(),
    }
    return info, unavailable


def _onnx_threads() -> int:
    from ova.audio import ONNX_THREADS

    return ONNX_THREADS


@functools.cache
def host_info() -> Info:
    """OS, CPU, RAM and GPUs (with the Windows driver version). Cached per process."""
    vm = psutil.virtual_memory()
    info: dict[str, Any] = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu": None,
        "logical_cpus": psutil.cpu_count(logical=True),
        "physical_cpus": psutil.cpu_count(logical=False),
        "ram_visible_gb": round(vm.total / 1024**3, 1),
        "gpus": None,
    }
    unavailable: dict[str, str] = {}
    for key in ("logical_cpus", "physical_cpus"):
        if info[key] is None:
            unavailable[f"host.{key}"] = "psutil.cpu_count returned None"
    if sys.platform != "win32":
        info["cpu"] = platform.processor() or None
        if info["cpu"] is None:
            unavailable["host.cpu"] = "platform.processor() is empty"
        unavailable["host.gpus"] = "GPU query implemented for Windows only"
        return info, unavailable
    script = (
        "$c = Get-CimInstance Win32_Processor | Select-Object -First 1 Name; "
        "$g = @(Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion); "
        "ConvertTo-Json -Compress -Depth 3 @{cpu = $c.Name; gpus = $g}"
    )
    try:
        raw = json.loads(_run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script]))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        unavailable["host.cpu"] = unavailable["host.gpus"] = f"Get-CimInstance failed: {exc!r}"
        return info, unavailable
    info["cpu"] = (raw.get("cpu") or "").strip() or None
    if info["cpu"] is None:
        unavailable["host.cpu"] = "Win32_Processor returned no name"
    info["gpus"] = [
        {"name": g.get("Name"), "driver_version": g.get("DriverVersion")}
        for g in raw.get("gpus") or []
    ]
    for i, g in enumerate(info["gpus"]):
        for key in ("name", "driver_version"):
            if g[key] is None:
                unavailable[f"host.gpus.{i}.{key}"] = "Win32_VideoController returned no value"
    info["gpu_driver_version_note"] = (
        "Windows driver version (Win32_VideoController.DriverVersion), not the AMD Adrenalin "
        "package version"
    )
    return info, unavailable


def _manifest_assets() -> list[dict]:
    """Downloaded assets, then locally built models (`built:`, no URL; fetch_models skips them)."""
    raw = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    built = [{**b, "url": None} for b in raw.get("built") or []]
    return list(raw.get("assets") or []) + built


def _field(cfg: AppConfig, dotted: str) -> Path | None:
    obj: Any = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return Path(obj)


def model_files(cfg: AppConfig) -> Info:
    """The manifest entry behind every asset the config uses (sha256 of the downloaded file or
    archive, from models/manifest.yaml)."""
    unavailable: dict[str, str] = {}
    try:
        assets = _manifest_assets()
    except (OSError, yaml.YAMLError) as exc:
        return {"files": None}, {"model_files": f"cannot read {rel(MANIFEST)}: {exc!r}"}
    files = []
    for dotted in _ASSET_FIELDS:
        path = _field(cfg, dotted)
        if path is None:
            continue
        match = None
        for a in assets:
            dest = (REPO_ROOT / a["dest"]).resolve()
            if path.resolve() == dest or dest in path.resolve().parents:
                match = a
                break
        if match is None:
            unavailable[f"model_files.{dotted}"] = f"{rel(path)} is not in {rel(MANIFEST)}"
            continue
        files.append({
            "used_as": dotted,
            "path": rel(path),
            "asset": match["name"],
            "url": match["url"],
            "sha256": match.get("sha256") or None,
            "licence": match.get("licence"),
        })  # fmt: skip
    return {"files": files, "sha256_source": rel(MANIFEST)}, unavailable


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def llama_info(cfg: AppConfig, command: list[str] | None) -> Info:
    """llama.cpp release tag (from the manifest URL), `llama-server --version` output, the exact
    launch arguments and the GGUF's sha256 computed now (compared with the manifest)."""
    unavailable: dict[str, str] = {}
    info: dict[str, Any] = {"tag": None, "version_output": None, "launch_args": None,
                            "model_sha256": None, "model_sha256_matches_manifest": None}
    if command is None:
        unavailable["llama_cpp"] = "llama-server not started (deps_factory override, e.g. tests)"
        return info, unavailable
    info["launch_args"] = [rel(a) if Path(a).is_absolute() else a for a in command]
    manifest_sha = None
    files, _ = model_files(cfg)
    for f in files.get("files") or []:
        if f["used_as"] == "llm.server_binary":
            m = re.search(r"/download/(b\d+)/", f["url"])
            info["tag"] = m.group(1) if m else None
        if f["used_as"] == "llm.model_path":
            manifest_sha = f["sha256"]
    if info["tag"] is None:
        unavailable["llama_cpp.tag"] = "no llama.cpp release URL for the server binary in the manifest"
    try:
        info["version_output"] = _run([str(cfg.llm.server_binary), "--version"]).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        unavailable["llama_cpp.version_output"] = f"`llama-server --version` failed: {exc!r}"
    try:
        info["model_sha256"] = sha256_file(cfg.llm.model_path)
        if manifest_sha:
            info["model_sha256_matches_manifest"] = info["model_sha256"] == manifest_sha.lower()
        else:
            unavailable["llama_cpp.model_sha256_matches_manifest"] = "model not in the manifest"
    except OSError as exc:
        unavailable["llama_cpp.model_sha256"] = unavailable["llama_cpp.model_sha256_matches_manifest"] = (
            f"cannot read the model: {exc!r}"
        )
    return info, unavailable


def config_snapshot(cfg: AppConfig) -> dict[str, Any]:
    """The loaded config with paths relative to the repository."""

    def walk(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, str) and Path(v).is_absolute():
            return rel(v)
        return v

    return walk(cfg.model_dump(mode="json"))
