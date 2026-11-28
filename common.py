"""Shared helpers: output folders that are never overwritten by accident, and run manifests."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def prepare_outdir(path: str | Path, overwrite: bool = False) -> Path:
    """Create the output folder. Refuse to write into a folder that already holds results."""
    out = Path(path)
    if out.exists() and any(out.iterdir()) and not overwrite:
        raise FileExistsError(f"{out} already holds results. Use a new --outdir, or pass --overwrite.")
    out.mkdir(parents=True, exist_ok=True)
    return out


def git_commit() -> str | None:
    """Current Git commit, with '-dirty' if there are uncommitted changes; None outside a repository."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                               check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def versions() -> dict:
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in ("numpy", "scipy", "torch", "matplotlib"):
        try:
            mod = __import__(name)
            v[name] = mod.__version__
        except ImportError:
            v[name] = None
    try:
        import torch
        v["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return v


def write_manifest(outdir: Path, settings: dict) -> None:
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "settings": settings,
        "versions": versions(),
        "git_commit": git_commit(),
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2))
