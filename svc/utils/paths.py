"""Repository paths, overridable with environment variables for containers and clusters."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

BTP_ROOT = Path(os.environ.get("SVC_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = BTP_ROOT / "configs"
DATA_DIR = Path(os.environ.get("SVC_DATA", BTP_ROOT / "data"))
MENAGERIE_DIR = Path(os.environ.get("SVC_MENAGERIE", BTP_ROOT / "third_party" / "mujoco_menagerie"))


def resolve_mjcf(path: str) -> Path:
    """Absolute paths pass through; relative ones are looked up in MuJoCo Menagerie."""
    p = Path(path)
    return p if p.is_absolute() else MENAGERIE_DIR / p


def git_hash() -> str:
    try:
        out = subprocess.run(["git", "-C", str(BTP_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", str(BTP_ROOT), "status", "--porcelain", "--", "svc"],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"
