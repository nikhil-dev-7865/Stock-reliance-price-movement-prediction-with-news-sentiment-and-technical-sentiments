"""Load configs/config.yaml and resolve paths relative to the project root."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path_of(cfg: dict, key: str, make_parent: bool = False) -> Path:
    """Absolute path of an entry in cfg['paths'] (created folders when make_parent)."""
    p = ROOT / cfg["paths"][key]
    if make_parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p
