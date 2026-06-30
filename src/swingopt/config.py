from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "default.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    for key in ("model_dir", "calendar_file", "reports_dir", "evolution_dir"):
        rel = cfg["paths"][key]
        cfg["paths"][key] = str((ROOT / rel).resolve())
    return cfg
