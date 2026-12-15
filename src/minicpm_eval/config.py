"""Load test settings from a TOML file."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "engine.toml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    with open(path, "rb") as f:
        config = tomllib.load(f)
    for key in ("server", "model", "voice"):
        config["engine"][key] = str(Path(config["engine"][key]).expanduser())
    return config
