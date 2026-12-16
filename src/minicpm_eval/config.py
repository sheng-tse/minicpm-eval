"""Load test settings from a TOML file."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "engine.toml"


def load_config(path: Path = DEFAULT_CONFIG, fixes: bool = False) -> dict:
    """Read the settings. `fixes` also applies the ones in its [fixes] section."""
    with open(path, "rb") as f:
        config = tomllib.load(f)
    for section, values in config.pop("fixes").items():
        if fixes:
            config[section] |= values
    for key in ("server", "model", "voice"):
        config["engine"][key] = str(Path(config["engine"][key]).expanduser())
    return config
