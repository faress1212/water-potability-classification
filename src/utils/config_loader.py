"""
Utility for loading the project's YAML configuration file.
"""

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    """
    Load the YAML configuration file.

    Args:
        config_path (str | Path): Path to the config.yaml file.

    Returns:
        dict: Parsed configuration.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    return config


def resolve_path(relative_path: str | Path) -> Path:
    """
    Resolve a path defined in config.yaml relative to the project root.

    Args:
        relative_path (str | Path): Path relative to the project root.

    Returns:
        Path: Absolute path.
    """
    return PROJECT_ROOT / relative_path
