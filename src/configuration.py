"""
Centralized experimental configuration loading for the
adaptive credit card fraud detection system.
"""

import json

from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]

CONFIG_PATH = (
    PROJECT_DIR
    / "config"
    / "experiment_config.json"
)


def load_config(config_path=CONFIG_PATH):

    config_path = Path(config_path)

    with config_path.open("r", encoding="utf-8") as file:

        config = json.load(file)

    return config