"""Load data/models.json, data/gpus.json and data/context_limits.json."""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name: str, key: str, data_dir: Path) -> dict:
    records = json.loads((data_dir / name).read_text(encoding="utf-8"))
    return {record[key]: record for record in records}


def load_models(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    models = _load("models.json", "repo_id", data_dir)
    for repo_id, card in _load("context_limits.json", "repo_id", data_dir).items():
        if repo_id in models:
            models[repo_id]["card_context"] = card
    return models


def load_gpus(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    return _load("gpus.json", "id", data_dir)
