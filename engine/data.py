"""Load data/models.json, data/gpus.json and data/context_limits.json."""

import json
from pathlib import Path

from .formats import GGUF_QUANT_TO_FORMAT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load(name: str, key: str, data_dir: Path) -> dict:
    records = json.loads((data_dir / name).read_text(encoding="utf-8"))
    return {record[key]: record for record in records}


def load_models(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    models = _load("models.json", "repo_id", data_dir)
    for repo_id, card in _load("context_limits.json", "repo_id", data_dir).items():
        if repo_id in models:
            models[repo_id]["card_context"] = card
    merge_gguf_files(models, data_dir)
    return models


def merge_gguf_files(models: dict[str, dict], data_dir: Path) -> None:
    """Add `gguf_files` ({format id: real file}) to the records that have a GGUF repository."""
    path = data_dir / "gguf_files.json"
    if not path.exists():
        return
    for entry in json.loads(path.read_text(encoding="utf-8")):
        model = models.get(entry["repo_id"])
        if model is None:
            continue
        files = {}
        # The same quantization can appear twice (a plain file and a variant such as an "unsloth
        # dynamic" one): the plainest name wins, so the choice does not depend on file order.
        for f in sorted(entry["files"], key=lambda f: (len(f["file"]), f["file"])):
            format_id = GGUF_QUANT_TO_FORMAT.get(f["quant"])
            if format_id and format_id not in files:
                files[format_id] = {
                    "quant": f["quant"], "file": f["file"], "bytes": f["bytes"], "shards": f["shards"],
                    "repo": entry["gguf_repo"], "selected_by": entry["selected_by"],
                    "url": f"https://huggingface.co/{entry['gguf_repo']}/blob/main/{f['file']}",
                }
        if files:
            model["gguf_files"] = files


def load_gpus(data_dir: Path = DATA_DIR) -> dict[str, dict]:
    return _load("gpus.json", "id", data_dir)
