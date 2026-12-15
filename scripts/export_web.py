"""Write the data the page reads, so the site needs no server: python -m scripts.export_web

    web/data/index.json              one compact entry per model: what search and the filters need
    web/data/models/<repo id>.json   the model's full record (what the engine reads)
    web/data/gpus.json               the GPU list

The records are the ones engine.data.load_models returns: data/models.json with the model-card
context limits (data/context_limits.json) and the real GGUF files (data/gguf_files.json) merged
in. Nothing is computed here that the engine computes: context limits and the native weight
format are worked out in the browser by the JavaScript engine, from the record.

--check writes nothing and exits 1 if the files on disk differ from what would be written.
"""

import argparse
import json
import sys
from pathlib import Path

from engine.data import DATA_DIR, load_gpus, load_models
from engine.formats import native_format

WEB_DATA = Path(__file__).resolve().parent.parent / "web" / "data"
HYBRID_LAYERS = ("linear_or_recurrent", "full_with_state")


def dumps(value) -> bytes:
    """Compact, stable JSON as bytes (so line endings do not depend on the platform)."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("utf-8")


def index_entry(model: dict) -> dict:
    """What the search and the filters read without opening the model's own file."""
    layers = model.get("attention_layers") or []
    return {
        "repo_id": model["repo_id"],
        "model_type": model["model_type"],
        "downloads": model["downloads"],
        "param_count": model["param_count"],
        "param_count_reliable": model["param_count_reliable"],
        "max_position_embeddings": model["max_position_embeddings"],
        "native_format": native_format(model),
        "quant_method": model["quant_method"],
        "active_params": model["active_params"],
        "active_params_estimated": model["active_params_estimated"],
        "is_moe": model["moe"] is not None,
        "is_hybrid": any(layer["type"] in HYBRID_LAYERS for layer in layers),
        "multimodal": bool(model["multimodal"]),
        "has_gguf": bool(model.get("gguf_files")),
    }


def build(data_dir: Path = DATA_DIR) -> dict[str, bytes]:
    """Every file to write, by its path under web/data."""
    models = load_models(data_dir)
    files: dict[str, bytes] = {}
    seen: dict[str, str] = {}
    for repo_id, model in models.items():
        path = f"models/{repo_id}.json"
        clash = seen.setdefault(path.lower(), repo_id)
        if clash != repo_id:
            raise SystemExit(f"{repo_id!r} and {clash!r} would share a file name on a case-insensitive disk")
        files[path] = dumps(model)
    entries = sorted(
        (index_entry(m) for m in models.values()), key=lambda e: (-(e["downloads"] or 0), e["repo_id"])
    )
    files["index.json"] = dumps({"count": len(entries), "models": entries})
    files["gpus.json"] = dumps({"gpus": list(load_gpus(data_dir).values())})
    return files


def existing(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*.json")} if root.exists() else set()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.export_web")
    parser.add_argument("--check", action="store_true", help="write nothing; fail if web/data is out of date")
    args = parser.parse_args(argv)

    files = build()
    stale = sorted(existing(WEB_DATA) - set(files))
    changed = sorted(p for p, data in files.items() if not (WEB_DATA / p).exists() or (WEB_DATA / p).read_bytes() != data)
    if args.check:
        if changed or stale:
            print(f"web/data is out of date: {len(changed)} files differ, {len(stale)} are stale. "
                  "Run: python -m scripts.export_web")
            return 1
        print(f"web/data is up to date ({len(files)} files)")
        return 0
    for path in changed:
        target = WEB_DATA / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(files[path])
    for path in stale:
        (WEB_DATA / path).unlink()
    print(f"wrote {len(changed)} of {len(files)} files, removed {len(stale)} stale ones, in {WEB_DATA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
