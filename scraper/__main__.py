"""python -m scraper --top-n <N> [--include repo1,repo2] [--refresh]

Takes the N most-downloaded text-generation models plus any --include repos, builds a
record for each, and keeps only the usable ones in data/models.json: status "ok" with a
reliable parameter count. Every other repository is listed with its reason in
data/dropped.json, so fewer than N models end up in the list.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

# Read HF_TOKEN from the project's .env; a variable already set in the shell wins.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from .build import build_record  # noqa: E402  (env vars must be set first)
from .hub import Hub  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def drop_reason(record: dict) -> str | None:
    """Why a record is not usable in the calculator, or None if it is."""
    if record["status"] != "ok":
        return f"{record['status']}: {record['status_reason']}"
    if record["param_count"] is None:
        return f"weights unavailable: {record['param_count_reason']}"
    if record["param_count_reliable"] is not True:
        return f"weights unavailable: parameter count not reliable: {record['param_count_reason']}"
    return None


def write_json(target: Path, data) -> None:
    partial = target.with_name(target.name + ".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    partial.replace(target)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scraper")
    parser.add_argument("--top-n", type=positive_int, required=True,
                        help="number of most-downloaded text-generation models to look at; "
                             "the unusable ones are dropped, so fewer end up in the list")
    parser.add_argument("--include", default="", help="extra repo ids, comma separated")
    parser.add_argument("--refresh", action="store_true", help="re-download cached configs")
    args = parser.parse_args(argv)

    hub = Hub(os.environ.get("HF_TOKEN"))
    wanted = {m.id: m.downloads for m in hub.top_models(args.top_n)}
    for repo_id in filter(None, (r.strip() for r in args.include.split(","))):
        wanted.setdefault(repo_id, None)

    records = []
    for number, (repo_id, downloads) in enumerate(wanted.items(), 1):
        record = build_record(hub, repo_id, downloads, DATA_DIR / "raw", args.refresh)
        records.append(record)
        print(f"[{number}/{len(wanted)}] {record['status']:<24} {repo_id}", flush=True)

    kept, dropped = [], []
    for record in records:
        reason = drop_reason(record)
        if reason is None:
            kept.append(record)
        else:
            dropped.append({
                "repo_id": record["repo_id"],
                "downloads": record["downloads"],
                "model_type": record["model_type"],
                "status": record["status"],
                "reason": reason,
            })

    write_json(DATA_DIR / "models.json", kept)
    write_json(DATA_DIR / "dropped.json", dropped)

    print(f"\nLooked at {len(records)} repositories; kept {len(kept)} in {DATA_DIR / 'models.json'}")
    print(f"Dropped {len(dropped)}, listed with reasons in {DATA_DIR / 'dropped.json'}:")
    for status, count in Counter(d["status"] for d in dropped).most_common():
        print(f"  {'ok but weights unavailable' if status == 'ok' else status}: {count}")


if __name__ == "__main__":
    main()
