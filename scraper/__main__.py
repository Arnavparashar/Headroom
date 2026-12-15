"""python -m scraper --top-n <N> [--include repo1,repo2] [--refresh]"""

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


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scraper")
    parser.add_argument("--top-n", type=positive_int, required=True,
                        help="number of most-downloaded text-generation models")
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

    target = DATA_DIR / "models.json"
    partial = target.with_name(target.name + ".tmp")
    partial.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    partial.replace(target)

    counts = Counter(r["status"] for r in records)
    print(f"\nWrote {len(records)} records to {target}")
    for status, count in counts.most_common():
        print(f"  {status}: {count}")


if __name__ == "__main__":
    main()
