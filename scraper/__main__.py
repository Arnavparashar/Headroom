"""python -m scraper [--orgs data/orgs.txt] [--include repo1,repo2] [--refresh]

Lists every text-generation and image-text-to-text repository of each organisation in
data/orgs.txt (author = the organisation, whatever its downloads), adds the official repos in
data/include.txt and any --include repos, builds a record for each, and keeps only the usable
ones in data/models.json: status "ok" with a reliable parameter count. Every other repository
is listed with its reason in data/dropped.json.

    python -m scraper --recheck gated,falcon_h1

rebuilds only the dropped entries whose status or model type is listed (and any include.txt
repo not yet seen) and merges the results into the existing files: the quick way to pick up a
newly supported architecture or newly granted access. `--rebuild multimodal` rebuilds usable
records in place (repo ids, model types, "multimodal" or "all").
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

# Read HF_TOKEN from the project's .env; a variable already set in the shell wins.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from .build import build_record  # noqa: E402  (env vars must be set first)
from .exclude import exclusion_reason  # noqa: E402
from .hub import Hub  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Image-text-to-text is a model's task tag on the Hub when it also reads images (Qwen3.5,
# Gemma 4 and others); only the text model is modelled, with the multimodal warning.
PIPELINE_TAGS = ("text-generation", "image-text-to-text")


def read_orgs(path: Path) -> list[str]:
    """Organisation ids from a text file: one per line, blank lines and # comments skipped."""
    orgs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name and name not in orgs:
            orgs.append(name)
    return orgs


def read_include(path: Path) -> list[str]:
    """Official repos to always scrape (data/include.txt): one repo id per line, # comments."""
    if not path.exists():
        return []
    repos = []
    for line in path.read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip()
        if name and name not in repos:
            repos.append(name)
    return repos


def excluded_record(repo_id: str, downloads: int | None, reason: str) -> dict:
    """The dropped.json entry for a repository excluded by name (scraper/exclude.py)."""
    return {"repo_id": repo_id, "downloads": downloads, "model_type": None, "status": "excluded",
            "reason": f"excluded: {reason}"}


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


TRANSIENT = "metadata request failed"


def retry_failed(hub, workers: int, refresh: bool) -> None:
    """Rebuild only the repositories dropped for a failed metadata request, then merge."""
    kept = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))
    dropped = json.loads((DATA_DIR / "dropped.json").read_text(encoding="utf-8"))
    again = {d["repo_id"]: d["downloads"] for d in dropped if TRANSIENT in d["reason"]}
    print(f"Retrying {len(again)} repositories dropped for a failed metadata request", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(build_record, hub, repo, downloads, DATA_DIR / "raw", refresh): repo
                   for repo, downloads in again.items()}
        rebuilt = {futures[f]: f.result() for f in as_completed(futures)}
    still, recovered = [], 0
    for entry in dropped:
        record = rebuilt.get(entry["repo_id"])
        if record is None:
            still.append(entry)
            continue
        reason = drop_reason(record)
        if reason is None:
            kept.append(record)
            recovered += 1
        else:
            still.append({**entry, "model_type": record["model_type"], "status": record["status"], "reason": reason})
    write_json(DATA_DIR / "models.json", kept)
    write_json(DATA_DIR / "dropped.json", still)
    left = sum(TRANSIENT in d["reason"] for d in still)
    print(f"Recovered {recovered}; {left} still failed; kept {len(kept)}, dropped {len(still)}")


def recheck(hub, selectors: set[str], include: list[str], workers: int, refresh: bool) -> None:
    """Rebuild dropped entries whose status or model type is in `selectors`, plus include repos
    that are in neither file, and merge the results: new usable records are appended to
    models.json, and a dropped entry is updated in place."""
    kept = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))
    dropped = json.loads((DATA_DIR / "dropped.json").read_text(encoding="utf-8"))
    known = {r["repo_id"] for r in kept} | {d["repo_id"] for d in dropped}
    again = {d["repo_id"]: d["downloads"] for d in dropped
             if d["status"] in selectors or d["model_type"] in selectors}
    new = {repo: None for repo in include if repo not in known}
    print(f"Rebuilding {len(again)} dropped repositories and {len(new)} new ones", flush=True)
    todo = {**again, **new}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(build_record, hub, repo, downloads, DATA_DIR / "raw", refresh): repo
                   for repo, downloads in todo.items()}
        rebuilt = {}
        for number, future in enumerate(as_completed(futures), 1):
            rebuilt[futures[future]] = future.result()
            if number % 50 == 0:
                print(f"[{number}/{len(todo)}]", flush=True)
    still, gained = [], 0
    for entry in dropped:
        record = rebuilt.pop(entry["repo_id"], None)
        if record is None:
            still.append(entry)
            continue
        reason = drop_reason(record)
        if reason is None:
            kept.append(record)
            gained += 1
        else:
            still.append({**entry, "model_type": record["model_type"], "status": record["status"], "reason": reason})
    for repo, record in rebuilt.items():     # new repositories from include.txt
        reason = drop_reason(record)
        if reason is None:
            kept.append(record)
            gained += 1
        else:
            still.append({"repo_id": repo, "downloads": record["downloads"], "model_type": record["model_type"],
                          "status": record["status"], "reason": reason})
    write_json(DATA_DIR / "models.json", kept)
    write_json(DATA_DIR / "dropped.json", still)
    print(f"Gained {gained} usable models; kept {len(kept)}, dropped {len(still)}")


def rebuild(hub, selectors: set[str], workers: int, refresh: bool) -> None:
    """Rebuild usable records whose repo id, model type or the word "multimodal" is in `selectors`,
    in place. A rebuilt record that is no longer usable moves to data/dropped.json."""
    kept = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))
    dropped = json.loads((DATA_DIR / "dropped.json").read_text(encoding="utf-8"))
    # Repositories that a name rule now excludes leave both lists for an "excluded" entry.
    named = {e["repo_id"]: exclusion_reason(e["repo_id"]) for e in [*kept, *dropped]}
    named = {repo: reason for repo, reason in named.items() if reason}
    moved = [excluded_record(e["repo_id"], e["downloads"], named[e["repo_id"]])
             for e in [*kept, *dropped] if e["repo_id"] in named and e.get("status") != "excluded"]
    dropped = [e for e in dropped if e["repo_id"] not in named or e["status"] == "excluded"] + moved
    kept = [r for r in kept if r["repo_id"] not in named]
    chosen = {r["repo_id"]: r["downloads"] for r in kept
              if "all" in selectors or r["repo_id"] in selectors or r["model_type"] in selectors
              or r["text_model_type"] in selectors or ("multimodal" in selectors and r["multimodal"])}
    print(f"Rebuilding {len(chosen)} usable records", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(build_record, hub, repo, downloads, DATA_DIR / "raw", refresh): repo
                   for repo, downloads in chosen.items()}
        rebuilt = {}
        for number, future in enumerate(as_completed(futures), 1):
            rebuilt[futures[future]] = future.result()
            if number % 50 == 0:
                print(f"[{number}/{len(chosen)}]", flush=True)
    result, lost = [], 0
    for old in kept:
        record = rebuilt.get(old["repo_id"])
        if record is None:
            result.append(old)
            continue
        reason = drop_reason(record)
        if reason is None:
            result.append(record)
        else:
            lost += 1
            dropped.append({"repo_id": old["repo_id"], "downloads": record["downloads"],
                            "model_type": record["model_type"], "status": record["status"], "reason": reason})
    write_json(DATA_DIR / "models.json", result)
    write_json(DATA_DIR / "dropped.json", dropped)
    print(f"Rebuilt {len(chosen) - lost}; {lost} no longer usable; kept {len(result)}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m scraper")
    parser.add_argument("--orgs", type=Path, default=DATA_DIR / "orgs.txt",
                        help="file of organisation ids whose repos are all listed")
    parser.add_argument("--include", default="", help="extra repo ids, comma separated")
    parser.add_argument("--include-file", type=Path, default=DATA_DIR / "include.txt",
                        help="file of official repo ids that are always scraped (one per line)")
    parser.add_argument("--recheck", default="", metavar="STATUS_OR_TYPE,...",
                        help="only rebuild dropped entries with these statuses or model types "
                             "(for example gated,falcon_h1), and merge them into the existing files")
    parser.add_argument("--rebuild", default="", metavar="REPO_OR_TYPE,...",
                        help="rebuild usable records in place: repo ids, model types, or 'multimodal' "
                             "or 'all' (to pick up a changed rule such as the vision-encoder measurement)")
    parser.add_argument("--refresh", action="store_true", help="re-download cached configs")
    parser.add_argument("--retry-failed", action="store_true",
                        help="only retry repositories that data/dropped.json lists as 'metadata request "
                             "failed' (a transient Hub error), and merge the results into the existing files")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 33), metavar="1-32",
                        help="repositories processed at once (default 8)")
    args = parser.parse_args(argv)

    hub = Hub(os.environ.get("HF_TOKEN"))
    always = read_include(args.include_file)
    if args.retry_failed:
        return retry_failed(hub, args.workers, args.refresh)
    if args.rebuild:
        return rebuild(hub, {s.strip() for s in args.rebuild.split(",") if s.strip()}, args.workers, args.refresh)
    if args.recheck:
        selectors = {s.strip() for s in args.recheck.split(",") if s.strip()}
        return recheck(hub, selectors, always, args.workers, args.refresh)
    orgs = read_orgs(args.orgs)
    if not orgs:
        parser.error(f"{args.orgs} lists no organisations")
    wanted = {}
    for org in orgs:
        listed = hub.org_models(org, PIPELINE_TAGS)
        print(f"{org}: {len(listed)} repositories", flush=True)
        for model in listed:
            wanted.setdefault(model.id, model.downloads)
    for repo_id in [*always, *filter(None, (r.strip() for r in args.include.split(",")))]:
        wanted.setdefault(repo_id, None)

    # Repositories that are not text LLMs are dropped by name, before any network call.
    excluded = {}
    for repo_id in list(wanted):
        reason = exclusion_reason(repo_id)
        if reason is not None:
            excluded[repo_id] = excluded_record(repo_id, wanted.pop(repo_id), reason)

    # Each repository is independent and mostly waits on the network, so run several at a
    # time. The records are put back in listing order afterwards.
    built = {}
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(build_record, hub, repo_id, downloads, DATA_DIR / "raw", args.refresh): repo_id
            for repo_id, downloads in wanted.items()
        }
        for number, future in enumerate(as_completed(futures), 1):
            record = future.result()
            built[futures[future]] = record
            print(f"[{number}/{len(wanted)}] {record['status']:<24} {record['repo_id']}", flush=True)
    records = [built[repo_id] for repo_id in wanted]

    kept, dropped = [], list(excluded.values())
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

    print(f"\nLooked at {len(records) + len(excluded)} repositories ({len(excluded)} excluded by name); "
          f"kept {len(kept)} in {DATA_DIR / 'models.json'}")
    print(f"Dropped {len(dropped)}, listed with reasons in {DATA_DIR / 'dropped.json'}:")
    for status, count in Counter(d["status"] for d in dropped).most_common():
        print(f"  {'ok but weights unavailable' if status == 'ok' else status}: {count}")


if __name__ == "__main__":
    main()
