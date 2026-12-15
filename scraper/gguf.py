"""Real GGUF file sizes, from the Hugging Face API only (nothing is downloaded).

For each model in data/models.json this finds one GGUF repository that declares itself a
quantization of that model, reads the size of every quantization file in it, and writes
data/gguf_files.json. The calculator then uses the real file size for a GGUF weight format
when a file exists, and the format table's bits per weight (a "lower estimate") when not.

    python -m scraper.gguf [--workers N] [--only repo1,repo2]

--only looks up just those models and merges the result into the existing data/gguf_files.json.

Which repository: the model's own organisation first (Qwen/Qwen3-4B-GGUF for Qwen/Qwen3-4B),
then ggml-org, then the most downloaded. A candidate must be named after the model (the
repository name minus "GGUF" must end with the model's name, so "-Tool" or "-i1" variants and
fine-tunes are not taken for it), and, where the GGUF reports its parameter count, that count
must be 0.6 to 1.1 times ours: it guards against a mislabelled repository, and leaves room for the
vision encoders and MTP weights that a GGUF keeps in separate files.
"""

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path

from engine.formats import FORMATS, GGUF_QUANT_TO_FORMAT

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RATIO_RANGE = (0.6, 1.1)
TRIED_PER_MODEL = 3

# Files in a GGUF repository that are not the model's text weights: vision/audio encoders,
# speculative-decoding drafts and heads, adapters.
AUXILIARY = re.compile(r"mmproj|mtp|eagle|dflash|draft|lora|vocab|imatrix", re.IGNORECASE)
# A real file's bits per weight must lie within this range of the format's table figure
# (measured files were up to 1.18 times it); a file outside it is not this model's weights.
PLAUSIBLE = (0.85, 1.35)

QUANT = re.compile(r"[-.]((?:i?q\d[\w]*)|f32|f16|bf16)$", re.IGNORECASE)
SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")


def quant_of(filename: str) -> str | None:
    """'dir/Qwen3-4B-Q4_K_M.gguf' -> 'q4_k_m'; None for files that are not the weights (mmproj, mtp)."""
    name = filename.rsplit("/", 1)[-1]
    if not name.endswith(".gguf") or AUXILIARY.search(name):
        return None
    stem = SHARD.sub("", name[: -len(".gguf")])
    match = QUANT.search(stem)
    return match.group(1).lower() if match else None


def plausible(quant: str, size: int, parameters: int | None) -> bool:
    """False when a listed format's file is far from its table bits per weight."""
    format_id = GGUF_QUANT_TO_FORMAT.get(quant)
    if format_id is None or not parameters:
        return True
    ratio = size * 8 / parameters / FORMATS[format_id].bpw
    return PLAUSIBLE[0] <= ratio <= PLAUSIBLE[1]


def quant_files(siblings, parameters: int | None = None) -> list[dict]:
    """One entry per quantization: sharded files are summed, incomplete sets and implausible sizes are skipped."""
    groups: dict[tuple, list] = defaultdict(list)
    for s in siblings:
        quant = quant_of(s.rfilename)
        if quant is not None and s.size is not None:
            directory, _, name = s.rfilename.rpartition("/")
            groups[(directory, SHARD.sub("", name[: -len(".gguf")]), quant)].append(s)
    files = []
    for (_, _, quant), parts in groups.items():
        parts.sort(key=lambda s: s.rfilename)
        match = SHARD.search(parts[0].rfilename[: -len(".gguf")])
        expected = int(match.group(2)) if match else 1
        if len(parts) != expected:
            continue   # an incomplete set of shards
        if not plausible(quant, sum(p.size for p in parts), parameters):
            continue
        files.append({"quant": quant, "file": parts[0].rfilename, "bytes": sum(p.size for p in parts),
                      "shards": expected})
    return sorted(files, key=lambda f: f["bytes"])


def compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def is_named_after(candidate_id: str, model_id: str) -> bool:
    name = compact(candidate_id.split("/", 1)[1])
    name = name[: -len("gguf")] if name.endswith("gguf") else name
    return name.endswith(compact(model_id.split("/", 1)[1]))


def tier(candidate_id: str, model_id: str) -> tuple[int, str]:
    author = candidate_id.split("/", 1)[0].lower()
    if author == model_id.split("/", 1)[0].lower():
        return 0, "lab"
    if author == "ggml-org":
        return 1, "ggml-org"
    return 2, "most downloaded"


def ranked(candidates, model_id: str) -> list[tuple[str, str]]:
    """(repo id, why chosen) in the order they are tried."""
    named = [c for c in candidates if c.id != model_id and is_named_after(c.id, model_id)]
    named.sort(key=lambda c: (tier(c.id, model_id)[0], -(c.downloads or 0)))
    return [(c.id, tier(c.id, model_id)[1]) for c in named[:TRIED_PER_MODEL]]


def entry_for(hub, record: dict) -> tuple[dict | None, str]:
    """(entry, note). The entry is None when no usable GGUF repository exists."""
    model_id = record["repo_id"]
    order = ranked(hub.gguf_candidates(model_id), model_id)
    if not order:
        return None, "no GGUF repository named after it"
    notes = []
    for repo, why in order:
        info = hub.gguf_info(repo)
        total = (getattr(info, "gguf", None) or {}).get("total")
        files = quant_files(info.siblings, total)
        if not files:
            notes.append(f"{repo}: no complete quantization files")
            continue
        ratio = round(total / record["param_count"], 4) if total and record.get("param_count") else None
        if ratio is not None and not RATIO_RANGE[0] <= ratio <= RATIO_RANGE[1]:
            notes.append(f"{repo}: {total:,} GGUF parameters against {record['param_count']:,} (ratio {ratio})")
            continue
        return {
            "repo_id": model_id, "gguf_repo": repo, "selected_by": why,
            "gguf_parameters": total, "parameter_ratio": ratio,
            "retrieved": date.today().isoformat(), "files": files,
        }, why
    return None, "; ".join(notes)


def run(hub, records: list[dict], workers: int = 8) -> tuple[list[dict], dict[str, str]]:
    found, skipped = {}, {}
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(entry_for, hub, r): r["repo_id"] for r in records}
        for number, future in enumerate(as_completed(futures), 1):
            repo_id = futures[future]
            try:
                entry, note = future.result()
            except Exception as error:   # one repository must not stop the run
                entry, note = None, f"{type(error).__name__}: {str(error)[:120]}"
            if entry:
                found[repo_id] = entry
            else:
                skipped[repo_id] = note
            if number % 50 == 0:
                print(f"[{number}/{len(records)}] {len(found)} with a GGUF repository", flush=True)
    order = {r["repo_id"]: i for i, r in enumerate(records)}
    return sorted(found.values(), key=lambda e: order[e["repo_id"]]), skipped


def main(argv: list[str] | None = None) -> None:
    from dotenv import load_dotenv

    load_dotenv(DATA_DIR.parent / ".env")
    from .hub import Hub

    parser = argparse.ArgumentParser(prog="python -m scraper.gguf")
    parser.add_argument("--workers", type=int, default=6, choices=range(1, 17), metavar="1-16")
    parser.add_argument("--only", default="", help="repo ids, comma separated: look up just these and merge")
    args = parser.parse_args(argv)
    records = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))
    target = DATA_DIR / "gguf_files.json"
    only = {r.strip() for r in args.only.split(",") if r.strip()}
    previous = []
    if only:
        records = [r for r in records if r["repo_id"] in only]
        previous = [e for e in json.loads(target.read_text(encoding="utf-8")) if e["repo_id"] not in only]
    entries, skipped = run(Hub(os.environ.get("HF_TOKEN")), records, args.workers)
    if only:
        order = {r["repo_id"]: i for i, r in enumerate(
            json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8")))}
        entries = sorted([*previous, *entries], key=lambda e: order.get(e["repo_id"], len(order)))
    partial = target.with_name(target.name + ".tmp")
    partial.write_text(json.dumps(entries, indent=1) + "\n", encoding="utf-8")
    partial.replace(target)
    print(f"{len(entries)} models in the file; of the {len(records)} looked up, {len(skipped)} have no GGUF repository.")
    by = defaultdict(int)
    for e in entries:
        by[e["selected_by"]] += 1
    print("chosen by:", dict(by))


if __name__ == "__main__":
    main()
