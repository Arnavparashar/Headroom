"""No-download check of our weight formats against real GGUF files.

For each GGUF repository the Hugging Face API gives, without downloading anything:
  * the size in bytes of every .gguf file (files_metadata), and
  * the parameter count of the GGUF itself (model_info.gguf.total).

observed bits per weight = file bytes * 8 / gguf.total
predicted bytes          = gguf.total * our bits per weight / 8   (our format table, engine/formats.py)

A GGUF file also holds a header, the tokenizer and some tensors at higher precision, so an
exact format can read a little above its block size. Files whose type is not in our format
table (Q2_K, Q3_K_*, IQ*, Q5_0) are recorded with their observed bits per weight and nothing to compare.

    python -m validation.weights          # writes the "weights" section of data/validation.json
"""

import json
import re
from datetime import date
from pathlib import Path

from engine.formats import FORMATS

ROOT = Path(__file__).resolve().parent.parent
VALIDATION_PATH = ROOT / "data" / "validation.json"
MODELS_PATH = ROOT / "data" / "models.json"

# GGUF repository -> the record in our model list it corresponds to (None: not in our list).
REPOS = {
    "Qwen/Qwen3-4B-GGUF": "Qwen/Qwen3-4B",
    "ggml-org/gemma-3-4b-it-GGUF": None,   # google/gemma-3-4b-it is gated, so it is not in models.json
    "ggml-org/Qwen3.5-4B-GGUF": "Qwen/Qwen3.5-4B",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    "mmnga/Moonlight-16B-A3B-Instruct-gguf": "moonshotai/Moonlight-16B-A3B-Instruct",
}

# GGUF file-name suffix (lower-cased) -> our format id.
SUFFIX_TO_FORMAT = {
    "f32": "FP32", "f16": "FP16", "bf16": "BF16",
    "q8_0": "Q8_0", "q6_k": "Q6_K", "q5_k_m": "Q5_K_M", "q4_k_m": "Q4_K_M", "q4_0": "Q4_0",
}


def quant_of(filename: str) -> str | None:
    """'Qwen3-4B-Q4_K_M.gguf' -> 'q4_k_m'; None for files that are not weights (mmproj, mtp)."""
    name = filename.rsplit("/", 1)[-1]
    if not name.endswith(".gguf") or name.startswith(("mmproj", "mtp")):
        return None
    match = re.search(r"[-.]((?:i?q\d[\w]*)|f32|f16|bf16)\.gguf$", name, flags=re.IGNORECASE)
    return match.group(1).lower() if match else None


def observed_bits(file_bytes: int, params: int) -> float:
    return file_bytes * 8 / params


def compare(file_bytes: int, params: int, format_id: str | None) -> dict:
    """One file against our format table."""
    row = {"observed_bits_per_weight": round(observed_bits(file_bytes, params), 4)}
    if format_id is None:
        row.update(our_format=None, our_bits_per_weight=None, predicted_bytes=None, error_percent=None)
        return row
    fmt = FORMATS[format_id]
    predicted = params * fmt.bpw / 8
    row.update(
        our_format=format_id,
        our_label=fmt.label,
        our_bits_per_weight=round(fmt.bpw, 4),
        predicted_bytes=round(predicted),
        error_percent=round((predicted - file_bytes) / file_bytes * 100, 2),   # negative: we predict less than the file
    )
    return row


def check_repo(info, our_record: dict | None) -> dict:
    params = info.gguf["total"]
    siblings = {s.rfilename: s.size for s in info.siblings if s.rfilename.endswith(".gguf")}
    files = []
    for name, size in sorted(siblings.items(), key=lambda kv: kv[1]):
        quant = quant_of(name)
        if quant is None:
            continue
        files.append({"file": name, "bytes": size, "quant": quant, **compare(size, params, SUFFIX_TO_FORMAT.get(quant))})
    entry = {
        "gguf_repo": info.id,
        "gguf_architecture": info.gguf.get("architecture"),
        "gguf_parameters": params,
        "other_gguf_files": {n: s for n, s in siblings.items() if quant_of(n) is None},
        "files": files,
    }
    if our_record is None:
        entry["our_record"] = None
        entry["parameter_note"] = "Not in our model list, so there is no parameter count of ours to compare."
    else:
        mtp = our_record.get("mtp_params") or 0
        entry["our_record"] = our_record["repo_id"]
        entry["our_parameters"] = our_record["param_count"]
        entry["our_parameters_minus_mtp"] = our_record["param_count"] - mtp
        entry["parameter_difference_vs_gguf"] = our_record["param_count"] - mtp - params
        entry["parameter_note"] = (
            "Our count covers the whole checkpoint (vision or audio encoders included, "
            "MTP weights taken off here); the GGUF holds the text model only, "
            "with the encoder and MTP in separate files (see other_gguf_files)."
        )
    return entry


def run() -> dict:
    from huggingface_hub import HfApi

    api = HfApi()   # public repositories, no token needed
    ours = {r["repo_id"]: r for r in json.loads(MODELS_PATH.read_text(encoding="utf-8"))}
    return {repo: check_repo(api.model_info(repo, files_metadata=True), ours.get(mine) if mine else None)
            for repo, mine in REPOS.items()}


def main() -> None:
    results = run()
    existing = json.loads(VALIDATION_PATH.read_text(encoding="utf-8")) if VALIDATION_PATH.exists() else {}
    existing.update(
        generated=date.today().isoformat(),
        method_weights=(
            "GGUF file sizes and gguf.total from the Hugging Face API (no download). "
            "bits per weight = bytes * 8 / gguf.total; compared with engine/formats.py."
        ),
        weights=results,
    )
    VALIDATION_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for repo, entry in results.items():
        print(f"\n{repo}  ({entry['gguf_parameters']:,} GGUF parameters; ours {entry.get('our_parameters', 'n/a')})")
        for f in entry["files"]:
            ours_bits = f["our_bits_per_weight"]
            err = f"{f['error_percent']:+.2f}%" if f["error_percent"] is not None else "-"
            print(f"  {f['quant']:8} observed {f['observed_bits_per_weight']:7.4f} bpw | ours {ours_bits if ours_bits else 'not in table':>13} | error {err}")


if __name__ == "__main__":
    main()
