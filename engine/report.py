"""Print a breakdown: python -m engine.report [repo_id ...] [--gpu id]

Uses each model's published weight format, a 16-bit KV cache and batch 1.
"""

import argparse

from .context import context_limits
from .data import load_gpus, load_models
from .formats import native_format
from .gpu_fit import UNAVAILABLE, fit, max_context
from .memory import kv_bytes, kv_elements, model_weight_bytes, part_bytes
from .settings import GIB, Settings
from .speed import decode_ceiling

CONTEXTS = (4096, 32768, 131072)
DEFAULT_MODELS = ("Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V3", "deepseek-ai/DeepSeek-V3.2")


def gib(value: float) -> str:
    return f"{value / GIB:,.2f}"


def describe(model: dict, gpu: dict) -> None:
    format_id = native_format(model)
    print(f"\n{'=' * 78}\n{model['repo_id']} on {gpu['name']}")
    if format_id is None:
        print("  native weight format not determined from the record")
        return
    base = Settings(format_id=format_id)
    weights = model_weight_bytes(model, base.fmt, base.include_mtp)
    print(f"  weights ({format_id}, {weights.exactness}): "
          + (f"{weights.value:,.0f} bytes = {gib(weights.value)} GiB"
             if weights.available else f"unavailable: {weights.reason}"))

    limits = context_limits(model)
    text = f"  context limits: max_position_embeddings {limits.declared:,}"
    if limits.native:
        text += f", {limits.native_label} {limits.native:,}"
        if limits.extended:
            text += f", extended {limits.extended:,} ({limits.method})"
        text += f"\n    source: {limits.source}"
    print(text)

    notes = dict.fromkeys(weights.warnings)
    for context in CONTEXTS:
        settings = Settings(format_id=format_id, context_tokens=context)
        print(f"\n  -- context {context:,} tokens, KV 16-bit, batch 1 --")
        elements = kv_elements(model, context)
        total = kv_bytes(elements, settings.batch, settings.kv_bits)
        if not total.available:
            print(f"  KV: unavailable: {total.reason}")
            continue
        detail = ", ".join(
            f"{p.name} {gib(part_bytes(p, settings.batch, settings.kv_bits))}" for p in elements.parts
        )
        print(f"  KV total ({total.exactness}): {total.value:,.0f} bytes = {gib(total.value)} GiB [{detail}]")

        report = fit(model, settings, gpu)
        notes.update(dict.fromkeys(total.warnings + report.warnings))
        if report.status == UNAVAILABLE:
            print(f"  fit: unavailable: {report.message}")
            continue
        print(f"  fit ({report.exactness}): {report.message}")
        print(f"  {'GPUs':>4} {'weights':>9} {'KV':>8} {'overhead':>8} {'used':>9} {'budget':>7} {'headroom':>9}  per GPU, GiB")
        for c in report.per_count:
            if not c.valid:
                print(f"  {c.count:>4} invalid: {c.reason}")
                continue
            print(f"  {c.count:>4} {gib(c.weights):>9} {gib(c.kv):>8} {gib(c.overhead):>8} "
                  f"{gib(c.used):>9} {gib(c.budget):>7} {gib(c.headroom):>9}  {'fits' if c.fits else 'no'}")
        if report.count is None:
            print("  speed ceiling: not shown, the model does not fit")
            continue
        speed = decode_ceiling(model, settings, gpu, report.count)
        notes.update(dict.fromkeys(speed.warnings))
        print(f"  decode ceiling on {report.count} GPU(s) ({speed.exactness}): "
              + (f"{speed.value:,.1f} tokens/s" if speed.available else f"unavailable: {speed.reason}"))

    print("\n  max context that fits (approximate):")
    for count in gpu["allowed_counts"]:
        best = max_context(model, base, gpu, count)
        if not best.available:
            print(f"    {count} GPU(s): {best.reason}")
            continue
        def shown(value, limit):
            return f"{value:,}" + (" (at the limit)" if value == limit else "")
        if best.lower_limit:
            print(f"    {count} GPU(s): within {best.lower_kind} {best.lower_limit:,}: "
                  f"{shown(best.lower_value, best.lower_limit)} | up to {best.limit:,}: "
                  f"{shown(best.value, best.limit)}")
        else:
            print(f"    {count} GPU(s): {shown(best.value, best.limit)}")
    print("\n  notes:")
    for note in notes:
        print(f"    - {note}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m engine.report")
    parser.add_argument("models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--gpu", default="h100-80gb-sxm")
    args = parser.parse_args(argv)
    models, gpus = load_models(), load_gpus()
    gpu = gpus[args.gpu]
    for repo_id in args.models:
        if repo_id in models:
            describe(models[repo_id], gpu)
        else:
            print(f"\n{repo_id}: not in data/models.json (add it with: python -m scraper --include {repo_id} --top-n N)")


if __name__ == "__main__":
    main()
