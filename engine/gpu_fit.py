"""Does a model fit on 1..N of a GPU under tensor parallelism?

All memory is in bytes; GPU memory and overhead are given in GiB (2^30).
    per-GPU weights + per-GPU KV + overhead <= memory_gib x 2^30 x usable_fraction
"""

from dataclasses import dataclass, replace

from .context import context_limits
from .memory import (
    SHARED_PARTS, kv_bytes, kv_elements, kv_head_counts, model_weight_bytes, part_bytes, part_share,
)
from .results import APPROXIMATE, Result, assumption, merge, unavailable
from .settings import GIB, Settings

FITS = "fits"
DOES_NOT_FIT = "does_not_fit"
UNAVAILABLE = "unavailable"

SHARED_NOTE = assumption(
    "MLA latent cache (and any indexer keys) is not split by tensor parallelism: "
    "each GPU holds the full cache."
)


@dataclass(frozen=True)
class CountFit:
    count: int
    valid: bool
    reason: str | None = None
    weights: float | None = None
    kv: float | None = None
    overhead: float | None = None
    used: float | None = None
    budget: float | None = None
    headroom: float | None = None
    fits: bool = False


@dataclass(frozen=True)
class FitReport:
    status: str                 # FITS, DOES_NOT_FIT or UNAVAILABLE
    message: str
    count: int | None = None    # smallest valid count that fits
    per_count: tuple[CountFit, ...] = ()
    exactness: str | None = None
    warnings: tuple[str, ...] = ()

    def at(self, count: int) -> CountFit | None:
        return next((c for c in self.per_count if c.count == count), None)


def usable_budget(gpu: dict, settings: Settings) -> Result:
    fraction = settings.usable_fraction
    if fraction is None:
        fraction = gpu.get("usable_fraction")
    if fraction is None:
        return unavailable(f"usable_fraction for {gpu['id']} is not confirmed (null)")
    return Result(gpu["memory_gib"] * GIB * fraction, APPROXIMATE)


def tensor_parallel_problem(model: dict, count: int) -> str | None:
    """Why `count` GPUs cannot be used, or None if they can."""
    heads, kv_heads = model.get("num_attention_heads"), model.get("num_kv_heads")
    if count == 1:
        return None
    if not heads or not kv_heads:
        return "head counts unknown"
    if heads % count:
        return f"{heads} attention heads are not divisible by {count}"
    for kv_heads in sorted(kv_head_counts(model)):
        if kv_heads % count and count % kv_heads:
            return (f"{kv_heads} KV heads can be neither split across nor "
                    f"replicated over {count} GPUs")
    return None


def _inputs(model: dict, settings: Settings, gpu: dict):
    """(budget, weights, kv elements) or the reason the fit is unavailable."""
    budget = usable_budget(gpu, settings)
    if not budget.available:
        return None, budget.reason
    weights = model_weight_bytes(model, settings.fmt, settings.include_mtp)
    if not weights.available:
        return None, weights.reason
    elements = kv_elements(model, settings.context_tokens)
    if not elements.available:
        return None, elements.reason
    return (budget, weights, elements), None


def _kv_per_gpu(model: dict, settings: Settings, elements, count: int) -> float:
    total = 0.0
    for part in elements.parts:
        total += part_bytes(part, settings.batch, settings.kv_bits) * part_share(model, part, count)
    return total


def _count_fit(model, settings, budget, weights, elements, count) -> CountFit:
    problem = tensor_parallel_problem(model, count)
    if problem:
        return CountFit(count, False, problem)
    per_weights = weights.value / count
    per_kv = _kv_per_gpu(model, settings, elements, count)
    overhead = settings.overhead_gib_per_gpu * GIB
    used = per_weights + per_kv + overhead
    return CountFit(
        count, True, None, per_weights, per_kv, overhead, used,
        budget.value, budget.value - used, used <= budget.value,
    )


def fit(model: dict, settings: Settings, gpu: dict) -> FitReport:
    inputs, reason = _inputs(model, settings, gpu)
    if inputs is None:
        return FitReport(UNAVAILABLE, reason)
    budget, weights, elements = inputs

    per_count = tuple(
        _count_fit(model, settings, budget, weights, elements, t)
        for t in gpu["allowed_counts"]
    )
    kv = kv_bytes(elements, settings.batch, settings.kv_bits)
    warnings = list(merge(weights.warnings, kv.warnings))
    if any(p.name in SHARED_PARTS for p in elements.parts):
        warnings.append(SHARED_NOTE)
    if max(gpu["allowed_counts"]) > 1:
        warnings.append(assumption("Per-GPU weights are total / count; replicated embeddings and norms are ignored."))
    warnings.append(assumption(f"Runtime overhead of {settings.overhead_gib_per_gpu:g} GiB per GPU is approximate."))

    best = next((c.count for c in per_count if c.fits), None)
    if best is not None:
        status, message = FITS, f"fits on {best} x {gpu['name']}"
    elif gpu["allowed_counts"] == [1, 2]:
        status, message = DOES_NOT_FIT, "does not fit on 2 GPUs"
    elif gpu["multi_gpu"]:
        status, message = DOES_NOT_FIT, f"does not fit on one node of {max(gpu['allowed_counts'])}"
    else:
        status, message = DOES_NOT_FIT, "does not fit"
    return FitReport(status, message, best, per_count, APPROXIMATE, merge(warnings))


@dataclass(frozen=True)
class MaxContext(Result):
    """value is capped at `limit`, the highest context the model can be set to.

    lower_value is the same figure capped at a lower limit below `limit`, if any.
    lower_kind says what that limit is:
      "default"  max_position_embeddings, where a model card says going past it
                 needs setup (Qwen3 and YaRN)
      "pre-YaRN length" / "pre-scaling length"
                 the original length, where config rope_scaling already extends it
    """

    limit: int | None = None
    lower_limit: int | None = None
    lower_value: int | None = None
    lower_kind: str | None = None


def _no_context(reason: str) -> MaxContext:
    return MaxContext(None, None, (), reason)


def max_context(model: dict, settings: Settings, gpu: dict, count: int) -> MaxContext:
    """Largest context that fits on `count` GPUs, up to the model's highest limit."""
    limits = context_limits(model)
    limit = limits.ceiling
    if not limit:
        return _no_context("max_position_embeddings unknown")
    if count not in gpu["allowed_counts"]:
        return _no_context(f"{count} is not an allowed count for {gpu['id']}")
    inputs, reason = _inputs(model, replace(settings, context_tokens=0), gpu)
    if inputs is None:
        return _no_context(reason)
    budget, weights, _ = inputs

    def fits(tokens: int) -> CountFit:
        return _count_fit(model, settings, budget, weights, kv_elements(model, tokens), count)

    empty = fits(0)
    if not empty.valid:
        return _no_context(empty.reason)
    if not empty.fits:
        return _no_context("weights and overhead alone exceed the usable budget")

    # Binary search: capped layers make KV size nonlinear in the context.
    low, high = 0, limit
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle).fits:
            low = middle
        else:
            high = middle - 1

    warnings = [assumption(f"Capped at the model's limit of {limit:,}.")] if low == limit else []
    warnings += list(kv_elements(model, low).warnings)
    lower, kind = limits.native, limits.native_label
    if model.get("card_context"):
        lower, kind = limits.declared, "default"
    if not lower or lower >= limit:
        lower = kind = None
    return MaxContext(
        low, APPROXIMATE, merge(warnings), limit=limit, lower_limit=lower,
        lower_value=None if lower is None else min(low, lower), lower_kind=kind,
    )
