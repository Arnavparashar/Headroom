"""Decode speed CEILING. It is an upper bound, never a prediction.

Under tensor parallelism over `count` GPUs, each GPU reads:
    per-GPU bytes = active_params x bpw / 8 / count + its share of the KV cache
    step time     = per-GPU bytes / per-GPU bandwidth
    tokens/s      = B / step time          (all B sequences together)

The KV share is the GPU's KV heads for normal attention, and the whole cache for
MLA, which is not split. With DeepSeek Sparse Attention one step reads:
    latent cache  min(context, index_topk) tokens
    indexer keys  all context tokens
Memory still stores all context tokens for both.

Bandwidth is decimal (GB/s x 1e9). Perfect bandwidth use and free
communication are assumed. There is no prefill estimate.
"""

from .gpu_fit import tensor_parallel_problem
from .memory import (
    MLA_LATENT, SHARED_PARTS, head_share, kv_elements, part_bytes, weight_bytes,
)
from .results import UPPER_BOUND, Result, merge, unavailable
from .settings import Settings


def sparse_attention_note(model: dict) -> str | None:
    """What a decode step reads under DeepSeek Sparse Attention, else None."""
    mla = model.get("mla") or {}
    if not mla.get("index_head_dim") or not mla.get("index_topk"):
        return None
    return (
        f"Sparse attention, per step: the latent cache read covers min(T, {mla['index_topk']:,}) "
        "tokens and the indexer keys read cover all T tokens. Memory stores all T for both."
    )


def kv_bytes_read(model: dict, settings: Settings, count: int = 1) -> Result:
    """KV bytes one of `count` GPUs reads in one decode step.

    Usually all the cache it holds. With DeepSeek Sparse Attention the index
    keys are all scanned, but the latent cache is read only for the index_topk
    selected tokens. Counting more than is read would break the upper bound.
    """
    elements = kv_elements(model, settings.context_tokens)
    if not elements.available:
        return unavailable(elements.reason)

    warnings = list(elements.warnings)
    total = 0.0
    for part in elements.parts:
        size = part_bytes(part, settings.batch, settings.kv_bits)
        if part.name not in SHARED_PARTS:
            size *= head_share(model, count)
        elif part.name == MLA_LATENT and model["mla"].get("index_head_dim"):
            top_k = model["mla"].get("index_topk")
            if not top_k:
                return unavailable("record has no index_topk, so the bytes read are unknown")
            if settings.context_tokens > top_k:
                size *= top_k / settings.context_tokens
            warnings.append(sparse_attention_note(model))
        total += size
    return Result(total, UPPER_BOUND, merge(warnings))


def decode_ceiling(model: dict, settings: Settings, gpu: dict, count: int = 1) -> Result:
    """Tokens per second (all sequences together) that cannot be exceeded."""
    active = model.get("active_params")
    if active is None:
        return unavailable(f"active parameters unknown: {model.get('active_params_reason')}")
    if count not in gpu["allowed_counts"]:
        return unavailable(f"{count} is not an allowed count for {gpu['id']}")
    problem = tensor_parallel_problem(model, count)
    if problem:
        return unavailable(problem)
    kv = kv_bytes_read(model, settings, count)
    if not kv.available:
        return kv

    per_gpu = weight_bytes(active, settings.fmt) / count + kv.value
    if per_gpu <= 0:
        return unavailable("nothing is read per step")
    tokens_per_second = settings.batch * gpu["memory_bandwidth_gbps"] * 1e9 / per_gpu

    warnings = ["Ceiling only: assumes perfect bandwidth use and no communication cost."]
    warnings += list(kv.warnings)
    if model.get("active_params_estimated"):
        warnings.append("Active parameter count is an estimate.")
    if model.get("moe") and settings.batch > 1:
        warnings.append(
            "Batched MoE: different tokens use different experts, so active parameters "
            "are a lower bound on the weights read."
        )
    return Result(tokens_per_second, UPPER_BOUND, merge(warnings))
