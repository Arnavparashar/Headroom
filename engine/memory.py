"""Weight and KV-cache memory. `model` is one record from data/models.json."""

from dataclasses import dataclass

from .context import context_warning
from .formats import WeightFormat
from .results import APPROXIMATE, EXACT, UPPER_BOUND, Result, combine, merge, unavailable

KV_BITS = (32, 16, 8, 4)

# DeepSeek's inference code stores the sparse-attention index keys as FP8 with
# one float32 scale per block of 128 values, whatever the KV precision:
# https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py
INDEX_KEY_BITS = 8
INDEX_SCALE_BITS = 32
INDEX_SCALE_BLOCK = 128

# Parts of a KV cache.
ATTENTION = "attention"            # per KV head: splits under tensor parallelism
MLA_LATENT = "mla_latent"          # shared by all heads: every GPU holds it all
INDEX_KEYS = "indexer_keys"        # likewise
INDEX_SCALES = "indexer_scales"    # likewise
SHARED_PARTS = (MLA_LATENT, INDEX_KEYS, INDEX_SCALES)


@dataclass(frozen=True)
class Part:
    name: str
    elements: int
    bits: int | None = None  # None: stored at the chosen KV precision


@dataclass(frozen=True)
class KVElements(Result):
    """Cached elements for one sequence. value is the sum of the parts."""

    parts: tuple[Part, ...] = ()


def weight_bytes(param_count: int, fmt: WeightFormat) -> float:
    return param_count * fmt.bpw / 8


# Bits for the tensors an MXFP4 checkpoint leaves unquantized.
_UNPACKED_BITS = {"BF16": 16, "F16": 16, "F32": 32}
MXFP4_VALUES = "U8"


def _mxfp4_checkpoint_bytes(model: dict, fmt: WeightFormat) -> Result:
    """Whole-checkpoint bytes: the packed values at 4.25 bits, the rest as stored."""
    dtypes = model.get("safetensors_dtypes") or {}
    if model.get("quant_method") != "mxfp4" or MXFP4_VALUES not in dtypes:
        return unavailable(f"{fmt.label} applies only to checkpoints published in MXFP4")
    rest = {name: n for name, n in dtypes.items() if name != MXFP4_VALUES}
    unknown = sorted(set(rest) - set(_UNPACKED_BITS))
    if unknown:
        return unavailable(f"the checkpoint also holds dtypes with no known size here: {', '.join(unknown)}")
    packed = dtypes[MXFP4_VALUES]
    total = weight_bytes(packed, fmt) + sum(n * _UNPACKED_BITS[name] / 8 for name, n in rest.items())
    note = (
        f"MXFP4 native: {packed:,} parameters at {fmt.bpw:g} bits and "
        f"{sum(rest.values()):,} at their stored precision."
    )
    return Result(total, fmt.exactness, (note,))


def active_weight_bytes(model: dict, fmt: WeightFormat) -> Result:
    """Weight bytes read per decode step."""
    active = model.get("active_params")
    if active is None:
        return unavailable(f"active parameters unknown: {model.get('active_params_reason')}")
    if not fmt.native_only:
        return Result(weight_bytes(active, fmt), fmt.exactness)

    whole = _mxfp4_checkpoint_bytes(model, fmt)
    if not whole.available:
        return whole
    if (model.get("num_nextn_predict_layers") or 0) > 0:
        return unavailable("MTP weights cannot be separated by dtype in an MXFP4 checkpoint")
    # The skipped weights are those of inactive experts, which are all MXFP4.
    inactive = model["param_count"] - active
    if not 0 <= inactive <= model["safetensors_dtypes"][MXFP4_VALUES]:
        return unavailable("inactive weights do not fit inside the MXFP4 part")
    return Result(whole.value - weight_bytes(inactive, fmt), fmt.exactness, whole.warnings)


def model_weight_bytes(model: dict, fmt: WeightFormat, include_mtp: bool = True) -> Result:
    """Weight memory for a model record, or why it cannot be computed."""
    total = model.get("param_count")
    if total is None:
        return unavailable(f"parameter count unknown: {model.get('param_count_reason')}")
    if model.get("param_count_reliable") is not True:
        return unavailable(f"parameter count is not reliable: {model.get('param_count_reason')}")

    warnings = list(model.get("warnings") or [])
    exactness = fmt.exactness
    mtp = model.get("mtp_params")

    if not include_mtp and model.get("num_nextn_predict_layers") is None:
        # Excluding could only lower the figure.
        exactness = combine(exactness, UPPER_BOUND)
        warnings.append(
            "It is unknown whether this architecture has MTP weights; "
            "include_mtp=false was not applied."
        )
    if (model.get("num_nextn_predict_layers") or 0) > 0:
        if include_mtp:
            size = f"{mtp:,} " if mtp else ""
            warnings.append(f"Weight memory includes {size}MTP weights.")
        elif mtp is None:
            return unavailable("MTP weights could not be measured, so they cannot be excluded")
        else:
            total -= mtp
            warnings.append(f"Weight memory excludes {mtp:,} MTP weights.")

    # A native FP8 checkpoint keeps some tensors at higher precision.
    dtypes = model.get("safetensors_dtypes") or {}
    if fmt.id == "FP8" and model.get("quant_method") == "fp8":
        higher = sum(n for name, n in dtypes.items() if not name.startswith("F8"))
        if higher:
            exactness = APPROXIMATE
            warnings.append(
                f"The checkpoint stores {higher:,} parameters above 8 bits; "
                "a uniform 8 bits is assumed here."
            )

    if fmt.native_only:
        if total != model["param_count"]:
            return unavailable("MTP weights cannot be separated by dtype in an MXFP4 checkpoint")
        mixed = _mxfp4_checkpoint_bytes(model, fmt)
        if not mixed.available:
            return mixed
        return Result(mixed.value, combine(exactness, mixed.exactness), merge(warnings, mixed.warnings))

    return Result(weight_bytes(total, fmt), exactness, merge(warnings))


def kv_elements(model: dict, context_tokens: int) -> KVElements:
    """Total cached elements for one sequence, summed layer by layer."""
    if context_tokens < 0:
        raise ValueError("context_tokens must not be negative")
    layers = model.get("attention_layers")
    if layers is None:
        return _no_kv(f"attention layout unavailable (status {model.get('status')!r}: "
                      f"{model.get('status_reason')})")

    heads_dim = None
    attention = latent = index_keys = index_scales = 0
    exactness, warnings = EXACT, []

    for number, layer in enumerate(layers):
        kind = layer["type"]
        if kind in ("full", "sliding", "chunked"):
            if heads_dim is None:
                heads_dim = model["num_kv_heads"] * model["head_dim"]
            tokens = context_tokens
            if kind == "sliding":
                tokens = min(tokens, layer["window_size"])
            elif kind == "chunked":
                tokens = min(tokens, layer["chunk_size"])
                exactness = APPROXIMATE
                warnings.append("Chunked-attention layers are approximated as capped at the chunk size.")
            attention += 2 * heads_dim * tokens  # keys and values
        elif kind == "mla":
            mla = model.get("mla")
            if not mla:
                return _no_kv(f"layer {number} is MLA but the record has no MLA sizes")
            latent += (mla["kv_lora_rank"] + mla["qk_rope_head_dim"]) * context_tokens
            if mla.get("index_head_dim"):
                index_keys += mla["index_head_dim"] * context_tokens
                index_scales += (mla["index_head_dim"] // INDEX_SCALE_BLOCK) * context_tokens
        elif kind == "linear_or_recurrent":
            exactness = APPROXIMATE
            warnings.append(
                "Linear-attention/recurrent layers have a fixed-size state that is not included."
            )
        else:
            return _no_kv(f"layer {number} has unknown attention type: {layer.get('reason')}")

    over = context_warning(model, context_tokens)
    if over:
        warnings.append(over)

    parts = tuple(
        part for part in (
            Part(ATTENTION, attention),
            Part(MLA_LATENT, latent),
            Part(INDEX_KEYS, index_keys, INDEX_KEY_BITS),
            Part(INDEX_SCALES, index_scales, INDEX_SCALE_BITS),
        ) if part.elements
    )
    return KVElements(
        sum(p.elements for p in parts), exactness, merge(warnings), parts=parts
    )


def _no_kv(reason: str) -> KVElements:
    return KVElements(None, None, (), reason)


def head_share(model: dict, count: int) -> float:
    """Fraction of the per-head KV cache one of `count` GPUs holds.

    num_kv_heads / count heads each, and at least one when heads are replicated.
    """
    kv_heads = model["num_kv_heads"]
    return max(1, kv_heads / count) / kv_heads


def part_bytes(part: Part, batch: int, kv_bits: int) -> float:
    return part.elements * batch * (part.bits or kv_bits) / 8


def kv_bytes(elements: KVElements, batch: int = 1, kv_bits: int = 16) -> Result:
    if batch < 1:
        raise ValueError("batch must be at least 1")
    if kv_bits not in KV_BITS:
        raise ValueError(f"kv_bits must be one of {KV_BITS}")
    if not elements.available:
        return unavailable(elements.reason, elements.warnings)

    exactness, warnings = elements.exactness, elements.warnings
    if kv_bits < 16:
        exactness = combine(exactness, APPROXIMATE)
        warnings = merge(warnings, ["Scale/zero-point overhead of a quantized KV cache is not modeled."])
    total = sum(part_bytes(p, batch, kv_bits) for p in elements.parts)
    return Result(total, exactness, warnings)
