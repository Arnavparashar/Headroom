"""Weight and KV-cache memory. `model` is one record from data/models.json."""

from dataclasses import dataclass

from .context import context_warning
from .formats import WeightFormat
from .results import APPROXIMATE, EXACT, UPPER_BOUND, Result, assumption, combine, merge, unavailable

KV_BITS = (32, 16, 8, 4)

# DeepSeek's inference code stores the sparse-attention index keys as FP8 with
# one float32 scale per block of 128 values, whatever the KV precision:
# https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/a7e62ac04ecb2c0a54d736dc46601c5606cf10a6/inference/model.py
INDEX_KEY_BITS = 8
INDEX_SCALE_BITS = 32
INDEX_SCALE_BLOCK = 128

# How a record's indexer keys are stored (mla["index_keys"]).
INDEX_KEYS_FP8 = "fp8_scaled"       # DeepSeek V3.2, as above
INDEX_KEYS_AT_KV = "kv_precision"   # GLM-5: the transformers cache stores the model dtype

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
    kv_heads: int | None = None  # ATTENTION parts: the KV head count of these layers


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
    note = assumption(
        f"MXFP4 native: {packed:,} parameters at {fmt.bpw:g} bits and "
        f"{sum(rest.values()):,} at their stored precision."
    )
    return Result(total, fmt.exactness, (note,))


def _gguf_file(model: dict, fmt: WeightFormat) -> dict | None:
    """The real GGUF file for this format, if the scraper found one."""
    return (model.get("gguf_files") or {}).get(fmt.id) if fmt.gguf else None


def active_weight_bytes(model: dict, fmt: WeightFormat) -> Result:
    """Weight bytes read per decode step."""
    active = model.get("active_params")
    if active is None:
        return unavailable(f"active parameters unknown: {model.get('active_params_reason')}")
    if not fmt.native_only:
        file = _gguf_file(model, fmt)
        if file and model.get("param_count"):
            # The file holds every expert; a decode step reads the active share of it. The file is
            # the text model only, so the share is of the parameters outside the vision encoder.
            vision = model.get("vision_params") or 0
            what = "active / language-model parameters" if vision else "active / total parameters"
            return Result(
                file["bytes"] * active / (model["param_count"] - vision), APPROXIMATE,
                (assumption(f"Active share of the size of {file['file']}: {what}."),),
            )
        return Result(weight_bytes(active, fmt), fmt.exactness)

    whole = _mxfp4_checkpoint_bytes(model, fmt)
    if not whole.available:
        return whole
    if (model.get("num_nextn_predict_layers") or 0) > 0:
        return unavailable("MTP weights cannot be separated by dtype in an MXFP4 checkpoint")
    # The skipped weights are those of inactive experts, which are all MXFP4.
    # What a step skips: inactive experts (MXFP4) and the untied input embedding (stored as is).
    embedding = model.get("input_embedding_params") or 0
    if model.get("vision_params"):
        return unavailable("a vision encoder inside an MXFP4 checkpoint is not modelled")
    embedding_bits = _UNPACKED_BITS.get(model.get("input_embedding_dtype"))
    if embedding and embedding_bits is None:
        return unavailable(f"input embedding stored as {model.get('input_embedding_dtype')} has no known size here")
    inactive = model["param_count"] - active - embedding
    if not 0 <= inactive <= model["safetensors_dtypes"][MXFP4_VALUES]:
        return unavailable("inactive weights do not fit inside the MXFP4 part")
    skipped = weight_bytes(inactive, fmt) + (embedding * embedding_bits / 8 if embedding else 0)
    return Result(whole.value - skipped, fmt.exactness, whole.warnings)


def model_weight_bytes(model: dict, fmt: WeightFormat, include_mtp: bool = True) -> Result:
    """Weight memory for a model record, or why it cannot be computed."""
    total = model.get("param_count")
    if total is None:
        return unavailable(f"parameter count unknown: {model.get('param_count_reason')}")
    if model.get("param_count_reliable") is not True:
        return unavailable(f"parameter count is not reliable: {model.get('param_count_reason')}")

    file = _gguf_file(model, fmt)
    if file:
        # A cited real file. Its size is exact for the file, but loading it adds a few runtime
        # buffers and the file also holds the header and the tokenizer, so it is approximate.
        note = assumption(
            f"Real size of {file['file']} in {file['repo']}"
            f"{' (' + str(file['shards']) + ' parts)' if file['shards'] > 1 else ''}: "
            "the text model only. Vision encoders and MTP weights are separate files and are not counted; "
            "the multi-token-prediction switch has no effect."
        )
        return Result(file["bytes"], APPROXIMATE, (note,), source=dict(file))

    warnings = list(model.get("warnings") or [])
    exactness = fmt.exactness
    mtp = model.get("mtp_params")
    if fmt.gguf:
        warnings.append(
            f"No {fmt.label} file of this model was found on Hugging Face, so the size is the format's "
            f"average of {fmt.bpw:g} bits per weight. Measured GGUF files were all larger, by up to about "
            "15% for hybrid and large-vocabulary models."
        )

    if not include_mtp and model.get("num_nextn_predict_layers") is None:
        # Excluding could only lower the figure.
        exactness = combine(exactness, UPPER_BOUND)
        warnings.append(
            "It is unknown whether this architecture has MTP weights; "
            "include_mtp=false was not applied."
        )
    if (model.get("num_nextn_predict_layers") or 0) > 0 and mtp != 0:  # 0: none are stored
        if include_mtp:
            size = f"{mtp:,} " if mtp else ""
            warnings.append(assumption(f"Weight memory includes {size}MTP weights."))
        elif mtp is None:
            return unavailable("MTP weights could not be measured, so they cannot be excluded")
        else:
            total -= mtp
            warnings.append(assumption(f"Weight memory excludes {mtp:,} MTP weights."))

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


FIXED_STATE_NOTE = "Linear-attention/recurrent layers have a fixed-size state that is not included."


def kv_elements(model: dict, context_tokens: int) -> KVElements:
    """Total cached elements for one sequence, summed layer by layer."""
    if context_tokens < 0:
        raise ValueError("context_tokens must not be negative")
    layers = model.get("attention_layers")
    if layers is None:
        return _no_kv("attention layout unavailable: the record has none")

    attention: dict[int, int] = {}  # KV head count -> cached elements
    latent = index_keys = index_scales = 0
    index_bits = None  # None: the indexer keys follow the KV precision
    exactness, warnings = EXACT, []

    for number, layer in enumerate(layers):
        kind = layer["type"]
        if kind in ("full", "sliding", "chunked", "full_with_state"):
            # Layers may override the model's head count and size (Gemma 4 full layers).
            heads = layer.get("num_kv_heads", model["num_kv_heads"])
            heads_dim = heads * layer.get("head_dim", model["head_dim"])
            tokens = context_tokens
            if kind == "sliding":
                tokens = min(tokens, layer["window_size"])
            elif kind == "chunked":
                tokens = min(tokens, layer["chunk_size"])
                exactness = APPROXIMATE
                warnings.append(assumption("Chunked-attention layers are approximated as capped at the chunk size."))
            attention[heads] = attention.get(heads, 0) + 2 * heads_dim * tokens  # keys and values
            if kind == "full_with_state":
                # Falcon-H1: full attention plus a Mamba mixer in the same layer. The KV part is
                # exact for the layer, but the fixed state is left out, as for Granite 4.0-H.
                exactness = APPROXIMATE
                warnings.append(FIXED_STATE_NOTE)
        elif kind == "mla":
            mla = model.get("mla")
            if not mla:
                return _no_kv(f"layer {number} is MLA but the record has no MLA sizes")
            latent += (mla["kv_lora_rank"] + mla["qk_rope_head_dim"]) * context_tokens
            if mla.get("index_head_dim") and layer.get("has_indexer", True):
                style = mla.get("index_keys")
                if style not in (INDEX_KEYS_FP8, INDEX_KEYS_AT_KV):
                    return _no_kv(f"layer {number} has indexer keys but the record does not say how they are stored")
                index_keys += mla["index_head_dim"] * context_tokens
                if style == INDEX_KEYS_FP8:
                    index_bits = INDEX_KEY_BITS
                    index_scales += (mla["index_head_dim"] // INDEX_SCALE_BLOCK) * context_tokens
                else:
                    exactness = combine(exactness, UPPER_BOUND)
                    warnings.append(INDEX_AT_KV_NOTE)
        elif kind == "no_cache":
            continue  # a layer with no attention state (Nemotron-H MoE/MLP, Gemma 4 KV reuse)
        elif kind == "linear_or_recurrent":
            exactness = APPROXIMATE
            warnings.append(FIXED_STATE_NOTE)
        else:
            return _no_kv(f"layer {number} has unknown attention type: {layer.get('reason')}")

    over = context_warning(model, context_tokens)
    if over:
        warnings.append(over)

    parts = tuple(
        part for part in (
            *(Part(ATTENTION, elements, kv_heads=heads) for heads, elements in sorted(attention.items())),
            Part(MLA_LATENT, latent),
            Part(INDEX_KEYS, index_keys, index_bits),
            Part(INDEX_SCALES, index_scales, INDEX_SCALE_BITS),
        ) if part.elements
    )
    return KVElements(
        sum(p.elements for p in parts), exactness, merge(warnings), parts=parts
    )


INDEX_AT_KV_NOTE = assumption(
    "Indexer keys are sized at the KV precision, as the transformers cache stores them; "
    "a serving engine may store them in FP8, so this is an upper bound."
)


def _no_kv(reason: str) -> KVElements:
    return KVElements(None, None, (), reason)


def head_share(model: dict, count: int, kv_heads: int | None = None) -> float:
    """Fraction of a per-head KV cache one of `count` GPUs holds.

    kv_heads / count heads each, and at least one when heads are replicated.
    kv_heads is the part's own head count; the model's if not given.
    """
    kv_heads = kv_heads or model["num_kv_heads"]
    return max(1, kv_heads / count) / kv_heads


def kv_head_counts(model: dict) -> set[int]:
    """Every KV head count the model's attention layers use."""
    counts = {model["num_kv_heads"]}
    counts.update(
        layer["num_kv_heads"] for layer in model.get("attention_layers") or []
        if layer.get("num_kv_heads")
    )
    return counts


def part_share(model: dict, part: Part, count: int) -> float:
    """Fraction of `part` one of `count` GPUs holds: heads split, shared parts whole."""
    if part.name in SHARED_PARTS:
        return 1.0
    return head_share(model, count, part.kv_heads)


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
