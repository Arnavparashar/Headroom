"""Turn a raw config.json into one schema. No network access, no side effects.

Each supported model_type is handled explicitly. Layer-selection rules follow
the configuration/modeling code of transformers (version in defaults.py).
Anything unrecognized raises UnsupportedArchitecture.
"""

from .defaults import DEFAULTS, TRANSFORMERS_VERSION, source_url

# Multimodal configs nest the language model under one of these keys.
NESTED_KEYS = ("text_config", "llm_config", "language_config")

# Used only when the nested config has no model_type of its own.
WRAPPER_TEXT_TYPE = {
    "gemma3": "gemma3_text", "llama4": "llama4_text", "gemma4": "gemma4_text",
    "qwen3_5": "qwen3_5_text", "qwen3_5_moe": "qwen3_5_moe_text",
}

LAYER_TYPE_NAMES = {
    "full_attention": "full",
    "sliding_attention": "sliding",
    "chunked_attention": "chunked",
    "linear_attention": "linear_or_recurrent",
    "mamba": "linear_or_recurrent",
    "indexed_attention": "mla",  # DeepSeek Sparse Attention: MLA latent cache + index keys
}

QWEN_WINDOW_TYPES = ("qwen2", "qwen3", "qwen3_moe")
MLA_TYPES = ("deepseek_v3", "deepseek_v32", "glm4_moe_lite", "glm_moe_dsa")
SPARSE_INDEXER_TYPES = ("deepseek_v32", "glm_moe_dsa")

# Models whose MTP layer count is stored under another key. The weights sit under
# `mtp.*` in the checkpoint and transformers ignores them on load
# (modeling_qwen3_5.py:1001 and modeling_qwen3_5_moe.py:1104:
# _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]).
MTP_COUNT_KEYS = {
    "qwen3_5_text": "mtp_num_hidden_layers",
    "qwen3_5_moe_text": "mtp_num_hidden_layers",
}

NEMOTRON_PATTERN = {"M": "linear_attention", "E": "moe", "*": "full_attention", "-": "mlp"}
NEMOTRON_BLOCKS = {"full_attention", "linear_attention", "moe", "mlp"}

# Where the indexer keys of a sparse-attention model are stored, and how big.
INDEX_KEYS_FP8 = "fp8_scaled"        # DeepSeek V3.2: FP8 values and FP32 block scales
INDEX_KEYS_AT_KV = "kv_precision"    # GLM-5: the transformers cache stores the model dtype


class UnsupportedArchitecture(Exception):
    """The config cannot be normalized without guessing."""


class _Reader:
    """Reads fields, falling back to documented transformers defaults and noting each use."""

    def __init__(self, config: dict, model_type: str):
        self.config = config
        self.model_type = model_type
        self.defaults = DEFAULTS[model_type]
        self.defaulted: dict[str, object] = {}

    def get(self, *keys: str):
        """Value of the first key present (even if null), else the default for keys[0]."""
        for key in keys:
            if key in self.config:
                return self.config[key]
        if keys[0] in self.defaults:
            self.defaulted[keys[0]] = self.defaults[keys[0]]
            return self.defaults[keys[0]]
        return None

    def integer(self, *keys: str, minimum: int = 1) -> int:
        value = self.get(*keys)
        if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
            raise UnsupportedArchitecture(
                f"'{keys[0]}' is missing or invalid (got {value!r})"
            )
        return value


def find_text_config(config: dict) -> tuple[dict, str | None, bool]:
    """Return (language-model config, its model_type, is_multimodal)."""
    top_type = config.get("model_type")
    multimodal = any(k in config for k in ("vision_config", "audio_config"))
    for key in NESTED_KEYS:
        if isinstance(config.get(key), dict):
            sub = config[key]
            return sub, sub.get("model_type") or WRAPPER_TEXT_TYPE.get(top_type), True
    return config, top_type, multimodal


def normalize(config: dict) -> tuple[dict, list[str]]:
    """Return (normalized fields, warnings). Raises UnsupportedArchitecture."""
    text, model_type, multimodal = find_text_config(config)
    if model_type not in DEFAULTS:
        raise UnsupportedArchitecture(f"model_type {model_type!r} is not supported")

    r = _Reader(text, model_type)
    warnings: list[str] = []

    if model_type == "gpt2":
        layers = r.integer("n_layer")
        heads = r.integer("n_head")
        hidden = r.integer("n_embd")
        max_positions = r.integer("n_positions")
    elif model_type == "nemotron_h":
        layers = len(_nemotron_blocks(r))
        heads = r.integer("num_attention_heads")
        hidden = r.integer("hidden_size")
        max_positions = r.integer("max_position_embeddings")
    else:
        layers = r.integer("num_hidden_layers")
        heads = r.integer("num_attention_heads")
        hidden = r.integer("hidden_size")
        max_positions = r.integer("max_position_embeddings")

    kv_heads = r.get("num_key_value_heads")
    if kv_heads is None:
        kv_heads = heads
    elif not isinstance(kv_heads, int) or kv_heads < 1:
        raise UnsupportedArchitecture(f"'num_key_value_heads' is invalid (got {kv_heads!r})")

    fields = {
        "text_model_type": model_type,
        "num_layers": layers,
        "num_attention_heads": heads,
        "num_kv_heads": kv_heads,
        "hidden_size": hidden,
        "head_dim": _head_dim(r, hidden, heads),
        "max_position_embeddings": max_positions,
        "rope_scaling": _rope_scaling(text),
        "attention_layers": _attention_layers(r, layers, warnings),
        "mla": _mla(r) if model_type in MLA_TYPES else None,
        "moe": _moe(r, layers),
        "multimodal": multimodal,
        "num_nextn_predict_layers": (
            text.get("num_nextn_predict_layers")
            or text.get(MTP_COUNT_KEYS.get(model_type, "num_nextn_predict_layers"))
            or 0
        ),
    }

    if r.defaulted:
        listed = ", ".join(f"{k}={v}" for k, v in r.defaulted.items())
        warnings.append(
            f"Fields absent from config.json, filled with transformers "
            f"v{TRANSFORMERS_VERSION} defaults ({source_url(model_type)}): {listed}"
        )
    return fields, warnings


def _rope_scaling(text: dict) -> dict | None:
    """Position-embedding scaling declared by the config, if any."""
    rope = text.get("rope_scaling") or text.get("rope_parameters")
    if not isinstance(rope, dict):
        return None
    kind = rope.get("rope_type") or rope.get("type")
    if kind in (None, "default"):
        return None
    original = rope.get("original_max_position_embeddings")
    return {
        "type": kind,
        "factor": rope.get("factor"),
        "original_max_position_embeddings": original or text.get("original_max_position_embeddings"),
    }


def _head_dim(r: _Reader, hidden: int, heads: int) -> int:
    """Explicit head_dim if present and not null; else hidden_size / num_attention_heads.

    When the key is absent and the library class defines its own head_dim
    default (e.g. Gemma 3: 256), the library uses that rather than the quotient.
    """
    if r.model_type in ("glm4_moe_lite", "glm_moe_dsa"):
        # MLA: the caches hold latents, not heads. transformers points head_dim at the
        # rotary slice (configuration_glm4_moe_lite.py:75; configuration_glm_moe_dsa.py:148).
        return r.integer("qk_rope_head_dim")
    value = r.get("head_dim")
    if value is not None:
        return value
    if hidden % heads:
        raise UnsupportedArchitecture(
            f"no head_dim and hidden_size {hidden} is not divisible by {heads} heads"
        )
    return hidden // heads


def _attention_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    special = {
        "nemotron_h": _nemotron_layers,
        "gemma4_text": _gemma4_layers,
        "glm_moe_dsa": _glm_dsa_layers,
        "deepseek_v4": _deepseek_v4_layers,
    }.get(r.model_type)
    declared = r.config.get("layer_types")
    if special is not None:
        result = special(r, layers, warnings)
    elif declared is not None:
        if len(declared) != layers:
            raise UnsupportedArchitecture(
                f"layer_types has {len(declared)} entries for {layers} layers"
            )
        result = [_declared_layer(r, name) for name in declared]
    else:
        result = _derived_layers(r, layers)

    unknown = sorted({e["reason"] for e in result if e["type"] == "unknown"})
    if unknown:
        count = sum(e["type"] == "unknown" for e in result)
        warnings.append(f"{count} layer(s) have unknown attention type: {'; '.join(unknown)}")
    return result


def _declared_layer(r: _Reader, name: str) -> dict:
    """Map one layer_types entry to the schema."""
    kind = LAYER_TYPE_NAMES.get(name)
    if kind is None:
        return _unknown(f"unrecognized layer type {name!r}")
    if kind == "sliding":
        if r.model_type in QWEN_WINDOW_TYPES and not r.config.get("use_sliding_window"):
            return _unknown("layer_types says sliding but use_sliding_window is not true")
        return _sliding(r.get("sliding_window"))
    if kind == "chunked":
        return _chunked(r.get("attention_chunk_size"))
    if kind == "mla" and r.model_type not in MLA_TYPES:
        return _unknown(f"layer type {name!r} on a non-MLA model_type")
    if kind == "full" and r.model_type in MLA_TYPES:
        return _unknown(f"layer type {name!r} on an MLA model_type")
    return {"type": kind}


def _derived_layers(r: _Reader, layers: int) -> list[dict]:
    """Per-layer attention for configs without layer_types."""
    model_type = r.model_type
    full = {"type": "full"}

    if model_type in ("llama", "opt", "gpt2"):
        return [full] * layers

    if model_type in ("mistral", "mixtral"):
        window = r.get("sliding_window")
        return [full if window is None else _sliding(window)] * layers

    if model_type in QWEN_WINDOW_TYPES:
        # A sliding_window value alone does nothing: it must be switched on.
        if "use_sliding_window" not in r.config and r.config.get("sliding_window") is None:
            return [full] * layers
        if not r.get("use_sliding_window"):
            return [full] * layers
        window = r.get("sliding_window")
        if window is None:
            return [full] * layers
        first = r.get("max_window_layers")
        if first is None:
            return [_unknown("sliding window enabled but max_window_layers is absent")] * layers
        # Layers below max_window_layers keep full attention.
        return [_sliding(window) if i >= first else full for i in range(layers)]

    if model_type == "gemma3_text":
        if r.config.get("use_bidirectional_attention"):
            raise UnsupportedArchitecture("bidirectional (embedding) Gemma 3 is not supported")
        window = r.get("sliding_window")
        pattern = r.integer("sliding_window_pattern")
        return [_sliding(window) if (i + 1) % pattern else full for i in range(layers)]

    if model_type == "gpt_oss":
        window = r.get("sliding_window")
        return [_sliding(window) if (i + 1) % 2 else full for i in range(layers)]

    if model_type == "llama4_text":
        chunk = r.get("attention_chunk_size")
        flags = r.config.get("no_rope_layers")
        if not flags:
            interval = r.integer("no_rope_layer_interval")
            flags = [int((i + 1) % interval != 0) for i in range(layers)]
        if len(flags) != layers:
            raise UnsupportedArchitecture(
                f"no_rope_layers has {len(flags)} entries for {layers} layers"
            )
        # In transformers a truthy entry selects chunked attention.
        return [_chunked(chunk) if f and chunk is not None else full for f in flags]

    if model_type == "jamba":
        period = r.integer("attn_layer_period")
        offset = r.integer("attn_layer_offset", minimum=0)
        return [
            full if i % period == offset else {"type": "linear_or_recurrent"}
            for i in range(layers)
        ]

    if model_type in ("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text"):
        # All paths below are src/transformers/models/... in transformers v5.27.1.
        # qwen3_next: configuration_qwen3_next.py. qwen3_5: configuration_qwen3_5.py:111-115
        # and qwen3_5_moe: configuration_qwen3_5_moe.py:120-124 derive layer_types as
        # "linear_attention" if (i + 1) % full_attention_interval else "full_attention".
        # modeling_qwen3_5.py:937-950 (DecoderLayer): a full_attention layer is
        # Qwen3_5Attention, which writes K and V with cache.update (line 876; qwen3_5_moe:
        # modeling_qwen3_5_moe.py:894) at num_key_value_heads x head_dim; a linear_attention
        # layer is a Gated DeltaNet that keeps a fixed conv/recurrent state (lines 314, 729).
        interval = r.integer("full_attention_interval")
        return [
            {"type": "linear_or_recurrent"} if (i + 1) % interval else full
            for i in range(layers)
        ]

    if model_type in MLA_TYPES:
        return [{"type": "mla"}] * layers

    raise UnsupportedArchitecture(f"no attention rule for model_type {model_type!r}")


def _nemotron_blocks(r: _Reader) -> list[str]:
    """Block type of every layer. configuration_nemotron_h.py __post_init__ and attribute_map.

    `layer_types` is an alias of `layers_block_type`; the pattern string
    (hybrid_override_pattern: M Mamba, E MoE, * attention, - MLP) is used only when the
    list is absent. The transformers default is a 4-layer toy pattern, so absence of both
    is refused instead of defaulted.
    """
    blocks = r.config.get("layers_block_type") or r.config.get("layer_types")
    if blocks is None:
        pattern = r.config.get("hybrid_override_pattern")
        if not isinstance(pattern, str) or not pattern:
            raise UnsupportedArchitecture(
                "neither layers_block_type nor hybrid_override_pattern is in the config"
            )
        bad = sorted(set(pattern) - set(NEMOTRON_PATTERN))
        if bad:
            raise UnsupportedArchitecture(f"hybrid_override_pattern has unknown letters {bad}")
        blocks = [NEMOTRON_PATTERN[c] for c in pattern]
    bad = sorted(set(blocks) - NEMOTRON_BLOCKS)
    if bad:
        raise UnsupportedArchitecture(f"unknown Nemotron-H block types {bad}")
    return blocks


def _nemotron_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    """Attention layers cache K/V; Mamba layers keep a fixed state; MoE and MLP layers cache nothing.

    Paths are src/transformers/... in v5.27.1. configuration_nemotron_h.py:84 (layer_types
    is an alias of layers_block_type), 171-177 (pattern string to list, default),
    215 (the four valid block types). modeling_nemotron_h.py:1026-1031 MIXER_TYPES and
    1057: full_attention is NemotronHAttention, whose forward writes K and V with
    cache.update (line 1004, num_key_value_heads x head_dim, lines 971-985); linear_attention
    is the Mamba2 mixer (fixed state); moe and mlp are feed-forward blocks.
    cache_utils.py:2253 turns "moe"/"mlp" layer types into a DummyLayer that stores nothing.
    """
    names = {
        "full_attention": {"type": "full"},
        "linear_attention": {"type": "linear_or_recurrent"},
        "moe": {"type": "no_cache"},
        "mlp": {"type": "no_cache"},
    }
    return [dict(names[block]) for block in _nemotron_blocks(r)]


def _gemma4_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    """Gemma 4: sliding / full layers with their own head shapes, some layers reuse KV.

    Paths are src/transformers/... in v5.27.1. configuration_gemma4.py:185-190 layer_types
    default (5 sliding : 1 full, hard-coded), 192-196 last layer forced to full, 205-216
    per_layer_config: every full layer gets head_dim = global_head_dim and, only when
    attention_k_eq_v, num_key_value_heads = num_global_key_value_heads. 222-247
    kv_sharing_modes: the last num_kv_shared_layers layers "reuse" the cache of an earlier
    layer of the same type. cache_utils.py:2246-2250 turns "reuse" layers into a
    DummyLayer that stores nothing. modeling_gemma4.py:1146-1157 (head_dim and KV heads from
    per_layer_config, is_kv_shared_layer), 1207-1224 (a reusing layer reads shared_kv_states;
    others call cache.update(key_states, value_states) at line 1222). With
    attention_k_eq_v there is no v_proj, so value_states starts as the same projection as
    the key (line 1212), but k_norm plus rotary (1214-1216) and v_norm (1218) make them
    two different tensors, and DynamicLayer.update (cache_utils.py:136-137, inherited by
    DynamicSlidingWindowLayer, line 196) concatenates `self.keys` and `self.values`
    separately. So K and V are both stored: the full-layer cache is 2 x heads x head_dim.
    """
    if r.config.get("use_bidirectional_attention") == "all":
        raise UnsupportedArchitecture("bidirectional (embedding) Gemma 4 is not supported")
    if "per_layer_config" in r.config:
        raise UnsupportedArchitecture("an explicit per_layer_config in config.json is not read")

    declared = r.config.get("layer_types")
    if declared is None:
        pattern = r.defaults["sliding_window_pattern"]
        r.defaulted["sliding_window_pattern"] = pattern
        declared = ["sliding_attention" if (i + 1) % pattern else "full_attention" for i in range(layers)]
    elif len(declared) != layers:
        raise UnsupportedArchitecture(f"layer_types has {len(declared)} entries for {layers} layers")
    bad = sorted(set(declared) - {"sliding_attention", "full_attention"})
    if bad:
        raise UnsupportedArchitecture(f"unrecognized Gemma 4 layer types {bad}")
    declared = list(declared)
    if declared[-1] != "full_attention":
        # transformers forces the last layer to full attention.
        declared[-1] = "full_attention"
        warnings.append("config.json's last layer is not full attention; transformers forces it to full attention.")

    window = r.get("sliding_window")
    kv_heads = r.get("num_key_value_heads")
    head_dim = r.get("head_dim")
    global_head_dim = r.get("global_head_dim")
    global_kv_heads = r.config.get("num_global_key_value_heads")
    if not r.get("attention_k_eq_v"):
        global_kv_heads = None
    shared = r.get("num_kv_shared_layers") or 0
    if not isinstance(shared, int) or not 0 <= shared <= layers:
        raise UnsupportedArchitecture(f"num_kv_shared_layers is invalid ({shared!r})")
    first_shared = layers - shared
    if shared and set(declared[:first_shared]) != set(declared):
        raise UnsupportedArchitecture(
            "KV sharing: the layer types that store a cache differ from those that reuse one"
        )

    result = []
    for i, name in enumerate(declared):
        if i >= first_shared and shared:
            result.append({"type": "no_cache"})
        elif name == "sliding_attention":
            result.append(_sliding(window))
        else:
            layer = {"type": "full"}
            if global_head_dim != head_dim:
                layer["head_dim"] = global_head_dim
            if global_kv_heads is not None and global_kv_heads != kv_heads:
                layer["num_kv_heads"] = global_kv_heads
            result.append(layer)
    return result


def _glm_dsa_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    """GLM-5: MLA latent in every layer; indexer keys only where the indexer runs.

    Paths are src/transformers/... in v5.27.1. configuration_glm_moe_dsa.py:133-146
    indexer_types default (index_topk_pattern letters, else index_topk_freq and
    index_skip_topk_offset), 155 layer_types default all "indexed_attention".
    modeling_glm_moe_dsa.py:437-438 `self.indexer = None if self.skip_topk else
    GlmMoeDsaIndexer(...)`; only the indexer writes indexer keys to the cache (line 336,
    cache.update_compressed_states, group size 1, one key of index_head_dim per token);
    every layer's attention writes the latent with cache.update(k_pass, k_rot) (line 488).
    """
    declared = r.config.get("layer_types")
    if declared is not None and (len(declared) != layers or set(declared) != {"indexed_attention"}):
        raise UnsupportedArchitecture("layer_types is not all 'indexed_attention'")

    modes = r.config.get("indexer_types")
    if modes is None:
        pattern = r.config.get("index_topk_pattern")
        if pattern is not None:
            try:
                modes = [{"F": "full", "S": "shared"}[c] for c in pattern]
            except (KeyError, TypeError):
                raise UnsupportedArchitecture("index_topk_pattern is not understood") from None
        else:
            freq = max(r.get("index_topk_freq"), 1)
            offset = r.get("index_skip_topk_offset")
            modes = ["full" if (max(i - offset + 1, 0) % freq) == 0 else "shared" for i in range(layers)]
    if len(modes) != layers or set(modes) - {"full", "shared"}:
        raise UnsupportedArchitecture("indexer_types is not a full/shared entry for every layer")
    return [{"type": "mla", "has_indexer": mode == "full"} for mode in modes]


def _deepseek_v4_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    """DeepSeek V4: every layer caches a sliding window plus compressed streams.

    Paths are src/transformers/... in v5.27.1. modeling_deepseek_v4.py:636
    cache.update(kv, kv) stores a sliding window (keys and values are the same tensor);
    611 and 432/515: compressed_sparse_attention and heavily_compressed_attention layers add
    cache.update_compressed_states (pooled entries plus an overlap tail; CSA also indexer
    keys, with a group size of 4 or 128 from config.compress_rates, configuration_deepseek_v4.py).
    cache_utils.py:316-470 DynamicCompressedLayer. What is stored per token depends on the
    cache implementation (K = V duplicated, tails, padding), so it is not modelled and
    the cache is reported unavailable rather than approximated.
    """
    reason = (
        "DeepSeek V4 compressed attention (CSA/HCA) is not modelled: its per-token cache "
        "depends on the runtime's compression and tail layout"
    )
    return [_unknown(reason) for _ in range(layers)]


def _sliding(window) -> dict:
    if not isinstance(window, int) or window < 1:
        return _unknown(f"sliding layer with no usable window size ({window!r})")
    return {"type": "sliding", "window_size": window}


def _chunked(chunk) -> dict:
    if not isinstance(chunk, int) or chunk < 1:
        return _unknown(f"chunked layer with no usable chunk size ({chunk!r})")
    return {"type": "chunked", "chunk_size": chunk}


def _unknown(reason: str) -> dict:
    return {"type": "unknown", "reason": reason}


def _mla(r: _Reader) -> dict:
    result = {
        "kv_lora_rank": r.integer("kv_lora_rank"),
        "qk_rope_head_dim": r.integer("qk_rope_head_dim"),
        "index_head_dim": None,
        "index_topk": None,
        "index_keys": None,
    }
    if r.model_type in SPARSE_INDEXER_TYPES:
        # Extra per-token, per-layer key cache of the sparse-attention indexer.
        result["index_head_dim"] = r.integer("index_head_dim")
        # The main cache is only read for this many selected tokens per query.
        result["index_topk"] = r.integer("index_topk")
        result["index_keys"] = INDEX_KEYS_FP8 if r.model_type == "deepseek_v32" else INDEX_KEYS_AT_KV
    return result


def _moe(r: _Reader, layers: int) -> dict | None:
    model_type = r.model_type
    shared_count, shared_size = 0, None
    per_token_keys = ("num_experts_per_tok", "experts_per_token")
    matrices, input_size = 3, r.integer("hidden_size") if model_type != "gpt2" else None

    if model_type == "mixtral":
        experts = r.integer("num_local_experts", "num_experts")
        inter = r.integer("intermediate_size")
        sparse = range(layers)
    elif model_type == "gpt_oss":
        experts = r.integer("num_local_experts", "num_experts")
        inter = r.integer("intermediate_size")
        sparse = range(layers)
    elif model_type in ("qwen3_moe", "qwen3_next"):
        experts = r.integer("num_experts", "num_local_experts", minimum=0)
        inter = r.integer("moe_intermediate_size")
        step = r.integer("decoder_sparse_step")
        dense_only = set(r.config.get("mlp_only_layers") or [])
        sparse = [
            i for i in range(layers)
            if i not in dense_only and experts > 0 and (i + 1) % step == 0
        ]
        if model_type == "qwen3_next":
            shared_count, shared_size = 1, r.integer("shared_expert_intermediate_size")
    elif model_type == "qwen3_5_moe_text":
        # modeling_qwen3_5_moe.py:1037-1046 (DecoderLayer) and 994-1000: every layer is a
        # Qwen3_5MoeSparseMoeBlock, with one shared expert (shared_expert_intermediate_size).
        experts = r.integer("num_experts")
        inter = r.integer("moe_intermediate_size")
        sparse = range(layers)
        shared_count, shared_size = 1, r.integer("shared_expert_intermediate_size")
    elif model_type == "gemma4_text":
        # modeling_gemma4.py:1346-1397 (Gemma4TextDecoderLayer): with enable_moe_block every
        # layer runs the dense MLP (intermediate_size) and the experts side by side.
        if not r.get("enable_moe_block"):
            return None
        experts = r.integer("num_experts")
        inter = r.integer("moe_intermediate_size")
        per_token_keys = ("top_k_experts",)
        sparse = range(layers)
        shared_count, shared_size = 1, r.integer("intermediate_size")
    elif model_type == "nemotron_h":
        # modeling_nemotron_h.py:783-788 (NemotronHExperts): two matrices per expert (up,
        # down; no gate) of size input_dim x moe_intermediate_size, input_dim =
        # moe_latent_size or hidden_size. Line 833: NemotronHMoE adds one shared
        # NemotronHMLP of moe_shared_expert_intermediate_size.
        experts = r.integer("n_routed_experts")
        inter = r.integer("moe_intermediate_size")
        sparse = [i for i, block in enumerate(_nemotron_blocks(r)) if block == "moe"]
        shared_count, shared_size = 1, r.integer("moe_shared_expert_intermediate_size")
        matrices = 2
        if r.config.get("moe_latent_size") is not None:
            input_size = r.integer("moe_latent_size")
    elif model_type == "deepseek_v4":
        # modeling_deepseek_v4.py:909-915 (DeepseekV4SparseMoeBlock): every layer (hash_moe or
        # moe) has the experts and one shared DeepseekV4MLP of moe_intermediate_size.
        experts = r.integer("n_routed_experts")
        inter = r.integer("moe_intermediate_size")
        kinds = r.config.get("mlp_layer_types")
        if kinds is not None and (len(kinds) != layers or set(kinds) - {"hash_moe", "moe"}):
            raise UnsupportedArchitecture("mlp_layer_types is not understood")
        sparse = range(layers)
        shared_count, shared_size = 1, inter
    elif model_type in MLA_TYPES:
        experts = r.integer("n_routed_experts")
        inter = r.integer("moe_intermediate_size")
        if r.config.get("moe_layer_freq", 1) != 1:
            raise UnsupportedArchitecture("moe_layer_freq other than 1 is not supported")
        kinds = r.config.get("mlp_layer_types")
        if kinds is not None:
            if len(kinds) != layers or set(kinds) - {"dense", "sparse"}:
                raise UnsupportedArchitecture("mlp_layer_types is not understood")
            sparse = [i for i, k in enumerate(kinds) if k == "sparse"]
        elif model_type == "glm4_moe_lite":
            # configuration_glm4_moe_lite.py:116-117: ["dense"] + ["sparse"] * (n - 1).
            # first_k_dense_replace is not a field of this config class, so a config that
            # disagrees with the default is refused instead of guessed.
            if r.config.get("first_k_dense_replace", 1) != 1:
                raise UnsupportedArchitecture(
                    "first_k_dense_replace other than 1 without mlp_layer_types is not read by transformers"
                )
            sparse = range(1, layers)
        else:
            sparse = range(r.integer("first_k_dense_replace", minimum=0), layers)
        shared_count = r.integer("n_shared_experts", minimum=0)
        shared_size = inter * shared_count if shared_count else None
    elif model_type == "llama4_text":
        experts = r.integer("num_local_experts", "num_experts")
        inter = r.integer("intermediate_size")
        sparse = r.config.get("moe_layers")
        if sparse is None:
            step = r.integer("interleave_moe_layer_step")
            sparse = range(step - 1, layers, step)
        shared_count, shared_size = 1, inter
    elif model_type == "jamba":
        experts = r.integer("num_experts", "num_local_experts")
        inter = r.integer("intermediate_size")
        period = r.integer("expert_layer_period")
        offset = r.integer("expert_layer_offset", minimum=0)
        sparse = [i for i in range(layers) if i % period == offset and experts > 1]
    else:
        return None

    sparse = sorted(set(sparse))
    if not sparse:
        return None
    per_token = r.integer(*per_token_keys)
    if per_token > experts:
        raise UnsupportedArchitecture(f"{per_token} experts per token but only {experts} experts")
    return {
        "num_experts": experts,
        "experts_per_token": per_token,
        "num_shared_experts": shared_count,
        "shared_expert_intermediate_size": shared_size,
        "expert_intermediate_size": inter,
        "matrices_per_expert": matrices,
        "expert_input_size": input_size,
        "num_moe_layers": len(sparse),
        "moe_layer_indices": sparse,
        "dense_layer_indices": [i for i in range(layers) if i not in set(sparse)],
    }
