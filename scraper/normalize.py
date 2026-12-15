"""Turn a raw config.json into one schema. No network access, no side effects.

Each supported model_type is handled explicitly. Layer-selection rules follow
the configuration/modeling code of transformers (version in defaults.py).
Anything unrecognized raises UnsupportedArchitecture.
"""

from .defaults import DEFAULTS, TRANSFORMERS_VERSION, source_url

# Multimodal configs nest the language model under one of these keys.
NESTED_KEYS = ("text_config", "llm_config", "language_config")

# Used only when the nested config has no model_type of its own.
WRAPPER_TEXT_TYPE = {"gemma3": "gemma3_text", "llama4": "llama4_text"}

LAYER_TYPE_NAMES = {
    "full_attention": "full",
    "sliding_attention": "sliding",
    "chunked_attention": "chunked",
    "linear_attention": "linear_or_recurrent",
    "mamba": "linear_or_recurrent",
    "indexed_attention": "mla",  # DeepSeek Sparse Attention: MLA latent cache + index keys
}

QWEN_WINDOW_TYPES = ("qwen2", "qwen3", "qwen3_moe")
MLA_TYPES = ("deepseek_v3", "deepseek_v32")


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
        "num_nextn_predict_layers": text.get("num_nextn_predict_layers") or 0,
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
    value = r.get("head_dim")
    if value is not None:
        return value
    if hidden % heads:
        raise UnsupportedArchitecture(
            f"no head_dim and hidden_size {hidden} is not divisible by {heads} heads"
        )
    return hidden // heads


def _attention_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    declared = r.config.get("layer_types")
    if declared is not None:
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

    if model_type == "qwen3_next":
        interval = r.integer("full_attention_interval")
        return [
            {"type": "linear_or_recurrent"} if (i + 1) % interval else full
            for i in range(layers)
        ]

    if model_type in MLA_TYPES:
        return [{"type": "mla"}] * layers

    raise UnsupportedArchitecture(f"no attention rule for model_type {model_type!r}")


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
    }
    if r.model_type == "deepseek_v32":
        # Extra per-token, per-layer key cache of the sparse-attention indexer.
        result["index_head_dim"] = r.integer("index_head_dim")
        # The main cache is only read for this many selected tokens per query.
        result["index_topk"] = r.integer("index_topk")
    return result


def _moe(r: _Reader, layers: int) -> dict | None:
    model_type = r.model_type
    shared_count, shared_size = 0, None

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
    per_token = r.integer("num_experts_per_tok", "experts_per_token")
    if per_token > experts:
        raise UnsupportedArchitecture(f"{per_token} experts per token but only {experts} experts")
    return {
        "num_experts": experts,
        "experts_per_token": per_token,
        "num_shared_experts": shared_count,
        "shared_expert_intermediate_size": shared_size,
        "expert_intermediate_size": inter,
        "num_moe_layers": len(sparse),
        "moe_layer_indices": sparse,
        "dense_layer_indices": [i for i in range(layers) if i not in set(sparse)],
    }
