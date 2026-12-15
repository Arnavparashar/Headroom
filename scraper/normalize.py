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
    "qwen2_vl": "qwen2_vl_text", "qwen2_5_vl": "qwen2_5_vl_text",
    "qwen3_vl": "qwen3_vl_text", "qwen3_vl_moe": "qwen3_vl_moe_text",
}

# Qwen2-VL and Qwen2.5-VL hub configs are flat: the language-model fields sit beside
# vision_config. transformers splits them into a text_config of the *_text type
# (configuration_qwen2_vl.py:169-177, configuration_qwen2_5_vl.py:192-200), so the flat dict is
# read as that text config. Paths are src/transformers/... in v5.27.1.
FLAT_VL_TEXT_TYPE = {"qwen2_vl": "qwen2_vl_text", "qwen2_5_vl": "qwen2_5_vl_text"}

LAYER_TYPE_NAMES = {
    "full_attention": "full",
    # Old names are remapped when a config loads: "mamba" -> "linear_attention" and "attention"
    # -> "full_attention" (configuration_utils.py:93-99, applied at :520). IBM Granite 4.0-H
    # configs still say "mamba" and "attention".
    "attention": "full",
    "sliding_attention": "sliding",
    "chunked_attention": "chunked",
    "linear_attention": "linear_or_recurrent",
    "mamba": "linear_or_recurrent",
    # LFM2 (and LFM2-MoE) layers are "full_attention" or "conv" (modeling_lfm2.py:423,
    # modeling_lfm2_moe.py:508: anything but "conv" is attention). An attention layer is
    # Lfm2Attention: K and V via cache.update (modeling_lfm2.py:240), num_key_value_heads x
    # head_dim with head_dim = hidden_size // num_attention_heads (:210; Lfm2Config has no
    # head_dim). A "conv" layer is Lfm2ShortConv (:373-395), whose cache entry is the same
    # LinearAttentionLayer as linear attention (cache_utils.py:1730-1731) holding one conv state
    # of width conv_L_cache, allocated once (cache_utils.py:1414-1435), so it does not grow.
    # Paths are src/transformers/... in v5.27.1.
    "conv": "linear_or_recurrent",
    "indexed_attention": "mla",  # DeepSeek Sparse Attention: MLA latent cache + index keys
}

# qwen2_vl_text / qwen2_5_vl_text: layer_types is sliding when sliding_window is set (only if
# use_sliding_window) and i >= max_window_layers (configuration_qwen2_vl.py:107-121,
# configuration_qwen2_5_vl.py:130-144), the same rule as qwen2. The attention class reads
# layer_types (modeling_qwen2_vl.py:507-508, modeling_qwen2_5_vl.py:626-627).
QWEN_WINDOW_TYPES = ("qwen2", "qwen3", "qwen3_moe", "qwen2_vl_text", "qwen2_5_vl_text")
# Types whose layer_types may say "sliding_attention" while use_sliding_window is off: the
# attention class (modeling_qwen2_moe.py:226-227, modeling_smollm3.py:193-195) then ignores the
# window but the cache would still build a sliding layer (cache_utils.py:2224-2266), so the
# layer is refused as unknown instead of guessed.
WINDOW_FLAG_TYPES = QWEN_WINDOW_TYPES + ("qwen2_moe", "smollm3")
# DeepseekV2 keeps the compressed latent: modeling_deepseek_v2.py:371-380 (kv_nope of
# kv_lora_rank and k_pe of qk_rope_head_dim, both 4D with one head, go into cache.update).
MLA_TYPES = ("deepseek_v3", "deepseek_v32", "deepseek_v2", "glm4_moe_lite", "glm_moe_dsa")

# Plain decoder LLMs whose attention is full K/V at num_key_value_heads x head_dim in every
# layer: Attention.forward calls cache.update(key_states, value_states, layer_idx) at
# modeling_granite.py:161, modeling_granitemoe.py:309, modeling_olmo.py:251,
# modeling_olmo2.py:239, modeling_olmoe.py:255, modeling_flex_olmo.py:252, modeling_phi.py:216,
# modeling_glm.py:242, modeling_glm4.py:242, modeling_glm4_moe.py:231 and, for Falcon,
# layer_past.update at modeling_falcon.py:318. Their configuration classes have no
# sliding_window or layer_types field, so the cache layer is a full DynamicLayer
# (cache_utils.py:2224-2242). All paths are src/transformers/... in v5.27.1.
#
# Qwen3-VL text decoders: Qwen3VLTextAttention (modeling_qwen3_vl.py:464-515) and
# Qwen3VLMoeTextAttention (modeling_qwen3_vl_moe.py:257-310) cache K and V with cache.update at
# num_key_value_heads x head_dim (:472, :265). Neither config has a sliding window
# (configuration_qwen3_vl_moe.py:113 sets it to None), so every layer is full.
PLAIN_FULL_TYPES = (
    "granite", "granitemoe", "olmo", "olmo2", "olmoe", "flex_olmo", "phi", "glm", "glm4",
    "glm4_moe", "falcon", "qwen3_vl_text", "qwen3_vl_moe_text",
)
SPARSE_INDEXER_TYPES = ("deepseek_v32", "glm_moe_dsa")

# Models whose MTP layer count is stored under another key. The weights sit under
# `mtp.*` in the checkpoint and transformers ignores them on load
# (modeling_qwen3_5.py:1001 and modeling_qwen3_5_moe.py:1104:
# _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]).
MTP_COUNT_KEYS = {
    "qwen3_5_text": "mtp_num_hidden_layers",
    "qwen3_5_moe_text": "mtp_num_hidden_layers",
}

# Models whose checkpoint stores `mtp.*` weights although config.json declares no MTP layers.
# Qwen3-Next's class ignores them on load (modeling_qwen3_next.py:1039,
# _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]), and its config has no count, so the layers
# are counted from the tensor names in the checkpoint (scraper.hub.Hub.mtp_layers).
MTP_IN_CHECKPOINT = ("qwen3_next",)

NEMOTRON_PATTERN = {"M": "linear_attention", "E": "moe", "*": "full_attention", "-": "mlp"}
NEMOTRON_BLOCKS = {"full_attention", "linear_attention", "moe", "mlp"}
NEMOTRON_LEGACY = {"attention": "full_attention", "mamba": "linear_attention"}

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
    if top_type in FLAT_VL_TEXT_TYPE:
        return config, FLAT_VL_TEXT_TYPE[top_type], True
    return config, top_type, multimodal


def normalize(config: dict) -> tuple[dict, list[str]]:
    """Return (normalized fields, warnings). Raises UnsupportedArchitecture."""
    text, model_type, multimodal = find_text_config(config)
    if any("TwoTower" in str(name) for name in config.get("architectures") or ()):
        # NemotronHTwoTowerForCausalLM: the checkpoint holds a context tower and a denoiser tower
        # under one tower's config; neither the cache nor the parameters read per step are modelled.
        raise UnsupportedArchitecture("two-tower architecture (context and denoiser towers) is not modelled")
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
    if model_type == "falcon":
        # configuration_falcon.py:94-96 (num_kv_heads falls back to num_attention_heads, then
        # num_key_value_heads is that value for the new architecture or without multi_query,
        # else 1) and modeling_falcon.py:278 (FalconAttention.num_kv_heads, the same rule).
        declared_kv = r.get("num_kv_heads")
        multi_query = r.get("multi_query")
        if declared_kv is not None and (not isinstance(declared_kv, int) or declared_kv < 1):
            raise UnsupportedArchitecture(f"'num_kv_heads' is invalid (got {declared_kv!r})")
        kv_heads = (heads if declared_kv is None else declared_kv) if (
            r.get("new_decoder_architecture") or not multi_query
        ) else 1
    elif model_type == "nemotron-nas":
        kv_heads = _nas_default_kv_heads(r, heads)
    elif kv_heads is None:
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
    # "mrope" (Qwen2-VL and Qwen2.5-VL) is converted to "default": multimodal position ids with
    # no length scaling (configuration_qwen2_vl.py:130-131, configuration_qwen2_5_vl.py:153-154).
    if kind in (None, "default", "mrope"):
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
    if r.model_type == "falcon":
        # modeling_falcon.py:244: head_dim = hidden_size // num_heads (no config.head_dim).
        if hidden % heads:
            raise UnsupportedArchitecture(f"hidden_size {hidden} is not divisible by {heads} heads")
        return hidden // heads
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
        "nemotron-nas": _nas_layers,
        "nemotron_h": _nemotron_layers,
        "gemma4_text": _gemma4_layers,
        "glm_moe_dsa": _glm_dsa_layers,
        "deepseek_v4": _deepseek_v4_layers,
    }.get(r.model_type)
    declared = r.config.get("layer_types")
    if declared is None and r.model_type == "granitemoehybrid":
        # layers_block_type is an alias of layer_types (configuration_granitemoehybrid.py:54).
        declared = r.config.get("layers_block_type")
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
        if r.model_type in WINDOW_FLAG_TYPES and not r.get("use_sliding_window"):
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

    if model_type == "granitemoehybrid":
        # configuration_granitemoehybrid.py:116-117: without layer_types every layer is
        # "linear_attention", i.e. a Mamba layer with a fixed-size state and no growing cache.
        return [{"type": "linear_or_recurrent"}] * layers

    if model_type == "falcon_h1":
        # Every Falcon-H1 decoder layer runs an attention block and a Mamba mixer side by side
        # (modeling_falcon_h1.py:979-1049); layers_block_type is "hybrid" for all of them, whatever
        # the config says (configuration_falcon_h1.py:132-134), and a "hybrid" layer gets a
        # LinearAttentionAndFullAttentionLayer cache (cache_utils.py:1533, mapping :1734): a KV
        # cache that grows with the context plus a fixed-size state. Attention is full:
        # head_dim = getattr(config, "head_dim", hidden // heads) (modeling_falcon_h1.py:176), KV heads =
        # num_key_value_heads (:177, :186), cache.update at :216, no sliding window. A config that
        # sets sliding_window or attention_chunk_size anyway is refused, as for the plain families.
        for key in ("sliding_window", "attention_chunk_size"):
            if r.config.get(key) is not None:
                return [_unknown(
                    f"config.json sets {key}={r.config[key]!r}, which falcon_h1 ignores in its "
                    "attention but transformers would still use to build the cache")] * layers
        return [{"type": "full_with_state"}] * layers

    if model_type in PLAIN_FULL_TYPES:
        # See PLAIN_FULL_TYPES. These classes do not read sliding_window or
        # attention_chunk_size, but transformers stores any leftover config key as an attribute
        # (configuration_utils.py:507-510) and the cache looks at those attributes, so a config
        # that sets one would be cached differently from what the model computes: refuse it.
        for key in ("sliding_window", "attention_chunk_size"):
            if r.config.get(key) is not None:
                return [_unknown(
                    f"config.json sets {key}={r.config[key]!r}, which {model_type} ignores in its "
                    f"attention but the transformers cache would apply"
                )] * layers
        return [full] * layers

    if model_type in ("mistral", "mixtral", "phi3", "phimoe"):
        # phi3 (modeling_phi3.py:233,247) and phimoe pass config.sliding_window to the
        # attention function like Mistral; with no layer_types the cache is sliding when
        # sliding_window is set (cache_utils.py:2234-2238). Defaults: sliding_window = None.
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

    if model_type == "qwen2_moe":
        # configuration_qwen2_moe.py:108-115 derives layer_types: "sliding_attention" when
        # (i + 1) is odd and i < max_window_layers and use_sliding_window, else "full_attention".
        # (This differs from qwen2/qwen3, where the layers from max_window_layers on slide.)
        # modeling_qwen2_moe.py:226-227 reads layer_types, :249 caches K and V.
        if not r.get("use_sliding_window"):
            return [full] * layers
        window = r.get("sliding_window")
        first = r.integer("max_window_layers", minimum=0)
        return [_sliding(window) if (i + 1) % 2 and i < first else full for i in range(layers)]

    if model_type == "olmo3":
        # configuration_olmo3.py:95-99: without layer_types, sliding_attention unless (i + 1) % 4
        # is 0, which is full_attention. modeling_olmo3.py:160-161 and :187 (cache.update).
        names = ["sliding_attention" if (i + 1) % 4 else "full_attention" for i in range(layers)]
        return [_declared_layer(r, name) for name in names]

    if model_type == "smollm3":
        # configuration_smollm3.py:99-113: a layer is sliding_attention only when
        # use_sliding_window is on, sliding_window is set and the layer has no RoPE
        # (no_rope_layers, by default every no_rope_layer_interval-th layer); else full.
        # modeling_smollm3.py:193-195 (window) and :220 (cache.update).
        interval = r.integer("no_rope_layer_interval")
        flags = r.config.get("no_rope_layers")
        if flags is None:
            flags = [int((i + 1) % interval != 0) for i in range(layers)]
        if len(flags) != layers:
            raise UnsupportedArchitecture(f"no_rope_layers has {len(flags)} entries for {layers} layers")
        slides = bool(r.get("use_sliding_window")) and r.get("sliding_window") is not None
        return [_sliding(r.get("sliding_window")) if slides and not flags[i] else full for i in range(layers)]

    if model_type == "lfm3":
        # configuration_lfm3.py:106-110: without layer_types, "full_attention" when i % 4 == 2,
        # "sliding_attention" when i % 4 == 0 and i > 0, else "conv". Lfm3Attention caches K and
        # V (modeling_lfm3.py:263, sliding_window passed at :236/:277); a conv layer's state is
        # updated in place by cache.update_conv_state (:388) and does not grow, as for LFM2.
        names = [
            "full_attention" if i % 4 == 2 else "sliding_attention" if i % 4 == 0 and i > 0 else "conv"
            for i in range(layers)
        ]
        return [_declared_layer(r, name) for name in names]

    if model_type == "lfm2":
        # configuration_lfm2.py:92-98: with no layer_types, full_attn_idxs names the attention
        # layers (every layer when it is absent too) and all others are "conv".
        idxs = r.config.get("full_attn_idxs")
        if idxs is not None and (
            not isinstance(idxs, list) or any(not isinstance(i, int) or not 0 <= i < layers for i in idxs)
        ):
            raise UnsupportedArchitecture("full_attn_idxs is not a list of layer indices")
        names = ["full_attention" if idxs is None or i in idxs else "conv" for i in range(layers)]
        return [_declared_layer(r, name) for name in names]

    if model_type == "lfm2_moe":
        # Lfm2MoeConfig has no default for layer_types (modeling_lfm2_moe.py:508 indexes it).
        return [_unknown("lfm2_moe config has no layer_types")] * layers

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
    # transformers renames the old words in place for every model (configuration_utils.py:
    # _LEGACY_LAYER_TYPE_REMAP, lines 93-99, applied at line 520): newer Nemotron-3 repos
    # still list "attention" and "mamba".
    blocks = [NEMOTRON_LEGACY.get(block, block) for block in blocks]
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


# Llama-Nemotron (model_type "nemotron-nas", class DeciLM) is not in transformers: its repository
# ships the modeling code (revision 387156d8d6868c19f3472fa607aa9bfc4f662333 of
# nvidia/Llama-3_3-Nemotron-Super-49B-v1, identical in Llama-3_1-Nemotron-Ultra-253B-v1 at
# 5b47def5b8957142d82faeb44bfad9349d02840d; Llama-3_1-Nemotron-51B-Instruct at
# f4d9431910e03eaffbe351ede20cdbb25d9765c2 has the same rules). Every layer has its own
# block_configs[i].attention:
#   modeling_decilm.py:362-364 (51B file :354-356): head_dim = hidden_size // num_heads and
#     num_key_value_heads = num_heads // n_heads_in_group, so each layer has its own KV head count;
#   modeling_decilm.py:440 (51B :429): attention layers call past_key_value.update(K, V);
#   variable_cache.py:83-84 (51B :83-84): a layer with attention.no_op or replace_with_linear
#     has no cache at all;
#   variable_cache.py:89-105: a layer with window_length gets a SlidingWindowCache or SinkCache,
#     every other layer a StaticCache sized max_position_embeddings x its own KV heads.
# A layer with a window or sink is refused as unknown (those caches are not modelled). The
# reference VariableCache preallocates max_position_embeddings per layer; the calculator sizes
# the cache by the context you give it, which is what a serving engine allocates.
NAS_ATTENTION_KEYS = ("no_op", "replace_with_linear", "n_heads_in_group", "window_length", "num_sink_tokens")


def _nas_blocks(r: _Reader, layers: int) -> list[dict]:
    blocks = r.config.get("block_configs")
    if not isinstance(blocks, list) or len(blocks) != layers:
        raise UnsupportedArchitecture(
            f"block_configs is missing or has {len(blocks) if isinstance(blocks, list) else 'no'} "
            f"entries for {layers} layers"
        )
    attention = []
    for block in blocks:
        if not isinstance(block, dict) or not isinstance(block.get("attention"), dict):
            raise UnsupportedArchitecture("a block_configs entry has no attention section")
        attention.append(block["attention"])
    return attention


def _nas_layer_kv_heads(heads: int, section: dict) -> int | None:
    group = section.get("n_heads_in_group")
    if not isinstance(group, int) or isinstance(group, bool) or group < 1 or heads % group:
        return None
    return heads // group


def _nas_default_kv_heads(r: _Reader, heads: int) -> int:
    """The model-level KV head count: that of the first layer that has a cache.

    Every cached layer carries its own count, so this is only the value the engine uses for
    layers without an override; it is always one that really occurs.
    """
    for section in _nas_blocks(r, r.integer("num_hidden_layers")):
        if not (section.get("no_op") or section.get("replace_with_linear")):
            found = _nas_layer_kv_heads(heads, section)
            if found is not None:
                return found
    raise UnsupportedArchitecture("no layer has a readable attention section")


def _nas_layers(r: _Reader, layers: int, warnings: list[str]) -> list[dict]:
    heads = r.integer("num_attention_heads")
    default = _nas_default_kv_heads(r, heads)
    result = []
    for section in _nas_blocks(r, layers):
        if section.get("no_op") or section.get("replace_with_linear"):
            result.append({"type": "no_cache"})
        elif section.get("window_length") is not None or section.get("num_sink_tokens") is not None:
            result.append(_unknown("window or sink attention caches are not modelled"))
        else:
            kv = _nas_layer_kv_heads(heads, section)
            if kv is None:
                result.append(_unknown(
                    f"n_heads_in_group={section.get('n_heads_in_group')!r} does not divide {heads} heads"))
            else:
                result.append({"type": "full", **({} if kv == default else {"num_kv_heads": kv})})
    return result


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

    if model_type in ("mixtral", "granitemoe", "phimoe"):
        # granitemoe: every layer is block_sparse_moe = GraniteMoeMoE (modeling_granitemoe.py:338),
        # experts gate_up_proj (2 x intermediate_size) and down_proj (:143-145), no shared expert.
        # phimoe: every layer is PhimoeSparseMoeBlock (modeling_phimoe.py:526), experts at
        # :308-310 with config.intermediate_size.
        experts = r.integer("num_local_experts", "num_experts")
        inter = r.integer("intermediate_size")
        sparse = range(layers)
    elif model_type in ("olmoe", "flex_olmo"):
        # Every layer is a SparseMoeBlock (modeling_olmoe.py:360, modeling_flex_olmo.py:356);
        # experts gate_up_proj (2 x intermediate_size) and down_proj (olmoe :286-288,
        # flex_olmo :303-305): three matrices of config.intermediate_size. No shared expert.
        experts = r.integer("num_experts")
        inter = r.integer("intermediate_size")
        sparse = range(layers)
    elif model_type == "gpt_oss":
        experts = r.integer("num_local_experts", "num_experts")
        inter = r.integer("intermediate_size")
        sparse = range(layers)
    elif model_type == "granitemoehybrid":
        # modeling_granitemoehybrid.py:1068-1086,1100-1106: every layer, whether Mamba or
        # attention, runs the experts (GraniteMoeHybridMoE, if num_local_experts > 0) plus one
        # shared GraniteMoeHybridMLP (:863-880, three matrices of shared_intermediate_size).
        # Experts: gate_up_proj (2 x intermediate_size) and down_proj (:958-970).
        experts = r.integer("num_local_experts", minimum=0)
        if experts == 0:
            return None
        inter = r.integer("intermediate_size")
        sparse = range(layers)
        shared_count, shared_size = 1, r.integer("shared_intermediate_size")
    elif model_type in ("qwen3_moe", "qwen3_next", "qwen2_moe", "qwen3_vl_moe_text"):
        # qwen3_vl_moe_text: modeling_qwen3_vl_moe.py:348-355 (the same sparse rule as qwen3_moe)
        # and its experts at :172-.. with moe_intermediate_size; no shared expert.
        experts = r.integer("num_experts", "num_local_experts", minimum=0)
        inter = r.integer("moe_intermediate_size")
        step = r.integer("decoder_sparse_step")
        dense_only = set(r.config.get("mlp_only_layers") or [])
        sparse = [
            i for i in range(layers)
            if i not in dense_only and experts > 0 and (i + 1) % step == 0
        ]
        if model_type in ("qwen3_next", "qwen2_moe"):
            # qwen2_moe: modeling_qwen2_moe.py:358-363 (same sparse rule) and :337 (one shared
            # Qwen2MoeMLP of shared_expert_intermediate_size); experts :279-281, three matrices.
            shared_count, shared_size = 1, r.integer("shared_expert_intermediate_size")
    elif model_type == "lfm2_moe":
        # modeling_lfm2_moe.py:514-517: layers below num_dense_layers use a dense MLP, the
        # rest Lfm2MoeSparseMoeBlock; experts hold gate_up_proj (2 x moe_intermediate_size)
        # and down_proj, i.e. three matrices (lines 132-140). No shared expert.
        experts = r.integer("num_experts")
        inter = r.integer("moe_intermediate_size")
        sparse = range(r.integer("num_dense_layers", minimum=0), layers)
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
    elif model_type in MLA_TYPES or model_type == "glm4_moe":
        # deepseek_v2: layers from first_k_dense_replace are DeepseekV2Moe (modeling_deepseek_v2.py:412),
        # one shared MLP of moe_intermediate_size x n_shared_experts (:126), experts :53-55.
        # glm4_moe: the same (modeling_glm4_moe.py:402-405 and :381-382, experts :339-341).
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
