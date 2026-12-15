"""Field defaults that Hugging Face `transformers` applies when config.json omits a field.

Every value below is copied from the configuration class in the pinned
transformers release; `source_url()` points at the file it came from. A default
is only ever used with a warning on the record that names the field.
"""

TRANSFORMERS_VERSION = "5.27.1"

_QWEN_WINDOW = {"use_sliding_window": False, "sliding_window": 4096}

_DEEPSEEK = {
    "hidden_size": 7168,
    "intermediate_size": 18432,
    "moe_intermediate_size": 2048,
    "num_hidden_layers": 61,
    "num_attention_heads": 128,
    "num_key_value_heads": 128,
    "n_shared_experts": 1,
    "n_routed_experts": 256,
    "num_experts_per_tok": 8,
    "first_k_dense_replace": 3,
    "kv_lora_rank": 512,
    "qk_rope_head_dim": 64,
}

DEFAULTS: dict[str, dict] = {
    "llama": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
    },
    "mistral": {
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 131072, "sliding_window": 4096,
    },
    "mixtral": {
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 131072, "num_experts_per_tok": 2,
        "num_local_experts": 8,
    },
    "qwen2": {
        "hidden_size": 4096, "intermediate_size": 22016, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32,
        "max_position_embeddings": 32768, "max_window_layers": 28, **_QWEN_WINDOW,
    },
    "qwen3": {
        "hidden_size": 4096, "intermediate_size": 22016, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 128,
        "max_position_embeddings": 32768, "max_window_layers": 28, **_QWEN_WINDOW,
    },
    "qwen3_moe": {
        "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 24,
        "num_attention_heads": 32, "num_key_value_heads": 4,
        "max_position_embeddings": 32768, "decoder_sparse_step": 1,
        "moe_intermediate_size": 768, "num_experts_per_tok": 8, "num_experts": 128,
        **_QWEN_WINDOW,
    },
    "qwen3_next": {
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 48,
        "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
        "max_position_embeddings": 32768, "decoder_sparse_step": 1,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "num_experts_per_tok": 10, "num_experts": 512, "full_attention_interval": 4,
    },
    "gemma3_text": {
        "hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 26,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
        "max_position_embeddings": 131072, "sliding_window": 4096,
        "sliding_window_pattern": 6,
    },
    "gpt_oss": {
        "hidden_size": 2880, "intermediate_size": 2880, "num_hidden_layers": 36,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64,
        "max_position_embeddings": 131072, "sliding_window": 128,
        "num_local_experts": 128, "num_experts_per_tok": 4,
    },
    "deepseek_v3": {**_DEEPSEEK, "max_position_embeddings": 4096},
    "deepseek_v32": {**_DEEPSEEK, "max_position_embeddings": 163840, "index_head_dim": 128,
                     "index_topk": 2048},
    "llama4_text": {
        "hidden_size": 5120, "intermediate_size": 8192, "num_hidden_layers": 48,
        "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
        "max_position_embeddings": 131072, "num_experts_per_tok": 1,
        "num_local_experts": 16, "interleave_moe_layer_step": 1,
        "no_rope_layer_interval": 4, "attention_chunk_size": 8192,
    },
    "jamba": {
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 262144, "num_experts_per_tok": 2,
        "num_experts": 16, "expert_layer_period": 2, "expert_layer_offset": 1,
        "attn_layer_period": 8, "attn_layer_offset": 4,
    },
    # configuration_qwen3_5.py, Qwen3_5TextConfig. full_attention_interval is read in
    # __post_init__ (kwargs.pop("full_attention_interval", 4)), not a class field.
    "qwen3_5_text": {
        "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 32,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
        "max_position_embeddings": 32768, "full_attention_interval": 4,
    },
    # configuration_qwen3_5_moe.py, Qwen3_5MoeTextConfig.
    "qwen3_5_moe_text": {
        "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        "num_key_value_heads": 2, "head_dim": 256, "max_position_embeddings": 32768,
        "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
        "num_experts_per_tok": 8, "num_experts": 256, "full_attention_interval": 4,
    },
    # configuration_gemma4.py, Gemma4TextConfig. global_head_dim (512) is read from
    # kwargs in __post_init__; the 5:1 sliding pattern is hard-coded there.
    "gemma4_text": {
        "hidden_size": 2304, "intermediate_size": 9216, "num_hidden_layers": 30,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256,
        "max_position_embeddings": 131072, "sliding_window": 512,
        "sliding_window_pattern": 6, "global_head_dim": 512, "attention_k_eq_v": False,
        "num_kv_shared_layers": 0, "enable_moe_block": False,
    },
    # configuration_glm4_moe_lite.py, Glm4MoeLiteConfig.
    "glm4_moe_lite": {
        "hidden_size": 2048, "intermediate_size": 10240, "moe_intermediate_size": 1536,
        "num_hidden_layers": 47, "num_attention_heads": 20, "num_key_value_heads": 20,
        "n_shared_experts": 1, "n_routed_experts": 64, "kv_lora_rank": 512,
        "qk_rope_head_dim": 64, "num_experts_per_tok": 4,
        "max_position_embeddings": 202752,
    },
    # configuration_glm_moe_dsa.py, GlmMoeDsaConfig. index_topk_freq and
    # index_skip_topk_offset are read from kwargs in __post_init__.
    "glm_moe_dsa": {
        "hidden_size": 6144, "intermediate_size": 12288, "moe_intermediate_size": 2048,
        "num_hidden_layers": 78, "num_attention_heads": 64, "num_key_value_heads": 64,
        "n_shared_experts": 1, "n_routed_experts": 256, "kv_lora_rank": 512,
        "qk_rope_head_dim": 64, "num_experts_per_tok": 8,
        "max_position_embeddings": 202752, "index_head_dim": 128, "index_topk": 2048,
        "first_k_dense_replace": 3, "index_topk_freq": 1, "index_skip_topk_offset": 2,
    },
    # configuration_nemotron_h.py, NemotronHConfig. The layer list has no usable default.
    "nemotron_h": {
        "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8,
        "head_dim": 128, "max_position_embeddings": 4096, "intermediate_size": 21504,
        "n_routed_experts": 8, "moe_intermediate_size": 7688,
        "moe_shared_expert_intermediate_size": 7688, "num_experts_per_tok": 2,
        "num_nextn_predict_layers": 0,
    },
    # configuration_deepseek_v4.py, DeepseekV4Config.
    "deepseek_v4": {
        "hidden_size": 4096, "moe_intermediate_size": 2048, "num_hidden_layers": 43,
        "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
        "num_experts_per_tok": 6, "n_routed_experts": 256, "n_shared_experts": 1,
        "max_position_embeddings": 1048576, "sliding_window": 128, "index_head_dim": 128,
        "index_topk": 512, "num_nextn_predict_layers": 1,
    },
    # configuration_lfm2.py, Lfm2Config (lines 67-90).
    "lfm2": {
        "hidden_size": 2560, "num_hidden_layers": 32, "num_attention_heads": 32,
        "num_key_value_heads": 8, "max_position_embeddings": 128000,
    },
    # configuration_lfm2_moe.py, Lfm2MoeConfig (lines 66-90).
    "lfm2_moe": {
        "hidden_size": 2048, "intermediate_size": 7168, "moe_intermediate_size": 1792,
        "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 128000, "num_dense_layers": 2, "num_experts_per_tok": 4,
        "num_experts": 32,
    },
    # Phase 9, Tier A. All values are the field defaults of the configuration class in
    # transformers v5.27.1 (paths src/transformers/models/<family>/configuration_<family>.py).
    # A key that is not a default (num_key_value_heads = None -> num_attention_heads) is
    # handled in normalize.py.
    # granite :64-70, granitemoe :60-66 (+ :81-82), olmo :67-73, olmo2 :70-76, olmo3 :65-71 (+ :85).
    "granite": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
    },
    "granitemoe": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
        "num_local_experts": 8, "num_experts_per_tok": 2,
    },
    "olmo": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
    },
    "olmo2": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
    },
    "olmo3": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048, "sliding_window": 4096,
    },
    # olmoe :60-79, flex_olmo :69-90 (OlmoeConfig and FlexOlmoConfig).
    "olmoe": {
        "hidden_size": 2048, "intermediate_size": 2048, "num_hidden_layers": 16,
        "num_attention_heads": 16, "max_position_embeddings": 4096,
        "num_experts_per_tok": 8, "num_experts": 64,
    },
    "flex_olmo": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 4096,
        "num_experts_per_tok": 5, "num_experts": 7,
    },
    # phi :63-72, phi3 :61-80, phimoe :63-81 (max_position_embeddings = 4096 * 32).
    "phi": {
        "hidden_size": 2048, "intermediate_size": 8192, "num_hidden_layers": 24,
        "num_attention_heads": 32, "max_position_embeddings": 2048,
    },
    "phi3": {
        "hidden_size": 3072, "intermediate_size": 8192, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 4096, "sliding_window": None,
    },
    "phimoe": {
        "hidden_size": 4096, "intermediate_size": 6400, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8,
        "max_position_embeddings": 131072, "sliding_window": None,
        "num_experts_per_tok": 2, "num_local_experts": 16,
    },
    # configuration_qwen2_moe.py :76-100.
    "qwen2_moe": {
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 16,
        "max_position_embeddings": 32768, "use_sliding_window": False, "sliding_window": 4096,
        "max_window_layers": 28, "decoder_sparse_step": 1, "moe_intermediate_size": 1408,
        "shared_expert_intermediate_size": 5632, "num_experts_per_tok": 4, "num_experts": 60,
    },
    # glm :56-64 and glm4 :56-64 (identical), glm4_moe :88-111.
    "glm": {
        "hidden_size": 4096, "intermediate_size": 13696, "num_hidden_layers": 40,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "glm4": {
        "hidden_size": 4096, "intermediate_size": 13696, "num_hidden_layers": 40,
        "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
        "max_position_embeddings": 131072,
    },
    "glm4_moe": {
        "hidden_size": 4096, "intermediate_size": 10944, "num_hidden_layers": 46,
        "num_attention_heads": 96, "num_key_value_heads": 8, "max_position_embeddings": 131072,
        "moe_intermediate_size": 1408, "num_experts_per_tok": 8, "n_shared_experts": 1,
        "n_routed_experts": 128, "first_k_dense_replace": 1,
    },
    # configuration_deepseek_v2.py :73-116. num_experts_per_tok has no default (None), so a
    # config without it is refused.
    "deepseek_v2": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048, "first_k_dense_replace": 0,
        "kv_lora_rank": 512, "n_routed_experts": 64, "n_shared_experts": 2,
        "qk_rope_head_dim": 64, "moe_intermediate_size": 1407,
    },
    # configuration_falcon.py :66-81. num_kv_heads (None) is resolved in normalize.py.
    "falcon": {
        "hidden_size": 4544, "num_hidden_layers": 32, "num_attention_heads": 71,
        "new_decoder_architecture": False, "multi_query": True, "max_position_embeddings": 2048,
    },
    # configuration_smollm3.py :72-91.
    "smollm3": {
        "hidden_size": 2048, "intermediate_size": 11008, "num_hidden_layers": 36,
        "num_attention_heads": 16, "num_key_value_heads": 4, "max_position_embeddings": 32768,
        "use_sliding_window": False, "sliding_window": None, "no_rope_layer_interval": 4,
    },
    # configuration_lfm3.py :70-93.
    "lfm3": {
        "hidden_size": 2048, "intermediate_size": 7680, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 4, "max_position_embeddings": 128000,
        "head_dim": 128, "sliding_window": 256,
    },
    # Tier B. The two Qwen2-VL text classes share one set of defaults
    # (configuration_qwen2_vl.py:70-102, configuration_qwen2_5_vl.py:108-125).
    "qwen2_vl_text": {
        "hidden_size": 8192, "intermediate_size": 29568, "num_hidden_layers": 80,
        "num_attention_heads": 64, "num_key_value_heads": 8, "max_position_embeddings": 32768,
        "max_window_layers": 80, **_QWEN_WINDOW,
    },
    "qwen2_5_vl_text": {
        "hidden_size": 8192, "intermediate_size": 29568, "num_hidden_layers": 80,
        "num_attention_heads": 64, "num_key_value_heads": 8, "max_position_embeddings": 32768,
        "max_window_layers": 80, **_QWEN_WINDOW,
    },
    # configuration_qwen3_vl.py:95-107
    "qwen3_vl_text": {
        "hidden_size": 4096, "intermediate_size": 22016, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 32, "head_dim": 128,
        "max_position_embeddings": 128000,
    },
    # configuration_qwen3_vl_moe.py:77-99 (head_dim is None there: hidden_size / heads, :112)
    "qwen3_vl_moe_text": {
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 16, "max_position_embeddings": 128000,
        "decoder_sparse_step": 1, "moe_intermediate_size": 1408, "num_experts_per_tok": 4,
        "num_experts": 60,
    },
    # configuration_granitemoehybrid.py:69-93
    "granitemoehybrid": {
        "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
        "num_attention_heads": 32, "max_position_embeddings": 2048, "num_local_experts": 8,
        "num_experts_per_tok": 2, "shared_intermediate_size": 1024,
    },
    # configuration_falcon_h1.py:55-77
    "falcon_h1": {
        "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
        "num_attention_heads": 32, "num_key_value_heads": 8, "max_position_embeddings": 8192,
    },
    # Remote code (DeciLM): every field comes from config.json, its block_configs, or nothing.
    "nemotron-nas": {},
    "opt": {
        "hidden_size": 768, "num_hidden_layers": 12, "num_attention_heads": 12,
        "max_position_embeddings": 2048,
    },
    "gpt2": {"n_embd": 768, "n_layer": 12, "n_head": 12, "n_positions": 1024},
}


# Llama-Nemotron's own modeling code (not in transformers), at the revision this was read.
NEMOTRON_NAS_CODE = (
    "https://huggingface.co/nvidia/Llama-3_3-Nemotron-Super-49B-v1/blob/"
    "387156d8d6868c19f3472fa607aa9bfc4f662333/configuration_decilm.py"
)


def source_url(model_type: str) -> str:
    """URL of the transformers configuration file for `model_type`."""
    folder = {
        "gemma3_text": "gemma3", "llama4_text": "llama4", "gemma4_text": "gemma4",
        "qwen3_5_text": "qwen3_5", "qwen3_5_moe_text": "qwen3_5_moe",
        "qwen2_vl_text": "qwen2_vl", "qwen2_5_vl_text": "qwen2_5_vl", "qwen3_vl_text": "qwen3_vl",
        "qwen3_vl_moe_text": "qwen3_vl_moe",
    }.get(model_type, model_type)
    if model_type == "nemotron-nas":
        return NEMOTRON_NAS_CODE
    return (
        f"https://github.com/huggingface/transformers/blob/v{TRANSFORMERS_VERSION}"
        f"/src/transformers/models/{folder}/configuration_{folder}.py"
    )
