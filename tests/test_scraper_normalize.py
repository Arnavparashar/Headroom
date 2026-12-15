"""Normalization tests against real config.json files saved in tests/fixtures/."""

import json
from pathlib import Path

import pytest

from scraper.normalize import UnsupportedArchitecture, normalize

FIXTURES = Path(__file__).parent / "fixtures"
FULL = {"type": "full"}
MLA = {"type": "mla"}
RECURRENT = {"type": "linear_or_recurrent"}


def sliding(size):
    return {"type": "sliding", "window_size": size}


def load(name):
    path = FIXTURES / f"{name}.json"
    if not path.exists():
        pytest.skip(f"{path.name} not downloaded: gated repo, needs HF_TOKEN (tests/fetch_fixtures.py)")
    return json.loads(path.read_text(encoding="utf-8"))


def check(fields, **expected):
    assert {key: fields[key] for key in expected} == expected


def test_llama3_8b():
    config = load("llama3_8b")
    fields, _ = normalize(config)
    check(
        fields,
        text_model_type="llama",
        num_layers=config["num_hidden_layers"],
        num_kv_heads=config["num_key_value_heads"],
        head_dim=config["hidden_size"] // config["num_attention_heads"],
        attention_layers=[FULL] * config["num_hidden_layers"],
        moe=None,
        mla=None,
    )


def test_llama31_8b():
    fields, warnings = normalize(load("llama3.1_8b"))
    check(fields, text_model_type="llama", num_layers=32, num_attention_heads=32,
          num_kv_heads=8, head_dim=128, max_position_embeddings=131072,
          attention_layers=[FULL] * 32, moe=None, mla=None)
    assert warnings == []


def test_gemma3_reads_text_config_and_repeats_the_window_pattern():
    config = load("gemma3_4b")
    fields, _ = normalize(config)
    text = config["text_config"]
    layers = text["num_hidden_layers"]
    check(fields, text_model_type="gemma3_text", multimodal=True, num_layers=layers)
    kinds = [layer["type"] for layer in fields["attention_layers"]]
    assert kinds == ["sliding" if (i + 1) % 6 else "full" for i in range(layers)]


def test_qwen3_8b():
    fields, warnings = normalize(load("qwen3_8b"))
    check(
        fields, num_layers=36, num_attention_heads=32, num_kv_heads=8, hidden_size=4096,
        head_dim=128, max_position_embeddings=40960, attention_layers=[FULL] * 36, moe=None,
    )
    assert warnings == []


def test_qwen3_06b_explicit_head_dim_wins():
    config = load("qwen3_0.6b")
    assert config["hidden_size"] // config["num_attention_heads"] == 64
    fields, _ = normalize(config)
    check(fields, num_layers=28, num_attention_heads=16, num_kv_heads=8, head_dim=128,
          attention_layers=[FULL] * 28)


def test_qwen3_30b_a3b_moe():
    fields, _ = normalize(load("qwen3_30b_a3b"))
    check(fields, num_layers=48, num_kv_heads=4, head_dim=128, attention_layers=[FULL] * 48)
    moe = fields["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"]) == (128, 8, 768)
    assert moe["num_moe_layers"] == 48 and moe["dense_layer_indices"] == []
    assert moe["num_shared_experts"] == 0


def test_gpt_oss_20b_alternates_sliding_and_full():
    fields, _ = normalize(load("gpt_oss_20b"))
    check(fields, num_layers=24, num_attention_heads=64, num_kv_heads=8, head_dim=64,
          attention_layers=[sliding(128), FULL] * 12)
    moe = fields["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"]) == (32, 4, 2880)


def test_mistral_7b_v01_slides_on_every_layer():
    fields, _ = normalize(load("mistral_7b_v0.1"))
    check(fields, num_layers=32, num_attention_heads=32, num_kv_heads=8, head_dim=128,
          max_position_embeddings=32768, attention_layers=[sliding(4096)] * 32, moe=None)


def test_deepseek_v3_mla_and_moe():
    fields, _ = normalize(load("deepseek_v3"))
    check(fields, num_layers=61, num_kv_heads=128, attention_layers=[MLA] * 61,
          num_nextn_predict_layers=1,
          mla={"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": None,
               "index_topk": None, "index_keys": None})
    moe = fields["moe"]
    assert moe["dense_layer_indices"] == [0, 1, 2]
    assert moe["num_moe_layers"] == 58
    assert (moe["num_experts"], moe["experts_per_token"], moe["num_shared_experts"]) == (256, 8, 1)


def test_deepseek_v32_records_the_indexer_cache():
    fields, _ = normalize(load("deepseek_v3.2"))
    check(fields, attention_layers=[MLA] * 61,
          mla={"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128,
               "index_topk": 2048, "index_keys": "fp8_scaled"})


def test_use_sliding_window_false_means_full_attention():
    config = load("qwen2.5_7b")
    assert config["sliding_window"] == 131072 and config["use_sliding_window"] is False
    fields, _ = normalize(config)
    assert fields["attention_layers"] == [FULL] * 28


def test_enabled_sliding_window_respects_max_window_layers():
    config = {**load("qwen2.5_7b"), "use_sliding_window": True, "max_window_layers": 20}
    fields, _ = normalize(config)
    assert fields["attention_layers"] == [FULL] * 20 + [sliding(131072)] * 8


def test_qwen3_next_linear_attention_hybrid():
    fields, _ = normalize(load("qwen3_next_80b"))
    assert fields["attention_layers"] == [RECURRENT, RECURRENT, RECURRENT, FULL] * 12
    assert fields["moe"]["num_shared_experts"] == 1


def test_jamba_mamba_hybrid():
    fields, _ = normalize(load("jamba"))
    full = [i for i, layer in enumerate(fields["attention_layers"]) if layer == FULL]
    assert full == [7, 21]
    assert fields["attention_layers"].count(RECURRENT) == 26
    assert fields["moe"] is None  # this config has a single expert


def test_mixtral_uses_intermediate_size_for_experts():
    fields, _ = normalize(load("mixtral_8x7b"))
    assert fields["moe"]["expert_intermediate_size"] == 14336
    assert fields["moe"]["num_moe_layers"] == 32


def test_gpt2_and_opt_legacy_field_names():
    gpt2, _ = normalize(load("gpt2"))
    check(gpt2, num_layers=12, num_attention_heads=12, num_kv_heads=12, head_dim=64,
          max_position_embeddings=1024, attention_layers=[FULL] * 12)
    opt, _ = normalize(load("opt_125m"))
    check(opt, num_layers=12, num_kv_heads=12, head_dim=64, max_position_embeddings=2048)


# The inputs below are synthetic: they exercise code paths, not real models.

def test_synthetic_llama4_chunked_layers():
    text = {"model_type": "llama4_text", "num_hidden_layers": 8, "attention_chunk_size": 100,
            "num_local_experts": 4, "num_experts_per_tok": 1}
    fields, _ = normalize({"model_type": "llama4", "text_config": text, "vision_config": {}})
    chunked = {"type": "chunked", "chunk_size": 100}
    assert fields["attention_layers"] == [chunked, chunked, chunked, FULL] * 2
    assert fields["multimodal"]


def test_synthetic_defaults_are_named_in_a_warning():
    fields, warnings = normalize({"model_type": "gemma3_text", "num_hidden_layers": 12})
    check(fields, num_attention_heads=8, num_kv_heads=4, head_dim=256)
    assert fields["attention_layers"] == ([sliding(4096)] * 5 + [FULL]) * 2
    assert len(warnings) == 1
    for name in ("num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window_pattern"):
        assert name in warnings[0]
    assert "configuration_gemma3.py" in warnings[0]


def test_synthetic_unknown_layer_type_is_flagged():
    fields, warnings = normalize(
        {"model_type": "llama", "num_hidden_layers": 2, "layer_types": ["full_attention", "banana"]}
    )
    assert fields["attention_layers"][1]["type"] == "unknown"
    assert any("banana" in w for w in warnings)


@pytest.mark.parametrize("config", [
    {"model_type": "somethingnew"},
    {},
    {"model_type": "llama", "hidden_size": None},
])
def test_synthetic_unrecognized_configs_fail_loudly(config):
    with pytest.raises(UnsupportedArchitecture):
        normalize(config)


# ------------------------------------------------------------------ Phase 7 families
# Per-layer rules are read from transformers 5.27.1; the comments in scraper/normalize.py
# cite the files and lines.

NO_CACHE = {"type": "no_cache"}


def test_qwen3_5_is_three_linear_layers_then_one_full():
    fields, warnings = normalize(load("qwen3_5_27b"))
    check(fields, text_model_type="qwen3_5_text", multimodal=True, num_layers=64,
          num_attention_heads=24, num_kv_heads=4, head_dim=256, num_nextn_predict_layers=1,
          moe=None, mla=None)
    kinds = [layer["type"] for layer in fields["attention_layers"]]
    assert kinds == (["linear_or_recurrent"] * 3 + ["full"]) * 16
    assert warnings == []


def test_qwen3_5_without_layer_types_derives_them_from_the_interval():
    config = load("qwen3_5_27b")
    declared = normalize(config)[0]["attention_layers"]
    del config["text_config"]["layer_types"]
    fields, warnings = normalize(config)           # full_attention_interval = 4 is in the config
    assert fields["attention_layers"] == declared and warnings == []
    del config["text_config"]["full_attention_interval"]
    fields, warnings = normalize(config)           # now the transformers default (4) is used, and said
    assert fields["attention_layers"] == declared
    assert "full_attention_interval=4" in warnings[0]


def test_qwen3_5_moe_has_a_shared_expert_in_every_layer():
    fields, _ = normalize(load("qwen3_5_35b_a3b"))
    check(fields, text_model_type="qwen3_5_moe_text", num_layers=40, num_kv_heads=2, head_dim=256)
    assert [layer["type"] for layer in fields["attention_layers"]].count("full") == 10
    moe = fields["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["num_moe_layers"]) == (256, 8, 40)
    assert (moe["num_shared_experts"], moe["shared_expert_intermediate_size"]) == (1, 512)
    assert moe["dense_layer_indices"] == []


def test_gemma4_26b_a4b_full_layers_have_their_own_head_shape():
    fields, _ = normalize(load("gemma4_26b_a4b"))
    check(fields, text_model_type="gemma4_text", num_layers=30, num_attention_heads=16,
          num_kv_heads=8, head_dim=256)
    layers = fields["attention_layers"]
    assert [i for i, layer in enumerate(layers) if layer["type"] == "full"] == [5, 11, 17, 23, 29]
    assert all(layer == {"type": "sliding", "window_size": 1024} for layer in layers if layer["type"] == "sliding")
    assert all(layer == {"type": "full", "head_dim": 512, "num_kv_heads": 2}
               for layer in layers if layer["type"] == "full")
    moe = fields["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"]) == (128, 8, 704)
    assert (moe["shared_expert_intermediate_size"], moe["num_moe_layers"]) == (2112, 30)


def test_gemma4_dense_without_global_kv_override_keeps_the_model_head_count():
    # attention_k_eq_v is false in E2B, so num_global_key_value_heads is not applied.
    fields, _ = normalize(load("gemma4_e2b"))
    fulls = [layer for layer in fields["attention_layers"] if layer["type"] == "full"]
    assert fulls and all(layer == {"type": "full", "head_dim": 512} for layer in fulls)
    assert fields["moe"] is None


def test_gemma4_layers_that_reuse_kv_hold_none():
    fields, _ = normalize(load("gemma4_e2b"))
    layers = fields["attention_layers"]
    # 35 layers, num_kv_shared_layers = 20: layers 15..34 reuse an earlier layer's cache.
    assert [layer["type"] for layer in layers[15:]] == ["no_cache"] * 20
    assert [layer["type"] for layer in layers[:15]].count("sliding") == 12
    assert [layer["type"] for layer in layers[:15]].count("full") == 3


def test_gemma4_refuses_what_it_cannot_read():
    config = load("gemma4_26b_a4b")
    config["text_config"]["use_bidirectional_attention"] = "all"
    with pytest.raises(UnsupportedArchitecture, match="bidirectional"):
        normalize(config)
    config = load("gemma4_26b_a4b")
    config["text_config"]["per_layer_config"] = {"0": {"head_dim": 1}}
    with pytest.raises(UnsupportedArchitecture, match="per_layer_config"):
        normalize(config)


def test_glm4_moe_lite_is_mla_with_a_dense_first_layer():
    fields, _ = normalize(load("glm4_7_flash"))
    check(fields, text_model_type="glm4_moe_lite", num_layers=47, head_dim=64,
          attention_layers=[MLA] * 47, num_nextn_predict_layers=1,
          mla={"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": None,
               "index_topk": None, "index_keys": None})
    moe = fields["moe"]
    assert moe["dense_layer_indices"] == [0] and moe["num_moe_layers"] == 46
    assert (moe["num_experts"], moe["experts_per_token"], moe["shared_expert_intermediate_size"]) == (64, 4, 1536)


def test_glm4_moe_lite_refuses_a_dense_prefix_that_transformers_would_ignore():
    config = load("glm4_7_flash")
    config["first_k_dense_replace"] = 3
    with pytest.raises(UnsupportedArchitecture, match="first_k_dense_replace"):
        normalize(config)


def test_glm_moe_dsa_without_indexer_types_runs_the_indexer_in_every_layer():
    fields, _ = normalize(load("glm5"))
    check(fields, text_model_type="glm_moe_dsa", num_layers=78,
          attention_layers=[{"type": "mla", "has_indexer": True}] * 78,
          mla={"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128,
               "index_topk": 2048, "index_keys": "kv_precision"})
    assert fields["moe"]["dense_layer_indices"] == [0, 1, 2]


def test_glm_moe_dsa_shared_layers_have_no_indexer():
    fields, _ = normalize(load("glm5_2"))
    flags = [layer["has_indexer"] for layer in fields["attention_layers"]]
    assert sum(flags) == 21 and len(flags) == 78
    assert [i for i, flag in enumerate(flags) if flag][:5] == [0, 1, 2, 6, 10]
    assert all(layer["type"] == "mla" for layer in fields["attention_layers"])


def test_glm_moe_dsa_derives_indexer_types_from_frequency_and_offset():
    config = load("glm5_2")
    explicit = config.pop("indexer_types")
    fields, _ = normalize(config)   # index_topk_freq 4 and index_skip_topk_offset 3 in the config
    assert [layer["has_indexer"] for layer in fields["attention_layers"]] == [m == "full" for m in explicit]


def test_nemotron_h_only_attention_layers_cache_and_mamba_keeps_a_state():
    fields, _ = normalize(load("nemotron3_super_120b"))
    check(fields, text_model_type="nemotron_h", num_layers=88, num_kv_heads=2, head_dim=128,
          num_nextn_predict_layers=1)
    kinds = [layer["type"] for layer in fields["attention_layers"]]
    assert (kinds.count("full"), kinds.count("linear_or_recurrent"), kinds.count("no_cache")) == (8, 40, 40)
    pattern = load("nemotron3_super_120b")["hybrid_override_pattern"]
    assert kinds == [{"*": "full", "M": "linear_or_recurrent", "E": "no_cache"}[c] for c in pattern]


def test_nemotron_h_experts_have_two_matrices_and_a_latent_input():
    moe = normalize(load("nemotron3_super_120b"))[0]["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"]) == (512, 22, 2688)
    assert (moe["matrices_per_expert"], moe["expert_input_size"]) == (2, 1024)   # moe_latent_size
    assert moe["num_moe_layers"] == 40 and moe["shared_expert_intermediate_size"] == 5376
    nano = normalize(load("nemotron3_nano_30b"))[0]["moe"]
    assert (nano["matrices_per_expert"], nano["expert_input_size"]) == (2, 2688)   # hidden_size


def test_nemotron_h_without_a_layer_list_is_refused_not_defaulted():
    config = load("nemotron3_nano_30b")
    del config["hybrid_override_pattern"]
    with pytest.raises(UnsupportedArchitecture, match="hybrid_override_pattern"):
        normalize(config)


def test_deepseek_v4_is_understood_but_its_cache_is_not_modelled():
    fields, warnings = normalize(load("deepseek_v4_flash"))
    check(fields, text_model_type="deepseek_v4", num_layers=43, num_kv_heads=1, head_dim=512,
          num_nextn_predict_layers=1, mla=None)
    assert {layer["type"] for layer in fields["attention_layers"]} == {"unknown"}
    assert "not modelled" in fields["attention_layers"][0]["reason"]
    assert fields["moe"]["num_moe_layers"] == 43 and fields["moe"]["num_shared_experts"] == 1
    assert any("not modelled" in w for w in warnings)


def test_gemma2_and_bloom_stay_unsupported():
    for name in ("gemma2", "bloom"):
        with pytest.raises(UnsupportedArchitecture, match="not supported"):
            normalize({"model_type": name})


# ------------------------------------------------------------------ Phase 9: LFM2, Nemotron-H legacy names
# Paths are src/transformers/... in v5.27.1 (see the comments in scraper/normalize.py).

def test_lfm2_names_attention_layers_by_full_attn_idxs_when_there_is_no_layer_types():
    config = load("lfm2_1_2b")
    assert "layer_types" not in config and config["full_attn_idxs"] == [2, 5, 8, 10, 12, 14]
    fields, _ = normalize(config)   # configuration_lfm2.py:92-98
    check(fields, text_model_type="lfm2", num_layers=16, num_kv_heads=8, head_dim=64, moe=None)
    kinds = [layer["type"] for layer in fields["attention_layers"]]
    assert [i for i, k in enumerate(kinds) if k == "full"] == config["full_attn_idxs"]
    assert kinds.count("linear_or_recurrent") == 10   # the "conv" layers: a fixed conv state


def test_lfm2_moe_reads_layer_types_and_has_three_matrix_experts_after_the_dense_layers():
    config = load("lfm2_8b_a1b")
    fields, _ = normalize(config)
    check(fields, text_model_type="lfm2_moe", num_layers=24, num_kv_heads=8, head_dim=64)
    assert [layer["type"] for layer in fields["attention_layers"]] == [
        {"full_attention": "full", "conv": "linear_or_recurrent"}[t] for t in config["layer_types"]
    ]
    moe = fields["moe"]   # modeling_lfm2_moe.py:514-517 (dense below num_dense_layers) and 132-140
    assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"]) == (32, 4, 1792)
    assert (moe["matrices_per_expert"], moe["expert_input_size"], moe["num_shared_experts"]) == (3, 2048, 0)
    assert moe["dense_layer_indices"] == [0, 1] and moe["num_moe_layers"] == 22


def test_lfm2_vl_wrapper_is_read_through_its_text_config():
    fields, _ = normalize(load("lfm2_vl_1_6b"))
    check(fields, text_model_type="lfm2", multimodal=True, num_layers=16, num_kv_heads=8)
    assert [i for i, l in enumerate(fields["attention_layers"]) if l["type"] == "full"] == [2, 5, 8, 10, 12, 14]


def test_lfm2_with_neither_layer_list_is_all_attention_as_the_transformers_default_is():
    config = {k: v for k, v in load("lfm2_1_2b").items() if k != "full_attn_idxs"}
    assert {l["type"] for l in normalize(config)[0]["attention_layers"]} == {"full"}


def test_lfm2_moe_without_layer_types_and_bad_full_attn_idxs_are_not_guessed():
    config = {k: v for k, v in load("lfm2_8b_a1b").items() if k != "layer_types"}
    fields, warnings = normalize(config)
    assert {l["type"] for l in fields["attention_layers"]} == {"unknown"} and "no layer_types" in warnings[0]
    with pytest.raises(UnsupportedArchitecture, match="full_attn_idxs"):
        normalize({**load("lfm2_1_2b"), "full_attn_idxs": [2, 99]})


def test_nemotron_h_legacy_block_names_are_renamed_as_transformers_does():
    config = load("nemotron3_ultra_550b")
    assert set(config["layers_block_type"]) == {"mamba", "moe", "attention"}   # legacy words
    fields, _ = normalize(config)
    kinds = [layer["type"] for layer in fields["attention_layers"]]
    assert (kinds.count("full"), kinds.count("linear_or_recurrent"), kinds.count("no_cache")) == (12, 48, 48)
    renamed = {**config, "layers_block_type": [
        {"mamba": "linear_attention", "attention": "full_attention"}.get(b, b) for b in config["layers_block_type"]
    ]}
    assert normalize(renamed)[0] == fields   # the new words give the identical record


# ------------------------------------------------- Phase 9, Tier A: plain decoder LLM families

def kinds(fields):
    return [layer["type"] for layer in fields["attention_layers"]]


def test_tier_a_fixtures_all_normalize_without_unknown_layers():
    for name in ("granite_3_0_8b", "granitemoe_3b_a800m", "olmo_1b", "olmo2_32b", "olmo3_7b", "olmoe_1b_7b",
                 "flex_olmo_bar_2x7b", "phi_2", "phi3_mini_4k", "phimoe_3_5", "qwen2_moe_a2_7b",
                 "glm_4_9b_chat_hf", "glm4_9b_0414", "glm4_5_air", "deepseek_v2_lite", "falcon_7b",
                 "falcon_40b", "smollm3_3b", "lfm3_1_7b"):
        fields, _ = normalize(load(name))
        assert "unknown" not in kinds(fields), name


def test_moe_layouts_of_the_new_families():
    # Every layer sparse, three matrices per expert, no shared expert: granitemoe, olmoe, flex_olmo, phimoe.
    for name, experts, top, size, layers in [
        ("granitemoe_3b_a800m", 40, 8, 512, 32), ("olmoe_1b_7b", 64, 8, 1024, 16),
        ("flex_olmo_bar_2x7b", 2, 2, 11008, 32), ("phimoe_3_5", 16, 2, 6400, 32),
    ]:
        moe = normalize(load(name))[0]["moe"]
        assert (moe["num_experts"], moe["experts_per_token"], moe["expert_intermediate_size"], moe["num_moe_layers"]) \
            == (experts, top, size, layers), name
        assert moe["num_shared_experts"] == 0 and moe["matrices_per_expert"] == 3
    # qwen2_moe: all 24 layers sparse plus one shared expert of 5,632.
    moe = normalize(load("qwen2_moe_a2_7b"))[0]["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["num_moe_layers"]) == (60, 4, 24)
    assert (moe["num_shared_experts"], moe["shared_expert_intermediate_size"]) == (1, 5632)
    # glm4_moe: layer 0 dense (first_k_dense_replace 1), 45 sparse, shared = 1 x 1,408.
    moe = normalize(load("glm4_5_air"))[0]["moe"]
    assert (moe["num_experts"], moe["num_moe_layers"], moe["dense_layer_indices"]) == (128, 45, [0])
    assert moe["shared_expert_intermediate_size"] == 1408
    # deepseek_v2 (Lite): layer 0 dense, 26 sparse, 2 shared experts of 1,408 = 2,816.
    moe = normalize(load("deepseek_v2_lite"))[0]["moe"]
    assert (moe["num_experts"], moe["experts_per_token"], moe["num_moe_layers"]) == (64, 6, 26)
    assert moe["shared_expert_intermediate_size"] == 2816 and moe["dense_layer_indices"] == [0]


def test_derived_layer_rules_without_layer_types():
    # olmo3: sliding unless (i + 1) % 4 == 0.
    config = {k: v for k, v in load("olmo3_7b").items() if k != "layer_types"}
    assert kinds(normalize(config)[0]) == (["sliding"] * 3 + ["full"]) * 8
    # lfm3: full when i % 4 == 2, sliding when i % 4 == 0 and i > 0, else conv.
    config = {k: v for k, v in load("lfm3_1_7b").items() if k != "layer_types"}
    layers = kinds(normalize({**config, "num_hidden_layers": 8})[0])
    assert layers == ["linear_or_recurrent", "linear_or_recurrent", "full", "linear_or_recurrent",
                      "sliding", "linear_or_recurrent", "full", "linear_or_recurrent"]
    # qwen2_moe: with the window on, even-index layers below max_window_layers slide.
    config = {**load("qwen2_moe_a2_7b"), "use_sliding_window": True, "sliding_window": 100, "max_window_layers": 6}
    layers = normalize(config)[0]["attention_layers"]
    assert [i for i, l in enumerate(layers) if l["type"] == "sliding"] == [0, 2, 4]
    assert layers[0] == sliding(100) and layers[1] == FULL and layers[6] == FULL
    # smollm3: only no-RoPE layers (every 4th) slide, and only with use_sliding_window and a window.
    config = {**load("smollm3_3b"), "use_sliding_window": True, "sliding_window": 50, "num_hidden_layers": 8}
    config.pop("layer_types", None); config.pop("no_rope_layers", None)
    layers = normalize(config)[0]["attention_layers"]
    assert [i for i, l in enumerate(layers) if l["type"] == "sliding"] == [3, 7]


def test_declared_sliding_layers_without_the_switch_are_not_guessed():
    for name, key in [("smollm3_3b", "smollm3"), ("qwen2_moe_a2_7b", "qwen2_moe")]:
        config = {**load(name), "use_sliding_window": False, "sliding_window": 64,
                  "layer_types": ["sliding_attention"] + ["full_attention"] * (load(name)["num_hidden_layers"] - 1)}
        assert normalize(config)[0]["attention_layers"][0]["type"] == "unknown", key


def test_a_plain_family_with_a_window_key_is_refused_not_guessed():
    # granite ignores sliding_window, but the transformers cache would build a sliding layer from
    # the leftover attribute (configuration_utils.py:507-510, cache_utils.py:2234-2238).
    fields, warnings = normalize({**load("granite_3_0_8b"), "sliding_window": 1024})
    assert set(kinds(fields)) == {"unknown"} and "granite ignores" in warnings[0]
    assert set(kinds(normalize({**load("granite_3_0_8b"), "sliding_window": None})[0])) == {"full"}


def test_falcon_kv_heads():
    config = load("falcon_7b")
    check(normalize(config)[0], num_kv_heads=1, head_dim=64, num_layers=32)
    # Without multi_query and without num_kv_heads every head has its own K and V.
    check(normalize({**config, "multi_query": False})[0], num_kv_heads=71)
    check(normalize({**config, "multi_query": False, "num_kv_heads": 8})[0], num_kv_heads=8)
    check(normalize(load("falcon_40b"))[0], num_kv_heads=8, head_dim=64)
    with pytest.raises(UnsupportedArchitecture, match="num_kv_heads"):
        normalize({**config, "num_kv_heads": 0})


def test_deepseek_v2_is_mla_without_an_indexer():
    fields, _ = normalize(load("deepseek_v2_lite"))
    assert set(kinds(fields)) == {"mla"} and fields["mla"] == {
        "kv_lora_rank": 512, "qk_rope_head_dim": 64,
        "index_head_dim": None, "index_topk": None, "index_keys": None,
    }
    with pytest.raises(UnsupportedArchitecture, match="num_experts_per_tok"):
        normalize({k: v for k, v in load("deepseek_v2_lite").items() if k != "num_experts_per_tok"})


# --------------------------------------------------------------------- Tier B families

def test_flat_qwen2_vl_configs_are_read_as_their_text_decoder():
    # Hub configs are flat; transformers splits them into a text_config (configuration_qwen2_vl.py:169-177).
    for name, window_layers in (("qwen2_vl_7b", 28), ("qwen2_5_vl_7b", 28)):
        fields, warnings = normalize(load(name))
        check(fields, num_layers=28, num_attention_heads=28, num_kv_heads=4, head_dim=128, multimodal=True,
              attention_layers=[FULL] * window_layers, rope_scaling=None)   # "mrope" is not scaling
        assert warnings == []
    assert normalize(load("qwen2_vl_7b"))[0]["text_model_type"] == "qwen2_vl_text"
    assert normalize(load("qwen2_5_vl_7b"))[0]["text_model_type"] == "qwen2_5_vl_text"


def test_qwen2_vl_sliding_window_only_when_switched_on():
    config = load("qwen2_vl_7b")
    assert set(layer["type"] for layer in normalize(config)[0]["attention_layers"]) == {"full"}
    # With use_sliding_window on, layers from max_window_layers (here 20) on slide
    # (configuration_qwen2_vl.py:113-121).
    on = normalize({**config, "use_sliding_window": True, "max_window_layers": 20})[0]["attention_layers"]
    assert on == [FULL] * 20 + [sliding(32768)] * 8
    # A declared "sliding_attention" with the switch off is refused, not guessed.
    declared = normalize({**config, "layer_types": ["sliding_attention"] * 28})[0]["attention_layers"]
    assert declared[0]["type"] == "unknown"


def test_qwen3_vl_nested_text_configs():
    dense = normalize(load("qwen3_vl_8b"))[0]
    check(dense, text_model_type="qwen3_vl_text", num_layers=36, num_kv_heads=8, head_dim=128, multimodal=True,
          max_position_embeddings=262144, moe=None)
    moe = normalize(load("qwen3_vl_235b_a22b"))[0]
    check(moe["moe"], num_experts=128, experts_per_token=8, expert_intermediate_size=1536,
          num_moe_layers=94, matrices_per_expert=3, num_shared_experts=0)
    assert moe["text_model_type"] == "qwen3_vl_moe_text" and set(l["type"] for l in moe["attention_layers"]) == {"full"}


def test_a_qwen3_vl_config_with_a_window_key_is_refused_not_guessed():
    config = load("qwen3_vl_8b")
    config["text_config"]["sliding_window"] = 4096
    assert normalize(config)[0]["attention_layers"][0]["type"] == "unknown"


def test_granitemoehybrid_layer_names_are_the_legacy_ones_transformers_remaps():
    # configuration_utils.py:93-99: "mamba" -> "linear_attention", "attention" -> "full_attention".
    fields, warnings = normalize(load("granite_4_0_h_micro"))
    types = [layer["type"] for layer in fields["attention_layers"]]
    assert types.count("full") == 4 and types.count("linear_or_recurrent") == 36
    assert [i for i, t in enumerate(types) if t == "full"] == [5, 15, 25, 35]
    check(fields, num_kv_heads=8, head_dim=64, moe=None)       # num_local_experts is 0: shared MLP only
    new_names = normalize({**load("granite_4_0_h_micro"), "layer_types": ["linear_attention", "full_attention"] * 20})[0]
    assert [l["type"] for l in new_names["attention_layers"][:2]] == ["linear_or_recurrent", "full"]


def test_granitemoehybrid_experts_and_defaults():
    fields = normalize(load("granite_4_0_h_small"))[0]
    # 72 experts of intermediate_size 768, 10 per token, one shared MLP of 1,536, in all 40 layers.
    check(fields["moe"], num_experts=72, experts_per_token=10, expert_intermediate_size=768,
          num_shared_experts=1, shared_expert_intermediate_size=1536, num_moe_layers=40, matrices_per_expert=3)
    # No layer_types: every layer is Mamba (configuration_granitemoehybrid.py:116-117).
    config = load("granite_4_0_h_micro")
    del config["layer_types"]
    assert set(l["type"] for l in normalize(config)[0]["attention_layers"]) == {"linear_or_recurrent"}
    # The alias layers_block_type is read like layer_types.
    config["layers_block_type"] = ["attention"] * 40
    assert normalize(config)[0]["attention_layers"] == [FULL] * 40


def test_nemotron_nas_reads_block_configs():
    fields, warnings = normalize(load("nemotron_nas_super_49b"))
    check(fields, num_layers=80, num_attention_heads=64, num_kv_heads=8, head_dim=128)
    types = [l["type"] for l in fields["attention_layers"]]
    assert types.count("full") == 49 and types.count("no_cache") == 31 and "unknown" not in types
    assert warnings == []
    # 51B: layers with their own head count carry it; replace_with_linear has no cache.
    layers = normalize(load("nemotron_nas_51b"))[0]["attention_layers"]
    assert sorted(l.get("num_kv_heads") for l in layers if l["type"] == "full" and "num_kv_heads" in l) == [1, 1, 1, 2, 2, 2, 2, 2, 2, 4]
    assert sum(l["type"] == "no_cache" for l in layers) == 26


def test_nemotron_nas_windows_and_bad_groups_are_not_guessed():
    config = load("nemotron_nas_super_49b")
    attention = next(b["attention"] for b in config["block_configs"] if not b["attention"]["no_op"])
    attention["window_length"] = 1024
    assert sum(l["type"] == "unknown" for l in normalize(config)[0]["attention_layers"]) >= 1
    broken = load("nemotron_nas_super_49b")
    next(b["attention"] for b in broken["block_configs"] if not b["attention"]["no_op"])["n_heads_in_group"] = 7
    assert any("does not divide" in l.get("reason", "") for l in normalize(broken)[0]["attention_layers"])
    short = load("nemotron_nas_super_49b")
    short["block_configs"] = short["block_configs"][:10]
    with pytest.raises(UnsupportedArchitecture, match="block_configs"):
        normalize(short)


def test_falcon_h1_layers_are_attention_plus_a_fixed_state():
    fields, warnings = normalize(load("falcon_h1_7b"))
    check(fields, num_layers=44, num_kv_heads=2, head_dim=128, moe=None)
    assert fields["attention_layers"] == [{"type": "full_with_state"}] * 44 and warnings == []
    # A leftover window key is refused, as for the plain families.
    windowed = normalize({**load("falcon_h1_7b"), "sliding_window": 4096})[0]["attention_layers"]
    assert windowed[0]["type"] == "unknown" and "sliding_window" in windowed[0]["reason"]
