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
               "index_topk": None})
    moe = fields["moe"]
    assert moe["dense_layer_indices"] == [0, 1, 2]
    assert moe["num_moe_layers"] == 58
    assert (moe["num_experts"], moe["experts_per_token"], moe["num_shared_experts"]) == (256, 8, 1)


def test_deepseek_v32_records_the_indexer_cache():
    fields, _ = normalize(load("deepseek_v3.2"))
    check(fields, attention_layers=[MLA] * 61,
          mla={"kv_lora_rank": 512, "qk_rope_head_dim": 64, "index_head_dim": 128,
               "index_topk": 2048})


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
