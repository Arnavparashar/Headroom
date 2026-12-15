"""Golden tests for engine/. Expected values are worked out by hand in the comments."""

import ast
import json
from pathlib import Path

import pytest

from engine.context import ContextLimits, context_limits
from engine.data import load_models
from engine.formats import FORMATS, native_format
from engine.gpu_fit import DOES_NOT_FIT, FITS, UNAVAILABLE, fit, max_context, tensor_parallel_problem
from engine.memory import (
    active_weight_bytes, kv_bytes, kv_elements, model_weight_bytes, weight_bytes,
)
from engine.results import APPROXIMATE, EXACT, LOWER_ESTIMATE, UPPER_BOUND
from engine.settings import GIB, Settings
from engine.speed import decode_ceiling, kv_bytes_read
from scraper.normalize import normalize

ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
FULL = {"type": "full"}


def record(fields=None, **extra):
    """A model record with the keys the engine reads."""
    base = {
        "param_count": 1_000_000, "param_count_reliable": True, "warnings": [],
        "active_params": 1_000_000, "moe": None, "mla": None,
        "num_nextn_predict_layers": 0, "max_position_embeddings": 1_000_000,
    }
    return {**base, **(fields or {}), **extra}


def dense(layers, heads=32, kv_heads=8, head_dim=128, **extra):
    return record(
        num_attention_heads=heads, num_kv_heads=kv_heads, head_dim=head_dim,
        attention_layers=layers, **extra,
    )


def fixture_record(name, **extra):
    config = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return record(normalize(config)[0], **extra)


def gpu(memory_gib=80, fraction=0.92, counts=(1, 2, 4, 8), bandwidth=3350):
    return {
        "id": "test-gpu", "name": "Test GPU", "memory_gib": memory_gib,
        "usable_fraction": fraction, "allowed_counts": list(counts),
        "multi_gpu": len(counts) > 1, "memory_bandwidth_gbps": bandwidth,
    }


# The fields the Qwen3 8B config gives: 36 full layers, 32 heads, 8 KV heads, head_dim 128.
QWEN3_8B = dense([FULL] * 36)


# ---------------------------------------------------------------- KV cache

def test_qwen3_8b_kv_matches_raschka():
    # per token: 36 layers x 2 (K and V) x 8 KV heads x 128 = 73,728
    elements = kv_elements(QWEN3_8B, 1)
    assert elements.value == 73_728
    # 73,728 x 32,768 tokens x batch 1 x 2 bytes = 4,831,838,208
    size = kv_bytes(kv_elements(QWEN3_8B, 32_768), batch=1, kv_bits=16)
    assert size.value == 4_831_838_208
    assert size.exactness == EXACT and size.warnings == ()


def test_deepseek_v3_mla():
    # per token: 61 layers x (512 + 64), no factor of 2 = 35,136
    elements = kv_elements(fixture_record("deepseek_v3"), 1)
    assert elements.value == 61 * 576 == 35_136
    assert [p.name for p in elements.parts] == ["mla_latent"]


def test_deepseek_v32_keeps_the_indexer_separate():
    parts = {p.name: p for p in kv_elements(fixture_record("deepseek_v3.2"), 1).parts}
    assert parts["mla_latent"].elements == 35_136          # same as V3
    assert parts["indexer_keys"].elements == 61 * 128 == 7_808
    assert parts["indexer_scales"].elements == 61          # one per 128 values
    assert (parts["indexer_keys"].bits, parts["indexer_scales"].bits) == (8, 32)


@pytest.mark.parametrize("kv_bits", [32, 16, 8, 4])
def test_indexer_precision_does_not_follow_kv_bits(kv_bits):
    elements = kv_elements(fixture_record("deepseek_v3.2"), 1)
    # latent follows kv_bits; keys stay 7,808 bytes and scales 61 x 4 = 244 bytes
    expected = 35_136 * kv_bits / 8 + 7_808 + 244
    assert kv_bytes(elements, 1, kv_bits).value == expected


def test_sliding_layers_stop_growing_at_the_window():
    window = {"type": "sliding", "window_size": 100}
    model = dense([FULL, window, FULL, window], heads=4, kv_heads=2, head_dim=4)
    # per layer per token: 2 x 2 x 4 = 16
    assert kv_elements(model, 50).value == 4 * 16 * 50        # 3,200
    assert kv_elements(model, 100).value == 4 * 16 * 100      # 6,400
    # beyond the window only the two full layers grow: 32,000 + 3,200
    assert kv_elements(model, 1000).value == 2 * 16 * 1000 + 2 * 16 * 100 == 35_200


def test_chunked_layers_are_capped_and_approximate():
    model = dense([{"type": "chunked", "chunk_size": 100}], kv_heads=2, head_dim=4)
    result = kv_elements(model, 1000)
    assert result.value == 2 * 2 * 4 * 100 and result.exactness == APPROXIMATE


def test_recurrent_layers_add_nothing_but_warn():
    model = dense([{"type": "linear_or_recurrent"}, FULL], kv_heads=2, head_dim=4)
    result = kv_elements(model, 10)
    assert result.value == 2 * 2 * 4 * 10
    assert result.exactness == APPROXIMATE and "not included" in result.warnings[0]


def test_unknown_layer_makes_the_whole_cache_unavailable():
    model = dense([FULL, {"type": "unknown", "reason": "banana"}])
    elements = kv_elements(model, 100)
    assert elements.value is None and "banana" in elements.reason
    size = kv_bytes(elements)
    assert size.value is None and "banana" in size.reason
    report = fit(model, Settings(), gpu())
    assert report.status == UNAVAILABLE and "banana" in report.message
    assert max_context(model, Settings(), gpu(), 1).value is None


def test_quantized_kv_is_labelled_approximate():
    assert kv_bytes(kv_elements(QWEN3_8B, 8), 1, 8).exactness == APPROXIMATE


def test_context_above_the_model_maximum_warns():
    model = dense([FULL], max_position_embeddings=1000)
    result = kv_elements(model, 2000)
    assert result.value == 2 * 8 * 128 * 2000
    assert "exceeds" in result.warnings[0]


QWEN3_CARD = {
    "native_context": 32_768, "extended_context": 131_072, "extension": "YaRN", "factor": 4,
    "extension_caveat": "static YaRN may hurt quality on shorter texts",
    "source_url": "https://example.invalid/card",
}


def test_qwen3_has_no_warning_up_to_the_default_limit():
    model = load_models()["Qwen/Qwen3-8B"]
    for tokens in (32_768, 32_769, 40_960):
        assert kv_elements(model, tokens).warnings == ()


def test_qwen3_warning_above_the_default_limit():
    model = load_models()["Qwen/Qwen3-8B"]
    warning = kv_elements(model, 40_961).warnings[0]
    for text in (
        "default limit of 40,960",
        "YaRN must be enabled",
        "rope_type yarn, factor 4.0, original_max_position_embeddings 32768",
        "static YaRN may hurt quality on shorter texts",
        "Native 32,768 and extended 131,072 are from the model card",
        "https://huggingface.co/Qwen/Qwen3-8B/",
    ):
        assert text in warning
    assert "above the extended limit" not in warning
    assert "above the extended limit" in kv_elements(model, 131_073).warnings[0]


def test_card_without_an_extension_does_not_mention_yarn():
    model = load_models()["Qwen/Qwen3-0.6B"]
    warning = kv_elements(model, 50_000).warnings[0]
    assert "no extended limit is stated" in warning and "YaRN" not in warning


def test_yarn_config_native_is_the_original_length():
    # DeepSeek V3: 4,096 x 40 = 163,840 = max_position_embeddings
    model = fixture_record("deepseek_v3", max_position_embeddings=163_840)
    limits = context_limits(model)
    assert (limits.native, limits.extended, limits.method) == (4096, 163_840, "YaRN factor 40")
    assert limits.native_label == "pre-YaRN length"
    warning = kv_elements(model, 200_000).warnings[0]
    assert "Pre-YaRN length 4,096" in warning and "extended limit 163,840" in warning


def test_llama3_factor_is_not_a_length_multiplier():
    model = fixture_record("llama3.1_8b")
    limits = context_limits(model)
    # 8,192 x 8 = 65,536, yet the declared maximum is 131,072
    assert (limits.native, limits.extended) == (8192, 131_072)
    assert limits.method == "llama3 rope scaling" and "factor" not in limits.method
    assert limits.native_label == "pre-scaling length"


def test_no_rope_scaling_and_no_card_means_one_limit():
    model = dense([FULL], max_position_embeddings=1000)
    assert context_limits(model) == ContextLimits(1000)


def test_max_context_reports_the_default_and_extended_limits():
    # 2 GiB GPU: 2^29 bytes are left for KV, at 2^13 bytes per token -> 65,536 tokens
    model = dense([FULL] * 2, param_count=2**28, max_position_embeddings=40_960,
                  card_context=QWEN3_CARD)
    best = max_context(model, Settings(), gpu(2, 1.0, (1,)), 1)
    assert (best.lower_kind, best.lower_limit, best.lower_value) == ("default", 40_960, 40_960)
    assert (best.limit, best.value) == (131_072, 65_536)


def test_max_context_lower_figure_is_native_for_config_rope_scaling():
    model = fixture_record("deepseek_v3", max_position_embeddings=163_840, param_count=1000)
    best = max_context(model, Settings(), gpu(), 1)
    assert (best.lower_kind, best.lower_limit, best.limit) == ("pre-YaRN length", 4096, 163_840)


def test_unknown_mtp_status_is_not_silently_ignored():
    model = record(num_nextn_predict_layers=None)
    result = model_weight_bytes(model, FORMATS["BF16"], include_mtp=False)
    assert result.value == 2_000_000 and result.exactness == UPPER_BOUND
    assert "was not applied" in result.warnings[0]


def test_include_mtp_is_ignored_for_models_without_mtp():
    model = record()
    assert model_weight_bytes(model, FORMATS["BF16"], include_mtp=False) == model_weight_bytes(model, FORMATS["BF16"])


def test_cited_context_limits_are_complete_and_consistent():
    entries = json.loads((ROOT / "data" / "context_limits.json").read_text(encoding="utf-8"))
    for entry in entries:
        assert entry["source_url"].startswith(f"https://huggingface.co/{entry['repo_id']}/blob/")
        if entry["extended_context"]:
            assert entry["native_context"] * entry["factor"] == entry["extended_context"]
            assert entry["extension_caveat"]
    qwen = load_models()["Qwen/Qwen3-8B"]
    assert context_limits(qwen).native == 32_768 and context_limits(qwen).extended == 131_072


# ---------------------------------------------------------------- weights and formats

def test_format_bits_per_weight():
    expected = {
        "FP32": 32, "BF16": 16, "FP16": 16, "FP8": 8, "INT8": 8,
        "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5, "Q4_0": 4.5,
        "Q5_K_M": 5.7036, "Q4_K_M": 4.8944,
        "AWQ_4BIT": 4.15625, "GPTQ_4BIT": 4.15625,     # 4 + 16/128 + 4/128
        "MXFP4": 4.25,                                  # 4 + 8/32
    }
    assert {f.id: f.bpw for f in FORMATS.values()} == expected
    approximate = {f.id for f in FORMATS.values() if f.exactness == APPROXIMATE}
    assert approximate == {"AWQ_4BIT", "GPTQ_4BIT", "MXFP4"}
    # Every GGUF format is a lower estimate without a real file, even Q8_0 and Q6_K: a file is
    # not one block type. They are flagged as GGUF so a real file can replace the table figure.
    gguf = {f.id for f in FORMATS.values() if f.gguf}
    assert gguf == {"Q8_0", "Q6_K", "Q5_K", "Q4_K", "Q4_0", "Q5_K_M", "Q4_K_M"}
    assert all(FORMATS[f].exactness == LOWER_ESTIMATE for f in gguf)


def test_weight_bytes():
    assert weight_bytes(8_000_000, FORMATS["Q4_0"]) == 4_500_000


def test_mtp_weights_are_counted_unless_switched_off():
    model = record(param_count=1000, mtp_params=100, num_nextn_predict_layers=1)
    assert model_weight_bytes(model, FORMATS["BF16"]).value == 2000
    assert model_weight_bytes(model, FORMATS["BF16"], include_mtp=False).value == 1800
    unmeasured = {**model, "mtp_params": None}
    assert model_weight_bytes(unmeasured, FORMATS["BF16"], include_mtp=False).value is None


@pytest.mark.parametrize("extra", [
    {"param_count": None, "param_count_reliable": None},
    {"param_count_reliable": False},
    {"param_count_reliable": None},
])
def test_untrusted_parameter_count_gives_no_weight_figure(extra):
    result = model_weight_bytes(record(**extra), FORMATS["BF16"])
    assert result.value is None and result.reason


def test_native_fp8_checkpoint_with_bf16_tensors_is_approximate():
    model = record(param_count=1000, quant_method="fp8",
                   safetensors_dtypes={"F8_E4M3": 900, "BF16": 100})
    result = model_weight_bytes(model, FORMATS["FP8"])
    assert result.value == 1000 and result.exactness == APPROXIMATE


# gpt-oss-20b's own counts, as the Hub reports them
GPT_OSS = record(
    param_count=20_914_757_184, active_params=4_193_246_784, quant_method="mxfp4",
    safetensors_dtypes={"BF16": 1_804_459_584, "U8": 19_110_297_600},
)


def test_mxfp4_native_matches_the_checkpoint_file_bytes():
    # 19,110,297,600 x 4.25 / 8 = 10,152,345,600; plus 1,804,459,584 x 2
    # = 13,761,264,768, the size of the tensors in the repository's headers
    result = model_weight_bytes(GPT_OSS, FORMATS["MXFP4"])
    assert result.value == 13_761_264_768 and result.exactness == APPROXIMATE
    assert native_format(GPT_OSS) == "MXFP4"


def test_mxfp4_speed_skips_only_the_inactive_mxfp4_experts():
    # inactive = 20,914,757,184 - 4,193,246,784 = 16,721,510,400 (28 of 32 experts)
    read = active_weight_bytes(GPT_OSS, FORMATS["MXFP4"])
    assert read.value == 13_761_264_768 - 16_721_510_400 * 4.25 / 8


def test_mxfp4_is_refused_for_other_checkpoints():
    result = model_weight_bytes(record(), FORMATS["MXFP4"])
    assert result.value is None and "only to checkpoints published in MXFP4" in result.reason
    odd = {**GPT_OSS, "safetensors_dtypes": {"U8": 10, "I64": 1}}
    assert "I64" in model_weight_bytes(odd, FORMATS["MXFP4"]).reason


# ---------------------------------------------------------------- GPU fit

def test_budget_is_in_gib():
    # 80 x 2^30 x 0.92 = 79,027,398,246.4 bytes
    report = fit(QWEN3_8B, Settings(), gpu(80, 0.92, (1,)))
    assert report.at(1).budget == 80 * 2**30 * 0.92 == pytest.approx(79_027_398_246.4)


def test_overhead_sits_inside_the_budget():
    report = fit(QWEN3_8B, Settings(context_tokens=0), gpu(80, 0.92, (1,)))
    used = report.at(1)
    assert used.overhead == GIB
    assert used.used == used.weights + used.kv + GIB
    assert used.headroom == used.budget - used.used


def test_null_usable_fraction_is_unavailable_until_the_user_sets_one():
    report = fit(QWEN3_8B, Settings(), gpu(fraction=None))
    assert report.status == UNAVAILABLE and "usable_fraction" in report.message
    assert report.per_count == ()
    assert max_context(QWEN3_8B, Settings(), gpu(fraction=None), 1).value is None
    assert fit(QWEN3_8B, Settings(usable_fraction=0.5), gpu(fraction=None)).status == FITS


@pytest.mark.parametrize("heads,kv_heads,count,valid", [
    (32, 8, 8, True),     # both divide
    (32, 2, 8, True),     # KV heads replicated: 8 % 2 == 0
    (32, 1, 4, True),
    (28, 4, 8, False),    # 28 heads not divisible by 8
    (32, 6, 4, False),    # 6 KV heads: 6 % 4 and 4 % 6 both non-zero
    (28, 4, 1, True),
])
def test_tensor_parallel_validity(heads, kv_heads, count, valid):
    problem = tensor_parallel_problem(dense([FULL], heads, kv_heads), count)
    assert (problem is None) is valid


def test_invalid_count_is_reported_not_hidden():
    report = fit(dense([FULL], heads=28, kv_heads=4), Settings(), gpu())
    assert not report.at(8).valid and "not divisible" in report.at(8).reason


def test_kv_is_split_by_head_and_replicated_when_heads_run_out():
    model = dense([FULL], heads=32, kv_heads=2, head_dim=4)
    report = fit(model, Settings(context_tokens=1000), gpu())
    total = 2 * 2 * 4 * 1000 * 2                  # 32,000 bytes
    assert report.at(1).kv == total
    assert report.at(2).kv == total / 2
    assert report.at(8).kv == total / 2           # one of the two heads on each GPU


def test_mla_cache_is_held_in_full_on_every_gpu():
    model = fixture_record("deepseek_v3.2")
    report = fit(model, Settings(format_id="FP8", context_tokens=1000), gpu())
    full = 35_136 * 1000 * 2 + 7_808 * 1000 + 244 * 1000
    assert [report.at(t).kv for t in (1, 2, 4, 8)] == [full] * 4
    assert any("each GPU holds the full cache" in w for w in report.warnings)


def test_smallest_fitting_count_and_the_messages_when_none_fits():
    # 200 GiB of BF16 weights, 73.6 GiB budget: 1 and 2 GPUs are too small
    # (201, 101 GiB), 4 is enough (about 51 GiB each)
    model = dense([FULL], param_count=100 * GIB)
    report = fit(model, Settings(), gpu())
    assert report.count == 4 and report.status == FITS
    assert [c.fits for c in report.per_count] == [False, False, True, True]
    huge = dense([FULL], param_count=10**15)
    assert fit(huge, Settings(), gpu()).message == "does not fit on one node of 8"
    assert fit(huge, Settings(), gpu(counts=(1, 2))).message == "does not fit on 2 GPUs"
    report = fit(huge, Settings(), gpu(counts=(1,)))
    assert report.status == DOES_NOT_FIT and report.message == "does not fit"


def test_max_context():
    # 2 GiB GPU, fraction 1: minus 1 GiB overhead and 0.5 GiB weights leaves 2^29 bytes.
    # KV per token: 4 layers x 2 x 8 x 128 x 2 bytes = 2^14. So T = 2^15.
    model = dense([FULL] * 4, param_count=2**28)
    assert max_context(model, Settings(), gpu(2, 1.0, (1,)), 1).value == 32_768


def test_max_context_with_sliding_layers():
    # per layer per token 2^12 bytes. Two full layers grow; two sliding stop at 1000:
    # 8192 T + 8,192,000 <= 536,870,912  ->  T = 64,536
    window = {"type": "sliding", "window_size": 1000}
    model = dense([FULL, FULL, window, window], param_count=2**28)
    assert max_context(model, Settings(), gpu(2, 1.0, (1,)), 1).value == 64_536


def test_max_context_is_capped_and_can_be_impossible():
    model = dense([FULL], param_count=1000, max_position_embeddings=500)
    capped = max_context(model, Settings(), gpu(), 1)
    assert capped.value == 500 and "Capped" in capped.warnings[0]
    huge = dense([FULL], param_count=10**15)
    assert max_context(huge, Settings(), gpu(), 1).value is None


# ---------------------------------------------------------------- speed ceiling

def test_speed_ceiling():
    # 13e9 x 16 / 8 = 26e9 bytes per step; 3,350e9 / 26e9 = 128.846...
    model = dense([FULL], active_params=13_000_000_000)
    result = decode_ceiling(model, Settings(context_tokens=0), gpu(), 1)
    assert result.value == pytest.approx(128.846, abs=0.001)
    assert result.exactness == UPPER_BOUND


def test_speed_scales_with_gpu_count_and_includes_the_kv_cache():
    model = dense([FULL], heads=8, kv_heads=8, head_dim=4, active_params=1000)
    # KV at T=100: 2 x 8 x 4 x 100 x 2 = 12,800 bytes; weights 2,000 bytes.
    # On 2 GPUs each reads half of both: 1,000 + 6,400 = 7,400 bytes.
    result = decode_ceiling(model, Settings(context_tokens=100), gpu(bandwidth=1), 2)
    assert result.value == pytest.approx(1e9 / 7_400)


def test_mla_under_tensor_parallelism_is_slower_than_splitting_the_cache():
    model = fixture_record("deepseek_v3", active_params=37_551_595_208)
    result = decode_ceiling(model, Settings(format_id="FP8", context_tokens=32_768), gpu(), 8)
    # weights per GPU: 37,551,595,208 / 8            = 4,693,949,401 bytes
    # full latent cache: 35,136 x 32,768 x 2         = 2,302,672,896 bytes
    # 3,350e9 / 6,996,622,297 = 478.8 tokens/s
    assert result.value == pytest.approx(3350e9 / 6_996_622_297) == pytest.approx(478.80, abs=0.01)
    # the old formula also split the cache over 8 GPUs: 8 x 3,350e9 / 39,854,268,104
    old = 8 * 3350e9 / (37_551_595_208 + 2_302_672_896)
    assert old == pytest.approx(672.45, abs=0.01) and result.value < old
    assert not any("loosens" in w for w in result.warnings)


def test_speed_uses_the_head_share_and_replicates_single_heads():
    model = dense([FULL], heads=8, kv_heads=2, head_dim=4, active_params=1000)
    # whole cache 2 x 2 x 4 x 100 x 2 = 3,200 bytes; on 8 GPUs each holds 1 of 2 heads
    assert kv_bytes_read(model, Settings(context_tokens=100), 1).value == 3_200
    assert kv_bytes_read(model, Settings(context_tokens=100), 8).value == 1_600


def test_sparse_attention_golden():
    model = fixture_record("deepseek_v3.2", active_params=38_403_119_248)
    settings = Settings(format_id="FP8", context_tokens=32_768)
    # read per step: latent 35,136 x 2 x 2,048          =   143,917,056
    #                keys    7,808 x 32,768             =   255,852,544
    #                scales  244 x 32,768               =     7,995,392
    assert kv_bytes_read(model, settings).value == 143_917_056 + 255_852_544 + 7_995_392
    # stored: the latent cache for all 32,768 tokens    = 2,302,672,896
    stored = kv_bytes(kv_elements(model, 32_768), 1, 16).value
    assert stored == 2_302_672_896 + 255_852_544 + 7_995_392 == 2_566_520_832
    # on 4 GPUs: 38,403,119,248 / 4 + 407,764,992 = 10,008,544,804 bytes
    result = decode_ceiling(model, settings, gpu(bandwidth=7700), 4)
    assert result.value == pytest.approx(7700e9 / 10_008_544_804)
    assert any("min(T, 2,048)" in w and "all T tokens" in w for w in result.warnings)


def test_speed_without_active_params_is_unavailable():
    model = dense([FULL], active_params=None, active_params_reason="unknown")
    assert decode_ceiling(model, Settings(), gpu()).value is None


def test_batched_moe_warns():
    model = dense([FULL], moe={"num_experts": 8})
    result = decode_ceiling(model, Settings(batch=4), gpu())
    assert any("lower bound on the weights read" in w for w in result.warnings)


def test_sparse_attention_reads_the_latent_cache_for_top_k_tokens_only():
    model = fixture_record("deepseek_v3.2")
    # all 4,096 index keys and scales, but latent entries for 2,048 tokens only
    read = kv_bytes_read(model, Settings(context_tokens=4096))
    assert read.value == 35_136 * 2 * 2048 + (7_808 + 244) * 4096
    # below top_k the whole cache is read
    assert kv_bytes_read(model, Settings(context_tokens=1000)).value == (35_136 * 2 + 8_052) * 1000


# ---------------------------------------------------------------- purity

def test_engine_has_no_web_imports():
    for path in (ROOT / "engine").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                assert not any(n.split(".")[0] in ("fastapi", "starlette", "api") for n in names), path


# ---------------------------------------------------------------- Phase 7 families
# Per-token cached elements, worked out by hand from each fixture's config.json.

def test_qwen3_5_counts_only_its_full_attention_layers():
    model = fixture_record("qwen3_5_27b")
    # 64 layers, every 4th full = 16. Each: 2 (K and V) x 4 KV heads x 256 = 2,048.
    assert kv_elements(model, 1).value == 16 * 2_048 == 32_768
    # 32K tokens: 32,768 x 32,768 = 1,073,741,824 elements = 2 GiB at 16 bits.
    result = kv_elements(model, 32_768)
    assert result.value == 1_073_741_824
    assert kv_bytes(result, 1, 16).value == 2 * GIB
    # The 48 Gated DeltaNet layers keep a fixed state that is not counted.
    assert result.exactness == APPROXIMATE and "not included" in result.warnings[0]


def test_qwen3_5_moe_golden():
    # 40 layers, every 4th full = 10. Each: 2 x 2 KV heads x 256 = 1,024.
    assert kv_elements(fixture_record("qwen3_5_35b_a3b"), 1).value == 10 * 1_024 == 10_240


def test_gemma4_26b_a4b_sliding_and_full_layers_differ_in_head_shape():
    model = fixture_record("gemma4_26b_a4b")
    # 25 sliding layers (window 1,024): 2 x 8 KV heads x 256 = 4,096 per token each.
    # 5 full layers (head_dim 512, 2 KV heads as attention_k_eq_v is true): 2 x 2 x 512 = 2,048.
    # The leading 2 stays with attention_k_eq_v: K and V are separate tensors in the cache
    # (modeling_gemma4.py:1212-1222 and cache_utils.py:136-137), so halving would be wrong.
    assert kv_elements(model, 1).value == 25 * 4_096 + 5 * 2_048 == 112_640
    # 32K tokens: sliding layers stop at 1,024 tokens, full layers keep growing.
    result = kv_elements(model, 32_768)
    assert result.value == 25 * 4_096 * 1_024 + 5 * 2_048 * 32_768 == 440_401_920
    assert result.exactness == EXACT and not result.warnings
    assert sorted((p.kv_heads, p.elements) for p in result.parts) == [
        (2, 5 * 2_048 * 32_768), (8, 25 * 4_096 * 1_024),
    ]


def test_gemma4_tensor_parallel_splits_each_layer_group_by_its_own_heads():
    model = fixture_record("gemma4_26b_a4b", num_attention_heads=16)
    assert tensor_parallel_problem(model, 4) is None       # 8 KV heads split, 2 replicated
    assert "3" in tensor_parallel_problem(model, 3)        # 16 heads cannot be split over 3
    config = gpu(counts=(1, 4))
    settings = Settings(format_id="BF16", context_tokens=32_768)
    four = fit(model | {"param_count": 4_000_000}, settings, config).per_count[1]
    # Four GPUs: the 8-head layers keep 8/4 = 2 heads = 1/4 of their cache; the 2-head layers
    # keep one head each (replicated) = 1/2 of theirs. Bytes at 16 bits:
    sliding = 25 * 4_096 * 1_024 * 2 / 4          # 52,428,800
    full = 5 * 2_048 * 32_768 * 2 / 2             # 335,544,320
    assert four.kv == sliding + full == 387_973_120


def test_gemma4_e2b_layers_that_reuse_kv_cache_nothing():
    model = fixture_record("gemma4_e2b")
    # Layers 0-14 store a cache: 12 sliding (window 512, 2 x 1 KV head x 256 = 512) and
    # 3 full (head_dim 512, 1 KV head: 2 x 1 x 512 = 1,024). Layers 15-34 reuse them: nothing.
    assert kv_elements(model, 1).value == 12 * 512 + 3 * 1_024 == 9_216
    result = kv_elements(model, 32_768)
    assert result.value == 12 * 512 * 512 + 3 * 1_024 * 32_768 == 103_809_024
    assert result.exactness == EXACT and not result.warnings   # no_cache is not a fixed state


def test_glm4_moe_lite_caches_one_latent_per_layer():
    # 47 layers x (kv_lora_rank 512 + qk_rope_head_dim 64) = 47 x 576
    assert kv_elements(fixture_record("glm4_7_flash"), 1).value == 27_072


def test_glm5_indexer_keys_follow_the_kv_precision_and_make_it_an_upper_bound():
    model = fixture_record("glm5")
    elements = kv_elements(model, 1)
    parts = {p.name: p for p in elements.parts}
    assert parts["mla_latent"].elements == 78 * 576 == 44_928
    assert parts["indexer_keys"].elements == 78 * 128 == 9_984
    assert parts["indexer_keys"].bits is None and "indexer_scales" not in parts
    assert elements.exactness == UPPER_BOUND and "FP8" in elements.warnings[0]
    # Both parts follow kv_bits: (44,928 + 9,984) x 2 bytes at 16 bits, x 1 byte at 8.
    assert kv_bytes(elements, 1, 16).value == 109_824
    assert kv_bytes(elements, 1, 8).value == 54_912


def test_glm5_shared_indexer_layers_hold_no_indexer_keys():
    elements = kv_elements(fixture_record("glm5_2"), 1)
    parts = {p.name: p.elements for p in elements.parts}
    # The latent is in all 78 layers; the indexer only in the 21 "full" ones: 21 x 128.
    assert parts == {"mla_latent": 44_928, "indexer_keys": 2_688}


def test_glm5_speed_reads_index_keys_only_where_they_are_held():
    # Shared layers (57 of 78) reuse the previous indexer layer's top-k and attend over
    # only those tokens (modeling_glm_moe_dsa.py:504-527), so ALL 78 layers read just
    # min(T, index_topk) latent entries; only the 21 indexer layers also scan keys.
    model = fixture_record("glm5_2")
    settings = Settings(format_id="BF16", context_tokens=4_096)
    # Latent: 44,928 x 4,096 = 184,025,088 elements, 2 bytes, only top_k 2,048 of 4,096 tokens read.
    latent = 184_025_088 * 2 * 2_048 / 4_096
    # Indexer keys: 2,688 x 4,096 = 11,010,048 elements x 2 bytes, all tokens scanned.
    keys = 11_010_048 * 2
    assert kv_bytes_read(model, settings).value == latent + keys == 206_045_184


def test_nemotron_h_counts_attention_layers_only():
    # Super: 8 attention layers x (2 x 2 KV heads x 128 = 512) = 4,096. Nano: 6 x 512 = 3,072.
    sup = kv_elements(fixture_record("nemotron3_super_120b"), 1)
    assert sup.value == 8 * 512 == 4_096
    assert kv_elements(fixture_record("nemotron3_nano_30b"), 1).value == 6 * 512 == 3_072
    # 40 Mamba layers keep a fixed state (warning); the 40 MoE layers cache nothing (no warning).
    assert sup.exactness == APPROXIMATE and len(sup.warnings) == 1


def test_deepseek_v4_weights_only_kv_is_unavailable_with_a_reason():
    model = fixture_record("deepseek_v4_flash")
    elements = kv_elements(model, 1_000)
    assert elements.value is None and "not modelled" in elements.reason
    assert kv_bytes(elements).value is None
    assert fit(model, Settings(), gpu()).status == UNAVAILABLE
    assert max_context(model, Settings(), gpu(), 1).value is None


def test_indexer_keys_with_no_stated_format_are_refused():
    model = fixture_record("glm5")
    model["mla"] = {**model["mla"], "index_keys": None}
    assert "does not say how" in kv_elements(model, 1).reason


def test_mtp_declared_but_not_stored_changes_nothing():
    model = record(num_nextn_predict_layers=1, mtp_params=0)
    kept = model_weight_bytes(model, FORMATS["BF16"], include_mtp=True)
    dropped = model_weight_bytes(model, FORMATS["BF16"], include_mtp=False)
    assert kept.value == dropped.value == 2_000_000 and kept.warnings == dropped.warnings == ()


# ------------------------------------------------------------------ Phase 9: LFM2, Nemotron-H legacy names

def test_lfm2_counts_only_the_attention_layers_and_keeps_the_fixed_state_warning():
    # LFM2-1.2B: 16 layers, 6 attention (2, 5, 8, 10, 12, 14), 10 "conv" layers with a fixed state.
    # head_dim = 2048 / 32 = 64, 8 KV heads: 2 x 8 x 64 = 1,024 per attention layer, x 6 = 6,144.
    model = fixture_record("lfm2_1_2b")
    elements = kv_elements(model, 1)
    assert elements.value == 6 * 1_024 == 6_144
    assert elements.exactness == APPROXIMATE and "fixed" in elements.warnings[0]
    # 4,096 tokens: 6,144 x 4,096 = 25,165,824 elements, 2 bytes each at 16 bits = 48 MiB.
    assert kv_bytes(kv_elements(model, 4_096), 1, 16).value == 6_144 * 4_096 * 2 == 50_331_648


def test_lfm2_moe_and_lfm2_vl_have_the_same_six_attention_layers():
    # LFM2-8B-A1B: layers 2, 6, 10, 14, 18, 21 are attention; 8 KV heads x 64 -> 6 x 1,024.
    assert kv_elements(fixture_record("lfm2_8b_a1b"), 1).value == 6 * 1_024 == 6_144
    # LFM2-VL-1.6B (text model lfm2): attention in 2, 5, 8, 10, 12, 14 -> 6 x 1,024.
    assert kv_elements(fixture_record("lfm2_vl_1_6b"), 1).value == 6_144


def test_nemotron_3_ultra_with_legacy_block_names():
    # 108 layers: 12 attention x (2 x 2 KV heads x 128 = 512) = 6,144; 48 Mamba layers keep a
    # fixed state (warning); the 48 MoE layers cache nothing.
    result = kv_elements(fixture_record("nemotron3_ultra_550b"), 1)
    assert result.value == 12 * 512 == 6_144
    assert result.exactness == APPROXIMATE and len(result.warnings) == 1


# ------------------------------------------------- Phase 9, Tier A: plain decoder LLM families
# Every expected value is worked out by hand. K and V are two tensors, so a full-attention
# layer holds 2 x KV heads x head_dim elements per token; a sliding layer holds that for at most
# `window` tokens; MLA holds (kv_lora_rank + qk_rope_head_dim) with no factor of 2.

def per_token(name):
    return kv_elements(fixture_record(name), 1).value


def test_granite_family_full_attention():
    # granite-3.0-8b: 40 layers x (2 x 8 KV heads x 128) = 40 x 2,048 = 81,920 per token.
    assert per_token("granite_3_0_8b") == 40 * 2_048 == 81_920
    # 4,096 tokens at 16 bits: 81,920 x 4,096 x 2 bytes = 671,088,640.
    assert kv_bytes(kv_elements(fixture_record("granite_3_0_8b"), 4_096), 1, 16).value == 671_088_640
    # granite-3.0-3b-a800m (granitemoe): 32 x (2 x 8 x 64 = 1,024) = 32,768.
    assert per_token("granitemoe_3b_a800m") == 32 * 1_024 == 32_768


def test_olmo_family():
    assert per_token("olmo_1b") == 16 * (2 * 16 * 128) == 65_536            # 16 layers, 16 KV heads
    assert per_token("olmo2_32b") == 64 * (2 * 8 * 128) == 131_072          # 64 layers, 8 KV heads
    assert per_token("olmoe_1b_7b") == 16 * (2 * 16 * 128) == 65_536        # 16 layers, 16 KV heads
    assert per_token("flex_olmo_bar_2x7b") == 32 * (2 * 32 * 128) == 262_144


def test_olmo3_sliding_and_full_layers():
    # Olmo-3-7B: 32 layers, layers 3, 7, ... 31 are full (8), the other 24 slide over 4,096 tokens.
    # Each layer is 2 x 32 KV heads x 128 = 8,192 per token.
    model = fixture_record("olmo3_7b")
    assert kv_elements(model, 1).value == 32 * 8_192 == 262_144
    # 8,192 tokens: sliding 24 x 8,192 x 4,096 = 805,306,368; full 8 x 8,192 x 8,192 = 536,870,912.
    assert kv_elements(model, 8_192).value == 805_306_368 + 536_870_912 == 1_342_177_280


def test_phi_family():
    assert per_token("phi_2") == 32 * (2 * 32 * 80) == 163_840              # head_dim 2,560 / 32 = 80
    # Phi-3-mini-4k: sliding_window 2,047 on all 32 layers, 2 x 32 x 96 = 6,144 per layer.
    # 4,096 tokens: min(4,096, 2,047) = 2,047 -> 32 x 6,144 x 2,047 = 402,456,576.
    assert kv_elements(fixture_record("phi3_mini_4k"), 4_096).value == 32 * 6_144 * 2_047 == 402_456_576
    # Phi-3.5-MoE: window 131,072 on 32 layers, 2 x 8 x 128 = 2,048 -> 65,536 per token below it.
    assert per_token("phimoe_3_5") == 32 * 2_048 == 65_536


def test_qwen2_moe_and_the_glm_family():
    assert per_token("qwen2_moe_a2_7b") == 24 * (2 * 16 * 128) == 98_304     # use_sliding_window is false
    assert per_token("glm_4_9b_chat_hf") == 40 * (2 * 2 * 128) == 20_480    # 2 KV heads
    assert per_token("glm4_9b_0414") == 20_480
    assert per_token("glm4_5_air") == 46 * (2 * 8 * 128) == 94_208          # 8 KV heads, 46 layers


def test_deepseek_v2_lite_caches_the_latent():
    # 27 layers x (kv_lora_rank 512 + qk_rope_head_dim 64) = 27 x 576 = 15,552 per token, no factor 2.
    assert per_token("deepseek_v2_lite") == 27 * 576 == 15_552
    # 4,096 tokens at 16 bits: 15,552 x 4,096 x 2 = 127,401,984 bytes.
    assert kv_bytes(kv_elements(fixture_record("deepseek_v2_lite"), 4_096), 1, 16).value == 127_401_984


def test_falcon_kv_heads_follow_multi_query_and_the_new_architecture():
    # falcon-7b: multi_query -> 1 KV head, head_dim 4,544 / 71 = 64: 32 x (2 x 1 x 64) = 4,096.
    assert per_token("falcon_7b") == 32 * 128 == 4_096
    # falcon-40b: new_decoder_architecture with num_kv_heads 8, head_dim 8,192 / 128 = 64:
    # 60 x (2 x 8 x 64 = 1,024) = 61,440.
    assert per_token("falcon_40b") == 60 * 1_024 == 61_440


def test_smollm3_is_full_attention_when_the_window_is_off():
    assert per_token("smollm3_3b") == 36 * (2 * 4 * 128) == 36_864


def test_lfm3_attention_sliding_and_conv_layers():
    # LFM3-1.7B: 24 layers = 13 conv (fixed state, not counted), 6 full, 5 sliding over 256 tokens;
    # each attention layer is 2 x 4 KV heads x 128 = 1,024 per token.
    model = fixture_record("lfm3_1_7b")
    result = kv_elements(model, 1_024)
    # 1,024 tokens: full 6 x 1,024 x 1,024 = 6,291,456; sliding 5 x 1,024 x 256 = 1,310,720.
    assert result.value == 6_291_456 + 1_310_720 == 7_602_176
    assert result.exactness == APPROXIMATE and "fixed" in result.warnings[0]


# ------------------------------------------------- real GGUF file sizes and the lower estimate

GGUF_FILE = {
    "quant": "q4_k_m", "file": "Toy-Q4_K_M.gguf", "bytes": 600_000, "shards": 1,
    "repo": "org/Toy-GGUF", "selected_by": "lab",
    "url": "https://huggingface.co/org/Toy-GGUF/blob/main/Toy-Q4_K_M.gguf",
}


def toy(**extra):
    return record(param_count=1_000_000, active_params=250_000, **extra)


def test_a_real_gguf_file_replaces_the_table_figure_and_is_cited():
    result = model_weight_bytes(toy(gguf_files={"Q4_K_M": GGUF_FILE}), FORMATS["Q4_K_M"])
    assert result.value == 600_000                      # the file's bytes, not 1,000,000 x 4.8944 / 8
    assert result.exactness == APPROXIMATE
    assert result.source["url"].endswith("Toy-Q4_K_M.gguf") and result.source["repo"] == "org/Toy-GGUF"
    assert "Toy-Q4_K_M.gguf" in result.warnings[0] and "multi-token-prediction switch has no effect" in result.warnings[0]


def test_without_a_file_the_table_figure_is_a_lower_estimate():
    # 1,000,000 x 4.8944 / 8 = 611,800 bytes.
    result = model_weight_bytes(toy(), FORMATS["Q4_K_M"])
    assert result.value == 611_800 and result.exactness == LOWER_ESTIMATE and result.source is None
    assert "No GGUF Q4_K_M file" in result.warnings[0]
    # A file for another quantization does not help this one; Q8_0 = 8.5 bits -> 1,062,500.
    other = model_weight_bytes(toy(gguf_files={"Q4_K_M": GGUF_FILE}), FORMATS["Q8_0"])
    assert other.value == 1_062_500 and other.exactness == LOWER_ESTIMATE


def test_files_are_only_used_for_gguf_formats():
    result = model_weight_bytes(toy(gguf_files={"Q4_K_M": GGUF_FILE}), FORMATS["BF16"])
    assert result.value == 2_000_000 and result.exactness == EXACT and result.source is None


def test_decode_reads_the_active_share_of_the_real_file():
    # 600,000 bytes x 250,000 active / 1,000,000 total = 150,000 bytes per step.
    assert active_weight_bytes(toy(gguf_files={"Q4_K_M": GGUF_FILE}), FORMATS["Q4_K_M"]).value == 150_000
    # Without the file: 250,000 x 4.8944 / 8 = 152,950.
    fallback = active_weight_bytes(toy(), FORMATS["Q4_K_M"])
    assert fallback.value == 152_950 and fallback.exactness == LOWER_ESTIMATE


def test_exactness_combines_with_a_lower_estimate():
    from engine.results import combine

    assert combine(LOWER_ESTIMATE, EXACT) == LOWER_ESTIMATE      # weights low, KV exact: still a lower estimate
    assert combine(LOWER_ESTIMATE, UPPER_BOUND) == APPROXIMATE   # opposite directions say nothing
    assert combine(LOWER_ESTIMATE, APPROXIMATE) == APPROXIMATE
    assert combine(UPPER_BOUND, EXACT) == UPPER_BOUND and combine(EXACT, EXACT) == EXACT


def test_gguf_files_are_merged_by_format_id(tmp_path):
    from engine.data import merge_gguf_files

    entry = {"repo_id": "org/Toy", "gguf_repo": "org/Toy-GGUF", "selected_by": "lab", "files": [
        {"quant": "q4_k_m", "file": "Toy-UD-Q4_K_M-extra-long-name.gguf", "bytes": 9, "shards": 1},
        {"quant": "q4_k_m", "file": "Toy-Q4_K_M.gguf", "bytes": 5, "shards": 1},        # the plainest name wins
        {"quant": "q4_k_xl", "file": "Toy-UD-Q4_K_XL.gguf", "bytes": 7, "shards": 1},  # not a format we list
        {"quant": "q8_0", "file": "Toy-Q8_0.gguf", "bytes": 11, "shards": 1},
    ]}
    (tmp_path / "gguf_files.json").write_text(json.dumps([entry, {**entry, "repo_id": "org/Unknown"}]), encoding="utf-8")
    models = {"org/Toy": {"repo_id": "org/Toy"}, "org/NoGguf": {"repo_id": "org/NoGguf"}}
    merge_gguf_files(models, tmp_path)
    assert set(models["org/Toy"]["gguf_files"]) == {"Q4_K_M", "Q8_0"}
    assert models["org/Toy"]["gguf_files"]["Q4_K_M"]["bytes"] == 5
    assert models["org/Toy"]["gguf_files"]["Q4_K_M"]["url"] == "https://huggingface.co/org/Toy-GGUF/blob/main/Toy-Q4_K_M.gguf"
    assert "gguf_files" not in models["org/NoGguf"]
    merge_gguf_files(models, tmp_path / "missing")      # no file at all is fine


def test_messages_are_strings_that_remember_their_kind():
    import copy

    from engine.results import ASSUMPTION, WARNING, Message, assumption, kind_of, merge

    note = assumption("how it was computed")
    assert note == "how it was computed" and kind_of(note) == ASSUMPTION
    assert kind_of("a plain string") == WARNING and kind_of(Message("x")) == WARNING
    assert kind_of(copy.deepcopy(note)) == ASSUMPTION
    assert [kind_of(m) for m in merge([note], ["a plain string"])] == [ASSUMPTION, WARNING]
    # The engine's own messages: overhead and per-GPU weights are assumptions, a missing GGUF file is a warning.
    fit_report = fit(QWEN3_8B, Settings(context_tokens=1024), gpu())
    kinds = {str(w): kind_of(w) for w in fit_report.warnings}
    assert kinds["Runtime overhead of 1 GiB per GPU is approximate."] == ASSUMPTION
    gguf = model_weight_bytes(toy(), FORMATS["Q4_K_M"])
    assert kind_of(gguf.warnings[0]) == WARNING and "No GGUF Q4_K_M file" in gguf.warnings[0]
    real = model_weight_bytes(toy(gguf_files={"Q4_K_M": GGUF_FILE}), FORMATS["Q4_K_M"])
    assert kind_of(real.warnings[0]) == ASSUMPTION


# --------------------------------------------------------------------- Tier B families
# Weight memory is the whole checkpoint (the vision encoder included, since servers load it);
# the KV cache comes from the text decoder only.

def test_qwen_vl_text_decoders():
    # Qwen2-VL-7B and Qwen2.5-VL-7B: 28 full layers x (2 x 4 KV heads x 128) = 28 x 1,024 = 28,672.
    # Their hub configs are flat, and use_sliding_window is false although sliding_window is 32,768.
    assert per_token("qwen2_vl_7b") == per_token("qwen2_5_vl_7b") == 28 * 1_024 == 28_672
    assert kv_elements(fixture_record("qwen2_vl_7b"), 4_096).value == 28_672 * 4_096 == 117_440_512
    # Qwen3-VL-8B: 36 x (2 x 8 x 128) = 36 x 2,048 = 73,728.
    assert per_token("qwen3_vl_8b") == 36 * 2_048 == 73_728
    # Qwen3-VL-235B-A22B: 94 x (2 x 4 x 128) = 94 x 1,024 = 96,256.
    assert per_token("qwen3_vl_235b_a22b") == 94 * 1_024 == 96_256


def test_granite_4_hybrid_counts_only_its_four_attention_layers():
    # granite-4.0-h-micro: layers 5, 15, 25 and 35 are attention (8 KV heads x head_dim 64 =
    # 2 x 8 x 64 = 1,024 each); the other 36 are Mamba layers with a fixed state that is not counted.
    micro = kv_elements(fixture_record("granite_4_0_h_micro"), 1_024)
    assert micro.value == 4 * 1_024 * 1_024 == 4_194_304
    assert micro.exactness == APPROXIMATE and "fixed-size state" in micro.warnings[0]
    # granite-4.0-h-small: head_dim 4,096 / 32 = 128, so 4 x (2 x 8 x 128) = 8,192 per token.
    assert per_token("granite_4_0_h_small") == 4 * 2_048 == 8_192


def test_nemotron_nas_layers_have_their_own_kv_heads_or_none():
    # Super-49B: 49 attention layers of 8 KV heads (64 heads / n_heads_in_group 8) x head_dim 128,
    # i.e. 2 x 8 x 128 = 2,048 each; the other 31 layers have no attention and no cache.
    assert per_token("nemotron_nas_super_49b") == 49 * 2_048 == 100_352
    # Ultra-253B: 64 attention layers (128 heads / 16 = 8 KV heads), 98 without: 64 x 2,048.
    assert per_token("nemotron_nas_ultra_253b") == 64 * 2_048 == 131_072
    # 51B-Instruct: 44 layers with 8 KV heads (2,048), 1 with 4 (1,024), 6 with 2 (512), 3 with 1 (256);
    # 8 layers have no attention and 18 replace it with a linear layer, neither of which has a cache.
    assert per_token("nemotron_nas_51b") == 44 * 2_048 + 1 * 1_024 + 6 * 512 + 3 * 256 == 94_976
    assert kv_elements(fixture_record("nemotron_nas_51b"), 1_000).exactness == EXACT


def test_nemotron_nas_kv_heads_split_each_group_by_its_own_count():
    # Tensor parallelism over 2: the 8-head layers split to 4 each, the 1-head layers are replicated.
    model = fixture_record("nemotron_nas_51b")
    assert tensor_parallel_problem(model, 2) is None
    one = kv_bytes(kv_elements(model, 1_000), 1, 16)
    assert one.value == 94_976 * 1_000 * 2


def test_falcon_h1_counts_its_attention_kv_and_is_labelled_like_granite_hybrid():
    # Falcon-H1-7B: 44 layers, each attention + Mamba; attention is 2 KV heads x head_dim 128,
    # so 2 x 2 x 128 = 512 per layer and 44 x 512 = 22,528 per token. The fixed Mamba state is not counted.
    falcon = kv_elements(fixture_record("falcon_h1_7b"), 1_000)
    assert falcon.value == 44 * 512 * 1_000 == 22_528_000
    # Tiny-90M: 24 layers x (2 x 2 x 64 = 256) = 6,144 per token.
    assert per_token("falcon_h1_tiny_90m") == 24 * 256 == 6_144
    # Same label and same warning as Granite 4.0-H, whose Mamba layers are separate from its attention layers.
    granite = kv_elements(fixture_record("granite_4_0_h_micro"), 1_000)
    assert falcon.exactness == granite.exactness == APPROXIMATE
    assert falcon.warnings[0] == granite.warnings[0] and "fixed-size state" in falcon.warnings[0]
    # Tensor parallelism uses the layer's KV heads (2): two GPUs hold one head each, four would replicate.
    assert tensor_parallel_problem(fixture_record("falcon_h1_7b"), 2) is None


def test_gguf_active_share_of_a_vision_language_model_is_of_the_text_parameters():
    # The real GGUF file is the text model only. 1,000 parameters of which 200 are the vision encoder,
    # 400 active: the file's active share is 400 / (1,000 - 200) = 0.5, not 400 / 1,000.
    from engine.memory import active_weight_bytes
    model = record(param_count=1000, active_params=400, vision_params=200,
                   gguf_files={"Q4_K_M": GGUF_FILE})
    result = active_weight_bytes(model, FORMATS["Q4_K_M"])
    assert result.value == 600_000 * 400 / 800 == 300_000
    assert "language-model parameters" in result.warnings[0]


def test_speed_ceiling_reads_the_output_layer_but_one_row_of_the_input_embedding():
    # An 8-weight toy: 3 in the input embedding (untied), 5 elsewhere, BF16. One step reads 5 weights = 10 bytes.
    # With 100 bytes/s that is 10 tokens/s; the old figure (all 8 weights, 16 bytes) was 6.25.
    toy = dense([FULL], param_count=8, active_params=5, input_embedding_params=3)
    assert decode_ceiling(toy, Settings(context_tokens=0), gpu(bandwidth=100e-9), 1).value == pytest.approx(10)
    # Weight memory keeps the embedding: all 8 weights.
    assert model_weight_bytes(toy, FORMATS["BF16"]).value == 16


def test_mxfp4_active_bytes_skip_the_embedding_at_its_stored_precision():
    # gpt-oss-20b: whole checkpoint minus inactive experts (4.25 bits) minus the BF16 input embedding.
    model = load_models()["openai/gpt-oss-20b"]
    from engine.memory import active_weight_bytes
    fmt = FORMATS["MXFP4"]
    whole = model_weight_bytes(model, fmt).value
    inactive_experts = 20_914_757_184 - 3_614_113_344 - 579_133_440          # 16,721,510,400
    assert active_weight_bytes(model, fmt).value == pytest.approx(whole - inactive_experts * 4.25 / 8 - 579_133_440 * 2)


def test_qwen3_8b_decode_ceiling_on_an_h100_golden():
    # H100 SXM 3,350 GB/s, BF16, 4,096 tokens, one GPU. Qwen3-8B's input embedding (151,936 x 4,096 =
    # 622,329,856, untied) is not read in a decode step, only its lm_head is.
    #   active weights  (8,190,735,360 - 622,329,856) x 2 bytes = 7,568,405,504 x 2 = 15,136,811,008
    #   KV cache        36 layers x 2 x 8 heads x 128 x 4,096 tokens x 2 bytes     =    603,979,776
    #   3,350e9 / 15,740,790,784 = 212.8 tokens/s   (it was 197.2 with the embedding counted as read)
    from engine.data import load_gpus
    model, h100 = load_models()["Qwen/Qwen3-8B"], load_gpus()["h100-80gb-sxm"]
    result = decode_ceiling(model, Settings(context_tokens=4_096), h100, 1)
    assert result.value == pytest.approx(3350e9 / 15_740_790_784) == pytest.approx(212.82, abs=0.01)
    old = 3350e9 / (8_190_735_360 * 2 + 603_979_776)
    assert old == pytest.approx(197.22, abs=0.01)
    # Qwen3-0.6B ties its embedding: counted once, as the output layer, so nothing changes.
    tied = load_models()["Qwen/Qwen3-0.6B"]
    assert tied["input_embedding_params"] == 0 and tied["active_params"] == tied["param_count"]
