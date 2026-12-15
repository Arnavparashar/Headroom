"""Parameter-count flags, the active-parameter formula and error handling. No network."""

import json
from pathlib import Path

import httpx2
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

from scraper.hub import ATTEMPTS, classify_error, with_retry
from scraper.normalize import normalize
from scraper.build import _drop_unloaded
from scraper.params import active_params, name_check, quantization_info, unloaded_tensors

FIXTURES = Path(__file__).parent / "fixtures"
# Hub safetensors.total for Qwen/Qwen3-30B-A3B, read 2026-12-14.
QWEN3_MOE_TOTAL = 30_532_122_624


def qwen3_moe_fields():
    config = json.loads((FIXTURES / "qwen3_30b_a3b.json").read_text(encoding="utf-8"))
    return normalize(config)[0]


@pytest.mark.parametrize("quant,reliable", [
    (None, True),
    ({"quant_method": "fp8"}, True),
    ({"quant_method": "awq"}, True),
    ({"quant_method": "gptq"}, True),
    ({"quant_method": "mxfp4"}, True),
    ({"quant_method": "bitsandbytes", "load_in_4bit": True}, False),
    ({"quant_method": "compressed-tensors", "format": "float-quantized"}, True),
    ({"quant_method": "compressed-tensors", "format": "pack-quantized"}, False),
    ({"quant_method": "something-else"}, False),
])
def test_quantization_reliability(quant, reliable):
    config = {"quantization_config": quant} if quant else {}
    assert quantization_info(config)[1] is reliable


def test_active_params_moe():
    active, estimated, reason = active_params(QWEN3_MOE_TOTAL, True, qwen3_moe_fields(), None)
    assert active == QWEN3_MOE_TOTAL - (128 - 8) * 3 * 2048 * 768 * 48 == 3_353_032_704
    assert estimated and reason is None
    assert name_check("Qwen/Qwen3-30B-A3B", active) is None  # 11.8% off: within 15%


def test_name_check_warns_beyond_tolerance():
    assert "A3B" in name_check("org/Model-30B-A3B", 5_000_000_000)
    assert name_check("org/Model-30B", 5_000_000_000) is None


def test_active_params_dense_equals_total():
    fields = {"moe": None, "num_nextn_predict_layers": 0}
    assert active_params(1000, True, fields, None) == (1000, False, None)


@pytest.mark.parametrize("total,reliable,fields,mtp", [
    (None, None, {"moe": None, "num_nextn_predict_layers": 0}, None),
    (1000, False, {"moe": None, "num_nextn_predict_layers": 0}, None),
    (1000, True, None, None),
    (1000, True, {"moe": None, "num_nextn_predict_layers": 1}, None),
])
def test_active_params_is_null_with_a_reason(total, reliable, fields, mtp):
    active, _, reason = active_params(total, reliable, fields, mtp)
    assert active is None and reason


def test_active_params_removes_measured_mtp_weights():
    fields = {"moe": None, "num_nextn_predict_layers": 1}
    assert active_params(1000, True, fields, 100) == (900, True, None)


def connection_failure():
    """What hf_hub_download raises when the Hub cannot be reached."""
    try:
        try:
            raise httpx2.ConnectError("no route")
        except httpx2.ConnectError as cause:
            raise LocalEntryNotFoundError("check your connection") from cause
    except LocalEntryNotFoundError as error:
        return error


def test_network_failure_is_an_error_not_no_config():
    assert classify_error(connection_failure())[0] == "error"


def test_transient_errors_are_retried_then_raised():
    calls, waits = [], []

    def fail():
        calls.append(1)
        raise connection_failure()

    with pytest.raises(LocalEntryNotFoundError):
        with_retry(fail, sleep=waits.append)
    assert len(calls) == ATTEMPTS
    # 6 attempts, doubling from 2 s, never waiting longer than 30 s: five waits.
    assert waits == [2.0, 4.0, 8.0, 16.0, 30.0]


def test_other_errors_are_not_retried():
    calls = []

    def fail():
        calls.append(1)
        raise ValueError("bad")

    with pytest.raises(ValueError):
        with_retry(fail, sleep=lambda _: None)
    assert len(calls) == 1


# Shapes from the safetensors headers of Qwen/Qwen3-0.6B, read 2026-12-15.
TIED_HEAD = {
    "lm_head.weight": ("BF16", [151936, 1024]),
    "model.embed_tokens.weight": ("BF16", [151936, 1024]),
}


def test_a_stored_copy_of_a_tied_embedding_is_counted_once():
    excluded, warnings = unloaded_tensors("qwen3", True, TIED_HEAD)
    assert excluded == {"BF16": 151936 * 1024}
    assert "counted once" in warnings[0]


@pytest.mark.parametrize("tie, warns", [(False, False), (None, True)])
def test_a_second_tensor_is_counted_unless_the_config_ties_it(tie, warns):
    excluded, warnings = unloaded_tensors("qwen3", tie, TIED_HEAD)
    assert excluded == {}
    assert bool(warnings) is warns


def test_gpt2_mask_buffers_are_not_parameters_but_attention_biases_are():
    tensors = {}
    for i in range(12):
        tensors[f"h.{i}.attn.bias"] = ("F32", [1, 1, 1024, 1024])
        tensors[f"h.{i}.attn.c_attn.bias"] = ("F32", [2304])
    excluded, _ = unloaded_tensors("gpt2", None, tensors)
    assert excluded == {"F32": 137_022_720 - 124_439_808}
    assert unloaded_tensors("llama", None, tensors)[0] == {}


class HeaderHub:
    def __init__(self, tensors):
        self.result = tensors

    def tensors(self, repo_id):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def tied_record():
    # Hub safetensors.total for Qwen/Qwen3-0.6B, which includes the copy.
    return {"repo_id": "a/b", "model_type": "qwen3", "param_count": 751_632_384,
            "param_count_reliable": True, "param_count_reason": None,
            "safetensors_dtypes": {"BF16": 751_632_384}, "unloaded_params": None, "warnings": []}


def test_qwen3_0_6b_is_counted_without_the_tied_copy():
    record = tied_record()
    _drop_unloaded(HeaderHub(TIED_HEAD), record, {"tie_word_embeddings": True}, {})
    assert record["param_count"] == 596_049_920
    assert record["safetensors_dtypes"] == {"BF16": 596_049_920}
    assert record["unloaded_params"] == 155_582_464


def test_unreadable_headers_make_the_count_unreliable():
    record = tied_record()
    _drop_unloaded(HeaderHub(ValueError("boom")), record, {"tie_word_embeddings": True}, {})
    assert record["param_count_reliable"] is False
    assert "tensor headers" in record["param_count_reason"]


# ------------------------------------------------------------------ Phase 7

def fixture_fields(name):
    config = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return normalize(config)[0]


def test_nemotron_h_experts_have_two_matrices_of_the_latent_width():
    fields = fixture_fields("nemotron3_super_120b")
    total = 123_611_033_088   # sum of the per-dtype counts in the safetensors headers, 2026-12-15
    # 512 experts, 22 active: 490 inactive x 2 matrices x 1,024 (moe_latent_size) x 2,688 x 40 layers
    inactive = 490 * 2 * 1_024 * 2_688 * 40
    assert inactive == 107_898_470_400
    fields = {**fields, "num_nextn_predict_layers": 0}
    assert active_params(total, True, fields, None) == (total - inactive, True, None) == (15_712_562_688, True, None)


def test_gemma4_with_per_layer_input_embeddings_gets_no_active_estimate():
    from scraper.params import active_params_blocker
    text = json.loads((FIXTURES / "gemma4_e2b.json").read_text(encoding="utf-8"))["text_config"]
    assert "lookup table" in active_params_blocker("gemma4_text", text)
    assert active_params_blocker("gemma4_text", {"hidden_size_per_layer_input": 0}) is None
    assert active_params_blocker("qwen3", text) is None


def test_deepseek_v4_packed_fp4_experts_make_the_count_unreliable():
    config = json.loads((FIXTURES / "deepseek_v4_flash.json").read_text(encoding="utf-8"))
    method, reliable, warning = quantization_info(config)
    assert (method, reliable) == ("fp8", False) and "packed" in warning
    config["expert_dtype"] = "fp8"      # the Base checkpoint keeps its experts in FP8
    assert quantization_info(config)[:2] == ("fp8", True)


def test_gemma4_kv_sharing_layers_k_v_projections_are_not_loaded():
    text = {"num_hidden_layers": 4, "num_kv_shared_layers": 2}
    tensors = {}
    for layer in range(4):
        for part in ("k_proj", "v_proj", "q_proj", "o_proj"):
            tensors[f"model.language_model.layers.{layer}.self_attn.{part}.weight"] = ("BF16", [8, 4])
        tensors[f"model.language_model.layers.{layer}.self_attn.k_norm.weight"] = ("BF16", [4])
    excluded, warnings = unloaded_tensors("gemma4_text", True, tensors, text)
    # layers 2 and 3: k_proj and v_proj (8 x 4 each) and k_norm (4)
    assert excluded == {"BF16": 2 * (2 * 32 + 4)} and "KV-sharing" in warnings[0]
    assert unloaded_tensors("gemma4_text", True, tensors, {"num_hidden_layers": 4})[0] == {}


class CountHub:
    """Stands in for scraper.hub.Hub for the parameter count only."""

    def __init__(self, total, parameters, tensors=None):
        from types import SimpleNamespace
        self.info = SimpleNamespace(
            downloads=1, safetensors=SimpleNamespace(total=total, parameters=parameters))
        self.result = tensors

    def model_info(self, repo_id):
        return self.info

    def tensors(self, repo_id):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def count_record():
    return {"repo_id": "a/b", "downloads": None, "param_count": None,
            "param_count_reason": None, "safetensors_dtypes": None, "warnings": []}


def test_a_hub_total_that_disagrees_with_its_dtype_counts_is_recounted_from_the_headers():
    from scraper.build import _add_param_count
    # ornith-ai/Ornith-1.0-9B, 2026-12-15: total 1,469,680 against 9,409,813,744 BF16 values.
    tensors = {"a": ("BF16", [9_409_813_744 // 4, 2]), "b": ("BF16", [9_409_813_744 // 4, 2])}
    record = count_record()
    _add_param_count(CountHub(1_469_680, {"BF16": 9_409_813_744}, tensors), record)
    assert record["param_count"] == 9_409_813_744
    assert record["safetensors_dtypes"] == {"BF16": 9_409_813_744}
    assert "disagrees" in record["warnings"][0]


def test_a_total_that_leaves_out_f32_tensors_is_recounted_too():
    from scraper.build import _add_param_count
    # Nemotron-3-Super: total 123,611,012,096 omits the 20,992 F32 values.
    tensors = {"w": ("BF16", [123_611_012_096]), "s": ("F32", [20_992])}
    record = count_record()
    _add_param_count(CountHub(123_611_012_096, {"BF16": 123_611_012_096, "F32": 20_992}, tensors), record)
    assert record["param_count"] == 123_611_033_088
    assert record["safetensors_dtypes"] == {"BF16": 123_611_012_096, "F32": 20_992}


def test_a_disagreeing_total_with_unreadable_headers_gives_no_count():
    from scraper.build import _add_param_count
    record = count_record()
    _add_param_count(CountHub(5, {"BF16": 10}, ValueError("boom")), record)
    assert record["param_count"] is None and "disagrees" in record["param_count_reason"]


def test_an_agreeing_total_needs_no_header_read():
    from scraper.build import _add_param_count
    record = count_record()
    _add_param_count(CountHub(10, {"BF16": 6, "F32": 4}, ValueError("never read")), record)
    assert record["param_count"] == 10 and record["warnings"] == []


def test_mtp_tensors_under_an_mtp_prefix_are_found(monkeypatch, tmp_path):
    import scraper.hub as hub_module
    from types import SimpleNamespace

    names = {
        "model.layers.0.mlp.w": [4], "mtp.layers.0.mlp.w": [6], "model.layers.2.mlp.w": [8],
        "model.language_model.mtp.fc.weight": [3],
    }
    header = SimpleNamespace(tensors={n: SimpleNamespace(shape=s) for n, s in names.items()})
    api = SimpleNamespace(parse_safetensors_file_metadata=lambda repo, filename: header)
    hub = hub_module.Hub.__new__(hub_module.Hub)
    hub.token, hub.api = False, api
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {n: "f.safetensors" for n in names}}), encoding="utf-8")
    monkeypatch.setattr(hub_module, "hf_hub_download", lambda *a, **k: str(index))
    # num_hidden_layers = 2: layer 2 is past the end (8), plus both mtp tensors (6 + 3).
    assert hub.mtp_params("a/b", 2) == 8 + 6 + 3


def test_a_declared_mtp_layer_with_no_stored_tensors_means_nothing_to_include():
    from scraper.build import _add_mtp

    class Hub:
        def mtp_params(self, repo_id, num_layers):
            assert num_layers == 32
            return 0

    record = {"repo_id": "a/b", "quant_method": None, "num_layers": 32, "mtp_params": None, "warnings": []}
    _add_mtp(Hub(), record, {})
    assert record["mtp_params"] == 0
    assert "stores no MTP tensors" in record["warnings"][0]
    # And the active-parameter formula takes it as measured: nothing to subtract.
    fields = {**fixture_fields("qwen3_5_35b_a3b")}
    active, _, reason = active_params(35_107_181_936, True, fields, 0, 0)  # multimodal: vision measured as 0
    assert reason is None and active is not None


# ----------------------------------------------- vision encoder: in the weights, not in the active parameters

DATA_DIR = Path(__file__).parent.parent / "data"


def test_vision_tensors_are_recognised_by_prefix():
    from scraper.params import is_packed_tensor, is_vision_tensor
    for name in ("visual.blocks.0.attn.qkv.weight", "model.visual.merger.mlp.0.weight",
                 "vision_tower.vision_model.embeddings.patch_embedding.weight",
                 "model.vision_tower.encoder.layers.0.mlp.fc1.weight", "multi_modal_projector.linear_1.weight",
                 "model.embed_vision.embedding_projection.weight", "mlp1.1.weight", "image_newline"):
        assert is_vision_tensor(name), name
    for name in ("model.language_model.layers.0.mlp.up_proj.weight", "lm_head.weight", "model.embed_tokens.weight",
                 "model.layers.0.self_attn.q_proj.weight", "visualizer.weight", "mtp.fc.weight"):
        assert not is_vision_tensor(name), name
    assert is_packed_tensor("visual.blocks.0.attn.qkv.qweight") and not is_packed_tensor("visual.patch_embed.weight")


def test_vision_params_are_summed_from_headers(monkeypatch, tmp_path):
    import scraper.hub as hub_module
    from types import SimpleNamespace

    names = {
        "model.language_model.layers.0.mlp.w": [100], "visual.blocks.0.attn.qkv.weight": [3, 4],
        "visual.merger.mlp.0.bias": [5], "lm_head.weight": [7],
    }
    header = SimpleNamespace(tensors={n: SimpleNamespace(shape=s) for n, s in names.items()})
    api = SimpleNamespace(parse_safetensors_file_metadata=lambda repo, filename: header)
    hub = hub_module.Hub.__new__(hub_module.Hub)
    hub.token, hub.api = False, api
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {n: "f.safetensors" for n in names}}), encoding="utf-8")
    monkeypatch.setattr(hub_module, "hf_hub_download", lambda *a, **k: str(index))
    assert hub.vision_params("a/b") == (3 * 4 + 5, False)         # 17; the language model is not counted
    names["visual.blocks.0.attn.qkv.qweight"] = [2]
    header.tensors["visual.blocks.0.attn.qkv.qweight"] = SimpleNamespace(shape=[2])
    assert hub.vision_params("a/b")[1] is True


def test_active_params_leave_out_the_vision_encoder_but_a_missing_measurement_blocks_them():
    dense = {"num_nextn_predict_layers": 0, "moe": None, "hidden_size": 8, "multimodal": True}
    assert active_params(1_000, True, dense, None, 120) == (880, False, None)
    assert active_params(1_000, True, dense, None, None) == (None, False, "vision encoder size could not be measured")
    # Not multimodal: no vision term is needed.
    assert active_params(1_000, True, {**dense, "multimodal": False}, None, None) == (1_000, False, None)
    # With experts: the encoder comes off before the inactive experts do.
    moe = {"num_experts": 8, "experts_per_token": 2, "matrices_per_expert": 3, "expert_intermediate_size": 5,
           "num_moe_layers": 4, "expert_input_size": None}
    inactive = (8 - 2) * 3 * 8 * 5 * 4                                  # 2,880
    assert active_params(10_000, True, {**dense, "moe": moe}, None, 400) == (10_000 - 400 - inactive, True, None)


def test_real_vision_language_records_exclude_their_encoder():
    """Qwen2-VL-7B-Instruct, checked against its published architecture, not against our own code.

    Vision tower (vision_config: embed_dim 1280, depth 32, mlp ratio 4, patch 14, temporal patch 2,
    merger to the 3,584-wide language model), by hand:
      patch embedding (3 x 2 x 14 x 14 x 1280, no bias)                         1,505,280
      one block: two LayerNorms 2 x 2,560, qkv 1280 x 3840 + 3840, proj 1280 x 1280 + 1280,
        fc1 1280 x 5120 + 5120, fc2 5120 x 1280 + 1280                          19,677,440
      32 blocks                                                                629,678,080
      merger: LayerNorm 2,560, Linear 5120 x 5120 + 5120, Linear 5120 x 3584 + 3584   44,575,744
      vision encoder                                                           675,759,104
    The Hub's total is 8,291,375,616, so the language model is 8,291,375,616 - 675,759,104 =
    7,615,616,512, which is Qwen2-7B's size. A decode step also skips the untied input embedding,
    152,064 x 3,584 = 544,997,376, leaving 7,070,619,136 read per step."""
    block = 2 * 2_560 + (1_280 * 3_840 + 3_840) + (1_280 * 1_280 + 1_280) + (1_280 * 5_120 + 5_120) + (5_120 * 1_280 + 1_280)
    assert block == 19_677_440
    merger = 2_560 + (5_120 * 5_120 + 5_120) + (5_120 * 3_584 + 3_584)
    vision = 3 * 2 * 14 * 14 * 1_280 + 32 * block + merger
    assert vision == 675_759_104
    models = {m["repo_id"]: m for m in json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))}
    qwen = models["Qwen/Qwen2-VL-7B-Instruct"]
    assert qwen["param_count"] == 8_291_375_616 and qwen["vision_params"] == vision
    assert 152_064 * 3_584 == qwen["input_embedding_params"] == 544_997_376
    assert qwen["active_params"] == 8_291_375_616 - vision - 544_997_376 == 7_070_619_136
    assert qwen["active_params_estimated"] is False
    # Qwen2.5-VL-7B-Instruct has the same language model.
    assert models["Qwen/Qwen2.5-VL-7B-Instruct"]["active_params"] == 7_070_619_136
    # Qwen3-VL-30B-A3B: the vision encoder used to inflate the active count to 3.89B and trigger the "A3B"
    # warning; with it and the 151,936 x 2,048 = 311,164,928 input embedding left out it is 3.04B.
    moe = models["Qwen/Qwen3-VL-30B-A3B-Instruct"]
    assert moe["active_params"] == 3_041_867_776 and moe["vision_params"] == 538_631_408
    assert not any("differ by more than" in w for w in moe["warnings"])


def test_the_decode_ceiling_reads_only_the_language_model():
    from engine.formats import FORMATS
    from engine.memory import active_weight_bytes, model_weight_bytes
    models = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))
    qwen = next(m for m in models if m["repo_id"] == "Qwen/Qwen2-VL-7B-Instruct")
    bf16 = FORMATS["BF16"]
    # Weights keep the whole checkpoint: 8,291,375,616 x 2 bytes. A decode step reads 7,070,619,136 x 2
    # (no vision encoder, one row of the input embedding).
    assert model_weight_bytes(qwen, bf16).value == 8_291_375_616 * 2
    assert active_weight_bytes(qwen, bf16).value == 7_070_619_136 * 2


# ------------------------------------------ input embedding: in the weights, one row read per step

def test_embedding_and_head_tensors_are_found_by_name():
    from scraper.params import is_input_embedding, is_output_head
    for name in ("model.embed_tokens.weight", "model.language_model.embed_tokens.weight", "transformer.wte.weight",
                 "transformer.word_embeddings.weight", "backbone.embeddings.weight"):
        assert is_input_embedding(name), name
    for name in ("model.layers.61.embed_tokens.weight",          # a multi-token-prediction layer's own copy
                 "model.vision_tower.vision_model.embeddings.weight", "model.embed_tokens_per_layer.weight",
                 "lm_head.weight", "mtp.embed_tokens.weight"):
        assert not is_input_embedding(name), name
    assert is_output_head("lm_head.weight") and is_output_head("model.language_model.lm_head.weight")
    assert not is_output_head("model.layers.61.lm_head.weight")


def test_untied_input_embedding_is_left_out_and_tied_is_counted_once():
    from scraper.params import input_embedding_excluded
    emb = {"model.embed_tokens.weight": ("BF16", [10, 4])}
    head = {"lm_head.weight": ("BF16", [10, 4])}
    # Untied (separate lm_head tensor counted): the 40-value embedding is not read in a decode step.
    assert input_embedding_excluded(False, emb, head) == (40, "BF16", None)
    assert input_embedding_excluded(None, emb, head) == (40, "BF16", None)   # config silent, both counted
    # Tied: no lm_head tensor, or one stored twice that is counted once; the matrix is the output layer.
    assert input_embedding_excluded(True, emb, {}) == (0, "BF16", None)
    assert input_embedding_excluded(True, emb, head) == (0, "BF16", None)
    # Not found, or more than one candidate: unknown, never guessed.
    assert input_embedding_excluded(False, {}, head)[0] is None
    assert "2 input embedding tensors" in input_embedding_excluded(False, {**emb, "a.wte.weight": ("BF16", [1])}, head)[2]


def test_active_params_take_off_the_untied_embedding_before_the_experts():
    dense = {"num_nextn_predict_layers": 0, "moe": None, "hidden_size": 8, "multimodal": False}
    assert active_params(1_000, True, dense, None, None, 120) == (880, False, None)
    assert active_params(1_000, True, dense, None, None, 0) == (1_000, False, None)           # tied
    # Unknown embedding: still counted, and the figure is an estimate.
    assert active_params(1_000, True, dense, None, None, None) == (1_000, True, None)
    moe = {"num_experts": 8, "experts_per_token": 2, "matrices_per_expert": 3, "expert_intermediate_size": 5,
           "num_moe_layers": 4, "expert_input_size": None}
    inactive = (8 - 2) * 3 * 8 * 5 * 4                                                         # 2,880
    assert active_params(10_000, True, {**dense, "moe": moe}, None, None, 400) == (10_000 - 400 - inactive, True, None)
    # With MTP and vision too: 10,000 - 300 (MTP) - 200 (vision) - 400 (embedding) - 2,880.
    both = {**dense, "moe": moe, "multimodal": True, "num_nextn_predict_layers": 1}
    assert active_params(10_000, True, both, 300, 200, 400) == (10_000 - 300 - 200 - 400 - inactive, True, None)


def test_hub_reads_the_embedding_and_head_headers(monkeypatch, tmp_path):
    import scraper.hub as hub_module
    from types import SimpleNamespace

    names = {
        "model.embed_tokens.weight": ("BF16", [10, 4]), "lm_head.weight": ("BF16", [10, 4]),
        "model.layers.0.mlp.w": ("BF16", [99]), "model.layers.2.embed_tokens.weight": ("BF16", [7]),
    }
    header = SimpleNamespace(tensors={n: SimpleNamespace(dtype=d, shape=s) for n, (d, s) in names.items()})
    hub = hub_module.Hub.__new__(hub_module.Hub)
    hub.token, hub.api = False, SimpleNamespace(parse_safetensors_file_metadata=lambda repo, filename: header)
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {n: "f.safetensors" for n in names}}), encoding="utf-8")
    monkeypatch.setattr(hub_module, "hf_hub_download", lambda *a, **k: str(index))
    embeddings, heads = hub.embedding_tensors("a/b")
    assert list(embeddings) == ["model.embed_tokens.weight"] and list(heads) == ["lm_head.weight"]


def test_real_records_follow_the_rule_and_the_a_names_agree():
    """Qwen3-8B (untied) and Qwen3-0.6B (tied), checked against their published shapes.

    Qwen3-8B: vocabulary 151,936 x hidden 4,096 = 622,329,856 left out of 8,190,735,360, so a decode
    step reads 7,568,405,504 parameters. Qwen3-0.6B ties its embedding: 596,049,920 are all read, once."""
    models = {m["repo_id"]: m for m in json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))}
    big = models["Qwen/Qwen3-8B"]
    assert 151_936 * 4_096 == big["input_embedding_params"] == 622_329_856
    assert big["active_params"] == 8_190_735_360 - 622_329_856 == 7_568_405_504 and not big["active_params_estimated"]
    small = models["Qwen/Qwen3-0.6B"]
    assert small["input_embedding_params"] == 0 and small["active_params"] == small["param_count"] == 596_049_920
    # Qwen3.5-35B-A3B: 2.95B once its 248,320 x 2,048 = 508,559,360 input embedding is left out, as the name says.
    qwen35 = models["Qwen/Qwen3.5-35B-A3B"]
    assert qwen35["input_embedding_params"] == 248_320 * 2_048 and abs(qwen35["active_params"] / 3e9 - 1) < 0.15
    assert not any("differ by more than" in w for w in qwen35["warnings"])
    # gpt-oss-20b: the model card's 3.6B active parameters.
    assert abs(models["openai/gpt-oss-20b"]["active_params"] - 3.6e9) < 0.05e9


# ------------------------------ Qwen3-Next: undeclared MTP layer, and the model card's stated active count

def test_qwen3_next_active_parameters_golden():
    """Qwen3-Next-80B-A3B: the checkpoint stores one multi-token-prediction layer (mtp.*) that config.json
    does not declare and transformers ignores on load (modeling_qwen3_next.py:1039). Left in, its 512
    experts counted as active and the estimate was 5.21B. Hub total 81,324,862,720, by hand:
      MTP layer: 512 experts x 3 x 2,048 x 512                                        1,610,612,736
        shared expert 3 x 2,048 x 512 + its gate 2,048 + router 512 x 2,048           4,196,352
        attention q 2,048 x 8,192, k and v 2,048 x 512 each, o 4,096 x 2,048           27,262,976
        q_norm + k_norm 2 x 256, two layer norms 2 x 2,048                              4,608
        fc 4,096 x 2,048, norm 2,048, two pre-fc norms 2 x 2,048                       8,394,752 -> 1,650,471,424
      input embedding (untied) 151,936 x 2,048                                           311,164,928
      inactive experts (512 - 10) x 3 x 2,048 x 512 x 48 layers                       75,799,461,888
    active = 81,324,862,720 - 1,650,471,424 - 311,164,928 - 75,799,461,888 = 3,563,764,480 (3.56B; the card
    says 3B: its lm_head, read in full, alone is 0.31B)."""
    assert 512 * 3 * 2_048 * 512 == 1_610_612_736
    mtp = 1_610_612_736 + (3 * 2_048 * 512 + 2_048 + 512 * 2_048) + (2_048 * 8_192 + 2 * 2_048 * 512 + 4_096 * 2_048) \
        + (2 * 256 + 2 * 2_048) + (4_096 * 2_048 + 2_048 + 2 * 2_048)
    assert mtp == 1_650_471_424
    inactive = (512 - 10) * 3 * 2_048 * 512 * 48
    assert inactive == 75_799_461_888
    models = {m["repo_id"]: m for m in json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))}
    nxt = models["Qwen/Qwen3-Next-80B-A3B-Instruct"]
    assert nxt["param_count"] == 81_324_862_720 and nxt["num_nextn_predict_layers"] == 1 and nxt["mtp_params"] == mtp
    assert nxt["input_embedding_params"] == 151_936 * 2_048
    assert nxt["active_params"] == 81_324_862_720 - mtp - 151_936 * 2_048 - inactive == 3_563_764_480
    assert any("declares no MTP layers" in w for w in nxt["warnings"])
    # Coder-Next stores no mtp tensors and gets the same figure from its 79,674,391,296 weights.
    assert models["Qwen/Qwen3-Coder-Next"]["active_params"] == 3_563_764_480


def test_mtp_layers_are_counted_from_tensor_names(monkeypatch, tmp_path):
    import scraper.hub as hub_module
    names = {"model.layers.0.w": "a", "mtp.layers.0.mlp.w": "a", "mtp.layers.0.x": "b", "mtp.layers.1.x": "b", "mtp.fc.weight": "b"}
    hub = hub_module.Hub.__new__(hub_module.Hub)
    hub.token = False
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": names}), encoding="utf-8")
    monkeypatch.setattr(hub_module, "hf_hub_download", lambda *a, **k: str(index))
    assert hub.mtp_layers("a/b") == 2
    index.write_text(json.dumps({"weight_map": {"model.layers.0.w": "a"}}), encoding="utf-8")
    assert hub.mtp_layers("a/b") == 0


def test_name_check_prefers_the_model_cards_stated_figure():
    # By the name alone, 3.5B against A3B is 16.7% off and warns.
    assert name_check("org/M-A3B", 3_500_000_000) is not None
    # The card says 3.4B: the estimate agrees, so no warning, whatever the name says.
    card = {"billions": 3.4, "card": "org/M-A3B", "as_written": "3.4B active"}
    assert name_check("org/M-A3B", 3_500_000_000, card) is None
    # The card says 3B and the estimate is 3.56B (18.8% off): the warning quotes the card, not the name.
    warning = name_check("org/M-Next", 3_564_000_000, {"billions": 3.0, "card": "org/M-Next", "as_written": "3B activated"})
    assert "3B active the model card states" in warning and "3B activated" in warning and "in the model name" not in warning
    # No card figure, no A-name: nothing to compare.
    assert name_check("org/Plain-8B", 7_000_000_000) is None


def test_stated_figures_are_in_the_records_and_resolve_the_lfm2_warnings():
    models = {m["repo_id"]: m for m in json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))}
    stated = json.loads((DATA_DIR / "stated_active_params.json").read_text(encoding="utf-8"))["entries"]
    for repo, entry in stated.items():
        assert models[repo]["stated_active_params"] == round(entry["billions"] * 1e9)
        assert models[repo]["stated_active_source"] == f"https://huggingface.co/{entry['card']}"
    # LFM2-8B-A1B: the card says 1.5B active; we estimate 1.56B. By the name (A1B) that was a 56% miss.
    assert "differ by more" not in " ".join(models["LiquidAI/LFM2-8B-A1B"]["warnings"])
    # LFM2.5-24B-A2B: our 2.45B is exactly the 2.45B on the MLX conversion's card, but the main card says
    # "2B", so that warning stays and quotes the card.
    assert any("2B active the model card states" in w for w in models["LiquidAI/LFM2.5-24B-A2B"]["warnings"])
    assert not any("differ by more" in w for w in models["LiquidAI/LFM2.5-24B-A2B-MLX-bf16"]["warnings"])


def test_two_tower_models_get_no_active_count():
    from scraper.params import active_params_blocker
    assert "two-tower" in active_params_blocker("nemotron_h", {}, ["NemotronHTwoTowerForCausalLM"])
    assert active_params_blocker("nemotron_h", {}, ["NemotronHForCausalLM"]) is None
