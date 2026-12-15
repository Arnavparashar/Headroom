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
    assert waits == [2.0, 4.0, 8.0]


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
