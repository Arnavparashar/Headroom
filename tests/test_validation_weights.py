"""The GGUF weight comparison (validation/weights.py), without any network access."""

import json
from types import SimpleNamespace

import pytest

from validation import weights


@pytest.mark.parametrize("name,expected", [
    ("Qwen3-4B-Q4_K_M.gguf", "q4_k_m"),
    ("gemma-3-4b-it-f16.gguf", "f16"),
    ("Qwen3.5-4B-BF16.gguf", "bf16"),
    ("Moonlight-16B-A3B-Instruct-IQ2_XXS.gguf", "iq2_xxs"),
    ("NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf", "q4_k_m"),
    ("mmproj-model-f16.gguf", None),          # the vision projector is not the weights
    ("mtp-Qwen3.5-4B-Q4_0.gguf", None),       # the MTP head is a separate file
    ("README.md", None),
])
def test_quant_of(name, expected):
    assert weights.quant_of(name) == expected


def test_exact_format_arithmetic():
    # Q8_0 is 34 bytes per 32 weights = 8.5 bits. 1,000,000 weights -> 1,062,500 bytes.
    row = weights.compare(file_bytes=1_065_000, params=1_000_000, format_id="Q8_0")
    assert row["our_bits_per_weight"] == 8.5
    assert row["predicted_bytes"] == 1_062_500
    assert row["observed_bits_per_weight"] == 8.52
    # (1,062,500 - 1,065,000) / 1,065,000 = -0.2347%
    assert row["error_percent"] == pytest.approx(-0.23, abs=0.005)


def test_a_type_we_do_not_have_is_recorded_without_a_comparison():
    row = weights.compare(file_bytes=3_296_000, params=8_000_000, format_id=None)
    assert row["observed_bits_per_weight"] == pytest.approx(3.296)
    assert row["our_format"] is None and row["error_percent"] is None and row["predicted_bytes"] is None


def test_check_repo_ignores_projector_files_and_removes_mtp_from_our_count():
    info = SimpleNamespace(
        id="org/x-GGUF", gguf={"total": 1_000_000, "architecture": "qwen35"},
        siblings=[
            SimpleNamespace(rfilename="x-Q8_0.gguf", size=1_065_000),
            SimpleNamespace(rfilename="mmproj-x-f16.gguf", size=500),
        ],
    )
    ours = {"repo_id": "org/x", "param_count": 1_300_000, "mtp_params": 100_000}
    entry = weights.check_repo(info, ours)
    assert [f["quant"] for f in entry["files"]] == ["q8_0"]
    assert entry["other_gguf_files"] == {"mmproj-x-f16.gguf": 500}
    assert entry["our_parameters_minus_mtp"] == 1_200_000
    assert entry["parameter_difference_vs_gguf"] == 200_000
    assert weights.check_repo(info, None)["our_record"] is None


def test_recorded_results_exist_and_use_our_own_format_table():
    from engine.formats import FORMATS

    data = json.loads(weights.VALIDATION_PATH.read_text(encoding="utf-8"))
    assert set(data["weights"]) == set(weights.REPOS)
    for entry in data["weights"].values():
        for f in entry["files"]:
            if f["our_format"]:
                assert f["our_bits_per_weight"] == round(FORMATS[f["our_format"]].bpw, 4)
