"""web/grouping.js: how the model list is grouped. Runs the real file with Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

GROUPING = Path(__file__).resolve().parent.parent / "web" / "grouping.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def run(expression: str):
    script = f"const G = require({json.dumps(str(GROUPING))}); console.log(JSON.stringify({expression}));"
    done = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", check=True, timeout=30)
    return json.loads(done.stdout)


def model(repo_id, params=1_000_000_000, native="BF16", quant=None, kind="llama"):
    return {"repo_id": repo_id, "model_type": kind, "param_count": params, "param_count_reliable": True,
            "native_format": native, "quant_method": quant}


@pytest.mark.parametrize("repo_id,family,label", [
    ("Qwen/Qwen3-4B", "Qwen3-4B", "default"),
    ("Qwen/Qwen3-4B-Base", "Qwen3-4B", "Base"),
    ("Qwen/Qwen3-4B-Instruct-2507", "Qwen3-4B-2507", "Instruct"),
    ("Qwen/Qwen3-4B-Instruct-2507-FP8", "Qwen3-4B-2507", "Instruct · FP8"),
    ("Qwen/Qwen2.5-7B-Instruct-AWQ", "Qwen2.5-7B", "Instruct · AWQ"),
    ("google/gemma-3-27b-it", "gemma-3-27b", "it"),
    ("google/gemma-3-27b-pt", "gemma-3-27b", "pt"),
    ("nvidia/Qwen3-Coder-480B-A35B-Instruct-NVFP4", "Qwen3-Coder-480B-A35B", "Instruct · NVFP4"),
    ("deepseek-ai/DeepSeek-V3.2", "DeepSeek-V3.2", "default"),
])
def test_a_name_splits_into_family_and_variant(repo_id, family, label):
    described = run(f"G.describe({json.dumps(repo_id)})")
    assert (described["family"], described["label"]) == (family, label)


def test_variants_of_one_model_sit_together_in_one_organisation():
    models = [
        model("Qwen/Qwen3-4B-Instruct-2507-FP8"), model("Qwen/Qwen3-4B-Base"), model("Qwen/Qwen3-4B"),
        model("Qwen/Qwen3-8B"), model("nvidia/Nemotron-X"), model("Qwen/Qwen3-4B-Instruct-2507"),
    ]
    groups = run(f"G.group({json.dumps(models)})")
    assert [g["org"] for g in groups] == ["nvidia", "Qwen"] and [g["count"] for g in groups] == [1, 5]
    qwen = {f["family"]: [v["model"]["repo_id"] for v in f["variants"]] for f in groups[1]["families"]}
    # Base first, then the plain name, then instruct, then quantized.
    assert qwen == {
        "Qwen3-4B": ["Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B"],
        "Qwen3-4B-2507": ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B-Instruct-2507-FP8"],
        "Qwen3-8B": ["Qwen/Qwen3-8B"],
    }


def test_organisations_and_families_sort_naturally_not_by_download_rank():
    models = [model(f"o/Model-{n}B") for n in (70, 8, 1)] + [model("A/x"), model("b/y")]
    groups = run(f"G.group({json.dumps(models)})")
    assert [g["org"] for g in groups] == ["A", "b", "o"]
    assert [f["family"] for f in groups[2]["families"]] == ["Model-1B", "Model-8B", "Model-70B"]


@pytest.mark.parametrize("query,expected", [
    ("", True),
    ("QWEN3-4B", True),          # repo id, any case
    ("fp8", True),               # format
    ("deepseek_v3", True),       # model type
    ("qwen3 fp8", True),         # every word, in any order
    ("fp8 qwen3 deepseek_v3", True),
    ("qwen3 awq", False),        # one word missing is enough to fail
    ("mistral", False),
])
def test_every_word_of_the_query_must_match_id_type_or_format(query, expected):
    quantized = model("Qwen/Qwen3-4B-FP8", native="FP8", kind="deepseek_v3")
    assert run(f"G.matches({json.dumps(quantized)}, {json.dumps(query)})") is expected


def test_format_label_falls_back_to_the_quantization_method():
    assert run(f"G.formatLabel({json.dumps(model('a/b', native='BF16'))})") == "BF16"
    assert run(f"G.formatLabel({json.dumps(model('a/b', native=None, quant='awq'))})") == "AWQ"
    assert run(f"G.formatLabel({json.dumps(model('a/b', native=None))})") == "—"
