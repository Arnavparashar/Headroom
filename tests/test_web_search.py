"""web/search.js: the calculator's fuzzy search, filters and grouping. Runs the real file with Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")


def run(expression: str, models=None, details=None):
    script = (
        f"const S = require({json.dumps(str(WEB / 'search.js'))}); const G = require({json.dumps(str(WEB / 'grouping.js'))});"
        f"const E = S.build({json.dumps(models or MODELS)}); const D = {json.dumps(details or {})};"
        f"console.log(JSON.stringify({expression}));")
    done = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", check=True, timeout=30)
    return json.loads(done.stdout)


def model(repo_id, params=8e9, native="BF16", quant=None, downloads=1, kind="llama"):
    return {"repo_id": repo_id, "model_type": kind, "downloads": downloads, "param_count": params,
            "param_count_reliable": True, "native_format": native, "quant_method": quant,
            "max_position_embeddings": 32768}


MODELS = [
    model("Qwen/Qwen3-8B", downloads=50, kind="qwen3"),
    model("Qwen/Qwen3-8B-FP8", native="FP8", quant="fp8", downloads=5, kind="qwen3"),
    model("Qwen/Qwen3-30B-A3B", params=30.5e9, downloads=20, kind="qwen3_moe"),
    model("meta-llama/Llama-3.1-8B-Instruct", downloads=90),
    model("meta-llama/Llama-3.1-70B-Instruct", params=70.6e9, downloads=40),
    model("TheOrg/Tiny-1B-AWQ", params=1e9, native=None, quant="awq", downloads=3),
    model("openai/gpt-oss-20b", params=21e9, native="MXFP4", downloads=70, kind="gpt_oss"),
]


def repos(expression, models=None, details=None):
    return run(f"{expression}.map((r) => r.entry.repo)", models, details)


def test_a_plain_substring_finds_the_model():
    assert repos("S.query(E, 'gpt-oss', null, D)") == ["openai/gpt-oss-20b"]


def test_letters_in_order_match_with_a_typo():
    assert repos("S.query(E, 'qwn3 8b', null, D)")[0] == "Qwen/Qwen3-8B"


def test_every_word_must_match():
    assert repos("S.query(E, 'llama zebra', null, D)") == []


def test_the_exact_name_ranks_above_longer_names():
    assert repos("S.query(E, 'qwen3-8b', null, D)")[:2] == ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8"]


def test_ties_go_to_the_more_downloaded_model():
    assert repos("S.query(E, 'llama', null, D)")[0] == "meta-llama/Llama-3.1-8B-Instruct"


def test_format_words_match_the_format_without_highlighting():
    found = run("S.query(E, 'mxfp4', null, D).map((r) => [r.entry.repo, r.ranges])")
    assert found == [["openai/gpt-oss-20b", []]]


def test_matching_letters_are_reported_as_ranges():
    found = run("S.query(E, 'llama', null, D)[0].ranges")
    assert found == [[5, 10]]
    parts = run("S.highlight('meta-llama/Llama', [[5, 10]], 11, 16)")
    assert parts == [{"text": "Llama", "hit": False}]


def test_highlight_splits_the_name_around_the_hits():
    parts = run("S.highlight('Qwen/Qwen3-8B', [[5, 10]], 5, 13)")
    assert parts == [{"text": "Qwen3", "hit": True}, {"text": "-8B", "hit": False}]


@pytest.mark.parametrize("size,expected", [
    ("s", ["TheOrg/Tiny-1B-AWQ"]),
    ("m", ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8", "meta-llama/Llama-3.1-8B-Instruct"]),
    ("l", ["Qwen/Qwen3-30B-A3B", "openai/gpt-oss-20b"]),
    ("xl", ["meta-llama/Llama-3.1-70B-Instruct"]),
])
def test_size_filter(size, expected):
    found = repos(f"S.query(E, '', {{sizes: new Set(['{size}'])}}, D)")
    assert sorted(found) == sorted(expected)


def test_organisation_and_format_filters_combine():
    found = repos("S.query(E, '', {orgs: new Set(['Qwen']), formats: new Set(['fp8'])}, D)")
    assert found == ["Qwen/Qwen3-8B-FP8"]


def test_values_inside_one_filter_group_are_alternatives():
    found = repos("S.query(E, '', {formats: new Set(['fp8', '4bit'])}, D)")
    assert sorted(found) == ["Qwen/Qwen3-8B-FP8", "TheOrg/Tiny-1B-AWQ", "openai/gpt-oss-20b"]


def test_architecture_filter_waits_for_the_records():
    assert repos("S.query(E, '', {archs: new Set(['moe'])}, D)") == []
    details = {"Qwen/Qwen3-30B-A3B": {"moe": {"num_experts": 128}, "multimodal": False, "attention_layers": [{"type": "full"}]},
               "Qwen/Qwen3-8B": {"moe": None, "multimodal": False, "attention_layers": [{"type": "full"}]}}
    assert repos("S.query(E, '', {archs: new Set(['moe'])}, D)", details=details) == ["Qwen/Qwen3-30B-A3B"]
    assert repos("S.query(E, '', {archs: new Set(['dense'])}, D)", details=details) == ["Qwen/Qwen3-8B"]


def test_hybrid_and_vision_come_from_the_records():
    details = {"a/h": {"moe": None, "multimodal": False, "attention_layers": [{"type": "full"}, {"type": "linear_or_recurrent"}]},
               "a/v": {"moe": None, "multimodal": True, "attention_layers": [{"type": "full"}]}}
    models = [model("a/h"), model("a/v")]
    assert repos("S.query(E, '', {archs: new Set(['hybrid'])}, D)", models, details) == ["a/h"]
    assert repos("S.query(E, '', {archs: new Set(['vision'])}, D)", models, details) == ["a/v"]


def test_gguf_filter_uses_the_records():
    details = {"Qwen/Qwen3-8B": {"gguf_files": {"Q4_K_M": {}}}, "meta-llama/Llama-3.1-8B-Instruct": {"gguf_files": {}}}
    found = repos("S.query(E, '', {formats: new Set(['gguf'])}, D)", details=details)
    assert found == ["Qwen/Qwen3-8B"]


def test_variants_are_grouped_under_the_family():
    found = run("S.group(S.query(E, 'qwen3-8b', null, D), G.describe).map((g) => [g.family, g.primary.entry.repo, g.items.map((i) => i.entry.repo)])")
    assert found == [["Qwen3-8B", "Qwen/Qwen3-8B", ["Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8"]]]


def test_the_row_of_a_family_is_its_plain_model_not_a_quantized_one():
    models = [model("Org/M-7B", downloads=1), model("Org/M-7B-AWQ", downloads=999, quant="awq")]
    found = run("S.group(S.query(E, 'm-7b', null, D), G.describe)[0].primary.entry.repo", models)
    assert found == "Org/M-7B"


def test_popular_takes_the_most_downloaded_family_first_without_repeats():
    found = run("S.popular(E, G.describe, 3).map((p) => p.entry.repo)")
    assert found == ["meta-llama/Llama-3.1-8B-Instruct", "openai/gpt-oss-20b", "Qwen/Qwen3-8B"]


def test_facet_counts_ignore_their_own_group():
    counts = run("[...S.facetCounts(E, 'orgs', {orgs: new Set(['Qwen']), sizes: new Set(['m'])}, D, (e) => [e.org])]")
    assert dict(counts) == {"Qwen": 2, "meta-llama": 1}
