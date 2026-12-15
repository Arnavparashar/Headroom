"""API tests. Real data files, plus synthetic records for cases they lack."""

import ast
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, create_app
from engine.data import DATA_DIR
from scraper.normalize import normalize

ROOT = Path(__file__).parent.parent
QWEN = "Qwen/Qwen3-8B"
V32 = "deepseek-ai/DeepSeek-V3.2"
H100 = "h100-80gb-sxm"
BARE = "test/bare-record"                 # status ok, but nothing else is known
WEIGHTS_ONLY = "test/deepseek-v4-weights-only"   # reliable weights, KV not modelled
NULL_GPU = "test-null-fraction"

REAL_MODELS = json.loads((DATA_DIR / "models.json").read_text(encoding="utf-8"))


def blank(repo_id, **known):
    """A record with the scraper's keys and nothing known."""
    record = {key: None for key in REAL_MODELS[0]}
    record.update(
        repo_id=repo_id, status="ok", warnings=[], active_params_estimated=False,
        sources={"config": f"https://huggingface.co/{repo_id}/resolve/main/config.json"},
    )
    record.update(known)
    return record


def weights_only_record():
    """DeepSeek V4's real config with a made-up reliable weight count (this is a test record)."""
    config = json.loads((ROOT / "tests" / "fixtures" / "deepseek_v4_flash.json").read_text(encoding="utf-8"))
    fields, warnings = normalize(config)
    return blank(
        WEIGHTS_ONLY, model_type="deepseek_v4", param_count=2_000_000_000, param_count_reliable=True,
        safetensors_dtypes={"BF16": 2_000_000_000}, active_params=1_000_000_000,
        active_params_estimated=True, warnings=warnings, **fields,
    )


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    web = tmp_path_factory.mktemp("web")
    (web / "index.html").write_text("<h1>placeholder</h1>", encoding="utf-8")
    synthetic = [blank(BARE), weights_only_record()]
    (data / "models.json").write_text(json.dumps(REAL_MODELS + synthetic), encoding="utf-8")
    gpus = json.loads((DATA_DIR / "gpus.json").read_text(encoding="utf-8"))
    gpus.append({**gpus[0], "id": NULL_GPU, "usable_fraction": None})
    (data / "gpus.json").write_text(json.dumps(gpus), encoding="utf-8")
    shutil.copy(DATA_DIR / "context_limits.json", data)
    return TestClient(create_app(data, web))


def estimate(client, expect=200, **body):
    body = {"model_id": QWEN, "context_tokens": 32_768, "weight_format": "BF16", **body}
    response = client.post("/api/estimate", json=body)
    assert response.status_code == expect, response.text
    return response.json()


# ---------------------------------------------------------------- lists

def test_model_list(client):
    body = client.get("/api/models").json()
    assert body["count"] == len(body["models"]) > 0
    assert set(body["models"][0]) == {
        "repo_id", "model_type", "downloads", "param_count", "param_count_reliable",
        "max_position_embeddings", "native_format", "quant_method",
    }
    downloads = [m["downloads"] or 0 for m in body["models"]]   # unknown counts sort last
    assert downloads == sorted(downloads, reverse=True)


def test_model_list_search(client):
    ids = {m["repo_id"] for m in client.get("/api/models").json()["models"]}
    assert {BARE, WEIGHTS_ONLY, QWEN} <= ids
    found = client.get("/api/models?q=qwen3-8b").json()["models"]
    ids = [m["repo_id"] for m in found]
    assert QWEN in ids and all("qwen3-8b" in repo_id.lower() for repo_id in ids)
    assert client.get("/api/models?q=deepseek_v32").json()["models"][0]["repo_id"] == V32
    assert client.get("/api/models?q=zzzz").json() == {"count": 0, "models": []}


def test_model_record_is_complete(client):
    for model in REAL_MODELS:
        body = client.get(f"/api/models/{model['repo_id']}").json()
        body.pop("context_limits"), body.pop("card_context", None), body.pop("native_format")
        assert body.keys() == model.keys()
        assert body["param_count"] == model["param_count"]


def test_qwen_context_limits_with_sources(client):
    limits = client.get(f"/api/models/{QWEN}").json()["context_limits"]
    assert [limits[k]["tokens"] for k in ("native", "default", "extended")] == [32_768, 40_960, 131_072]
    assert limits["extended"]["method"] == "YaRN factor 4"
    card = f"https://huggingface.co/{QWEN}/blob/"
    assert limits["native"]["source_url"].startswith(card)
    assert limits["extended"]["source_url"].startswith(card)
    assert limits["default"]["source_url"].endswith(f"{QWEN}/resolve/main/config.json")


def test_config_rope_scaling_limits_cite_the_config(client):
    limits = client.get(f"/api/models/{V32}").json()["context_limits"]
    assert [limits[k]["tokens"] for k in ("native", "default", "extended")] == [4096, 163_840, 163_840]
    assert all(limits[k]["source_url"].endswith("config.json") for k in limits)


def test_unknown_limits_are_null(client):
    limits = client.get(f"/api/models/{BARE}").json()["context_limits"]
    assert limits == {"native": None, "default": None, "extended": None}


def test_unknown_model_is_404(client):
    assert client.get("/api/models/nobody/nothing").status_code == 404
    assert "unknown model" in estimate(client, 404, model_id="nobody/nothing")["detail"]


def test_gpus_and_formats(client):
    gpus = {g["id"]: g for g in client.get("/api/gpus").json()["gpus"]}
    assert gpus[H100]["memory_gib"] == 80 and gpus[H100]["memory_bandwidth_gbps"] == 3350
    formats = client.get("/api/formats").json()
    assert formats["kv_bits"] == [32, 16, 8, 4]
    assert {"BF16", "Q4_K_M", "AWQ_4BIT"} <= {f["id"] for f in formats["formats"]}
    assert "lm_head" in formats["embedding_note"]


# ---------------------------------------------------------------- estimate

def test_estimate_totals(client):
    body = estimate(client)
    assert {"supported", "status", "status_reason"}.isdisjoint(body)
    assert body["weights"] == {
        "bytes": 16_381_470_720, "exactness": "exact", "warnings": [], "reason": None, "source": None}
    assert body["kv"]["bytes"] == 4_831_838_208
    assert body["total"]["bytes"] == 16_381_470_720 + 4_831_838_208
    assert len(body["fit"]) == len(client.get("/api/gpus").json()["gpus"])


def test_single_gpu_row_is_in_gib(client):
    body = estimate(client, gpu_id=H100)
    [row] = body["fit"]
    assert (row["status"], row["min_count"], row["count"]) == ("fits", 1, 1)
    usage = row["usage"]
    assert usage["budget_gib"] == pytest.approx(80 * 0.92)
    assert usage["kv_gib"] == 4.5 and usage["overhead_gib"] == 1.0
    assert usage["used_gib"] == pytest.approx(usage["weights_gib"] + 4.5 + 1.0)
    assert [c["count"] for c in row["counts"]] == [1, 2, 4, 8]
    assert row["decode_ceiling"]["exactness"] == "upper_bound"
    context = row["max_context"]
    assert (context["lower_kind"], context["lower_limit"], context["limit"]) == ("default", 40_960, 131_072)


def test_response_has_no_byte_sized_gpu_fields(client):
    [row] = estimate(client, gpu_id=H100)["fit"]
    assert not any(key.endswith("_bytes") for key in row["usage"])


def test_chosen_count(client):
    [row] = estimate(client, model_id=V32, weight_format="FP8", gpu_id="b200-hgx", gpu_count=2)["fit"]
    assert (row["status"], row["count"], row["min_count"]) == ("does_not_fit", 2, 4)
    assert [c["count"] for c in row["counts"]] == [2]
    assert row["decode_ceiling"]["tokens_per_second"] is None
    assert row["max_context"]["tokens"] is None and "exceed" in row["max_context"]["reason"]


def test_nothing_fits(client):
    [row] = estimate(client, model_id=V32, weight_format="FP8", gpu_id=H100)["fit"]
    assert row["message"] == "does not fit on one node of 8"
    assert row["usage"] is None and row["count"] is None
    assert "gpu_count" in row["max_context"]["reason"]


@pytest.mark.parametrize("body,field", [
    ({"batch": 0}, "batch"),
    ({"weight_format": "Q2"}, "weight_format"),
    ({"kv_bits": 12}, "kv_bits"),
    ({"context_tokens": -1}, "context_tokens"),
    ({"usable_fraction": 0}, "usable_fraction"),
    ({"usable_fraction": 1.01}, "usable_fraction"),
    ({"overhead_gib_per_gpu": -1}, "overhead_gib_per_gpu"),
    ({"overhead_gb_per_gpu": 1}, "overhead_gb_per_gpu"),   # unknown field, not ignored
])
def test_invalid_input(client, body, field):
    detail = estimate(client, 422, **body)["detail"]
    assert field in detail[0]["loc"]


def test_non_finite_numbers_are_rejected_cleanly(client):
    raw = ('{"model_id": "Qwen/Qwen3-8B", "context_tokens": 1, "weight_format": "BF16",'
           ' "overhead_gib_per_gpu": Infinity}')
    response = client.post("/api/estimate", content=raw, headers={"content-type": "application/json"})
    assert response.status_code == 422


def test_gpu_count_rules(client):
    assert "needs gpu_id" in estimate(client, 422, gpu_count=2)["detail"][0]["msg"]
    assert "must be one of" in estimate(client, 422, gpu_id=H100, gpu_count=3)["detail"]
    assert "unknown GPU" in estimate(client, 404, gpu_id="abacus")["detail"]


def test_usable_fraction_override_and_null(client):
    [row] = estimate(client, gpu_id=NULL_GPU)["fit"]
    assert row["status"] == "unavailable" and row["usable_fraction"] is None
    assert row["usage"] is None and row["max_context"]["tokens"] is None
    [row] = estimate(client, gpu_id=NULL_GPU, usable_fraction=0.5)["fit"]
    assert row["status"] == "fits" and row["usable_fraction"] == 0.5
    # without a GPU there is nothing to override
    detail = estimate(client, 422, usable_fraction=0.5)["detail"]
    assert "usable_fraction needs gpu_id" in detail[0]["msg"]


def test_include_mtp(client):
    def weights(model, include):
        return estimate(client, model_id=model, weight_format="FP8", include_mtp=include)["weights"]["bytes"]

    assert weights(V32, True) - weights(V32, False) == 13_478_088_816
    assert weights(QWEN, True) == weights(QWEN, False)


def test_context_warnings_are_the_engines(client):
    assert estimate(client, context_tokens=40_960)["warnings"] == []
    over = estimate(client, context_tokens=131_072)["warnings"]
    assert len(over) == 1 and "YaRN must be enabled" in over[0]["text"]
    assert "above the extended limit" not in over[0]["text"]
    assert over[0]["kind"] == "warning"
    above = estimate(client, context_tokens=200_000)
    assert "above the extended limit" in above["warnings"][0]["text"]
    assert above["total"]["bytes"] is not None  # warned, not blocked
    assert above["warnings"][0] in above["kv"]["warnings"]


def test_sparse_attention_note_is_present_even_when_nothing_fits(client):
    body = estimate(client, model_id=V32, weight_format="FP8", gpu_id=H100)
    assert any("min(T, 2,048)" in w["text"] for w in body["warnings"])
    fitting = estimate(client, model_id=V32, weight_format="FP8", gpu_id="b200-hgx")
    note = next(w for w in body["warnings"] if "min(T" in w["text"])
    assert note["kind"] == "assumption"
    assert note in fitting["fit"][0]["decode_ceiling"]["warnings"]
    assert not any("Sparse" in w["text"] for w in estimate(client)["warnings"])


def test_a_record_with_nothing_known_gives_no_numbers(client):
    body = estimate(client, model_id=BARE)
    for key in ("weights", "kv", "total"):
        assert body[key]["bytes"] is None and body[key]["reason"]
    assert {r["status"] for r in body["fit"]} == {"unavailable"}
    assert all(r["decode_ceiling"]["tokens_per_second"] is None for r in body["fit"])


def test_weights_only_model_keeps_its_weights_and_says_why_the_cache_is_missing(client):
    body = estimate(client, model_id=WEIGHTS_ONLY)
    assert body["weights"]["bytes"] == 4_000_000_000     # 2 billion BF16 values, from the test record
    assert "not modelled" in body["kv"]["reason"]
    assert body["kv"]["bytes"] is None and body["total"]["bytes"] is None
    assert {r["status"] for r in body["fit"]} == {"unavailable"}
    # DeepSeek V4 declares MTP layers, so excluding them cannot be done without a measured size.
    without = estimate(client, model_id=WEIGHTS_ONLY, include_mtp=False)["weights"]
    assert without["bytes"] is None and "MTP" in without["reason"]


@pytest.mark.parametrize("model,expected", [
    (QWEN, "BF16"), (V32, "FP8"), ("microsoft/DialoGPT-small", "FP16"),
    ("openai/gpt-oss-20b", "MXFP4"), (BARE, None),
])
def test_native_format(client, model, expected):
    assert client.get(f"/api/models/{model}").json()["native_format"] == expected


def test_context_warning_has_its_own_field(client):
    assert estimate(client, context_tokens=40_960)["context"]["warning"] is None
    body = estimate(client, context_tokens=40_961)
    assert body["context"]["warning"] == body["warnings"][0]["text"]


# ---------------------------------------------------------------- app

def test_the_site_is_served():
    real = TestClient(app, follow_redirects=False)
    assert real.get("/").status_code == 200 and 'src="/hero.js"' in real.get("/").text
    page = real.get("/calculator/")
    assert page.status_code == 200 and 'src="/app.js"' in page.text
    for path in ("/methodology/", "/about/"):
        assert real.get(path).status_code == 200
    assert real.get("/favicon.svg").status_code == 200 and real.get("/og-image.png").status_code == 200
    assert "javascript" in real.get("/app.js").headers["content-type"]
    assert "text/css" in real.get("/style.css").headers["content-type"]


def test_the_site_loads_nothing_from_other_sites_and_never_builds_html_from_data():
    web = ROOT / "web"
    for script in web.glob("*.js"):
        text = script.read_text(encoding="utf-8")
        assert "innerHTML" not in text and "insertAdjacentHTML" not in text, script.name
    for page in web.glob("**/index.html"):
        text = page.read_text(encoding="utf-8")
        assert 'src="http' not in text and 'rel="stylesheet" href="http' not in text, page


def test_static_files_are_served_at_root(client):
    assert "placeholder" in client.get("/").text


def test_real_app_starts_and_data_is_not_reread():
    assert TestClient(app).get("/api/gpus").status_code == 200


def test_api_never_imports_hugging_face_or_the_scraper():
    for folder in ("api", "engine"):
        for path in (ROOT / folder).glob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                    assert not any(n.split(".")[0] in ("huggingface_hub", "scraper") for n in names), path


def test_page_files_are_revalidated_so_edits_show_on_a_plain_refresh():
    from api.main import WEB_DIR

    real = TestClient(create_app(DATA_DIR, WEB_DIR))   # the real page files, not the placeholder
    for path in ("/", "/style.css", "/app.js"):
        response = real.get(path)
        assert response.status_code == 200 and response.headers["cache-control"] == "no-cache"
        assert response.headers.get("etag")   # so an unchanged file costs a 304, not a download


def test_estimate_cites_a_real_gguf_file_and_falls_back_to_a_lower_estimate(tmp_path):
    data = tmp_path / "data"
    web = tmp_path / "web"
    data.mkdir(); web.mkdir()
    (web / "index.html").write_text("x", encoding="utf-8")
    (data / "models.json").write_text(json.dumps(REAL_MODELS), encoding="utf-8")
    shutil.copy(DATA_DIR / "gpus.json", data)
    shutil.copy(DATA_DIR / "context_limits.json", data)
    entry = {"repo_id": QWEN, "gguf_repo": "Qwen/Qwen3-8B-GGUF", "selected_by": "lab", "files": [
        {"quant": "q4_k_m", "file": "Qwen3-8B-Q4_K_M.gguf", "bytes": 5_027_783_488, "shards": 1}]}
    (data / "gguf_files.json").write_text(json.dumps([entry]), encoding="utf-8")
    client = TestClient(create_app(data, web))

    real = estimate(client, weight_format="Q4_K_M")["weights"]
    assert real["bytes"] == 5_027_783_488 and real["exactness"] == "approximate"
    assert real["source"]["url"] == "https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/main/Qwen3-8B-Q4_K_M.gguf"
    assert real["source"]["selected_by"] == "lab"

    fallback = estimate(client, weight_format="Q8_0")["weights"]       # no Q8_0 file in the data
    assert fallback["exactness"] == "lower_estimate" and fallback["source"] is None
    assert fallback["bytes"] == round(8_190_735_360 * 8.5 / 8)

    total = estimate(client, weight_format="Q8_0")["total"]
    assert total["exactness"] == "lower_estimate"                      # weights low + KV exact
    detail = client.get(f"/api/models/{QWEN}").json()
    assert detail["gguf_files"]["Q4_K_M"]["file"] == "Qwen3-8B-Q4_K_M.gguf"
    formats = {f["id"]: f["exactness"] for f in client.get("/api/formats").json()["formats"]}
    assert formats["Q8_0"] == "lower_estimate" and formats["BF16"] == "exact"


def test_every_message_carries_a_kind_from_the_engine(client):
    """The page sorts messages by this tag, not by their wording."""
    body = estimate(client, gpu_id=H100, weight_format="BF16", kv_bits=8)
    messages = (
        body["weights"]["warnings"] + body["kv"]["warnings"] + body["total"]["warnings"]
        + body["fit"][0]["warnings"] + body["fit"][0]["decode_ceiling"]["warnings"]
        + body["fit"][0]["max_context"]["warnings"]
    )
    assert messages and all(set(m) == {"kind", "text"} and m["kind"] in {"assumption", "warning"} for m in messages)
    kinds = {m["text"]: m["kind"] for m in messages}
    assert kinds["Runtime overhead of 1 GiB per GPU is approximate."] == "assumption"
    assert kinds["Ceiling only: assumes perfect bandwidth use and no communication cost."] == "assumption"
    # A figure that may be off is a warning.
    assert any(k == "warning" and t.startswith("Scale/zero-point overhead") for t, k in kinds.items())
