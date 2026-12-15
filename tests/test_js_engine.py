"""The browser engine: it must match the Python engine, and the data the page reads must be current."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import export_web, make_vectors

ROOT = Path(__file__).parent.parent
NODE = shutil.which("node")


def test_the_vectors_were_made_from_the_current_engine():
    """If this fails, the Python engine changed: run `python -m scripts.make_vectors`, then the JS tests."""
    recorded = json.loads((ROOT / "tests" / "vectors.json").read_text(encoding="utf-8"))["source_hash"]
    assert recorded == make_vectors.source_hash(), (
        "engine/ or api/estimate.py changed since tests/vectors.json was written: "
        "run `python -m scripts.make_vectors` and `node --test tests/js/engine.test.mjs`"
    )


def test_the_page_data_is_current():
    """web/data is generated from data/: run `python -m scripts.export_web` after the scraper."""
    files = export_web.build()
    stale = sorted(export_web.existing(export_web.WEB_DATA) - set(files))
    changed = sorted(
        p for p, data in files.items()
        if not (export_web.WEB_DATA / p).exists() or (export_web.WEB_DATA / p).read_bytes() != data
    )
    assert not changed and not stale, (
        f"web/data is out of date ({len(changed)} files differ, {len(stale)} are stale): "
        "run `python -m scripts.export_web`"
    )


def test_the_index_has_what_search_and_filters_need():
    index = json.loads((export_web.WEB_DATA / "index.json").read_text(encoding="utf-8"))
    assert index["count"] == len(index["models"]) > 1000
    needed = {"repo_id", "model_type", "downloads", "param_count", "param_count_reliable", "native_format",
              "quant_method", "active_params", "is_moe", "is_hybrid", "multimodal", "has_gguf"}
    for entry in index["models"]:
        assert needed <= set(entry), entry["repo_id"]
    qwen = next(e for e in index["models"] if e["repo_id"] == "Qwen/Qwen3-8B")
    assert (qwen["is_moe"], qwen["is_hybrid"], qwen["multimodal"]) == (False, False, False)
    assert any(e["is_moe"] for e in index["models"])
    assert any(e["is_hybrid"] for e in index["models"])
    assert any(e["multimodal"] for e in index["models"])
    assert any(e["has_gguf"] for e in index["models"])


@pytest.mark.skipif(NODE is None, reason="Node is not installed")
def test_the_javascript_engine_matches_the_python_engine_exactly():
    done = subprocess.run(
        [NODE, "--test", "tests/js/engine.test.mjs"], cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert done.returncode == 0, done.stdout[-4000:] + done.stderr[-2000:]


def test_the_pages_never_call_the_api():
    """The site is static files: nothing a page loads may need the FastAPI server."""
    web = ROOT / "web"
    pages = [p for p in web.rglob("*") if p.suffix in (".js", ".html", ".css") and "data" not in p.relative_to(web).parts]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        assert "/api/" not in text, f"{page.relative_to(ROOT)} refers to /api/"
