"""The README and docs: their numbers come from the data files, their links and images exist, and the old name is gone."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = {p: p.read_text(encoding="utf-8") for p in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]}


def test_counts_in_the_readme_are_the_counts_in_the_data():
    models = json.loads((ROOT / "data" / "models.json").read_text(encoding="utf-8"))
    gpus = json.loads((ROOT / "data" / "gpus.json").read_text(encoding="utf-8"))
    orgs = {m["repo_id"].split("/")[0] for m in models}
    assert f"**{len(models):,} open models** from {len(orgs)} organisations" in README
    assert f"for {len(gpus)} GPUs" in README
    assert f"models-{len(models):,}".replace(",", "%2C") in README           # the models badge
    dropped = json.loads((ROOT / "data" / "dropped.json").read_text(encoding="utf-8"))
    assert f"{len(models):,} models" in (ROOT / "docs" / "DEVELOPMENT.md").read_text(encoding="utf-8")
    assert f"{len(dropped):,} repositories are dropped" in (ROOT / "docs" / "DEVELOPMENT.md").read_text(encoding="utf-8")


def test_every_local_link_and_image_in_the_docs_exists():
    for path, text in DOCS.items():
        for ref in re.findall(r'(?:\]\(|src="|href=")(?!https?:|#|mailto:)([^)"#?]+)', text):
            assert (path.parent / ref).exists(), f"{path.name} links to {ref}, which does not exist"


def test_the_project_is_called_headroom_and_credits_no_one():
    for path, text in DOCS.items():
        assert "memcalc" not in text.lower() and "memory calculator" not in text.lower(), path.name
        assert not re.search(r"inspired|credit|thanks to|acknowledg", text, re.I), path.name
        assert not re.search(r"(?<![\w.`/-])@[A-Za-z][\w-]+", text), f"{path.name} mentions someone with @"
    assert README.lstrip().startswith("<p align=\"center\">") and "<h1 align=\"center\">Headroom</h1>" in README
    assert "Know if your model fits before you rent the GPU." in README
