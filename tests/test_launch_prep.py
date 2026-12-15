"""Launch preparation: the config the pages are written from, the security headers, the workflow."""

import json
import re
from pathlib import Path

from scripts import apply_site

LIVE = "https://headroom.arnav-parashar2000.workers.dev"

ROOT = Path(__file__).parent.parent
GITHUB = "https://github.com/Arnavparashar/Headroom"


def test_the_pages_match_site_config_json():
    assert apply_site.main(["--check"]) == 0, "run python -m scripts.apply_site"


def test_every_github_link_uses_the_project_address():
    pages = [*(ROOT / "web").glob("*.html"), *(ROOT / "web").glob("*/index.html")]
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for href in re.findall(r'<a [^>]*href="(https://github\.com/[^"]*)"[^>]*>(?:GitHub|Report)', text):
            assert href.startswith(GITHUB), (page.name, href)
        assert 'class="report-link"' in text and "Report a wrong number" in text, page


def test_launch_values_are_in_site_config_and_none_is_left_as_a_todo():
    config = apply_site.load()
    assert config["github_url"] == GITHUB
    assert config["licence"] == "MIT"
    assert config["site_url"] == LIVE
    assert config["preview_image_url"] == LIVE + "/og-image.png"
    assert apply_site.main(["--todo"]) == 0
    licence = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert licence.startswith("MIT License") and "Copyright (c) 2026 Arnav Parashar" in licence
    for page in (ROOT / "web").rglob("*.html"):
        text = page.read_text(encoding="utf-8")
        assert "TODO" not in text, page
        assert f'content="{LIVE}/og-image.png"' in text, page
        path = apply_site.page_path(page)
        assert f'<link rel="canonical" href="{LIVE}{path}">' in text and f'<meta property="og:url" content="{LIVE}{path}">' in text, page
        assert "pages.dev" not in text, page
    assert "released under the MIT licence" in (ROOT / "web" / "about" / "index.html").read_text(encoding="utf-8")


def test_the_content_security_policy_is_strict():
    text = (ROOT / "web" / "_headers").read_text(encoding="utf-8")
    policy = re.search(r"^\s+Content-Security-Policy: (.+)", text, re.M).group(1)
    directives = dict(d.strip().split(" ", 1) for d in policy.split(";") if d.strip() and " " in d.strip())
    assert directives["default-src"] == "'none'"
    assert directives["script-src"] == "'self' https://static.cloudflareinsights.com"
    assert "'unsafe-inline'" not in policy and "'unsafe-eval'" not in policy
    assert directives["style-src"] == "'self'" and directives["frame-ancestors"] == "'none'"
    # No page carries an inline script or style, which the policy would block.
    for page in (ROOT / "web").rglob("*.html"):
        html = page.read_text(encoding="utf-8")
        assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html), page
        assert "<style" not in html and ' style="' not in html, page


def test_the_weekly_workflow_is_not_enabled_and_uses_the_secret():
    text = (ROOT / ".github" / "workflows" / "weekly-scrape.yml").read_text(encoding="utf-8")
    assert not re.search(r"^\s*schedule:", text, re.M), "the schedule must stay commented out until launch"
    assert "secrets.HF_TOKEN" in text
    assert "git diff --cached --quiet" in text      # commits only if the data changed


def test_no_page_credits_or_names_an_inspiration():
    for page in (ROOT / "web").rglob("*.html"):
        text = page.read_text(encoding="utf-8").lower()
        assert "inspired by" not in text and 'id="credit"' not in text, page


def test_wrangler_config_serves_web_as_static_assets():
    text = (ROOT / "wrangler.jsonc").read_text(encoding="utf-8")
    config = json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
    assert config["name"] == "headroom"
    assert config["assets"] == {"directory": "web"}
    assert config["observability"] == {"enabled": True} and config["workers_dev"] is True
    assert (ROOT / config["assets"]["directory"] / "_headers").is_file()
