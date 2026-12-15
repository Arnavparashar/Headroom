"""The site is plain files in web/: they must all be there, load nothing from other sites, and never build HTML from data."""

import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
WEB = ROOT / "web"
PAGES = {"/": "index.html", "/calculator/": "calculator/index.html", "/methodology/": "methodology/index.html", "/about/": "about/index.html"}


def test_the_pages_exist_and_every_local_file_they_load_exists():
    for url, name in PAGES.items():
        text = (WEB / name).read_text(encoding="utf-8")
        for ref in re.findall(r'(?:src|href)="(/[^"#?]*)"', text):
            target = WEB / ref.lstrip("/")
            assert ref in PAGES or target.is_file() or (target / "index.html").is_file(), f"{name} loads {ref}, which is missing"
    assert 'src="/hero.js"' in (WEB / "index.html").read_text(encoding="utf-8")
    assert 'type="module" src="/app.js"' in (WEB / "calculator/index.html").read_text(encoding="utf-8")
    for name in ("favicon.svg", "og-image.png", "_headers"):
        assert (WEB / name).is_file()


def test_the_scripts_the_modules_import_exist():
    for script in list(WEB.glob("*.js")) + list(WEB.glob("engine/*.js")):
        for ref in re.findall(r'(?:import|export)[^;\n]*?from "([^"]+)"', script.read_text(encoding="utf-8")):
            target = (WEB / ref.lstrip("/")) if ref.startswith("/") else (script.parent / ref)
            assert target.is_file(), f"{script.relative_to(ROOT)} imports {ref}"


def test_the_site_loads_nothing_from_other_sites_and_never_builds_html_from_data():
    for script in list(WEB.glob("*.js")) + list(WEB.glob("engine/*.js")):
        text = script.read_text(encoding="utf-8")
        assert "innerHTML" not in text and "insertAdjacentHTML" not in text, script.name
    for page in WEB.glob("**/index.html"):
        text = page.read_text(encoding="utf-8")
        assert 'src="http' not in text and 'rel="stylesheet" href="http' not in text, page
