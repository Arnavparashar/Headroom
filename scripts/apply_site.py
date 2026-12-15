"""Put the launch values of site.config.json into the pages: python -m scripts.apply_site

The pages are plain HTML (they need no build step and no script to show their links), so these
few values are written into them. site.config.json is the one place to edit.

    site_url           the site's own address: each page's canonical link and og:url
    github_url         the footer's GitHub link, the About page, and "Report a wrong number"
    preview_image_url  og:image and twitter:image. While it is a TODO the pages keep the relative
                       /og-image.png, which works on the site but not for the link previews other
                       sites build, which need a full address.
    licence            the About page's licence paragraph. While it is a TODO the page says the
                       licence has not been chosen.

--todo   list the values still marked TODO and exit 1 if there are any
--check  write nothing; exit 1 if a page differs from what the config says
"""

import argparse
import json
import re
import sys
from html import escape
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "site.config.json"
PAGES = sorted((ROOT / "web").glob("*.html")) + sorted((ROOT / "web").glob("*/index.html"))

FONTS = (
    "The self-hosted fonts (Inter, Inter Tight and JetBrains Mono) are under the SIL Open Font License; "
    "their licence files are published next to them in <code>/fonts/</code>. "
    "Model and GPU figures come from public sources, each cited."
)
REPORT_BODY = (
    "Model and settings (the calculator's address bar has a link that restores them):\n\n"
    "Which number looks wrong:\n\n"
    "What it should be, and where you checked:\n"
)


def is_todo(value: str) -> bool:
    return value.strip().upper().startswith("TODO")


def load() -> dict:
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def report_url(github: str) -> str:
    return f"{github}/issues/new?title={quote('Wrong number: ')}&body={quote(REPORT_BODY)}"


def licence_text(licence: str, github: str) -> str:
    if is_todo(licence):
        return f"The code licence has not been chosen yet. {FONTS}"
    return (
        f'The code is released under the {escape(licence)} licence, copyright 2026 Arnav Parashar: '
        f'<a href="{escape(github)}/blob/main/LICENSE" rel="noopener noreferrer">the licence text</a>. {FONTS}'
    )


def page_path(page: Path) -> str:
    """The address path a page is served at: web/index.html is /, web/about/index.html is /about/."""
    rel = page.relative_to(ROOT / "web").parent.as_posix()
    return "/" if rel == "." else f"/{rel}/"


def apply(text: str, config: dict, path: str = "/") -> str:
    github = config["github_url"].rstrip("/")
    if not is_todo(config["site_url"]):
        url = escape(config["site_url"].rstrip("/") + path)
        text = re.sub(r'[ \t]*<link rel="canonical" href="[^"]*">\r?\n|[ \t]*<meta property="og:url" content="[^"]*">\r?\n', "", text)
        text = re.sub(
            r'(<meta property="og:type" content="website">)(\r?\n)',
            lambda m: f'<link rel="canonical" href="{url}">{m[2]}<meta property="og:url" content="{url}">{m[2]}' + m[1] + m[2], text,
        )
    text = re.sub(r'(<a href=")[^"]*(" rel="noopener noreferrer">GitHub</a>)', lambda m: m[1] + github + m[2], text)
    text = re.sub(r'(<a class="report-link" href=")[^"]*(")', lambda m: m[1] + escape(report_url(github)) + m[2], text)
    image = "/og-image.png" if is_todo(config["preview_image_url"]) else config["preview_image_url"]
    text = re.sub(
        r'(<meta (?:property="og:image"|name="twitter:image") content=")[^"]*(")',
        lambda m: m[1] + escape(image) + m[2], text,
    )
    text = re.sub(
        r'(<p id="licence-text">).*?(</p>)', lambda m: m[1] + licence_text(config["licence"], github) + m[2], text, flags=re.S,
    )
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.apply_site")
    parser.add_argument("--todo", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    config = load()
    todo = {k: v for k, v in config.items() if not k.startswith("_") and is_todo(v)}
    if args.todo:
        for key, value in todo.items():
            print(f"TODO {key}: {value}")
        print(f"{len(todo)} value(s) still to decide" if todo else "no TODO values left")
        return 1 if todo else 0
    changed = []
    for page in PAGES:
        old = page.read_bytes().decode("utf-8")
        new = apply(old, config, page_path(page))
        if new != old:
            changed.append(page)
            if not args.check:
                page.write_bytes(new.encode("utf-8"))
    if args.check:
        for page in changed:
            print(f"{page.relative_to(ROOT)} differs from site.config.json: run python -m scripts.apply_site")
        return 1 if changed else 0
    print(f"updated {len(changed)} page(s); {len(todo)} value(s) still TODO" if todo else f"updated {len(changed)} page(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
