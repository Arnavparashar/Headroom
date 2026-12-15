"""Serve web/ as a static host does: python -m scripts.serve [port]   (default 8000)

Plain files and nothing else: no API, no engine process. It adds what Python's own http.server
lacks: the right type for .js and .json files (Windows can map .js to text/plain, which stops module
scripts loading), no-cache so edits show on a plain refresh, and the headers of web/_headers, the
Content-Security-Policy included, so a page that breaks the policy breaks here too.
"""

import functools
import http.server
import mimetypes
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent / "web"

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/json", ".json")


def site_headers() -> list[tuple[str, str]]:
    """The headers web/_headers gives every path (its "/*" block)."""
    out, active = [], False
    for line in (WEB / "_headers").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            active = line.strip() == "/*"
        elif active:
            name, _, value = line.strip().partition(":")
            out.append((name.strip(), value.strip()))
    return out


class Handler(http.server.SimpleHTTPRequestHandler):
    headers_to_add = site_headers()
    quiet = False

    def log_message(self, *args):
        if not self.quiet:
            super().log_message(*args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        for name, value in self.headers_to_add:
            self.send_header(name, value)
        super().end_headers()


def make_server(port: int, quiet: bool = False) -> http.server.ThreadingHTTPServer:
    handler = type("SiteHandler", (Handler,), {"quiet": quiet})
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(handler, directory=str(WEB)))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Serving {WEB} at http://127.0.0.1:{port}  (Ctrl+C to stop)")
    try:
        make_server(port).serve_forever()
    except KeyboardInterrupt:
        pass
