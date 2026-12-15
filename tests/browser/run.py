"""Serve the site on a test port, run the browser checks against it, then stop.

    python tests/browser/run.py [screenshots-folder] [--api]

By default web/ is served by a plain static file server (Python's http.server) with the headers of
web/_headers, including the Content-Security-Policy: no API, no engine, nothing but files, which is
how the site is hosted. With --api the FastAPI app serves it
instead (the local development server).

Needs Node, the playwright-core package (resolved through NODE_PATH or node_modules) and a Chromium
build; set CHROMIUM to its executable if it is not the default Playwright location.
"""

import functools
import http.server
import mimetypes
import pathlib
import subprocess
import sys
import threading
import time

here = pathlib.Path(__file__).resolve().parent
project = here.parent.parent
args = [a for a in sys.argv[1:] if not a.startswith("--")]
use_api = "--api" in sys.argv
shots = pathlib.Path(args[0] if args else here / "shots")
shots.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(project))
PORT = 8766

# Windows can map these to text/plain through the registry, and a module script then does not load.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/json", ".json")


def site_headers() -> list[tuple[str, str]]:
    """The headers web/_headers gives every path (the "/*" block), so the checks run under the real policy."""
    out, active = [], False
    for line in (project / "web" / "_headers").read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace():
            active = line.strip() == "/*"
        elif active:
            name, _, value = line.strip().partition(":")
            out.append((name.strip(), value.strip()))
    return out


SITE_HEADERS = site_headers()


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        for name, value in SITE_HEADERS:
            self.send_header(name, value)
        super().end_headers()


if use_api:
    import uvicorn
    from api.main import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 20
    while not server.started:
        if time.time() > deadline or not thread.is_alive():
            sys.exit("server did not start")
        time.sleep(0.05)
    stop = lambda: setattr(server, "should_exit", True)
else:
    handler = functools.partial(Quiet, directory=str(project / "web"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stop = server.shutdown

print("serving web/ with", "the FastAPI app" if use_api else "Python's plain static file server", f"on port {PORT}")
try:
    result = subprocess.run(["node", str(here / "ui.js"), str(shots)], timeout=600)
finally:
    stop()
    thread.join(10)
    print("server stopped:", not thread.is_alive())
sys.exit(result.returncode)
