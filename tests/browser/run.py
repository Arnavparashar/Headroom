"""Serve the site on a test port, run the browser checks against it, then stop.

    python tests/browser/run.py [screenshots-folder]

web/ is served by scripts/serve.py: plain static files with the headers of web/_headers, including
the Content-Security-Policy. No API, no engine process, nothing but files, which is how the site is
hosted. Needs Node, the playwright-core package (resolved through NODE_PATH or node_modules) and a
Chromium build; set CHROMIUM to its executable if it is not the default Playwright location.
"""

import pathlib
import subprocess
import sys
import threading

here = pathlib.Path(__file__).resolve().parent
project = here.parent.parent
shots = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else here / "shots")
shots.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(project))

from scripts.serve import make_server  # noqa: E402

PORT = 8766
server = make_server(PORT, quiet=True)
thread = threading.Thread(target=server.serve_forever, daemon=True)
thread.start()
print(f"serving web/ with scripts/serve.py (plain static files) on port {PORT}")
try:
    result = subprocess.run(["node", str(here / "ui.js"), str(shots)], timeout=600)
finally:
    server.shutdown()
    thread.join(10)
    print("server stopped:", not thread.is_alive())
sys.exit(result.returncode)
