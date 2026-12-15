"""Start the app on a test port, run the browser checks, then stop.

    python tests/browser/run.py [screenshots-folder]

Needs Node, the playwright-core package (resolved through NODE_PATH or node_modules) and a Chromium
build; set CHROMIUM to its executable if it is not the default Playwright location.
"""

import pathlib
import subprocess
import sys
import threading
import time

here = pathlib.Path(__file__).resolve().parent
project = here.parent.parent
shots = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else here / "shots")
shots.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(project))

import uvicorn
from api.main import app

server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8766, log_level="warning"))
thread = threading.Thread(target=server.run, daemon=True)
thread.start()
deadline = time.time() + 20
while not server.started:
    if time.time() > deadline or not thread.is_alive():
        sys.exit("server did not start")
    time.sleep(0.05)
try:
    result = subprocess.run(["node", str(here / "ui.js"), str(shots)], timeout=420)
finally:
    server.should_exit = True
    thread.join(10)
    print("server stopped:", not thread.is_alive())
sys.exit(result.returncode)
