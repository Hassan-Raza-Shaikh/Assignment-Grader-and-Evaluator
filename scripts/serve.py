"""Start the Classify marking app (DECISIONS D10):  python scripts/serve.py

Opens http://127.0.0.1:8600 in the browser. The server listens on this computer only, so nobody else on
the network can reach it, and student work goes only to the local Ollama model.

By default it marks 3 students at once (D16: 25% faster on an M1 Pro with identical marks). The Ollama app
answers one request at a time, so the server starts its own private `ollama serve` on 127.0.0.1:11436 with
3 parallel slots and stops it on exit. `--workers 1` uses the Ollama app as before.
"""

from __future__ import annotations

import argparse
import atexit
import shutil
import threading
import webbrowser
from pathlib import Path

import uvicorn

from gradeai.api.app import create_app
from gradeai.marking import llm, run
from gradeai.marking.speed import start_parallel_server

APP_OLLAMA_PORT = 11436  # not 11434 (the Ollama app) or 11435 (the speed experiment)
PARALLEL_CTX = 16384  # one context size for every call, so parallel slots never force a model reload


def use_parallel_ollama(workers: int) -> None:
    """Start a private Ollama with `workers` slots and point marking at it; fall back to one at a time."""
    if workers <= 1:
        return
    if shutil.which("ollama") is None:
        print("ollama command not found; marking one student at a time through the Ollama app")
        return
    log = run.WORK_DIR / "ollama_parallel.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    try:
        server = start_parallel_server(workers, Path(log), port=APP_OLLAMA_PORT)
    except RuntimeError as exc:
        print(f"{exc}; marking one student at a time through the Ollama app")
        return
    atexit.register(server.terminate)
    llm.OLLAMA_URL = f"http://127.0.0.1:{APP_OLLAMA_PORT}"
    llm.FIXED_CTX = PARALLEL_CTX
    run.STUDENT_WORKERS = workers
    print(f"Marking {workers} students at once (private Ollama on port {APP_OLLAMA_PORT})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    ap.add_argument("--workers", type=int, default=3,
                    help="students marked at once (default 3; 1 = one at a time through the Ollama app)")
    args = ap.parse_args()
    use_parallel_ollama(args.workers)
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    print(f"Classify is running at {url}  (press Ctrl+C to stop)")
    # 127.0.0.1, never 0.0.0.0: the app must not be reachable from other machines.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
