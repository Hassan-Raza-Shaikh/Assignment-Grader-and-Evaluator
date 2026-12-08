"""Start the Classify marking app (DECISIONS D10):  python scripts/serve.py

Opens http://127.0.0.1:8600 in the browser. The server listens on this computer only, so nobody else on
the network can reach it, and student work goes only to the local Ollama model.
"""

from __future__ import annotations

import argparse
import threading
import webbrowser

import uvicorn

from gradeai.api.app import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8600)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    print(f"Classify is running at {url}  (press Ctrl+C to stop)")
    # 127.0.0.1, never 0.0.0.0: the app must not be reachable from other machines.
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
