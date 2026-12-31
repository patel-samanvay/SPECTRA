"""Build missing local artifacts and serve the dashboard on loopback."""

import os
import subprocess
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn


def run(module, *args):
    subprocess.run([sys.executable, "-m", module, *args], check=True)


def main():
    url = "http://127.0.0.1:8766/"

    def show():
        if not os.environ.get("SPECTRA_NO_BROWSER"):
            webbrowser.open(url)

    try:
        import json

        with urllib.request.urlopen(url + "api/dataset", timeout=2) as r:
            if "recordings" in json.load(r):
                return show()
    except (OSError, ValueError):
        pass
    if not Path("frontend/dist/index.html").exists():
        raise SystemExit("Run setup.bat or build frontend first")
    if not Path("results/audit.json").exists() or not all(
        (Path("data/processed") / (room + str(i) + ".npz")).exists()
        for room in "ABC"
        for i in range(8 if room == "B" else 9)
    ):
        run("src.records")
    run("src.dictionary")
    if not list(Path("results/runs").glob("*.json")) or not list(
        Path("models").glob("*.joblib")
    ):
        run("src.train", "quick")
    threading.Timer(3, show).start()
    uvicorn.run("backend.app:app", host="127.0.0.1", port=8766)


if __name__ == "__main__":
    main()
