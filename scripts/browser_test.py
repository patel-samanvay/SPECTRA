import os
import shutil
import subprocess
import sys
import time
import urllib.request

url = "http://127.0.0.1:8778"
with subprocess.Popen(
    [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        "8778",
    ]
) as proc:
    try:
        for attempt in range(60):
            if proc.poll() is not None:
                raise SystemExit("Test server exited early")
            try:
                with urllib.request.urlopen(url + "/api/dataset", timeout=3):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise TimeoutError("Test server startup")
        subprocess.run(
            [
                shutil.which("npm.cmd" if os.name == "nt" else "npm"),
                "--prefix",
                "frontend",
                "run",
                "browser",
            ],
            env=dict(os.environ, SPECTRA_URL=url),
            check=True,
        )
    finally:
        proc.terminate()
