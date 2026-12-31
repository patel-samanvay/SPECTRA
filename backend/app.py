import json
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.analysis import inventory, summarize
from src.replay import Session
from src.signals import DURATIONS, MODES, audit, clean, recording, spectrum
from src.train import CLASS, DEEP, DEFAULT, REG, REGISTRY, RESULTS, read, save

app = FastAPI(title="SPECTRA", version="1.0")
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
)


@app.middleware("http")
async def local(request: Request, call_next):
    if request.method == "POST" and request.headers.get("origin") not in [
        None,
        str(request.base_url).rstrip("/"),
    ]:
        return JSONResponse({"detail": "Local requests only"}, 403)
    return await call_next(request)


@app.get("/api/dataset")
def dataset():
    return audit()


def get_record(key):
    try:
        return recording(key)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, "Recording unavailable")


@app.get("/api/recordings/{key}")
def metadata(key: str):
    get_record(key)
    return next(i for i in audit()["recordings"] if i["id"] == key)


@app.get("/api/signals/{key}")
def signals(
    key: str,
    rx: int = Query(1, ge=1, le=3),
    tx: int = Query(1, ge=1, le=2),
    sc: int = Query(1, ge=1, le=30),
    method: str = "filtered",
    start: float = Query(0, ge=0, le=200),
    span: float = Query(8, ge=1, le=30),
    size: int = Query(3, ge=1, le=11),
):
    if method not in ["raw", "filtered", "smooth", "hampel", "normalized"]:
        raise HTTPException(422, "Unknown filter")
    t, r, a, _ = get_record(key)
    sel = (t >= start) & (t < start + span)
    if sel.sum() < 4:
        raise HTTPException(422, "No usable signal in this range")
    t, r, a = t[sel], r[sel], a[sel, :, rx - 1, tx - 1]
    data = np.c_[r, a[:, sc - 1]]
    processed = clean(data, method, size)
    spec = spectrum(t, processed[:, [rx - 1, 4]])
    return dict(
        t=t.round(5).tolist(),
        raw=data.round(3).tolist(),
        processed=processed.round(3).tolist(),
        heat=a.round(2).tolist(),
        spectrum=None if spec is None else np.c_[spec[0], spec[1]].tolist(),
    )


@app.get("/api/features")
def features():
    with np.load("data/features/2s-filtered-0.npz") as f:
        return dict(
            names=f["names"].tolist(),
            shape=f["X"].shape,
            first=f["X"][0].tolist(),
            primary=int(sum(f["y"] < 8)),
        )


def files():
    paths = []
    for folder, patterns in [
        ("results", ["*.csv", "*.json", "*.html", "*.md"]),
        ("results/figures", ["*.svg", "*.png", "*.html"]),
        ("data/features", ["*.npz"]),
        ("releases", ["*.zip", "*.txt"]),
        ("models", ["*.pt", "*.joblib", "*.json"]),
        ("results/runs", ["*.csv", "*.json"]),
        ("results/confusion", ["*.csv"]),
    ]:
        for pattern in patterns:
            paths.extend(Path(folder).glob(pattern))
    return {
        p.as_posix(): p
        for p in paths
        if p.is_file() and not p.is_symlink() and ".tmp." not in p.name
    }


@app.get("/api/export")
def export(file: str):
    path = files().get(file)
    if path is None:
        raise HTTPException(404, "Unknown export")
    return FileResponse(path, filename=path.name)


@app.get("/api/figure/{name}")
def figure(name: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.png", name):
        raise HTTPException(404)
    p = files().get("results/figures/" + name)
    if p is None:
        raise HTTPException(404)
    return FileResponse(p)


@app.get("/api/files")
def exports():
    return sorted(files())


@app.get("/api/models")
def models():
    runs = inventory()
    return dict(
        groups=summarize(runs),
        runs=[
            {
                k: r[k]
                for k in [
                    "id",
                    "group",
                    "started",
                    "train",
                    "room",
                    "config",
                    "stats",
                    "version",
                    "dataset",
                    "n_train",
                    "n_test",
                    "kind",
                ]
            }
            | {"mae": r["metrics"]["mae"]}
            for r in runs
        ],
        failures=[read(p) for p in REGISTRY.glob("failure-*.json")],
        algorithms=CLASS + REG + ["Ordinal", "Late"] + DEEP,
        deep=DEEP,
        reg=REG,
    )


@app.get("/api/evaluation/{run}")
def evaluation(run: str):
    if (
        not re.fullmatch("[a-f0-9]{14}-[ABC]", run)
        or not (RESULTS / (run + ".json")).exists()
    ):
        raise HTTPException(404)
    return read(RESULTS / (run + ".json"))


@app.get("/api/explain")
def importance():
    path = Path("results/importance.json")
    if not path.exists():
        raise HTTPException(404, "Run the analysis profile to generate explanations")
    return read(path)


def replay(key, group):
    try:
        return Session(key, group)
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(422, "Matching replay model unavailable") from e


@app.get("/api/predict/{group}/{key}/{index}")
def prediction(group: str, key: str, index: int):
    s = replay(key, group)
    if not 0 <= index < len(s.bounds):
        raise HTTPException(422, "Invalid index")
    return s.frame(index)


def event(data):
    return "data: " + json.dumps(data) + "\n\n"


@app.get("/api/replay/{group}/{key}")
def stream(group: str, key: str, index: int = 0, speed: float = 1):
    if speed not in (0.5, 1, 2, 5, 10):
        raise HTTPException(422, "Invalid speed")
    s = replay(key, group)
    if not 0 <= index < len(s.bounds):
        raise HTTPException(422, "Invalid window")

    def frames():
        t = s.record[0]
        origin = time.monotonic()
        offset = t[s.bounds[index][0]]
        for k in range(index, len(s.bounds)):
            due = origin + (t[s.bounds[k][1] - 1] - offset) / speed
            while (delay := due - time.monotonic()) > 0:
                time.sleep(min(0.5, delay))
                if delay > 0.5:
                    yield ": waiting\n\n"
            yield event(s.frame(k))
        yield event(dict(done=True))

    return StreamingResponse(frames(), media_type="text/event-stream")


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    algorithm: str
    mode: str
    width: float = 2
    seed: int = Field(42, ge=0, le=1000000)
    method: str = "filtered"
    strategy: str = "loro"
    epochs: int = Field(12, ge=1, le=80)
    trees: int = Field(48, ge=5, le=250)
    batch: int = Field(96, ge=8, le=512)
    lr: float = Field(0.003, ge=0.00001, le=0.1)
    tune: bool = False
    subset: str = "all"
    reduction: str = "none"
    profile: str = "custom"
    replicate: str = Field("", pattern="^([a-f0-9]{32})?$")


lock = threading.Lock()
worker = None
current = {}


def status():
    if not current:
        return dict(status="idle")
    if current["status"] == "running" and worker.poll() is not None:
        current.update(
            status="completed" if worker.returncode == 0 else "failed", end=time.time()
        )
    log = (REGISTRY / (current["id"] + ".log")).read_text(errors="replace")
    return dict(
        **current,
        elapsed=round(current.get("end", time.time()) - current["start"]),
        log=log[-3500:],
        folds=len(re.findall(r"^(?:Verified|Cached) ", log, re.M)),
    )


@app.post("/api/jobs")
def launch(config: Config):
    global worker, current
    c = DEFAULT | config.model_dump()
    a = c["algorithm"]
    if (
        a not in CLASS + REG + DEEP + ["Ordinal", "Late"]
        or c["width"] not in DURATIONS
        or c["mode"] not in MODES
        or c["method"]
        not in ["raw", "filtered", "smooth", "normalized", "hampel", "calibrated"]
        or c["strategy"] not in ["loro", "chrono"]
        or c["subset"] not in ["all", "stat", "time", "freq"]
        or c["reduction"] not in ["none", "PCA", "select"]
        or c["profile"] not in ["quick", "standard", "full", "custom"]
        or (a in ["Dual", "Late"] or c["method"] == "calibrated")
        and c["mode"] != "Hybrid"
        or a in DEEP
        and (
            c["strategy"] == "chrono"
            or c["subset"] != "all"
            or c["reduction"] != "none"
        )
        or a == "Late"
        and c["reduction"] != "none"
    ):
        raise HTTPException(
            422,
            "Unsupported combination. Dual, Late and calibrated require Hybrid. Neural runs require LORO and unreduced sequences.",
        )
    with lock:
        if worker and worker.poll() is None:
            raise HTTPException(409, "Training active")
        job = uuid.uuid4().hex
        c["replicate"] = (
            c["replicate"]
            if current.get("status") in ("cancelled", "failed")
            and current.get("config") == c
            else job
        )
        path = REGISTRY / (job + ".json")
        save(path, c)
        with (REGISTRY / (job + ".log")).open("w") as log:
            worker = subprocess.Popen(
                [sys.executable, "-u", "-m", "src.train", str(path)],
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        current = dict(id=job, status="running", config=c, start=time.time())
        return status()


@app.post("/api/jobs/cancel")
def cancel():
    with lock:
        if worker and worker.poll() is None:
            worker.terminate()
            worker.wait(timeout=10)
            current.update(status="cancelled", end=time.time())
        return status()


@app.get("/api/jobs")
def jobs():
    return status()


@app.get("/api/jobs/events")
def progress():
    def events():
        while True:
            value = status()
            yield event(value)
            if value["status"] != "running":
                break
            time.sleep(0.7)

    return StreamingResponse(events(), media_type="text/event-stream")


if Path("frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory="frontend/dist", html=True), name="dashboard")
