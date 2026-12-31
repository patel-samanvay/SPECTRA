import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import app as api
from src.analysis import inventory
from src.train import RESULTS

client = TestClient(api.app)


@pytest.mark.parametrize(
    "route",
    [
        "dataset",
        "recordings/A0",
        "signals/A1?sc=3",
        "features",
        "models",
        "jobs",
        "files",
    ],
)
def test_get(route):
    assert client.get("/api/" + route).status_code == 200


def test_replay_export():
    entry = next(
        r
        for r in inventory()
        if r["config"]["strategy"] == "loro"
        and r["config"]["algorithm"] == "Extra"
        and r["room"] == "B"
    )
    path = entry["group"] + "/B3"
    assert client.get("/api/evaluation/" + entry["id"]).json()["train"] == ["A", "C"]
    saved = client.get("/api/predict/" + path + "/0").json()
    assert saved["actual"] == 3 and saved["packets"] > 0 and 0 <= saved["count"] <= 7
    assert client.get("/api/replay/" + path + "?speed=3").status_code == 422
    assert client.get("/api/predict/" + path + "/9999").status_code == 422
    assert client.get("/api/predict/" + entry["group"] + "/B8/0").status_code == 422
    assert client.get(
        "/api/export", params={"file": "results/runs/" + entry["id"] + ".csv"}
    ).content.startswith(b"window,actual")
    assert client.get("/api/export?file=../README.md").status_code == 404
    assert client.get("/api/signals/A0?rx=8").status_code == 422
    assert client.get("/api/signals/D3").status_code == 404


def test_validation():
    for extra in [
        dict(algorithm="shell"),
        dict(mode="unknown"),
        dict(method="bad"),
        dict(width=0),
        dict(seed=-1),
        dict(epochs=10000),
        dict(path="foo"),
        dict(algorithm="Dual", mode="CSI"),
    ]:
        assert (
            client.post(
                "/api/jobs", json=dict(algorithm="Extra", mode="Hybrid") | extra
            ).status_code
            == 422
        )
    assert (
        client.post(
            "/api/jobs", headers={"Origin": "https://example.org"}, json={}
        ).status_code
        == 403
    )


def test_background_cancel_resume(monkeypatch, tmp_path):
    # Copy just a feature cache into an isolated project. No benchmark outputs are changed.
    root = Path.cwd()
    for name in ["experiments", "results", "data/features"]:
        (tmp_path / name).mkdir(parents=True)
    for name in ["results/audit.json", "data/features/2s-filtered-0.npz"]:
        shutil.copyfile(root / name, tmp_path / name)
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(api, "current", {})
    monkeypatch.setattr(api, "worker", None)
    j = client.post("/api/jobs", json=dict(algorithm="Ridge", mode="CSI")).json()
    assert j["status"] == "running"
    assert client.post("/api/jobs", json=j["config"]).status_code == 409
    assert client.post("/api/jobs/cancel").json()["status"] == "cancelled"
    resumed = client.post("/api/jobs", json=j["config"]).json()
    assert resumed["config"] == j["config"]
    for _ in range(180):
        j = client.get("/api/jobs").json()
        if j["status"] != "running":
            break
        time.sleep(0.5)
    assert j["status"] == "completed", j
    assert j["folds"] == 3 and len(list(RESULTS.glob("*.json"))) == 3


def test_interrupted_checkpoint(monkeypatch, tmp_path):
    import numpy as np

    from src import neural
    from src.train import DEFAULT

    monkeypatch.setattr(neural, "DEVICE", "cpu")
    rng = np.random.default_rng(4)
    X = rng.normal(size=(40, 48, 4)).astype("f")
    y = np.arange(40) % 8
    mask = np.arange(40) < 32
    config = DEFAULT | dict(algorithm="CNN", epochs=3)
    path = tmp_path / "resume.pt"
    neural.stage(X, y, mask, config, path, 1, True)
    assert path.with_suffix(".resume").exists()
    _, continued = neural.stage(X, y, mask, config, path, 3, True)
    _, direct = neural.stage(X, y, mask, config, tmp_path / "direct.pt", 3, True)
    assert continued == direct and len(continued) == 3
