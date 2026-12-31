import hashlib
import importlib.metadata
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import psutil

from .classical import CLASS, DEEP, REG, fit_classic
from .metrics import evaluate, rounded, split
from .signals import DURATIONS, MODES, matrix

DEFAULT = dict(
    algorithm="Extra",
    mode="Hybrid",
    width=2.0,
    method="filtered",
    strategy="loro",
    seed=42,
    trees=48,
    epochs=12,
    batch=96,
    lr=0.003,
    tune=False,
    reduction="none",
    subset="all",
    profile="custom",
)
MODELS = Path("models")
RESULTS = Path("results/runs")
REGISTRY = Path("experiments")
for folder in (MODELS, RESULTS, REGISTRY):
    folder.mkdir(exist_ok=True, parents=True)


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(str(x))


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=plain, allow_nan=False, indent=2))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def columns(d, c):
    names = d["names"]
    allowed = {"RSSI", "CSI"} if c["mode"] == "Hybrid" else {c["mode"]}
    mask = np.array(
        [
            n.split(".")[0] in allowed
            and (c["subset"] == "all" or n.split(".")[1] == c["subset"])
            for n in names
        ]
    )
    return mask, dict(RSSI=slice(0, 4), CSI=slice(4, None), Hybrid=slice(None))[
        c["mode"]
    ]


def inputs(d, c):
    mask, ch = columns(d, c)
    if c["algorithm"] in DEEP:
        return d["seq"][:, :, ch]
    return d["X"][:, mask]


def predict(model, X):
    if hasattr(model, "infer"):
        return model.infer(X)
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)
        return prob.argmax(1), prob
    return model.predict(X), None


@lru_cache(maxsize=5)
def reload_model(run, sha):
    path = MODELS / (run + (".pt" if (MODELS / (run + ".pt")).exists() else ".joblib"))
    if digest(path) != sha:
        raise ValueError("Model integrity check failed")
    if path.suffix == ".pt":
        from .neural import restore

        return restore(path)
    return joblib.load(path)


def versions():
    result = {"python": platform.python_version()}
    for name in (
        "numpy",
        "scipy",
        "scikit-learn",
        "torch",
        "xgboost",
        "catboost",
        "lightgbm",
        "joblib",
    ):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return result


def write_predictions(run, d, te, p, prob):
    import csv

    tmp = RESULTS / (run + ".partial")
    with tmp.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["window", "actual", "raw", "count", "error", "start", "end"]
            + ([] if prob is None else [f"p{k}" for k in range(8)])
        )
        for k, i in enumerate(np.where(te)[0]):
            q = rounded(p[k])
            w.writerow(
                [
                    d["id"][i],
                    d["y"][i],
                    p[k],
                    q,
                    q - d["y"][i],
                    d["start"][i],
                    d["end"][i],
                ]
                + ([] if prob is None else list(prob[k]))
            )

    tmp.replace(RESULTS / (run + ".csv"))


def run_fold(c, d, room, force=False):
    alg = c["algorithm"]
    deep = alg in DEEP
    sha = str(d["fingerprint"])
    group = hashlib.sha256(
        (json.dumps(c, sort_keys=True) + sha + "v1").encode()
    ).hexdigest()[:14]
    run = group + "-" + room
    meta = RESULTS / (run + ".json")
    path = MODELS / (run + (".pt" if deep else ".joblib"))
    if (
        not force
        and meta.exists()
        and path.exists()
        and (RESULTS / (run + ".csv")).exists()
        and (MODELS / (run + ".json")).exists()
        and read(meta)["model_sha"] == digest(path)
    ):
        print("Cached", run, flush=True)
        return
    print(run, room, c["mode"], alg, c["width"], c["method"], c["strategy"], flush=True)
    tr, te = split(d, room, c["strategy"])
    X = inputs(d, c)
    y = d["y"]
    names = d["names"][columns(d, c)[0]]
    boundary = sum(n.startswith("RSSI.") for n in names)
    timestamp = datetime.now(timezone.utc).isoformat()
    info = dict(
        id=run,
        group=group,
        version=1,
        config=c,
        room=room,
        train=np.unique(d["room"][tr]),
        n_train=int(tr.sum()),
        n_test=int(te.sum()),
        dataset=sha,
        started=timestamp,
        versions=versions(),
        kind="regression"
        if alg in REG
        else "ordinal"
        if alg == "Ordinal"
        else "classification",
        shape=X.shape[1:],
        classes=list(range(8)),
        features=names
        if not deep
        else (
            ["A", "B", "C", "total"]
            + [f"link{i + 1}" for i in range(6)]
            + [f"sc{i + 1}" for i in range(30)]
        )[columns(d, c)[1]],
    )
    start = time.perf_counter()
    if deep:
        from .neural import train_net

        model, extra = train_net(X[tr], y[tr], d["room"][tr], c, path)
    else:
        model, extra = fit_classic(c, X[tr], y[tr], d["room"][tr], boundary)
        extra["parameters"] = {
            k: repr(v) for k, v in model.get_params().items() if "__" in k
        }
        tmp = path.with_suffix(".partial")
        joblib.dump(model, tmp, compress=3)
        tmp.replace(path)
    elapsed = time.perf_counter() - start
    model_sha = digest(path)
    test = X[te]
    p, prob = predict(model, test)
    loaded = reload_model(run, model_sha)
    repeat, rprob = predict(loaded, test)
    np.testing.assert_allclose(repeat, p, atol=1e-5)
    if prob is not None:
        np.testing.assert_allclose(prob, rprob, atol=1e-5)
    lat = []
    for row in test[:24]:
        begin = time.perf_counter()
        predict(loaded, row[None])
        lat.append((time.perf_counter() - begin) * 1000)
    mem = psutil.Process().memory_info()
    stats = dict(
        seconds=elapsed,
        prep_ms=d["prep"][te].mean(),
        feature_ms=d["feat"][te].mean(),
        latency=np.mean(lat),
        p50=np.median(lat),
        p95=np.percentile(lat, 95),
        process_peak_mb=getattr(mem, "peak_wset", mem.rss) / 2**20,
        size_mb=path.stat().st_size / 2**20,
        inputs=X.shape[-1],
    )
    info.update(
        model_sha=model_sha,
        stats=stats,
        details=extra,
        metrics=evaluate(y[te], p, alg in REG),
        status="completed",
    )
    write_predictions(run, d, te, p, prob)
    save(meta, info)
    save(MODELS / (run + ".json"), info)
    print("Verified", run, "MAE", round(info["metrics"]["mae"], 3), flush=True)
    return info


def profile(name):
    algs = {
        "quick": ["Dummy", "Extra", "Ridge", "CNN"],
        "standard": CLASS + REG + ["Ordinal", "Late"] + DEEP,
        "full": DEEP,
    }[name]
    for a in algs:
        for mode in MODES:
            if mode != "Hybrid" and a in ["Late", "Dual"]:
                continue
            yield dict(
                algorithm=a,
                mode=mode,
                epochs={"quick": 2, "standard": 12, "full": 30}[name],
                trees=24 if name == "quick" else 48,
                tune=name != "quick",
                profile=name,
            )
    if name == "full":
        for mode in MODES:
            for options in (
                [dict(width=float(w)) for w in DURATIONS if w != 2]
                + [dict(subset=s) for s in ["stat", "time", "freq"]]
                + [dict(method=s) for s in ["raw", "normalized", "hampel"]]
                + [dict(reduction=s) for s in ["PCA", "select"]]
                + [dict(strategy="chrono")]
            ):
                yield dict(algorithm="ExtraReg", mode=mode, profile=name, **options)
        yield dict(algorithm="ExtraReg", method="calibrated", profile=name)


def execute(configs, force=False):
    failures = []
    for opts in configs:
        c = DEFAULT | opts
        c["width"] = float(c["width"])
        d = matrix(c["width"], c["method"])
        for room in "CBA":
            try:
                run_fold(c, d, room, force)
            except Exception as e:
                traceback.print_exc()
                failure = dict(
                    config=c,
                    room=room,
                    error=str(e),
                    status="failed",
                    started=datetime.now(timezone.utc).isoformat(),
                )
                save(REGISTRY / f"failure-{time.time_ns()}.json", failure)
                failures.append(failure)
    return len(failures)


if __name__ == "__main__":
    arg = sys.argv[1]
    configs = [read(Path(arg))] if arg.endswith(".json") else profile(arg)
    if "--classic" in sys.argv:
        configs = [c for c in configs if c["algorithm"] not in DEEP]
    if "--deep" in sys.argv:
        configs = [c for c in configs if c["algorithm"] in DEEP]
    sys.exit(int(bool(execute(configs, "--force" in sys.argv))))
