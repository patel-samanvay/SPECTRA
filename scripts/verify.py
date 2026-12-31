"""Check delivered tables against inference from the local model bundle."""

import csv
from pathlib import Path

import numpy as np

import src  # noqa: F401
from src.analysis import inventory, load
from src.signals import audit
from src.train import (
    MODELS,
    RESULTS,
    inputs,
    matrix,
    predict,
    read,
    rounded,
    save,
    split,
)


def verify_all():
    runs = inventory()
    assert runs
    errors = []
    last = None
    checked = 0
    differences = []
    for r in sorted(runs, key=lambda x: (x["config"]["method"], x["config"]["width"])):
        config = r["config"]
        spec = (config["width"], config["method"])
        if last != spec:
            d = matrix(*spec)
            last = spec
        try:
            assert read(MODELS / (r["id"] + ".json")) == r
            assert r["dataset"] == audit()["sha256"]
            _, te = split(d, r["room"], config["strategy"])
            pred, prob = predict(load(r), inputs(d, config)[te])
            with (RESULTS / (r["id"] + ".csv")).open() as f:
                rows = list(csv.DictReader(f))
            assert [p["window"] for p in rows] == list(d["id"][te])
            np.testing.assert_array_equal(d["y"][te], [int(p["actual"]) for p in rows])
            np.testing.assert_array_equal(
                rounded(pred), [int(p["count"]) for p in rows]
            )
            assert np.isclose(
                np.mean(abs(rounded(pred) - d["y"][te])), r["metrics"]["mae"]
            )
            np.testing.assert_allclose(
                pred, [float(p["raw"]) for p in rows], rtol=1e-5, atol=1e-5
            )
            if prob is not None:
                scores = np.array(
                    [[float(row[f"p{i}"]) for i in range(8)] for row in rows]
                )
                differences.append(float(np.max(abs(scores - prob))))
                np.testing.assert_allclose(scores, prob, atol=0.0001)
            checked += len(rows)
        except Exception as e:
            errors.append((r["id"], repr(e)))
    summary = dict(
        folds=len(runs),
        rows_checked=checked,
        max_score_difference=max(differences, default=0),
        errors=errors,
    )
    print(summary)
    save(Path("results/verification.json"), summary)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    verify_all()
