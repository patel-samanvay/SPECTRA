from pathlib import Path

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer

from .metrics import counting
from .train import (
    MODES,
    RESULTS,
    inputs,
    matrix,
    read,
    reload_model,
    rounded,
    save,
    split,
)


def inventory():
    return [read(f) for f in sorted(RESULTS.glob("*.json"))]


def summarize(runs):
    groups = {}
    for r in runs:
        groups.setdefault(r["group"], []).append(r)
    rows = []
    for key, values in groups.items():
        if len(values) != 3:
            continue
        c = values[0]["config"].copy()
        if "replicate" in c:
            c["profile"] = "custom"
        row = dict(group=key, **c, kind=values[0]["kind"])
        for field in ("metrics", "stats"):
            for metric, v in values[0][field].items():
                if isinstance(v, (int, float)):
                    row[metric] = float(np.mean([a[field][metric] for a in values]))
        maes = {a["room"]: a["metrics"]["mae"] for a in values}
        row.update(
            **maes, worst=max(maes.values()), std=float(np.std(list(maes.values())))
        )
        if "continuous" in values[0]["metrics"]:
            row["continuous_mae"] = float(
                np.mean([a["metrics"]["continuous"]["mae"] for a in values])
            )
        rows.append(row)
    return sorted(rows, key=lambda a: a["mae"])


def reference(runs, alg, mode, room):
    return next(
        r
        for r in runs
        if "replicate" not in r["config"]
        and r["config"]["profile"] == "standard"
        and r["config"]["algorithm"] == alg
        and r["config"]["mode"] == mode
        and r["room"] == room
    )


def load(r):
    return reload_model(r["id"], r["model_sha"])


def perturbations(runs):
    data = []
    for tag in ["", "half", "missing", "noise", "drop"]:
        d = matrix(perturb=tag)
        for room in "ABC":
            for mode in MODES:
                ref = reference(runs, "ExtraReg", mode, room)
                test = (d["room"] == room) & (d["y"] < 8)
                for supp in [False, True] if not tag and room != "B" else [False]:
                    mask = (d["room"] == room) & (d["y"] == 8) if supp else test
                    p = rounded(load(ref).predict(inputs(d, ref["config"])[mask]))
                    y = d["y"][mask]
                    data.append(
                        dict(
                            mode=mode,
                            room=room,
                            change="8p" if supp else tag or "original",
                            mean=p.mean(),
                            n=len(y),
                            **counting(y, p),
                        )
                    )
    save(Path("results/robustness.json"), data)


def explain(runs):
    from catboost import Pool

    d = matrix()
    names = d["names"]
    out = {}
    for room in "ABC":
        tree = reference(runs, "ExtraReg", "Hybrid", room)
        clf = reference(runs, "CatBoost", "Hybrid", room)
        _, te = split(d, room, "loro")
        X, y = d["X"][te], d["y"][te]
        pipe = load(tree)

        def score(y, p):
            return np.mean(abs(y - rounded(p)))

        imp = permutation_importance(
            pipe,
            X,
            y,
            scoring=make_scorer(score, greater_is_better=False),
            n_repeats=3,
            random_state=42,
        )
        cat = load(clf)
        pool = Pool(cat[0].transform(X[:64]), y[:64])
        shap = cat[-1].get_feature_importance(pool, type="ShapValues", thread_count=3)
        pred = int(cat.predict(X[:1]).ravel()[0])
        vals = shap[0, pred, :-1]
        out[room] = dict(
            names=names,
            tree=pipe[-1].feature_importances_,
            permutation=imp.importances_mean,
            shap=np.abs(shap[:, :, :-1]).mean((0, 1)),
            local=vals,
            example=dict(
                window=d["id"][te][0],
                actual=int(y[0]),
                prediction=pred,
                base=float(shap[0, pred, -1]),
                logit=float(shap[0, pred].sum()),
            ),
        )
        print("Explained", room, flush=True)
    save(Path("results/importance.json"), out)


if __name__ == "__main__":
    runs = inventory()
    explain(runs)
    perturbations(runs)
