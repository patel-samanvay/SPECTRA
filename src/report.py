"""Rebuild tables and publication-independent diagnostic figures from verified folds."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from .analysis import inventory, read, reference, summarize
from .signals import MODES, audit, clean, grid, matrix, recording

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
from scipy.signal import spectrogram
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path("results")
FIG = ROOT / "figures"
COLORS = ["#008294", "#7249c8", "#e17537"]
plt.rcParams.update(
    {
        "figure.figsize": (9, 4.7),
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.titleweight": "bold",
        "font.size": 10,
    }
)


def finish(name, title, x="", y="", legend=False):
    plt.title(title, loc="left", pad=14)
    if x:
        plt.xlabel(x)
    if y:
        plt.ylabel(y)
    if legend:
        plt.legend(frameon=False)
    plt.tight_layout()
    for ext in ("svg", "png"):
        plt.savefig(FIG / (name + "." + ext), dpi=220, bbox_inches="tight")
    plt.close()


def table(runs):
    rows = summarize(runs)
    df = pd.DataFrame(rows)
    standard = df[df.profile == "standard"].copy()
    for idx, r in standard.iterrows():
        other = standard[["mae", "latency", "size_mb", "process_peak_mb"]]
        standard.loc[idx, "pareto"] = not (
            (other <= other.loc[idx]).all(axis=1) & (other < other.loc[idx]).any(axis=1)
        ).any()
    standard.to_csv(ROOT / "benchmark.csv", index=False)
    df.to_csv(ROOT / "comparison.csv", index=False)
    fold = []
    (ROOT / "confusion").mkdir(exist_ok=True)
    for r in runs:
        m = r["metrics"]
        fold.append(
            dict(
                id=r["id"],
                room=r["room"],
                **r["config"],
                **r["stats"],
                **{k: v for k, v in m.items() if isinstance(v, (float, int))},
                **{
                    "continuous_" + k: v
                    for k, v in m.get("continuous", {}).items()
                    if isinstance(v, (float, int))
                },
            )
        )
        for field in ("confusion", "normalized"):
            np.savetxt(
                ROOT / "confusion" / (r["id"] + "-" + field + ".csv"),
                m[field],
                delimiter=",",
                fmt="%.8g",
            )
    pd.DataFrame(fold).to_csv(ROOT / "folds.csv", index=False)
    chrono = df[(df.profile == "full") & (df.strategy == "chrono")].set_index("mode")
    base = standard[standard.algorithm == "ExtraReg"].set_index("mode")
    gap = pd.DataFrame({"cross": base.mae, "within": chrono.mae})
    gap["gap"] = gap.cross - gap.within
    gap.to_csv(ROOT / "gap.csv")
    print(gap)
    print(
        standard.groupby("mode").head(1)[
            ["mode", "algorithm", "mae", "accuracy", "within1", "A", "B", "C"]
        ]
    )
    return df, standard


def signal_plots():
    data = pd.DataFrame(audit()["recordings"])
    data.groupby("room").complete.sum().plot.bar(rot=0)
    finish("01-rooms", "Complete CSI records by room", "Room", "Packets")
    data.pivot(index="label", columns="room", values="complete").plot.bar(rot=0)
    finish(
        "02-classes",
        "Recording inventory • 8 people supplementary",
        "People",
        "Packets",
    )
    t, r, a, _ = recording("C3")
    keep = t <= 8
    t, r, a = t[keep], r[keep], a[keep]
    plt.plot(t, r[:, 3], lw=1)
    finish("03-rssi", "C3 · aggregate received signal", "Time (s)", "RSSI (dBm)")
    plt.plot(t, r[:, :3], lw=1)
    plt.legend(["A", "B", "C"])
    finish("04-antenna", "C3 · receive chains", "Time (s)", "RSSI (dBm)")
    plt.plot(t, r[:, 3], alpha=0.55, label="Raw")
    plt.plot(t, clean(r)[:, 3], label="Median 3")
    finish("05-filter", "C3 · window preview", "Time (s)", "Aggregate RSSI (dBm)", True)
    a = a[:, :, 0, 0]
    plt.plot(t, a[:, 0])
    finish("06-csi", "C3 · RX1 TX1 · group 1", "Time (s)", "Amplitude (counts)")
    plt.pcolormesh(t, np.arange(1, 31), a.T, shading="nearest")
    plt.colorbar(label="Amplitude (counts)")
    finish("07-heat", "C3 · RX1 TX1", "Time (s)", "Subcarrier group")
    plt.hist(a.ravel(), bins=40)
    finish(
        "08-distribution",
        "C3 · RX1 TX1 · all groups",
        "Amplitude (counts)",
        "Observations",
    )
    if np.diff(t).max() < 0.3:
        f, s, p = spectrogram(
            grid(t, a, 161)[:, 0], fs=160 / t[-1], nperseg=40, noverlap=36
        )
        plt.pcolormesh(s, f[f <= 5], 10 * np.log10(p[f <= 5] + 1e-12), shading="auto")
        plt.colorbar(label="dB re 1 count²/Hz")
        finish(
            "09-spectrogram",
            "C3 · interpolated CSI group 1 · descriptive",
            "Time (s)",
            "Frequency (Hz)",
        )
    d = matrix()
    mask = (d["room"] != "C") & (d["y"] < 8)
    X = d["X"][mask]
    indices = np.linspace(0, X.shape[1] - 1, 12, dtype=int)
    plt.imshow(np.corrcoef(X[:, indices].T), vmin=-1, vmax=1, cmap="coolwarm")
    plt.xticks(range(12), d["names"][indices], rotation=65, ha="right", fontsize=7)
    plt.yticks(range(12), d["names"][indices], fontsize=7)
    plt.colorbar(label="Pearson r")
    finish("10-correlation", "A + B · training features")
    coords = PCA(2, random_state=42).fit_transform(StandardScaler().fit_transform(X))
    plt.scatter(*coords.T, c=d["y"][mask], s=6, cmap="viridis", alpha=0.7)
    plt.colorbar(label="People")
    finish("11-pca", "A + B · standardized training windows", "PC 1", "PC 2")


def plots(runs, df, s):
    for i, k, label in [
        (12, "accuracy", "Exact accuracy"),
        (13, "mae", "MAE (people)"),
        (14, "rmse", "RMSE (people)"),
        (23, "seconds", "Fit and save (s)"),
        (24, "latency", "Single-window inference (ms)"),
        (25, "process_peak_mb", "Process high-water mark (MiB)"),
        (26, "size_mb", "Model size (MiB)"),
    ]:
        s.pivot(index="algorithm", columns="mode", values=k).plot.bar(
            width=0.85, figsize=(12, 5)
        )
        finish(f"{i}-{k}", "Standard · equal room means", "", label)
    s[s.algorithm == "ExtraReg"].plot.bar(x="mode", y=["A", "B", "C"], rot=0)
    finish(
        "15-modalities",
        "Extra Trees regression · held-out rooms",
        "Signal",
        "MAE (people)",
    )
    ref = reference(runs, "ExtraReg", "Hybrid", "C")
    plt.imshow(ref["metrics"]["normalized"], vmin=0, vmax=1, cmap="viridis")
    plt.colorbar(label="Fraction within actual class")
    finish(
        "16-confusion",
        "Hybrid Extra Trees regression · C",
        "Predicted people",
        "Actual people",
    )
    pred = pd.read_csv(ROOT / "runs" / (ref["id"] + ".csv"))
    plt.plot(pred.actual, label="Actual")
    plt.scatter(pred.index, pred["count"], s=5, label="Estimate")
    finish(
        "17-counts",
        "Hybrid Extra Trees regression · C · grouped by recording",
        "Window index",
        "People",
        True,
    )
    plt.hist(pred.error, bins=np.arange(-7.5, 8), rwidth=0.8)
    finish(
        "18-errors",
        "Hybrid Extra Trees regression · C",
        "Signed error (people)",
        "Windows",
    )
    density = []
    for mode in MODES:
        levels = []
        for room in "ABC":
            r = reference(runs, "ExtraReg", mode, room)
            levels.append(list(r["metrics"]["by_level"].values()))
            p = pd.read_csv(ROOT / "runs" / (r["id"] + ".csv"))
            for tag, sel in zip(
                ["empty", "low", "medium", "high"], [[0], [1, 2], [3, 4, 5], [6, 7]]
            ):
                density.append(
                    dict(
                        mode=mode,
                        room=room,
                        density=tag,
                        mae=p.error[p.actual.isin(sel)].abs().mean(),
                    )
                )
        plt.plot(np.mean(levels, axis=0), marker="o", label=mode)
    pd.DataFrame(density).to_csv(ROOT / "density.csv", index=False)
    finish(
        "19-level",
        "Extra Trees regression · equal room means",
        "Actual people",
        "MAE (people)",
        True,
    )
    pd.read_csv(ROOT / "gap.csv").plot.bar(x="mode", y=["cross", "within"], rot=0)
    finish(
        "20-generalization",
        "Extra Trees regression · transfer vs chronological holdout",
        "Signal",
        "MAE (people)",
    )
    for index, k in enumerate(["loss", "val_loss"], 21):
        for alg in ["CNN", "LSTM", "GRU", "Dual"]:
            r = reference(runs, alg, "Hybrid", "C")
            h = r["details"]["history"]
            plt.plot(
                [row["epoch"] for row in h],
                [row[k] for row in h],
                marker=".",
                label=alg,
            )
        finish(
            f"{index}-{k}",
            ("Inner training A" if k == "loss" else "Inner validation B")
            + " · hybrid · C excluded",
            "Epoch",
            "Cross entropy",
            True,
        )
    imp = read(ROOT / "importance.json")["C"]
    pd.Series(imp["permutation"], index=imp["names"]).nlargest(
        12
    ).sort_values().plot.barh()
    finish(
        "27-permutation",
        "Hybrid Extra Trees regression · C",
        "Increase in MAE after shuffle",
    )
    sub = df[
        (df.algorithm == "ExtraReg")
        & (df.method == "filtered")
        & (df.subset == "all")
        & (df.strategy == "loro")
        & (df.reduction == "none")
        & (df.profile != "custom")
    ]
    sub.pivot_table(index="width", columns="mode", values="mae").plot(marker="o")
    finish(
        "28-duration",
        "Extra Trees regression · equal room means",
        "Window (s)",
        "MAE (people)",
    )
    for mode in MODES:
        q = s[s["mode"] == mode]
        plt.scatter(q.latency, q.mae, label=mode)
    plt.xscale("log")
    finish(
        "29-cost",
        "Standard · latency vs error",
        "Single-window inference (ms)",
        "MAE (people)",
        True,
    )
    for room in "ABC":
        r = reference(runs, "Extra", "Hybrid", room)
        p = pd.read_csv(ROOT / "runs" / (r["id"] + ".csv"))
        hit, pr = calibration_curve(
            p.error == 0,
            p.filter(regex="^p[0-7]$").max(axis=1),
            n_bins=6,
            strategy="uniform",
        )
        plt.plot(pr, hit, marker=".", label=room)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    finish(
        "30-reliability",
        "Hybrid Extra Trees · descriptive only · uncalibrated",
        "Mean maximum class score",
        "Observed accuracy",
        True,
    )
    px.scatter(
        s,
        x="latency",
        y="mae",
        color="mode",
        symbol="kind",
        hover_name="algorithm",
        log_x=True,
        template="plotly_dark",
        labels={"latency": "Inference (ms)", "mae": "Mean absolute error (people)"},
    ).write_html(FIG / "interactive.html")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    runs = inventory()
    df, s = table(runs)
    signal_plots()
    plots(runs, df, s)
