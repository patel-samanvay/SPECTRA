import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from .records import ROOT

DURATIONS = [0.5, 1, 2, 5, 10]
MODES = ["RSSI", "CSI", "Hybrid"]


def audit():
    return json.loads(Path("results/audit.json").read_text())


@lru_cache(maxsize=4)
def recording(key):
    if key not in {r["id"] for r in audit()["recordings"]}:
        raise ValueError(key)
    with np.load(ROOT / f"{key}.npz") as f:
        ok = f["valid"]
        idx = f["idx32"][ok]
        iq = f["iq32"][ok].astype(float)
        return (
            f["seconds"][idx],
            f["rssi"][idx].astype(float),
            np.hypot(iq[..., 0], iq[..., 1]),
            f["gain"][ok],
        )


def windows(t, width, overlap=0, packets=False):
    if not 0 <= overlap < 1 or width <= 0:
        raise ValueError("invalid window")
    if packets:
        n = int(width)
        for i in range(0, len(t) - n + 1, max(1, round(n * (1 - overlap)))):
            yield i, i + n
        return
    if np.any(np.diff(t) <= 0):
        raise ValueError("Non-monotone clock. Use packet fallback")
    for start in np.arange(0, t[-1] - width + 1e-9, width * (1 - overlap)):
        i, j = np.searchsorted(t, [start, start + width])
        if j - i >= max(8, 18 * width) and np.diff(
            np.r_[start, t[i:j], start + width]
        ).max() <= min(width * 0.35, 0.30):
            yield int(i), int(j)


def clean(x, method="filtered", size=3):
    x = x.copy()
    if not np.isfinite(x).all():
        for col in x.T:
            bad = ~np.isfinite(col)
            col[bad] = (
                np.interp(np.where(bad)[0], np.where(~bad)[0], col[~bad])
                if not bad.all()
                else 0
            )
    if method in ("filtered", "hampel", "calibrated"):
        med = median_filter(x, (size, 1), mode="nearest")
        if method == "hampel":
            mad = median_filter(abs(x - med), (size, 1), mode="nearest")
            return np.where(abs(x - med) > 4.4478 * np.maximum(mad, 1e-4), med, x)
        return med
    if method == "smooth":
        return uniform_filter1d(x, size, axis=0)
    if method == "normalized":
        return (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    return x


def grid(t, x, n):
    u = np.linspace(t[0], t[-1], n)
    j = np.clip(np.searchsorted(t, u), 1, len(t) - 1)
    f = ((u - t[j - 1]) / (t[j] - t[j - 1]))[:, None]
    return x[j - 1] + f * (x[j] - x[j - 1])


def spectrum(t, x):
    # Interpolate on approximately 20 Hz grid, limit reported bins to <= 5 Hz.
    span = t[-1] - t[0]
    if (
        len(t) < 6
        or span < 0.25
        or span <= 0
        or np.diff(t).max() > 0.30
        or (len(t) - 1) / span < 12
    ):
        return None
    n = max(6, round(span * 20) + 1)
    y = grid(t, x, n)
    f = np.fft.rfftfreq(n, span / (n - 1))
    power = abs(np.fft.rfft((y - y.mean(0)) * np.hanning(n)[:, None], axis=0) / n) ** 2
    use = (f > 0) & (f <= 5)
    return f[use], power[use]


def summaries(t, x, prefix, channels):
    out = {}

    def add(kind, stat, values):
        for ch, v in zip(channels, values):
            out[f"{prefix}.{kind}.{ch}.{stat}"] = v

    centered = x - x.mean(0)
    z = centered / np.maximum(x.std(0), 1e-8)
    q = np.percentile(x, [0, 10, 25, 50, 75, 90, 100], axis=0)
    for name, v in zip(
        [
            "min",
            "p10",
            "median",
            "p90",
            "max",
            "mean",
            "std",
            "variance",
            "iqr",
            "mad",
            "rms",
            "skew",
            "excess",
            "range",
        ],
        [
            q[0],
            q[1],
            q[3],
            q[5],
            q[6],
            x.mean(0),
            x.std(0),
            x.var(0),
            q[4] - q[2],
            np.median(abs(x - q[3]), axis=0),
            np.sqrt((x * x).mean(0)),
            (z**3).mean(0),
            (z**4).mean(0) - 3,
            q[6] - q[0],
        ],
    ):
        add("stat", name, v)
    bins = np.minimum(7, ((x - q[0]) / np.maximum(q[-1] - q[0], 1e-9) * 8).astype(int))
    hist = (bins[:, :, None] == np.arange(8)).mean(0)
    add("stat", "entropy", -(hist * np.log2(hist + 1e-15)).sum(1))
    add("time", "delta", abs(np.diff(x, axis=0)).mean(0))
    add("time", "lag1", (z[:-1] * z[1:]).mean(0))
    add("time", "cov1", (centered[:-1] * centered[1:]).mean(0))
    result = spectrum(t, x)
    spec = np.zeros((3, x.shape[1]))
    if result is not None:
        f, p = result
        energy = p.sum(0)
        prob = p / (energy + 1e-15)
        spec = [
            energy,
            -(prob * np.log2(prob + 1e-15)).sum(0),
            np.where(energy > 1e-12, f[p.argmax(0)], 0),
        ]
    for k, v in zip(["energy", "entropy", "peakHz"], spec):
        add("freq", k, v)
    for i, a in enumerate(channels):
        for j, b in enumerate(channels[:i]):
            out[f"{prefix}.stat.{b}-{a}.corr"] = (z[:, i] * z[:, j]).mean()
    out[f"{prefix}.stat.all.spread"] = x.std(1).mean()
    return out


def extract(record, i, j, method="filtered", perturb="", seed=42, carriers=None):
    begin = time.perf_counter()
    t, r, a, g = (v[i:j] for v in record)
    rng = np.random.default_rng(seed)
    if perturb == "missing":
        keep = rng.random(len(t)) > 0.2
        keep[[0, -1]] = True
        t, r, a, g = (v[keep] for v in (t, r, a, g))
    if perturb == "half":
        t, r, a, g = (v[::2] for v in (t, r, a, g))
    if perturb == "noise":
        r = r + rng.normal(size=r.shape)
        a = np.maximum(0, a + rng.normal(size=a.shape))
    if perturb == "drop":
        a = a.copy()
        a[:, ::4] = 0
    if method == "calibrated":
        a = a * g[:, None, None, None]
    if carriers is not None:
        a = a[:, carriers]
    r = clean(r, method)
    a = clean(a.reshape(len(t), -1), method).reshape(len(t), -1, 6)
    pre = time.perf_counter()
    links = a.mean(1)
    sc = a.mean(2)
    d = summaries(t, r, "RSSI", ["A", "B", "C", "sum"])
    d.update(
        summaries(
            t, links, "CSI", [f"R{i}T{j}" for i in range(1, 4) for j in range(1, 3)]
        )
    )
    z = (sc - sc.mean(0)) / np.maximum(sc.std(0), 1e-9)
    for k, v in enumerate(sc.T):
        d[f"CSI.stat.sc{k + 1}.mean"] = v.mean()
        d[f"CSI.stat.sc{k + 1}.std"] = v.std()
    d["CSI.stat.all.adjacent"] = (z[:, 1:] * z[:, :-1]).mean() if sc.shape[1] > 1 else 0
    eig = np.linalg.eigvalsh(z.T @ z / len(z)).clip(min=0)[::-1]
    for k, s in enumerate(eig[:3]):
        d[f"CSI.stat.pc{k + 1}.share"] = s / max(eig.sum(), 1e-12)
        d[f"CSI.stat.pc{k + 1}.singular"] = np.sqrt(s * len(z))
    seq = grid(t, np.column_stack([r, links, sc]), 48)
    values = np.array(list(d.values()), dtype="f")
    if not (np.isfinite(values).all() and np.isfinite(seq).all()):
        raise ValueError("non-finite features")
    return (
        list(d),
        values,
        seq.astype("f"),
        (pre - begin) * 1000,
        (time.perf_counter() - pre) * 1000,
    )


def matrix(width=2, method="filtered", perturb="", overlap=0, packets=False):
    folder = Path("data/features")
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{width:g}{'p' if packets else 's'}-{method}{'-' + perturb if perturb else ''}-{overlap:g}"
    path = folder / (name + ".npz")
    fingerprint = audit()["sha256"]
    if path.exists():
        with np.load(path) as f:
            if str(f["fingerprint"]) == fingerprint:
                return dict(f)
    rows = []
    for item in audit()["recordings"]:
        key = item["id"]
        record = recording(key)
        t = record[0]
        for i, j in windows(t, width, overlap, packets):
            names, x, seq, prep, feat = extract(
                record, i, j, method, perturb, len(rows)
            )
            rows.append(
                (
                    f"{key}-{i}-{j}",
                    key,
                    item["room"],
                    item["label"],
                    i,
                    j,
                    t[i],
                    t[j - 1],
                    j - i,
                    np.diff(t[i:j]).max(),
                    prep,
                    feat,
                    x,
                    seq,
                )
            )
    data = dict(
        zip(
            "id key room y i j start end count max_gap prep feat X seq".split(),
            map(np.asarray, zip(*rows)),
        )
    )
    data.update(names=np.array(names), fingerprint=np.array(fingerprint))
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(name, len(rows), data["X"].shape, flush=True)
    return data


if __name__ == "__main__":
    import sys

    for w in sys.argv[1:] or [2]:
        matrix(float(w))
