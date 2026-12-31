import re
from time import perf_counter

import numpy as np

from .signals import audit, extract, windows
from .sources import Intel5300RecordingSource
from .train import DEEP, RESULTS, columns, predict, read, reload_model, rounded


class Session:
    def __init__(self, key, group):
        if not re.fullmatch("[ABC][0-7]", key) or not re.fullmatch(
            "[a-f0-9]{14}", group
        ):
            raise ValueError("Invalid selection")
        self.key = key
        self.run = group + "-" + key[0]
        self.meta = read(RESULTS / (self.run + ".json"))
        self.c = c = self.meta["config"]
        if (
            self.meta["dataset"] != audit()["sha256"]
            or self.meta["room"] != key[0]
            or key[0] in self.meta["train"]
            or c["strategy"] != "loro"
        ):
            raise ValueError("Requires a matching held-out room")
        self.record = Intel5300RecordingSource(key).read()
        self.bounds = list(windows(self.record[0], c["width"]))
        self.model = reload_model(self.run, self.meta["model_sha"])

    def frame(self, index):
        if index < 0 or index >= len(self.bounds):
            raise ValueError("Window out of range")
        i, j = self.bounds[index]
        names, x, seq, prep, feat = extract(self.record, i, j, self.c["method"])
        mask, ch = columns(dict(names=np.array(names)), self.c)
        X = seq[:, ch] if self.c["algorithm"] in DEEP else x[mask]
        if list(X.shape) != self.meta["shape"]:
            raise ValueError("Feature mismatch")
        start = perf_counter()
        p, prob = predict(self.model, X[None])
        ms = (perf_counter() - start) * 1000
        count = int(rounded(p[0]))
        actual = int(self.key[1])
        t, r, a, _ = self.record
        return dict(
            index=index,
            total=len(self.bounds),
            actual=actual,
            count=count,
            raw=float(p[0]),
            error=abs(count - actual),
            probabilities=None if prob is None else prob[0].tolist(),
            ms=ms,
            feature=prep + feat,
            packets=j - i,
            gap=float(np.diff(t[i:j]).max() * 1000),
            start=float(t[i]),
            end=float(t[j - 1]),
            signal=np.column_stack(
                [t[i:j], r[i:j, -1], a[i:j].mean((1, 2, 3))]
            ).tolist(),
        )
