"""Run locally after training to export only the public demo inputs."""

import csv
import gzip
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results"
fields = [
    "group",
    "algorithm",
    "mode",
    "width",
    "method",
    "seed",
    "subset",
    "reduction",
    "profile",
    "kind",
    "mae",
    "accuracy",
    "within1",
    "A",
    "B",
    "C",
]
out = []
with (ROOT / "comparison.csv").open() as f:
    rows = list(csv.DictReader(f))
for row in rows:
    if row["strategy"] != "loro" or row.get("replicate"):
        continue
    item = {k: row[k] for k in fields}
    series = {}
    for room in "ABC":
        path = ROOT / "runs" / (row["group"] + "-" + room)
        meta = json.loads(path.with_suffix(".json").read_text())
        assert room not in meta["train"] and meta["room"] == room
        errors = []
        with path.with_suffix(".csv").open() as f:
            for r in csv.DictReader(f):
                y, pred = int(r["actual"]), int(r["count"])
                assert 0 <= y <= 7 and 0 <= pred <= 7
                errors.append(abs(pred - y))
                series.setdefault(room + str(y), []).append(
                    [round(float(r["end"]), 2), pred]
                )
        assert abs(mean(errors) - float(row[room])) < 1e-8
    assert len(series) == 24
    item["series"] = series
    out.append(item)
payload = json.dumps(out, separators=(",", ":"), allow_nan=False).encode()
(HERE / "predictions.json.gz").write_bytes(gzip.compress(payload, mtime=0))
print(
    len(out),
    "groups,",
    sum(len(s) for r in out for s in r["series"].values()),
    "held-out counts",
)
