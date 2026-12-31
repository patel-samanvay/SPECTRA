import csv

import numpy as np
import pytest

from src.analysis import inventory
from src.metrics import evaluate, rounded, split, verify
from src.records import HEADER, ROOT, calibrate, decode, elapsed, frames, identity
from src.replay import Session
from src.signals import audit, clean, extract, matrix, windows
from src.sources import CSVRecordingSource, FutureESP32Source, SyntheticTestSource
from src.train import DEFAULT, columns, fit_classic, read, save


def test_format():
    payload = bytes([0xF8, 0x07, 0x04]) + bytes(69)
    h = HEADER.pack(1000, 9, 1, 1, 41, 0, 0, -91, 32, 0, 72, 14)
    body = b"\xbb" + h + payload
    rows, e = frames(
        len(body).to_bytes(2, "big") + body + b"\x00\x01\xff\x00\x01\xbb\x00\x40\xbb"
    )
    assert len(rows) == 1 and rows[0][0][:5] == (1000, 9, 1, 1, 41)
    assert e == {"malformed": 1, "other": 1, "trailing": 1}
    iq, valid = decode([rows[0][1]], 1, 1, [0])
    assert valid[0] and list(iq[0, 0, 0, 0]) == [-1, -128]


def test_reference_bits():
    # Independent scalar bit cursor across all streams and groups. Compare stored hardware ordering.
    from pathlib import Path

    for key in ("A1", "B3", "C4"):
        raw = Path("data/extracted/Room" + key[0] + "/" + key[1] + "p").read_bytes()
        with np.load(ROOT / (key + ".npz")) as f:
            for suffix in ["32", "31"]:
                if "idx" + suffix not in f:
                    continue
                iq = f["iq" + suffix]
                for k in set([0, len(iq) // 2, len(iq) - 1]):
                    i = f["idx" + suffix][k]
                    pos = f["offset"][i] + 23
                    value = int.from_bytes(raw[pos : pos + f["length"][i]], "little")
                    cursor = 0
                    for sc in range(30):
                        cursor += 3
                        for rx in range(3):
                            target = (int(f["selector"][i]) >> (rx * 2)) & 3
                            for tx in range(int(suffix[1])):
                                for part in range(2):
                                    expected = ((value >> cursor) + 128) % 256 - 128
                                    assert iq[k, sc, target, tx, part] == expected
                                    cursor += 8


def test_measurement():
    actual = calibrate(np.array([[40, 40, 0]]), np.array([10]))
    assert np.isnan(actual[0, 2])
    np.testing.assert_allclose(actual[0, [0, 1, 3]], [-14, -14, -10.9897], atol=1e-4)
    np.testing.assert_allclose(elapsed([2**32 - 2, 3, 10]), [0, 5e-6, 12e-6])
    assert identity("RoomB/7p") == ("B", 7)
    with pytest.raises(ValueError):
        identity("RoomB/10p")


def test_windows():
    t = np.arange(201) / 50
    assert list(windows(t, 2)) == [(0, 100), (100, 200)]
    assert len(list(windows(t, 2, 0.5))) == 3
    assert len(list(windows(t, 40, packets=True))) == 5
    assert list(windows(np.r_[t[:50], t[100:]], 2)) == [(50, 150)]
    with pytest.raises(ValueError):
        list(windows(t[::-1], 2))


def test_features():
    record = SyntheticTestSource().read()
    names, x, seq, *_ = extract(record, 0, 100, "raw")
    assert x[names.index("RSSI.stat.A.mean")] == pytest.approx(
        record[1][:100, 0].mean()
    )
    assert seq.shape == (48, 40) and len(names) == len(set(names)) == 300
    np.testing.assert_allclose(clean(record[1], "normalized").mean(0), 0, atol=1e-6)
    _, other, seq2, *_ = extract(
        (record[0], record[1] + 20, record[2], record[3] * 2), 0, 100, "raw"
    )
    mask = np.char.startswith(np.array(names), "CSI.")
    np.testing.assert_array_equal(x[mask], other[mask])
    np.testing.assert_array_equal(seq[:, 4:], seq2[:, 4:])


def test_sources(tmp_path):
    t, r, a, _ = SyntheticTestSource(10).read()
    path = tmp_path / "trace.csv"
    np.savetxt(path, np.c_[t, r, a.reshape(10, -1)], delimiter=",", header="signals")
    np.testing.assert_allclose(CSVRecordingSource(path).read()[2], a)
    with pytest.raises(NotImplementedError):
        FutureESP32Source().read()


@pytest.fixture(scope="module")
def data():
    return matrix()


def test_audit(data):
    a = audit()
    assert (
        len(a["recordings"]) == 26
        and a["complete"] == 229837
        and a["primary"] == 210832
    )
    assert sum(data["y"] < 8) == 2087 and np.isfinite(data["X"]).all()
    assert set(data["key"][data["y"] == 8]) == {"A8", "C8"}
    assert all(
        n.split(".")[0] in ["CSI", "RSSI"]
        and n.split(".")[1] in ["stat", "time", "freq"]
        and not set(n.split("."))
        & {"key", "room", "label", "timestamp", "file", "id", "y", "start", "end"}
        for n in data["names"]
    )
    for mode in ("RSSI", "CSI"):
        mask, _ = columns(data, DEFAULT | dict(mode=mode))
        assert all(n.startswith(mode + ".") for n in data["names"][mask])


@pytest.mark.parametrize("room", list("ABC"))
@pytest.mark.parametrize("strategy", ["loro", "chrono"])
def test_leakage(data, room, strategy):
    tr, te = split(data, room, strategy)
    if strategy == "loro":
        assert not set(data["key"][tr]) & set(data["key"][te])
    for k in set(data["key"][tr | te]):

        def packets(mask):
            return {
                p for i, j in zip(data["i"][mask], data["j"][mask]) for p in range(i, j)
            }

        assert not packets(tr & (data["key"] == k)) & packets(te & (data["key"] == k))
    with pytest.raises(AssertionError):
        verify(data, tr | te, te, room, strategy)
    bad = dict(data, id=data["id"].copy())
    bad["id"][te] = bad["id"][tr][0]
    with pytest.raises(AssertionError):
        verify(bad, tr, te, room, strategy)
    if strategy == "chrono":
        bad = dict(data, start=data["start"].copy())
        bad["start"][te] = 0
        with pytest.raises(AssertionError):
            verify(bad, tr, te, room, strategy)


def test_fit(data, tmp_path):
    tr, te = split(data, "B", "loro")
    X = data["X"].astype(float)
    X[te] += 10000
    c = DEFAULT | dict(algorithm="Ridge", reduction="PCA")
    model, _ = fit_classic(c, X[tr], data["y"][tr], data["room"][tr], 91)
    np.testing.assert_allclose(model[0].mean_, X[tr].mean(0))
    assert model[1].n_samples_ == sum(tr)
    p = model.predict(X[te])
    assert np.isfinite(p).all()
    file = tmp_path / "experiment.json"
    save(file, dict(config=c, shape=p.shape))
    assert read(file)["shape"] == [int(te.sum())]


def test_metrics():
    y = np.arange(8)
    p = np.array([-1.0, 2.0, 3.0, 2.0, 4.0, 5.0, 6.0, 9.0])
    m = evaluate(y, p, True)
    assert (
        m["accuracy"] == 5 / 8
        and m["within1"] == 1
        and m["mae"] == 3 / 8
        and m["continuous"]["mae"] == 6 / 8
    )
    assert rounded(p).tolist() == [0, 2, 3, 2, 4, 5, 6, 7]


@pytest.mark.parametrize(
    "alg,mode",
    [
        ("Extra", "Hybrid"),
        ("Ridge", "RSSI"),
        ("CNN", "CSI"),
        ("Ordinal", "Hybrid"),
        ("Dual", "Hybrid"),
    ],
)
def test_replay(alg, mode):
    found = [
        r
        for r in inventory()
        if r["config"]["algorithm"] == alg
        and r["config"]["mode"] == mode
        and r["room"] == "C"
        and r["config"]["profile"] in ["quick", "standard"]
    ]
    if not found:
        pytest.skip("Run standard for optional replay checks")
    r = found[0]
    sess = Session("C0", r["group"])
    with open("results/runs/" + r["id"] + ".csv") as f:
        row = next(csv.DictReader(f))
    frame = sess.frame(0)
    assert frame["raw"] == pytest.approx(float(row["raw"]), abs=1e-4)
    assert frame["count"] == int(row["count"]) and 0 <= frame["count"] <= 7
    with pytest.raises(ValueError):
        sess.frame(-1)
    with pytest.raises(ValueError):
        Session("C8", r["group"])
