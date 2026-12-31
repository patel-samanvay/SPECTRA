"""Intel 5300 .dat reader. Axes: packet, subcarrier, RX, TX."""

import hashlib
import json
import re
import struct
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

ZIP = Path("Device-free_RF_Human_Sensing_Datasets-master.zip")
ROOT = Path("data/processed")
HEADER = struct.Struct("<IH2xBBBBBbBBHH")
KEYS = "timestamp counter rx tx a b c noise agc selector length rate".split()


def identity(name):
    m = re.fullmatch(r"Room([ABC])/([0-8])p", name)
    if not m:
        raise ValueError(name)
    return m[1], int(m[2])


def frames(blob):
    pos = 0
    rows = []
    errors = Counter(malformed=0, trailing=0, other=0)
    while pos < len(blob):
        n = int.from_bytes(blob[pos : pos + 2], "big")
        pos += 2
        if pos + n > len(blob):
            errors["trailing"] += 1
            break
        body = blob[pos : pos + n]
        pos += n
        if body and body[0] != 187:
            errors["other"] += 1
            continue
        if n >= 21:
            h = HEADER.unpack_from(body, 1)
            r, t = h[2:4]
            if (
                1 <= r <= 3
                and 1 <= t <= 3
                and n - 21 == h[-2] == (30 * (16 * r * t + 3) + 7) // 8
            ):
                rows.append((h, body[21:], pos - n - 2))
                continue
        errors["malformed"] += 1
    return rows, errors


def decode(payload, r, t, selectors):
    # Take signed bytes at 3 + (3+16*r*t)*k + 8*j, little-endian bit order.
    data = np.frombuffer(b"".join(payload), np.uint8).reshape(len(payload), -1)
    bits = np.unpackbits(data, axis=1, bitorder="little")[:, : 30 * (3 + 16 * r * t)]
    iq = np.packbits(
        bits.reshape(len(data), 30, -1)[:, :, 3:], axis=2, bitorder="little"
    ).view(np.int8)
    iq = iq.reshape(len(data), 30, r, t, 2)
    perm = (np.asarray(selectors)[:, None] >> (2 * np.arange(r))) & 3
    valid = (np.sort(perm) == np.arange(r)).all(1)
    perm[~valid] = np.arange(r)
    return np.take_along_axis(iq, perm.argsort()[:, None, :, None, None], axis=2), valid


def elapsed(ts):
    delta = np.diff(np.asarray(ts, dtype=np.int64))
    delta[delta < -(2**31)] += 2**32
    return np.r_[0, delta.cumsum()] / 1e6


def calibrate(raw, agc):
    db = np.where(raw > 0, raw.astype(float) - 44 - agc[:, None], np.nan)
    power = np.nansum(10 ** (db / 10), axis=1)
    return np.column_stack(
        [db, 10 * np.log10(np.where(power > 0, power, np.nan))]
    ).astype("f")


def parse(blob, key):
    rows, errors = frames(blob)
    room, label = identity(key)
    if not rows:
        raise ValueError(f"No complete feedback in {key}")
    meta = dict(zip(KEYS, np.array([x[0] for x in rows]).T))
    ts = elapsed(meta["timestamp"])
    dc = np.diff(meta["counter"]) % 65536
    raw = np.stack([meta[x] for x in "abc"], axis=1)
    rss = calibrate(raw, meta["agc"])
    configs = Counter(h[2:4] for h, _, _ in rows)
    out = dict(
        **meta, seconds=ts, rssi=rss, raw=raw, offset=np.array([v[2] for v in rows])
    )
    bad = 0
    for r, t in configs:
        idx = np.flatnonzero((meta["rx"] == r) & (meta["tx"] == t))
        iq, ok = decode([rows[i][1] for i in idx], r, t, meta["selector"][idx])
        bad += int(sum(~ok))
        out[f"iq{r}{t}"] = iq
        out[f"idx{r}{t}"] = idx
        if (r, t) == (3, 2):
            out["valid"] = ok
            c = iq.astype("f")
            power = np.square(c).sum(axis=(1, 2, 3, 4)) / 30
            noise = meta["noise"][idx]
            scale = 10 ** (rss[idx, 3] / 10) / np.maximum(power, 1e-12)
            thermal = 10 ** (np.where(noise == -127, -92, noise) / 10)
            out["gain"] = np.sqrt(2 * scale / (thermal + 6 * scale)).astype("f")
            z = c[..., 0] + 1j * c[..., 1]
            jumps = (
                None
                if len(z) < 2
                else float(np.mean(np.abs(np.angle(z[1:] * z[:-1].conj())) > np.pi / 2))
            )
    np.savez(ROOT / f"{room}{label}.npz", **out)
    dt = np.diff(ts)
    reliable = bool(len(dt) and np.all(dt > 0))
    return dict(
        id=room + str(label),
        room=room,
        label=label,
        complete=len(ts),
        discarded=sum(errors.values()),
        **errors,
        configurations={f"{r}x{t}": n for (r, t), n in configs.items()},
        groups=30,
        invalid_order=bad,
        duration=float(ts[-1]),
        hz=float(len(dt) / ts[-1]) if reliable else None,
        reliable=reliable,
        large_gaps=int(sum(dt > 0.5)),
        median_ms=float(np.median(dt) * 1000) if len(dt) else None,
        max_gap_ms=float(dt.max() * 1000) if len(dt) else None,
        missing_estimate=int(sum(dc[(dc > 1) & (dc < 32768)] - 1)),
        counter_anomalies=int(sum((dc == 0) | (dc >= 32768))),
        unavailable=int(np.isnan(rss[:, :3]).sum()),
        raw_range=[int(raw.min()), int(raw.max())],
        dbm=[float(np.nanmin(rss[:, 3])), float(np.nanmax(rss[:, 3]))]
        if np.isfinite(rss[:, 3]).any()
        else None,
        phase_jump_fraction=jumps if (3, 2) in configs else None,
    )


def process():
    ROOT.mkdir(parents=True, exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    audit = []
    with zipfile.ZipFile(ZIP) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(bad)
        for path in sorted(z.namelist()):
            match = re.fullmatch(
                re.escape(ZIP.stem)
                + r"/(?:WiFi-CrowdCounting/)?(Room[ABC]/[0-8]p|README.md|LICENSE)",
                path,
            )
            if not match:
                continue
            key = match[1]
            data = z.read(path)
            dest = Path("data/extracted") / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            if key.startswith("Room"):
                item = parse(data, key)
                audit.append(item)
                print(
                    item["id"],
                    item["configurations"],
                    round(item["duration"], 2),
                    item["hz"],
                    item["max_gap_ms"],
                    item["trailing"],
                    item["invalid_order"],
                )
    if {i["id"] for i in audit if i["label"] < 8} != {
        r + str(y) for r in "ABC" for y in range(8)
    }:
        raise ValueError("Incomplete primary set")
    report = dict(
        sha256=hashlib.sha256(ZIP.read_bytes()).hexdigest(),
        complete=sum(i["complete"] for i in audit),
        primary=sum(i["configurations"].get("3x2", 0) for i in audit if i["label"] < 8),
        recordings=audit,
    )
    Path("results/audit.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["complete"], report["primary"])


if __name__ == "__main__":
    process()
