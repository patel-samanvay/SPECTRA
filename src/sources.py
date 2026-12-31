"""Local sources only. CSV amplitudes are unscaled, carrier-major RX-major TX-minor."""

from pathlib import Path
from typing import Protocol

import numpy as np

from .signals import recording


class Source(Protocol):
    def read(self) -> tuple[np.ndarray, ...]: ...


class Intel5300RecordingSource:
    def __init__(self, key):
        self.key = key

    def read(self):
        return recording(self.key)


class CSVRecordingSource:
    def __init__(self, path):
        self.path = Path(path)

    def read(self):
        if self.path.suffix.lower() != ".csv" or self.path.stat().st_size > 100_000_000:
            raise ValueError("Invalid CSV")
        x = np.loadtxt(self.path, delimiter=",", skiprows=1, ndmin=2)
        if (
            x.shape[1] != 185
            or len(x) < 2
            or not np.isfinite(x).all()
            or np.any(np.diff(x[:, 0]) <= 0)
            or np.any(x[:, 5:] < 0)
        ):
            raise ValueError("Expected seconds, four dBm fields and 180 amplitudes")
        return (
            x[:, 0] - x[0, 0],
            x[:, 1:5],
            x[:, 5:].reshape(-1, 30, 3, 2),
            np.ones(len(x)),
        )


class SyntheticTestSource:
    def __init__(self, n=501, seed=7):
        self.n, self.seed = n, seed

    def read(self):
        rng = np.random.default_rng(self.seed)
        return (
            np.arange(self.n) / 50,
            rng.normal(-55, 1, (self.n, 4)),
            abs(rng.normal(15, 3, (self.n, 30, 3, 2))),
            np.ones(self.n),
        )


class FutureESP32Source:
    def read(self):
        raise NotImplementedError(
            "Disabled. Requires consent, new calibration and training."
        )
