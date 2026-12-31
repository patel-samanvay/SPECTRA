"""Describe engineered feature columns and sequence channels."""

import csv
from pathlib import Path

from .signals import matrix

DEFINITIONS = {
    "min": "Minimum",
    "max": "Maximum",
    "mean": "Arithmetic mean",
    "std": "Population standard deviation",
    "variance": "Population variance",
    "iqr": "75th minus 25th percentile",
    "mad": "Median absolute deviation about the median",
    "rms": "Root mean square",
    "p10": "10th percentile",
    "p90": "90th percentile",
    "median": "50th percentile",
    "skew": "Mean cubed z-score",
    "excess": "Mean fourth power of z-score minus 3",
    "range": "Maximum minus minimum",
    "delta": "Mean absolute first difference",
    "lag1": "Mean product of adjacent standardized samples",
    "cov1": "Mean product of adjacent centered samples",
    "spread": "Time-mean across-channel standard deviation",
    "corr": "Mean product of two standardized channels",
    "adjacent": "Mean neighboring subcarrier correlation",
    "share": "Fraction of standardized subcarrier variance",
    "singular": "Singular value of standardized subcarrier matrix",
    "peakHz": "Largest non-DC spectral bin in Hz through 5 Hz",
    "energy": "Sum of squared Hann FFT magnitudes divided by squared grid length through 5 Hz",
}


def write_dictionary():
    with Path("results/features.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["name", "signal", "family", "channel", "definition"])
        for name in matrix()["names"]:
            signal, kind, channel, k = name.split(".")
            detail = DEFINITIONS.get(
                k,
                "Shannon entropy (bits) of "
                + (
                    "spectral power fractions"
                    if kind == "freq"
                    else "eight equal-width amplitude bins"
                ),
            )
            w.writerow([name, signal, kind, channel, detail])


if __name__ == "__main__":
    write_dictionary()
