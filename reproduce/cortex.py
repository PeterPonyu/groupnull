"""What the programs in this folder share: the deposited folder with prepared tests, true maps, simulated people, and tables."""

import argparse
import csv
from pathlib import Path

import numpy as np

import groupnull

# The sources of noise: a measure in a cohort. Resting-state maps of single people come first; "runs" and "sequences" are differences between two scans of a child.
FIVE = ("pnc", "hbn", "nki", "bhrc", "ccnp")  # the open cohorts
ABIDE = [f"abide1_{m}" for m in ("alff", "falff", "reho", "lfcd", "degree", "eigenvector", "vmhc")]
RESTING = ABIDE + [f"{c}_{m}" for m in ("alff", "reho") for c in FIVE]
SOURCES = RESTING + ["hbn_runs_alff", "hbn_runs_reho", "hbn_t1", "hbn_agegap", "hbn_thickness", "hbn_sequences_t1", "hbn_sequences_agegap"]
SOURCES += [f"{c}_{m}" for c in ("adhd200", "abide1") for m in ("t1", "agegap")]
KINDS = ("variogram", "spin", "moran")  # of surrogate axes
# Variance of the true map over that of the noise in the t-map, and its correlation with the axis.
TRUE_MAPS = {"none": (0, 0), "weak": (1, 0), "strong": (9, 0), "weak aligned": (1, -0.35), "strong aligned": (9, -0.35)}
FIELDS = ((1.5, 15), (2.5, 25))  # smoothness and range (mm) of the true maps, with 10% white noise


class Cortex(groupnull.MapsAndNoise):
    """The deposited folder, with one prepared test per kind of surrogate axes."""

    def __init__(self, folder):
        super().__init__(folder)
        self.a = groupnull.ranked(self.axis)
        self.m = {k: groupnull.ranked(self.surrogates(k)) for k in KINDS}
        self.test = {k: groupnull.CorrectedTest(self.axis, self.surrogates(k)) for k in KINDS}
        self.roots = [np.linalg.cholesky(groupnull.Field(s, r, 0.1).covariance(self.distance)) for s, r in FIELDS]

    def true_map(self, kind, rng):
        """A smooth true map in units of the noise of the t-map."""
        size, r = TRUE_MAPS[kind]
        if size == 0:
            return np.zeros(len(self.a))
        u = self.roots[rng.integers(2)] @ rng.standard_normal(len(self.a))
        if r:
            u -= u.mean()
            u -= (u @ self.a) * self.a
            u = np.sqrt(len(u)) * (r * self.a + np.sqrt(1 - r**2) * u / np.linalg.norm(u))
        return np.sqrt(size) * u

    def lenders(self, source):
        """Noise of the same measure in every other cohort: {cohort: covariance}"""
        cohort, _, measure = source.partition("_")
        return {c: self.noise(f"{c}_{measure}") for c in ("abide1", *FIVE, "adhd200") if c != cohort and f"{c}_{measure}" in SOURCES}


class People:
    """People for simulated studies: drawn from the maps of real people (rows), or from the normal distribution with their covariance."""

    def __init__(self, maps=None, covariance=None, count=None):
        self.maps, self.count = maps, count if maps is None else len(maps)
        self.root = None if covariance is None else root(covariance)

    def draw(self, n, rng):
        """n people (0: as many as there are). Real people are drawn without replacement and their maps get random signs, so that no effect exists."""
        n = n or self.count
        if self.maps is None:
            return rng.standard_normal((n, self.root.shape[1])) @ self.root.T
        return self.maps[rng.permutation(len(self.maps))[:n]] * (rng.integers(0, 2, n) * 2 - 1)[:, None]


def root(covariance):
    """Matrix R with R R' = covariance, also if a direction has no variance or rounding has made it slightly negative."""
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        values, vectors = np.linalg.eigh(covariance)
        return vectors * np.sqrt(np.maximum(values, 0))


def group_maps(noise, roots, size, n, rng):
    """n simulated group maps (rows) that have nothing to do with the axis: normal noise with this covariance, plus smooth true maps
    with `size` times its variance (0: none), each from one of two fields, whose covariances have these roots."""
    parcels = len(noise)
    y = rng.standard_normal((n, parcels)) @ root(noise).T
    if size:
        g, first = rng.standard_normal((n, parcels)), rng.integers(2, size=n) == 0
        y += np.sqrt(size) * np.where(first[:, None], g @ roots[0].T, g @ roots[1].T)
    return y


def test_many(axis, null, y, noise, rng):
    """`groupnull.corrected_test` for many maps (rows) that share their noise: p of the usual and of the corrected test, and lambda.

    axis and null are ranks, one surrogate per row."""
    length, ranks = ((y - y.mean(1, keepdims=True)) ** 2).sum(1), groupnull.ranked(y)
    r, k = np.abs(ranks @ axis), ranks @ null.T
    known, real, random = (k**2).mean(1), axis @ noise @ axis / length, ((null @ noise) * null).sum(1).mean() / length
    needed = np.maximum(np.maximum(known, real), known + real - random)
    added = k + np.sqrt(needed - known)[:, None] * rng.standard_normal(k.shape)
    usual, corrected = ((1 + (np.abs(q) >= r[:, None]).sum(1)) / (1 + len(null)) for q in (k, added))
    return usual, corrected, needed / known


def program(description, **defaults):
    """Argument parser with the options that every program has."""
    parser = argparse.ArgumentParser(description=description.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("maps_and_noise"), help="the folder maps_and_noise (default: in the working folder)")
    parser.add_argument("--out", type=Path, help="write the table to this CSV file")
    for name, value in defaults.items():
        parser.add_argument(f"--{name}", type=type(value), default=value, help=f"default: {value}")
    return parser


def show(rows, out=None, digits=3, quiet=False):
    """Print a list of dictionaries as a table (unless quiet), and write it to a CSV file."""
    keys = list(dict.fromkeys(k for r in rows for k in r))
    cells = [[_text(r.get(k), digits) for k in keys] for r in rows]
    widths = [max(map(len, column)) for column in zip(keys, *cells)]
    for line in () if quiet else (keys, *cells):
        print("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip())
    if out:
        with open(out, "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(keys)
            w.writerows([_text(r.get(k), 6) for k in keys] for r in rows)


def _text(value, digits):
    return "" if value is None else f"{value:.{digits}g}" if isinstance(value, (float, np.floating)) else str(value)
