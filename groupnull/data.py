"""Read maps, tables and the folder `maps_and_noise` that is stored beside the source data."""

import csv
import gzip
from pathlib import Path

import numpy as np

from .surrogates import distances


def read_table(path):
    """Numbers of a .csv, .tsv, .txt (also .gz), .npy or .npz file, and the names of its columns (None without a header)."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.atleast_2d(np.load(path, allow_pickle=False)), None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            if len(z.files) != 1:
                raise ValueError(f"{path} holds {len(z.files)} arrays; one is expected")
            return np.atleast_2d(z[z.files[0]]), None
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path, newline="") as f:
        text = f.read()
    split = "," if "," in text else "\t" if "\t" in text else " "
    rows = [[c.strip() for c in r if c.strip() or split != " "] for r in csv.reader(text.splitlines(), delimiter=split) if r]
    header = None if all(_number(c) is not None for c in rows[0]) else rows.pop(0)
    values = np.array([[np.nan if _number(c) is None else _number(c) for c in r] for r in rows])
    if header is not None:  # leave out columns without numbers, such as names of parcels
        keep = ~np.isnan(values).all(0)
        header, values = [h for h, k in zip(header, keep) if k], values[:, keep]
    return values, header


def read_map(path, column=None):
    """One value per parcel: the only column (or row) of a file, or the column with this name."""
    values, header = read_table(path)
    if column is not None:
        if header is None or column not in header:
            raise ValueError(f"{path} has no column {column!r}; its columns are {header}")
        return values[:, header.index(column)]
    if min(values.shape) != 1:
        raise ValueError(f"{path} has {values.shape[1]} columns of numbers; choose one by its name: {header}")
    return values.ravel()


def _number(text):
    if text.lower() in ("", "na", "nan"):
        return np.nan
    try:
        return float(text)
    except ValueError:
        return None


class MapsAndNoise:
    """The deposited folder: the sensorimotor-association axis in the 400 parcels of Schaefer et al. (17-network order), surrogate
    axes, and the noise of people for the kinds of maps that noise/index.csv describes.

    parcels, coordinates, distance   names, centres (mm) and distances of the parcels
    axis                             the axis as ranks from 1 (sensorimotor) to 400 (association), without ties
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        if not (self.folder / "parcels.csv").is_file():
            raise FileNotFoundError(f"{self.folder} is not the folder maps_and_noise (it has no parcels.csv)")
        with open(self.folder / "parcels.csv", newline="") as f:
            rows = list(csv.DictReader(f))
        self.parcels = [r["parcel"] for r in rows]
        self.coordinates = np.array([[float(r[k]) for k in ("x", "y", "z")] for r in rows])
        self.distance = distances(self.coordinates)
        self.axis = np.array([float(r["order"]) for r in rows])

    def surrogates(self, kind="variogram"):
        """1,000 surrogate axes: "variogram", "spin" or "moran"."""
        return read_table(self.folder / "surrogates" / f"{kind}.csv.gz")[0]

    def rotations(self):
        """1,000 rotations of the cortical surface as parcel numbers (from 0): `values[rotations]` are spins of any axis or map."""
        return read_table(self.folder / "surrogates" / "rotations.csv.gz")[0].astype(int) - 1

    def noise(self, name):
        """Correlation of people's maps between parcels, for instance "abide1_reho". For a t-map it is the noise covariance."""
        file = self.folder / "noise" / f"{name}.csv.gz"
        if not file.is_file():
            raise ValueError(f"no noise named {name!r}; there are {', '.join(self.names())}")
        return read_table(file)[0]

    def names(self):
        return sorted(f.name[: -len(".csv.gz")] for f in (self.folder / "noise").glob("*.csv.gz"))
