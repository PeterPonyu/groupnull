"""How cortical thickness differs between people in the 68 regions of the published maps of disorders, from the tables of FreeSurfer.

Get these files first:
  - from the Preprocessed Connectomes Project, ABIDE-I, FreeSurfer 5.1: stats/lh.aparc.stats and stats/rh.aparc.stats of every person,
    stored in one folder as NAME_lh.txt and NAME_rh.txt, where NAME is the FILE_ID of the person
  - the table Phenotypic_V1_0b_preprocessed1.csv of the same project

  python reproduce/thickness_noise.py --tables FOLDER --phenotypes Phenotypic_V1_0b_preprocessed1.csv

Site and a linear and quadratic effect of age are removed. It prints the numbers of people and compares the correlation matrices with
published/noise68_abide1_*.csv.gz in the folder maps_and_noise.
"""

import csv
from pathlib import Path

import numpy as np
from cortex import program, show
from published_maps import index

import groupnull


def thickness(file, regions, side):
    """Mean thickness of the regions in a table of FreeSurfer (column ThickAvg)."""
    out = np.full(len(regions), np.nan)
    for line in file.read_text().splitlines():
        cells = line.split()
        if cells and line[0] != "#" and f"{side}_{cells[0]}" in regions:
            out[regions.index(f"{side}_{cells[0]}")] = float(cells[4])
    return out


def correlation(maps, site, age):
    """Correlation between regions over people, without site and age; sites with fewer than five people are left out."""
    keep = np.isin(site, [s for s in np.unique(site) if (site == s).sum() >= 5])
    maps, site, age = maps[keep], site[keep], age[keep]
    age = (age - age.mean()) / age.std()
    design = np.column_stack([site == s for s in np.unique(site)] + [age, age**2]).astype(float)
    return np.corrcoef((maps - design @ np.linalg.lstsq(design, maps, rcond=None)[0]).T), len(maps)


def main():
    parser = program(__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--phenotypes", type=Path, required=True)
    a = parser.parse_args()
    regions = [r["region"] for r in index(a.data / "published" / "regions.csv")]
    maps, site, age = [], [], []
    with open(a.phenotypes, newline="") as f:
        for r in csv.DictReader(f):
            files = [a.tables / f"{r['FILE_ID']}_{h}.txt" for h in ("lh", "rh")]
            if all(p.exists() for p in files):
                left, right = (thickness(p, regions, s) for p, s in zip(files, "LR"))
                maps.append(np.where(np.isnan(left), right, left))
                site.append(r["FILE_ID"].rsplit("_", 1)[0])
                age.append(float(r["AGE_AT_SCAN"] or "nan"))
    maps, site, age = np.array(maps), np.array(site), np.array(age)
    good = np.isfinite(maps).all(1) & (maps > 1).all(1) & np.isfinite(age)
    mean = maps.mean(1)
    middle = np.median(mean[good])
    good &= np.abs(mean - middle) <= 4 * 1.4826 * np.median(np.abs(mean[good] - middle))  # within four robust standard deviations
    rows = []
    for name, who in (("abide1_all", good), ("abide1_under_18", good & (age < 18)), ("abide1_18_and_older", good & (age >= 18))):
        c, people = correlation(maps[who], site[who], age[who])
        stored = groupnull.read_table(a.data / "published" / f"noise68_{name}.csv.gz")[0]
        rows.append({"name": name, "people": people, "largest difference from the deposited matrix": float(np.abs(c - stored).max())})
    show(rows, a.out)


if __name__ == "__main__":
    main()
