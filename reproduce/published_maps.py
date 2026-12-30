"""78 published maps against the axis, tested without the people behind them: 57 maps of the resting brain and 21 of disorders.

The maps of the resting brain are t- and z-maps from NeuroVault, averaged in 400 parcels. The noise of such an average has the
variance that neurovault_maps.py reads from the map. The maps of disorders are standardized differences of cortical thickness from the
ENIGMA Toolbox in 68 regions; the numbers of patients and controls give the size of their noise. The correlation of the noise between
regions is borrowed: noise/ and published/noise68_* in the folder maps_and_noise.

  python reproduce/published_maps.py
"""

import csv
import warnings

import numpy as np
from cortex import KINDS, Cortex, program, show

import groupnull


def index(file):
    with open(file, newline="") as f:
        return list(csv.DictReader(f))


def one_map(tests, y, noise):
    with warnings.catch_warnings():  # borrowed noise can be larger than the map itself; the test is then strict
        warnings.simplefilter("ignore")
        results = {k: tests[k](y, noise) for k in KINDS}
    row = {"correlation": results["variogram"].rho, "lambda": results["variogram"].lam}
    for k, r in results.items():
        row |= {k: r.p_usual, f"{k} corrected": r.p}
    return row


def resting(cortex):
    """The 57 maps of the resting brain. The lender is the cohort whose noise is largest along the axis among those that have the measure."""
    folder, rows = cortex.folder / "published", []
    for m in index(folder / "resting_index.csv"):
        y = groupnull.read_map(folder / "resting_maps.csv", m["name"])
        noise = float(m["noise_variance"]) * cortex.noise(m["lender"])
        rows.append({"map": m["name"], "study": m["study"], "people": m["people"], "measure": m["measure"], "contrast": m["contrast"]} | one_map(cortex.test, y, noise))
    return rows


def disorders(folder, times=1.0, lender=None):
    """The 21 maps of disorders. times multiplies the variance of the noise, as if the differences varied from site to site."""
    folder, rows = folder / "published", []
    axis = groupnull.read_map(folder / "regions.csv", "axis")
    tests = {k: groupnull.CorrectedTest(axis, groupnull.read_table(folder / f"surrogates68_{k}.csv.gz")[0], ties="average") for k in KINDS}
    for m in index(folder / "disorder_index.csv"):
        d = groupnull.read_map(folder / "disorder_maps.csv", m["name"])
        patients, controls = (groupnull.read_map(folder / "disorder_people.csv", f"{m['name']}_{k}") for k in ("patients", "controls"))
        correlation = groupnull.read_table(folder / f"noise68_{lender or m['lender']}.csv.gz")[0]
        noise = times * groupnull.difference_noise(d, patients, controls, correlation)
        rows.append({"map": m["name"], "people": m["people"], "patients": m["patients"], "controls": m["controls"]} | one_map(tests, d, noise))
    return rows


def count(rows):
    """Maps with p up to 0.05, before and after the correction."""
    return {k: (sum(r[k] <= 0.05 for r in rows), sum(r[f"{k} corrected"] <= 0.05 for r in rows)) for k in KINDS}


def main():
    a = program(__doc__).parse_args()
    cortex = Cortex(a.data)
    both = []
    for title, rows in (("Resting brain", resting(cortex)), ("Disorders", disorders(cortex.folder))):
        print(f"\n{title}: {len(rows)} maps, median lambda {np.median([r['lambda'] for r in rows]):.1f}")
        show(rows)
        print("p up to 0.05, usual and corrected:", ", ".join(f"{k} {u} and {c}" for k, (u, c) in count(rows).items()))
        both += [{"collection": title} | r for r in rows]
    show(both, a.out, quiet=True)


if __name__ == "__main__":
    main()
