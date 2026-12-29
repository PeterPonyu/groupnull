"""Studies in which nothing follows the axis, tested with the usual and with the corrected spatial null test.

The cortex, the axis and the people are simulated, so the example needs no data. People differ in smooth patterns, and three
times as much along the axis as along a surrogate of it. Real resting-state maps are like this (2 to 5 times).

  python examples/simulated_study.py
  python examples/simulated_study.py --save my_study    also writes the files of the first study, as a pattern for your own
"""

import argparse
from pathlib import Path

import numpy as np

import groupnull

SMOOTH = groupnull.Field(smoothness=1.5, length=20, white=0.1)  # how maps vary over the cortex; length in mm


def simulated_cortex(parcels=200, seed=1):
    """Distances between the parcels of two half spheres (mm), a smooth axis, and 1,000 surrogate axes."""
    k = np.arange(parcels // 2) + 0.5
    height, angle = 1 - 4 * k / parcels, np.pi * (1 + 5**0.5) * k
    ring = np.sqrt(1 - height**2)
    x, y, z = 40 * np.abs(ring * np.cos(angle)) + 5, 80 * ring * np.sin(angle), 50 * height
    distance = groupnull.distances(np.vstack([np.c_[-x, y, z], np.c_[x, y, z]]))
    axis = SMOOTH.draw(distance, 1, np.random.default_rng(seed))[0]
    return distance, axis, groupnull.variogram_surrogates(axis, distance, n=1000)


def simulated_people(people, excess, distance, axis, surrogates, rng):
    """One map per person: smooth noise, `excess` times as strong along the axis as along a surrogate on average."""
    a, m = (groupnull.unit(v) for v in (axis, surrogates))
    covariance = SMOOTH.covariance(distance)
    extra = excess * ((m @ covariance) * m).sum(1).mean() - a @ covariance @ a
    maps = SMOOTH.draw(distance, people, rng)
    return maps + np.outer(rng.standard_normal(people) * np.sqrt(max(extra, 0)), a)


def save(folder, maps, axis, surrogates):
    """people.csv: a row per person; axis.csv: a value per parcel; surrogates.csv.gz: a row per surrogate axis."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "people.csv", maps, fmt="%.6f", delimiter=",")
    np.savetxt(folder / "axis.csv", axis, fmt="%.6f")
    np.savetxt(folder / "surrogates.csv.gz", surrogates, fmt="%.6f", delimiter=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--save", type=Path, metavar="FOLDER", help="write the maps of the people, the axis and the surrogate axes of the first study to this folder")
    folder = parser.parse_args().save

    distance, axis, surrogates = simulated_cortex()
    test, rng, results, shown = groupnull.CorrectedTest(axis, surrogates), np.random.default_rng(2), [], None
    for _ in range(500):
        maps = simulated_people(50, 3, distance, axis, surrogates, rng)
        t_map, noise, df = groupnull.group_map(maps)
        results.append(test(t_map, noise, df))
        if shown is None and results[-1].p_usual < 0.05:
            shown = results[-1], maps

    print("One of 500 studies in which nothing follows the axis:")
    print(shown[0])
    if folder:
        save(folder, shown[1], axis, surrogates)
    print()
    usual, corrected = np.mean([r.p_usual <= 0.05 for r in results]), np.mean([r.p <= 0.05 for r in results])
    print(f"All 500: the usual test calls {usual:.0%} significant, the corrected test {corrected:.0%}.")
