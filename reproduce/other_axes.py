"""Is the failure tied to one axis or to 400 parcels? Ten other maps of the cortex in its place, and the axis over larger parcels.

The ten maps are those from which the axis was built. Take the file brainmaps_schaefer.csv from the repository of the axis (GitHub,
PennLINC/S-A_ArchetypalAxis); its rows are the 400 parcels in the same order as here.

  python reproduce/other_axes.py                                       the axis itself, over 400, 200 and 100 parcels (a minute)
  python reproduce/other_axes.py --reference brainmaps_schaefer.csv    and the ten other maps (four minutes; the study has --maps 2000)
"""

import csv

import numpy as np
from cortex import RESTING, Cortex, group_maps, program, show, test_many
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import groupnull

SIZES = {"none": 0, "weak": 1, "strong": 9}  # variance of the true map over that of the noise


def one_condition(axis, null, noise, roots, size, maps, rng):
    """Simulated maps against an axis: % significant in the usual and in the corrected test, and the median lambda."""
    usual, corrected, lam = test_many(axis, null, group_maps(noise, roots, size, maps, rng), noise, rng)
    return {"usual": 100 * float((usual <= 0.05).mean()), "corrected": 100 * float((corrected <= 0.05).mean()), "lambda": float(np.median(lam))}


def all_conditions(axis, null, covariances, roots, maps, rng):
    """{(measure, true map): outcome}"""
    return {(name, true_map): one_condition(axis, null, c, roots, size, maps, rng) for name, c in covariances.items() for true_map, size in SIZES.items()}


def larger_parcels(cortex, count):
    """Weights (count x 400) that average neighbouring parcels within each hemisphere, and the mean distances between the new parcels."""
    d = cortex.distance.copy()
    left = cortex.coordinates[:, 0] < 0
    d[left[:, None] != left] = 1000  # no parcel crosses the midline
    group = fcluster(linkage(squareform(d, checks=False), "average"), count, "maxclust")
    weights = np.array([(group == j) / (group == j).sum() for j in np.unique(group)])
    distance = weights @ cortex.distance @ weights.T
    np.fill_diagonal(distance, 0)
    return weights, (distance + distance.T) / 2


def coarse(cortex, count, covariances):
    """The axis, its distances, the noise and the roots of the smooth fields over fewer parcels."""
    w, distance = larger_parcels(cortex, count)
    noise = {k: w @ c @ w.T for k, c in covariances.items()}
    noise = {k: c / np.sqrt(np.outer(np.diag(c), np.diag(c))) for k, c in noise.items()}  # a t-map has noise variance one in every parcel
    fields = [w @ r @ r.T @ w.T for r in cortex.roots]
    return w @ cortex.a, distance, noise, [np.linalg.cholesky(f / np.diag(f).mean()) for f in fields]


def main():
    parser = program(__doc__, maps=500, seed=0)
    parser.add_argument("--reference", help="brainmaps_schaefer.csv")
    a = parser.parse_args()
    cortex = Cortex(a.data)
    covariances = {s: cortex.noise(s) for s in RESTING}
    tasks = [("S-A axis", cortex.axis, cortex.distance, covariances, cortex.roots)]
    tasks += [("S-A axis", *coarse(cortex, n, covariances)) for n in (200, 100)]
    if a.reference:
        with open(a.reference, newline="") as f:
            header, *lines = csv.reader(f)
        tasks += [(name, x, cortex.distance, covariances, cortex.roots) for name, x in zip(header, np.array(lines, dtype=float).T)]
    rows, every = [], []
    for j, (name, values, distance, noise, roots) in enumerate(tasks):
        axis, full = groupnull.ranked(values), len(values) == len(cortex.axis)
        null = {"variogram": groupnull.variogram_surrogates(axis, distance, seed=a.seed)} | ({"spin": np.asarray(values)[cortex.rotations()]} if full else {})
        for i, (test, m) in enumerate(null.items()):
            found = all_conditions(axis, groupnull.ranked(m), noise, roots, a.maps, np.random.default_rng([a.seed, j, i]))
            one = {"axis": name, "parcels": len(values), "test": test}
            every += [{**one, "source": s, "true map": t, **v} for (s, t), v in found.items()]
            for t in SIZES:
                v = [q for (_, k), q in found.items() if k == t]
                rows.append({**one, "true map": t, "usual": np.mean([q["usual"] for q in v]), "corrected": np.mean([q["corrected"] for q in v]), "corrected, largest": max(q["corrected"] for q in v)})
    show(rows)
    if a.out:
        show(every, a.out, quiet=True)
    v = [q for q in every if q["test"] == "variogram" and q["parcels"] == len(cortex.axis)]
    x, y = (np.array(q) for q in zip(*((100 * groupnull.false_alarm_rate(q["lambda"]), q["usual"]) for q in v)))
    print(f"\nRate of the usual variogram test predicted from lambda, {len(v)} conditions: correlation {np.corrcoef(x, y)[0, 1]:.2f}, mean error {np.abs(x - y).mean():.1f} points")


if __name__ == "__main__":
    main()
