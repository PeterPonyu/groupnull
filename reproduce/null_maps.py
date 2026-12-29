"""Surrogates of the map instead of the axis.

Variogram surrogates of a map fail like those of the axis if they fit its variogram. With the coarse smoothing neighbourhoods that
are the common default they are too smooth, and hide the problem.

  python reproduce/null_maps.py                    5 maps per source (about 3 minutes; the study has 150)
"""

import numpy as np
from cortex import RESTING, Cortex, program, show

import groupnull
from groupnull.surrogates import Variogram

NEIGHBOURS = {"coarse": np.linspace(40, 280, 13).astype(int), "fine": np.array([3, 4, 6, 8, 10, 13, 17, 22, 30, 40, 80, 160, 280])}  # parcels


def one_map(cortex, variogram, y, rng, n=200):
    """p-value and spread of the null correlations for one map: axis randomised, map randomised with coarse and with fine smoothing."""
    r, scale = groupnull.ranked(y), np.sqrt(len(y))
    null, curve = {"axis randomised": cortex.m["variogram"] @ r}, {"map": variogram(scale * groupnull.unit(y))}
    for k, sizes in NEIGHBOURS.items():
        m = groupnull.variogram_surrogates(y, cortex.distance, n=n, seed=rng, neighbours=sizes, exact_values=False)
        null[k], curve[k] = groupnull.ranked(m) @ cortex.a, variogram(scale * groupnull.unit(m)).mean(0)
    rho = abs(r @ cortex.a)
    return {k: ((1 + (np.abs(v) >= rho).sum()) / (1 + len(v)), v.std()) for k, v in null.items()}, curve


def main():
    a = program(__doc__, maps=5, seed=0).parse_args()
    cortex, rng, rows, curves = Cortex(a.data), np.random.default_rng(a.seed), [], []
    variogram = Variogram(cortex.distance)
    for source in [*RESTING, "smooth maps without noise of people"]:
        root = np.linalg.cholesky(cortex.noise(source)) if source in RESTING else None
        done = [one_map(cortex, variogram, (cortex.roots[rng.integers(2)] if root is None else root) @ rng.standard_normal(len(cortex.a)), rng) for _ in range(a.maps)]
        row = {"maps": source}
        for k in done[0][0]:
            row[f"{k}, % significant"] = 100 * float(np.mean([p[k][0] <= 0.05 for p, _ in done]))
            row[f"{k}, spread"] = float(np.mean([p[k][1] for p, _ in done]))
        rows.append(row)
        curves += [c for _, c in done] if source in RESTING else []
    show(rows, a.out)
    print("\nVariogram of the noise maps and of their surrogates")
    show([{"distance (mm)": float(h), **{k: float(np.mean([c[k][i] for c in curves])) for k in curves[0]}} for i, h in enumerate(variogram.lags)])


if __name__ == "__main__":
    main()
