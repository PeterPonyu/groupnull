"""Two other ways to bring the noise of people into a spatial test. Both are worse than the corrected test and are here for comparison.

fitted null      The map is modelled as a smooth field plus noise with the covariance of the people. The field is fitted by maximum
                 likelihood, and the null correlations come from maps simulated from the sum.
standard error   The sampling variance of the observed correlation is added to the surrogate correlations.

  python reproduce/other_forms.py                 100 people, no true map, 20 studies for each of seven measures of ABIDE-I
"""

import numpy as np
from cortex import ABIDE, TRUE_MAPS, Cortex, People, program, show
from noise import noise_of_people
from scipy.linalg import LinAlgError, cholesky, solve_triangular
from scipy.optimize import minimize

import groupnull
from groupnull.calibrated import RANGES, SMOOTHNESS, matern


def standard_error(y, noise, axis, surrogates, rng):
    """Lambda and p if the sampling variance of r, as far as it exceeds that of a surrogate, takes the place of the missing variance.

    axis and surrogates are ranks; noise as in `groupnull.corrected_test`.
    """
    c = noise if noise.shape[0] == noise.shape[1] else noise.T @ noise
    y = y - y.mean()
    length, axes = np.linalg.norm(y), np.vstack([axis, surrogates])
    u, r, projected = y / length, axes @ groupnull.ranked(y), axes @ c
    variance = ((projected * axes).sum(1) - 2 * r * (projected @ u) + r**2 * (u @ c @ u)) / length**2 / np.maximum(1 - r**2, 0.05)
    added, null = max(0.0, variance[0] - variance[1:].mean()), r[1:]
    p = (1 + (np.abs(null + np.sqrt(added) * rng.standard_normal(len(null))) >= abs(r[0])).sum()) / (1 + len(null))
    return 1 + added / (null**2).mean(), float(p)


class FittedNull:
    """p-value of the correlation with the axis among maps simulated from a fitted smooth field plus noise with a known covariance."""

    def __init__(self, cortex):
        self.axis, self.distance = cortex.a, cortex.distance
        self.kernels = {s: np.array([matern(cortex.distance, s, r) for r in RANGES]) for s in SMOOTHNESS}

    def fit(self, y, noise):
        """Variance and kind of the most likely smooth field, given the covariance of the noise."""
        y = y - y.mean()
        size, own, one = len(y), y @ y / len(y), np.eye(len(y))
        base = noise + 10 * own + 1e-3 * own * one  # the constant stands for the unknown mean of the map
        first, step = np.log(RANGES[0]), np.log(RANGES[1] / RANGES[0])

        def loss(covariance):
            try:
                root = cholesky(covariance, lower=True)
            except LinAlgError:
                return 1e12
            w = solve_triangular(root, y, lower=True)
            return np.log(np.diag(root)).sum() + 0.5 * w @ w

        def trial(q, kernels):
            variance, place, white = np.exp(q[0]), (q[1] - first) / step, 1 / (1 + np.exp(-q[2]))
            if not 0 <= place <= len(RANGES) - 1 or not 1e-6 * own <= variance <= 1e3 * own or abs(q[2]) > 9:
                return 1e12
            k = min(int(place), len(RANGES) - 2)  # between two ranges of the grid the kernels are mixed
            smooth = (1 - place + k) * kernels[k] + (place - k) * kernels[k + 1]
            return loss(variance * (1 - white) * smooth + variance * white * one + base)

        best, variance, field = loss(base), 0.0, groupnull.Field(1.5, 18.0, 0.1)  # no field at all
        start = np.array([np.log(max(own - np.trace(noise) / size, 0.1 * own)), np.log(18), -2])
        simplex = start + np.array([[0, 0, 0], [0.8, 0, 0], [0, 0.55, 0], [0, 0, 1.5]])
        for smoothness, kernels in self.kernels.items():
            found = minimize(trial, start, args=(kernels,), method="Nelder-Mead", options={"maxfev": 80, "xatol": 0.05, "fatol": 0.03, "initial_simplex": simplex})
            if found.fun < best:
                best, variance = found.fun, float(np.exp(found.x[0]))
                field = groupnull.Field(smoothness, float(np.exp(found.x[1])), float(1 / (1 + np.exp(-found.x[2]))))
        return variance, field

    def __call__(self, y, noise, rng, maps=1000):
        variance, field = self.fit(y, noise)
        size, c = len(y), variance * field.covariance(self.distance) + noise
        null = groupnull.ranked(rng.standard_normal((maps, size)) @ np.linalg.cholesky(c + 1e-6 * np.trace(c) / size * np.eye(size)).T) @ self.axis
        return float((1 + (np.abs(null) >= abs(groupnull.ranked(y) @ self.axis)).sum()) / (1 + maps))


def main():
    parser = program(__doc__, studies=20, people=100, seed=0)
    parser.add_argument("--true-map", nargs="+", default=["none"], choices=list(TRUE_MAPS), help="default: none")
    a = parser.parse_args()
    cortex, rows = Cortex(a.data), []
    fitted, null = FittedNull(cortex), cortex.m["variogram"]
    for s, source in enumerate(ABIDE):
        people = People(covariance=cortex.noise(source))
        for t, true_map in enumerate(a.true_map):
            found = {}
            for i in range(a.studies):
                rng = np.random.default_rng([a.seed, s, t, i])
                y, noise, df = groupnull.group_map(people.draw(a.people, rng))
                y = y + cortex.true_map(true_map, rng)
                p = {"fitted null": fitted(y, noise_of_people(noise, cortex)[0], rng), "standard error": standard_error(y, noise, cortex.a, null, rng)[1]}
                p |= {"corrected": cortex.test["variogram"](y, noise, df, rng=rng).p}
                for k, v in p.items():
                    found.setdefault(k, []).append(v <= 0.05)
            rows.append({"source": source, "true map": true_map, **{k: 100 * float(np.mean(v)) for k, v in found.items()}})
    rows.append({"source": "mean", **{k: float(np.mean([r[k] for r in rows if k in r])) for k in rows[0] if k not in ("source", "true map")}})
    show(rows, a.out)


if __name__ == "__main__":
    main()
