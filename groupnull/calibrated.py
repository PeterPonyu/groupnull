"""A calibrated spatial null test: the map is ranked among maps that were simulated from a smooth field fitted to it.

Spatial null tests are not exact for smooth maps. This test simulates maps without any alignment from a random field that is as
smooth as the map, applies the usual test to all of them, and reports the rank of the map. Like every test that sees only the
map, it does not know the noise of the people; correct its p-value with `groupnull.correct_p` and the lambda of `corrected_test`.
"""

from dataclasses import dataclass

import numpy as np

from .correction import SIDES, ranked

SMOOTHNESS = (0.5, 1.5, 2.5)
RANGES = np.exp(np.linspace(np.log(3), np.log(150), 45))  # mm
WHITE = np.r_[0.001, 0.003, 0.01, 0.02, 0.035, 0.05, 0.075, np.arange(0.1, 0.301, 0.05), np.arange(0.4, 0.901, 0.1)]


def matern(distance, smoothness, length):
    """Correlation of a Matern field at these distances; smoothness 0.5, 1.5 or 2.5, length in the units of the distances."""
    d = np.sqrt(2 * smoothness) * np.asarray(distance, dtype=float) / length
    return np.exp(-d) * {0.5: 1.0, 1.5: 1 + d, 2.5: 1 + d + d**2 / 3}[smoothness]


@dataclass(frozen=True)
class Field:
    """A smooth random field with a share of white noise, variance one."""

    smoothness: float
    length: float
    white: float

    def covariance(self, distance):
        return (1 - self.white) * matern(distance, self.smoothness, self.length) + self.white * np.eye(len(distance))

    def draw(self, distance, n, rng):
        """n maps (rows)."""
        root = np.linalg.cholesky(self.covariance(distance) + 1e-5 * np.eye(len(distance)))
        return rng.standard_normal((n, len(distance))) @ root.T


class CalibratedTest:
    """Prepare the test for one axis and one set of surrogates, then call it with a map to get the p-value.

    axis, surrogates   as in `corrected_test`
    distance           distances between parcels in mm (parcels x parcels)
    maps               number of simulated maps
    alternative        "two-sided", "less" or "greater"

    The preparation takes a few seconds for 400 parcels. `fit` returns the field that fits a map best (maximum likelihood).
    """

    def __init__(self, axis, surrogates, distance, maps=2000, seed=0, alternative="two-sided"):
        if alternative not in SIDES:
            raise ValueError(f"alternative must be one of {SIDES}")
        self.axis, self.surrogates, self.distance = ranked(axis), ranked(surrogates), np.asarray(distance, dtype=float)
        self.maps, self.seed, self.alternative = maps, seed, alternative
        self.kernels = [(s, float(r)) for s in SMOOTHNESS for r in RANGES]
        values, vectors = zip(*(np.linalg.eigh(matern(self.distance, *k)) for k in self.kernels))
        variance = np.maximum((1 - WHITE)[:, None] * np.array(values)[:, None] + WHITE[:, None], 1e-9)  # kernels x shares x parcels
        self.vectors, self.precision, self.size = np.array(vectors), 1 / variance, np.log(variance).sum(-1)
        self.reference = {}

    def fit(self, y):
        """Field with the highest likelihood on a grid of smoothness, range and share of white noise. For several maps (rows): a list."""
        z = np.atleast_2d(np.asarray(y, dtype=float))
        z = (z - z.mean(1, keepdims=True)) / z.std(1, ddof=1, keepdims=True)
        loss = [size + (z @ vectors) ** 2 @ precision.T for size, vectors, precision in zip(self.size, self.vectors, self.precision)]
        best = np.stack(loss, axis=1).reshape(len(z), -1).argmin(1)
        fields = [Field(*self.kernels[j // len(WHITE)], float(WHITE[j % len(WHITE)])) for j in best]
        return fields if np.ndim(y) == 2 else fields[0]

    def __call__(self, y):
        """p-value of the map: its rank among maps simulated from the fitted field. For several maps (rows): an array."""
        maps, p = np.atleast_2d(np.asarray(y, dtype=float)), []
        for field, (h, s) in zip(self.fit(maps), self.strength(maps).T):
            if field not in self.reference:
                rng = np.random.default_rng([self.seed, *(int(1000 * v) for v in (field.smoothness, field.length, field.white))])
                parts = [min(2000, self.maps - k) for k in range(0, self.maps, 2000)]
                self.reference[field] = np.hstack([self.strength(field.draw(self.distance, n, rng)) for n in parts])
            hits, z = self.reference[field]
            p.append(float((1 + ((hits < h) | ((hits == h) & (z >= s))).sum()) / (1 + self.maps)))
        return np.array(p) if np.ndim(y) == 2 else p[0]

    def strength(self, maps):
        """For each map, how many surrogates correlate at least as strongly as the axis, and its distance from their mean in SD."""
        r = ranked(maps)
        rho, null = r @ self.axis, r @ self.surrogates.T
        if self.alternative == "less":
            rho, null = -rho, -null
        elif self.alternative == "two-sided":
            rho, null = np.abs(rho), np.abs(null)
        return np.array([(null >= rho[:, None]).sum(1), (rho - null.mean(1)) / null.std(1)])
