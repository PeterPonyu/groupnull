"""Does a group brain map follow a reference axis? A spatial null test that also counts the noise of the people.

A group map is a true map plus noise of the people who were measured. A spatial null test compares the map's correlation with
the axis to its correlations with surrogate axes. This covers one accident: a smooth true map may lie along the axis by chance.
It misses the other one: people may differ more along the real axis than along a surrogate. The corrected test adds this missing
variance. It needs the map, the axis, surrogate axes from any toolbox, and the covariance of the noise between parcels.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import stats

SIDES = ("two-sided", "less", "greater")


@dataclass(frozen=True)
class Result:
    """Outcome of the corrected test. Print it for a short summary."""

    rho: float  # rank correlation of the map with the axis
    lam: float  # variance of rho when nothing is aligned, divided by the variance that the surrogates assume
    p: float  # p-value of the corrected test
    p_usual: float  # p-value of the usual spatial null test
    noise_share: float  # share of the map's variance that is noise of people
    excess: float  # noise along the axis, divided by the mean noise along a surrogate
    parcels: int
    surrogates: int
    alternative: str

    def __str__(self):
        lines = (
            ("correlation with the axis", f"{self.rho:.2f}"),
            ("p, usual spatial null test", f"{self.p_usual:.3f}"),
            ("noise of people", f"{self.noise_share:.0%} of the map, {self.excess:.1f} times as strong along the axis as along a surrogate"),
            ("lambda", f"{self.lam:.2f}"),
            ("p, corrected", f"{self.p:.3f}"),
        )
        rate = false_alarm_rate(self.lam)
        note = f"Of maps like this one that have nothing to do with the axis, the usual test calls {rate:.0%} significant at p < 0.05."
        return "\n".join(f"{name:<28}{value}" for name, value in lines) + "\n" + note


class CorrectedTest:
    """The corrected test for one axis and one set of surrogates. Prepare it once, then call it with every map.

    axis         the reference axis, one value per parcel
    surrogates   surrogate axes from any spatial null, surrogates x parcels or its transpose. If the map varies slowly over the
                 cortex (a range of about 30 mm or more), use Moran surrogates or a `CalibratedTest`: a very smooth true map
                 varies less along the surrogates than along the real axis, and the correction does not remove this error. For a
                 range of 15, 30 and 50 mm the corrected test errs in 4, 4 and 4% of the maps with Moran surrogates, in 4, 5
                 and 6% with variogram surrogates, and in 5, 8 and 11% with rotated axes (spin test).
    alternative  "two-sided", "less" (negative correlation) or "greater"
    ties         "order": equal values are ranked in the order in which NumPy sorts them, as in the simulations of the study.
                 "average": they share their mean rank. Use this if many parcels have the same value, as in a thresholded map.
    """

    def __init__(self, axis, surrogates, alternative="two-sided", ties="order"):
        if alternative not in SIDES:
            raise ValueError(f"alternative must be one of {SIDES}")
        self.alternative, self.ties = alternative, ties
        self.axis = np.asarray(axis, dtype=float).ravel()
        self.surrogates = np.atleast_2d(np.asarray(surrogates, dtype=float))
        n = len(self.axis)
        if self.surrogates.shape[1] != n and self.surrogates.shape[0] == n:
            self.surrogates = self.surrogates.T
        if self.surrogates.shape[1] != n:
            raise ValueError(f"the axis has {n} parcels, but the surrogates are {' x '.join(map(str, self.surrogates.shape))}")
        self.complete = np.isfinite(self.axis) & np.isfinite(self.surrogates).all(0)
        self._warn_of_ties(self.axis[self.complete], "axis")
        self.ranks = self._ranks(self.complete)

    def __call__(self, y, noise, df=None, rng=None):
        """Test a map. The arguments are those of `corrected_test`; the outcome is a `Result`."""
        y, noise = np.asarray(y, dtype=float).ravel(), np.atleast_2d(np.asarray(noise, dtype=float))
        n = len(self.axis)
        if len(y) != n or noise.shape[1] != n:
            raise ValueError(f"the axis has {n} parcels, the map {len(y)}, and the noise is {noise.shape[0]} x {noise.shape[1]}")
        square = noise.shape[0] == n and (np.array_equal(noise, noise.T) or np.allclose(noise, noise.T, equal_nan=True))  # a covariance
        keep = self.complete & np.isfinite(y) & np.isfinite(noise.diagonal() if square else noise.sum(0))
        if keep.sum() < 10 or np.ptp(y[keep]) == 0:
            raise ValueError(f"the map is constant or has a value in only {keep.sum()} parcels that the other inputs cover")
        if not keep.all():
            y, noise = y[keep], noise[np.ix_(keep, keep)] if square else noise[:, keep]
        self._warn_of_ties(y, "map")
        ranks = self.ranks if (keep == self.complete).all() else self._ranks(keep)
        a, m = ranks["axis"], ranks["surrogates"]

        size, r = ((y - y.mean()) ** 2).sum(), ranked(y, self.ties)
        rho, null = float(a @ r), m @ r
        known = (null**2).mean()  # the variance that the spatial null assumes
        if "products" not in ranks and (square or len(y) < len(m)):
            ranks["products"] = m.T @ m / len(m)  # the mean of m' C m over the surrogates m is the sum of C times this matrix
        if square:
            real, random = a @ noise @ a, (noise * ranks["products"]).sum()
            total = np.trace(noise) - noise.sum() / len(y)
        else:
            real = ((noise @ a) ** 2).sum()
            random = ((noise @ ranks["products"]) * noise).sum() if "products" in ranks else ((noise @ m.T) ** 2).sum(0).mean()
            total = ((noise - noise.mean(1, keepdims=True)) ** 2).sum()
        real, random, share = real / size, random / size, total / size  # noise along the axis, along a surrogate, in all
        needed = max(known, real, known + real - random)  # the variance when nothing is aligned
        if share > 2 and _chance_of_so_small_a_map(noise, square, share) < 1e-4:
            warnings.warn(
                f"The noise is {share:.0f} times as large as the map, which is hardly chance. Both must have the same units: a t-map goes "
                "with the correlation of the residuals, an average with the covariance of people divided by their number. And the maps "
                "of all people must have the same scale.",
                stacklevel=2,
            )
        return Result(
            rho=rho,
            lam=float(needed / known),
            p=_p_value(rho, null, np.sqrt(needed - known), df, self.alternative, rng),
            p_usual=_p_value(rho, null, 0.0, df, self.alternative),
            noise_share=float(share),
            excess=float(real / random),
            parcels=len(y),
            surrogates=len(null),
            alternative=self.alternative,
        )

    def _ranks(self, keep):
        return {"axis": ranked(self.axis[keep], self.ties), "surrogates": ranked(self.surrogates[:, keep], self.ties)}

    def _warn_of_ties(self, x, name):
        largest = np.unique(x, return_counts=True)[1].max(initial=0)
        if self.ties == "order" and largest > 0.1 * len(x):
            warnings.warn(f'{largest} parcels of the {name} have the same value. Give them the same rank with ties="average".', stacklevel=3)


def corrected_test(y, axis, surrogates, noise, df=None, alternative="two-sided", rng=None, ties="order"):
    """Test the rank correlation of a group map with a reference axis.

    y            the group map, one value per parcel
    axis         the reference axis, one value per parcel
    surrogates   surrogate axes from any spatial null (variogram, Moran, spin, ...), surrogates x parcels or its transpose;
                 `CorrectedTest` says how they differ
    noise        covariance of the noise in y between parcels (parcels x parcels), in the units of y: for a t-map the correlation
                 of the residuals, for an average the covariance of people divided by their number, for anything else the
                 covariance of bootstrap maps. Or the scaled residual maps (people x parcels) that `group_map` returns, whose
                 cross-product is this covariance; that form also suits maps with thousands of vertices.
    df           degrees of freedom of the covariance; None if it was borrowed or comes from a bootstrap
    alternative  "two-sided", "less" (negative correlation) or "greater"
    rng          None: the p-value is averaged over the added noise and is the same at every call.
                 A NumPy random generator: one random draw per surrogate, as in the simulations of the study.
    ties         "order" or "average", see `CorrectedTest`

    Parcels with a missing value are left out. Returns a `Result`. To test many maps, prepare a `CorrectedTest`.
    """
    return CorrectedTest(axis, surrogates, alternative, ties)(y, noise, df, rng)


def group_map(maps, design=None, contrast=None, statistic="t"):
    """Group map of a linear model in every parcel, with its noise.

    maps       one map per person, people x parcels
    design     regressors, people x regressors, with a column of ones or one column per site (default: a column of ones)
    contrast   weight of each regressor (default: the first one alone)
    statistic  "t" for the t-map, "effect" for the average or the regression weight itself

    Returns the map, its scaled residual maps (people x parcels; their cross-product is the covariance of the noise), and the
    degrees of freedom: the three things that `corrected_test` takes as y, noise and df.
    """
    maps = np.asarray(maps, dtype=float)
    design = np.ones((len(maps), 1)) if design is None else np.asarray(design, dtype=float)
    contrast = np.eye(design.shape[1])[0] if contrast is None else np.asarray(contrast, dtype=float)
    if len(design) != len(maps) or len(contrast) != design.shape[1]:
        raise ValueError("design needs one row per person, contrast one weight per column of the design")
    inverse = np.linalg.pinv(design)
    if not np.allclose(contrast @ inverse @ design, contrast, atol=1e-6):
        raise ValueError("the design cannot separate this contrast from the other regressors")
    residuals = maps - design @ (inverse @ maps)
    df = len(maps) - int(np.linalg.matrix_rank(design))
    if df < 1:
        raise ValueError("more regressors than people")
    effect = contrast @ inverse @ maps
    scaled = np.linalg.norm(contrast @ inverse) * residuals / np.sqrt(df)
    if statistic == "effect":
        return effect, scaled, df
    if statistic == "t":
        error = np.sqrt((scaled**2).sum(0))  # standard error in every parcel
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(error > 0, effect / error, np.nan), np.where(error > 0, scaled / error, np.nan), df
    raise ValueError('statistic must be "t" or "effect"')


def correct_p(p, lam, alternative="two-sided"):
    """Correct the p-value of another calibrated spatial test for a given lambda."""
    p, lam = np.asarray(p, dtype=float), np.asarray(lam, dtype=float)
    if alternative == "two-sided":
        return 2 * stats.norm.cdf(stats.norm.ppf(p / 2) / np.sqrt(lam))
    return stats.norm.cdf(stats.norm.ppf(p) / np.sqrt(lam))


def approximate_lambda(t_map, excess):
    """Rough lambda from a published t-map alone, rather too high than too low.

    In a t-map the noise of every parcel has variance one, so noise makes up at most the share 1 / (variance of the t-values).
    excess says how many times stronger the noise is along the axis than along a surrogate: about 2 to 4 for resting-state
    measures (the file noise/index.csv of maps_and_noise has it for each measure and three kinds of surrogates). For a map of
    pure noise lambda equals this ratio only on average, not in every map.
    """
    return max(1.0, 1 + (excess - 1) / np.nanvar(np.asarray(t_map, dtype=float)))


def false_alarm_rate(lam, level=0.05):
    """Share of unrelated maps that the usual two-sided test calls significant at this level."""
    return 2 * stats.norm.sf(stats.norm.isf(level / 2) / np.sqrt(lam))


def unit(x):
    """Centre along the last axis and scale to length one."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean(-1, keepdims=True)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def ranked(x, ties="order"):
    """Ranks along the last axis, centred, of length one: the product of two such rows is their rank correlation."""
    if ties == "average":
        return unit(stats.rankdata(x, axis=-1))
    if ties != "order":
        raise ValueError('ties must be "order" or "average"')
    x = np.asarray(x)
    ranks = np.empty(x.shape)
    np.put_along_axis(ranks, np.argsort(x, axis=-1), np.broadcast_to(np.arange(float(x.shape[-1])), x.shape), axis=-1)
    return unit(ranks)


def _chance_of_so_small_a_map(noise, square, share):
    """Chance that noise alone makes a map this small (its squared length approximated by a multiple of chi-squared)."""
    c = noise - noise.mean(1, keepdims=True)
    if square:
        c = c - c.mean(0)
    else:
        c = c @ c.T if len(c) < c.shape[1] else c.T @ c
    dimensions = np.trace(c) ** 2 / (c**2).sum()
    return stats.chi2.cdf(dimensions / share, dimensions)


def _p_value(rho, null, spread, df, alternative, rng=None):
    """Share of the surrogate correlations, with the missing variance added, that are at least as strong. The axis counts as one."""
    if rng is not None:
        null, spread = null + spread * (rng.standard_normal(len(null)) if df is None else rng.standard_t(df, len(null))), 0.0
    noise = stats.norm if df is None else stats.t(df)

    def below(x, null):
        """Chance that each correlation, with the added variance, is x or smaller."""
        return noise.cdf((x - null) / spread) if spread > 0 else (null <= x).astype(float)

    if alternative == "two-sided":
        extreme = below(-abs(rho), null) + below(-abs(rho), -null)
    else:
        extreme = below(rho, null) if alternative == "less" else below(-rho, -null)
    return float((1 + np.minimum(extreme, 1).sum()) / (1 + len(null)))
