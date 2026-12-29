"""The noise of people along the axis, and how to make a noise covariance from the maps of your own people.

The study computed the excess before the matrices were drawn towards a smooth field, so the values here differ a little.

  python reproduce/noise.py                                          the deposited covariances (less than a minute)
  python reproduce/noise.py --maps people.csv --write my_noise.csv.gz        a covariance from your own maps, one person per row
"""

import numpy as np
from cortex import RESTING, SOURCES, Cortex, program, show

import groupnull
from groupnull.calibrated import RANGES, SMOOTHNESS, matern


def closest_field(correlation, distance):
    """Smooth stationary correlation (Matern, with a share of white noise) that is closest to this one in least squares."""
    pairs, best, field = np.triu_indices(len(distance), 1), np.inf, None
    c = correlation[pairs]
    for smoothness in SMOOTHNESS:
        for length in RANGES[::2]:
            k = matern(distance[pairs], smoothness, length)
            share = np.clip(k @ c / (k @ k), 0.001, 0.95)
            loss = share**2 * (k @ k) - 2 * share * (k @ c)
            if loss < best:
                best, field = loss, groupnull.Field(smoothness, float(length), 1 - share)
    return field.covariance(distance)


def noise_of_people(maps, cortex):
    """Correlation between parcels over people, drawn towards the closest smooth field; the variance along the axis is kept.

    maps: people x parcels. Scale every person's map to mean zero and variance one over the parcels and subtract the mean of the
    site first. Returns the matrix and the weight of the smooth field, which is small if there are many people.
    """
    z = maps / np.sqrt((maps**2).mean(0))
    c = z.T @ z / len(z)
    k, off = closest_field(c, cortex.distance), ~np.eye(len(c), dtype=bool)
    sampling = ((z**2).T @ z**2 / len(z) - c**2) / len(z)  # variance of every entry of c
    weight = float(np.clip(sampling[off].sum() / ((c - k)[off] ** 2).sum(), 0, 1))
    e = (1 - weight) * c + weight * k
    return e + (cortex.a @ (c - e) @ cortex.a) * np.outer(cortex.a, cortex.a), weight


def centred(c):
    return c - c.mean(0) - c.mean(1)[:, None] + c.mean()


def describe(c, cortex, fit, rng, maps=100):
    """Noise along the axis relative to smooth fields fitted to maps of this noise, for the axis and for random axes as smooth as it."""
    distance = cortex.distance
    smooth = [centred(f.covariance(distance)) for f in fit(rng.standard_normal((maps, len(c))) @ np.linalg.cholesky(c).T)]
    smooth = np.mean([k / np.trace(k) for k in smooth], axis=0)
    own = centred(c) / np.trace(centred(c))
    random_axes = groupnull.ranked(fit(cortex.axis).draw(distance, 1000, rng))

    def excess(axes):
        return ((axes @ own) * axes).sum(-1) / ((axes @ smooth) * axes).sum(-1)

    value, other = float(excess(cortex.a[None])[0]), excess(random_axes)
    first = np.linalg.eigh(own)[1][:, -1]
    low, middle, high = (float(v) for v in np.percentile(other, [5, 50, 95]))
    return {"excess": value, "random axes, 5%": low, "median": middle, "95%": high, "random axes above, %": 100 * float((other >= value).mean()),
            "strongest pattern, correlation with the axis": abs(float(first @ cortex.a))}


def main():
    parser = program(__doc__, seed=0)
    parser.add_argument("--maps", help="your own maps, people x parcels")
    parser.add_argument("--write", help="file for the covariance made from --maps")
    a = parser.parse_args()
    cortex = Cortex(a.data)
    if a.maps:
        x = groupnull.read_table(a.maps)[0]
        x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
        c, weight = noise_of_people(x - x.mean(0), cortex)
        print(f"{len(x)} people, weight of the smooth field {weight:.2f}")
        if a.write:
            np.savetxt(a.write, c, fmt="%.4f", delimiter=",")
        return
    fit = groupnull.CalibratedTest(cortex.axis, cortex.surrogates("variogram"), cortex.distance).fit
    show([{"source": s, **describe(cortex.noise(s), cortex, fit, np.random.default_rng([a.seed, j]))} for j, s in enumerate(SOURCES)], a.out)
    pattern = np.linalg.eigh(centred(np.mean([cortex.noise(s) for s in RESTING], axis=0)))[1][:, -1]
    print(f"\nStrongest pattern of the mean of {len(RESTING)} resting-state measures: correlation with the axis {abs(pattern @ cortex.a):.2f}")
    y = groupnull.ranked(np.random.default_rng(a.seed).standard_normal((40000, len(pattern))) @ np.linalg.cholesky(cortex.noise("abide1_reho")).T)
    limit = np.quantile(np.abs(y @ cortex.m["variogram"].T), 0.95)
    print(f"Maps of noise alone (regional homogeneity) outside the 95% range of the null axes: {100 * (np.abs(y @ cortex.a) > limit).mean():.0f}%")


if __name__ == "__main__":
    main()
