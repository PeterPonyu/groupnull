"""Ten tests on the same simulated studies.

Three spatial null tests randomise the axis, one randomises the map, two know only the people, and four know both. The people are
drawn from the normal distribution with the covariances of the 17 resting-state sources, as in the study.

  python reproduce/ten_tests.py                    20 studies per source and true map (about 6 minutes; the study has 600)
"""

import numpy as np
from cortex import RESTING, TRUE_MAPS, Cortex, People, program, show

import groupnull
from groupnull.surrogates import moran_vectors

NAMES = {
    "usual variogram": "Variogram surrogates of the axis",
    "usual spin": "Spin test",
    "usual moran": "Moran surrogates of the axis",
    "moran of map": "Moran surrogates of the map",
    "signs": "Signs of people flipped",
    "bootstrap": "Bootstrap of people, 95% interval",
    "standard error": "Variogram, standard error of r added",
    "corrected variogram": "Variogram, corrected",
    "corrected spin": "Spin, corrected",
    "corrected moran": "Moran, corrected",
}
DRAWS = 1000


def study(cortex, vectors, people, n, true_map, rng):
    """p-values of all tests for one study (the bootstrap gives 0 or 1), and the squared correlation with its calculated variance."""
    maps = people.draw(n, rng)
    maps = maps + cortex.true_map(true_map, rng) * maps.std(0, ddof=1) / np.sqrt(n)
    y, noise, df = groupnull.group_map(maps)
    r, size, p = groupnull.ranked(y), ((y - y.mean()) ** 2).sum(), {}
    rho = r @ cortex.a

    def two_sided(null):
        return (1 + (np.abs(null) >= abs(rho)).sum()) / (1 + len(null))

    for k in ("variogram", "spin", "moran"):
        null, t = cortex.m[k] @ r, rng.standard_t(df, len(cortex.m[k]))
        result = cortex.test[k](y, noise, df)
        p[f"usual {k}"], assumed = result.p_usual, (null**2).mean()
        p[f"corrected {k}"] = two_sided(null + np.sqrt((result.lam - 1) * assumed) * t)
        if k == "variogram":
            along = [((noise @ cortex.a) ** 2).sum() / size, ((noise @ cortex.m[k].T) ** 2).sum(0).mean() / size]
            moments = {"simulated": rho**2, "calculated": assumed + along[0] - along[1], "surrogates": assumed}
            slope = (cortex.a - (cortex.a @ groupnull.unit(y)) * groupnull.unit(y)) / np.sqrt(size)  # of r, when the map changes a little
            p["standard error"] = two_sided(null + np.sqrt(((noise @ slope) ** 2).sum()) * t)

    centred = maps - maps.mean(0)
    mean = (rng.integers(0, 2, (DRAWS, n)) * 2.0 - 1) @ centred / n  # people's deviations from the average map with random signs
    p["signs"] = two_sided(groupnull.ranked(mean / np.sqrt((centred**2).sum(0) - n * mean**2)) @ cortex.a)
    weight = rng.multinomial(n, np.full(n, 1 / n), DRAWS) / n  # people drawn with replacement
    mean = weight @ maps
    low, high = np.percentile(groupnull.ranked(mean / np.sqrt(weight @ maps**2 - mean**2)) @ cortex.a, [2.5, 97.5])
    p["bootstrap"] = float(low <= 0 <= high)
    signs = rng.integers(0, 2, (DRAWS, vectors.shape[1])) * 2.0 - 1
    p["moran of map"] = two_sided(groupnull.ranked(signs * ((y - y.mean()) @ vectors) @ vectors.T) @ cortex.a)
    return p, moments


def main():
    a = program(__doc__, studies=20, people=100, seed=0).parse_args()
    cortex = Cortex(a.data)
    vectors, rates, moments = moran_vectors(cortex.distance), {name: {"test": text} for name, text in NAMES.items()}, []
    for j, true_map in enumerate(TRUE_MAPS):
        found = []
        for s, source in enumerate(RESTING):
            people = People(covariance=cortex.noise(source))
            done = [study(cortex, vectors, people, a.people, true_map, np.random.default_rng([a.seed, j, s, i])) for i in range(a.studies)]
            found += [p for p, _ in done]
            if "aligned" not in true_map:
                moments.append({"source": source, "true map": true_map, **{k: float(np.mean([m[k] for _, m in done])) for k in done[0][1]}})
        for name, row in rates.items():
            row[true_map] = 100 * np.mean([p[name] <= 0.05 for p in found])
        print(f"done: true map {true_map}", flush=True)
    print("\nSignificant at 5%, in % of studies")
    show(list(rates.values()), a.out)
    print("\nVariance of the rank correlation with the axis when nothing is aligned")
    show(moments)


if __name__ == "__main__":
    main()
