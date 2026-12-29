"""How well does the calculation of the missing variance hold? Every step of it against simulated maps.

  python reproduce/derivation.py                   2,000 maps per condition (about a minute; the study has 10,000)
"""

import numpy as np
from cortex import RESTING, Cortex, group_maps, program, root, show
from scipy.stats import norm

import groupnull

SIZES = {"none": 0, "weak": 1, "strong": 9}  # variance of the true map over that of the noise
LIMIT = norm.ppf(0.975) ** 2  # of a squared correlation over its variance, two-sided at 5%


def steps(cortex, source, size, maps, rng):
    """Calculated over simulated variance, and false alarms with the usual and with the calculated variance (normal quantile)."""
    c, a, m = cortex.noise(source), cortex.a, cortex.m["variogram"]
    y = group_maps(c, cortex.roots, size, maps, rng)
    y -= y.mean(1, keepdims=True)
    length = (y**2).sum(1)
    real, random = a @ c @ a, ((m @ c) * m).sum(1).mean()
    a2, m2 = (y @ a) ** 2, ((y @ m.T) ** 2).mean(1)  # squared projections on the axis, and on the surrogates
    r = groupnull.ranked(y)
    r2, assumed = (r @ a) ** 2, ((r @ m.T) ** 2).mean(1)  # the same for rank correlations
    calculated = assumed + (real - random) / length
    needed = np.maximum(np.maximum(calculated, real / length), assumed)

    def false_alarms(squared, variance):
        return 100 * float((squared > LIMIT * variance).mean())

    return {
        "projection": float((m2 + real - random).mean() / a2.mean()),
        "correlation": float(((m2 + real - random) / length).mean() / (a2 / length).mean()),
        "rank correlation": float(calculated.mean() / r2.mean()),
        "assumed by the surrogates": float(assumed.mean() / r2.mean()),
        "false alarms, usual": false_alarms(r2, assumed),
        "noise alone": false_alarms(r2, real / length),
        "corrected": false_alarms(r2, needed),
        "with the surrogates' variance of another map": false_alarms(a2, np.roll(m2, 1) + real - random),
        "true variance": false_alarms(a2, a2.mean()),
    }


def strongest_pattern(cortex):
    """The pattern in which people differ most, on average over the resting-state measures, as a covariance with mean variance one."""
    mean = np.mean([cortex.noise(s) for s in RESTING], axis=0)
    pattern = groupnull.unit(np.linalg.eigh(mean - mean.mean(0) - mean.mean(1)[:, None] + mean.mean())[1][:, -1])
    return len(pattern) * np.outer(pattern, pattern)


def three_tests(cortex, noise, share, maps, rng):
    """Maps that are noise to this share, without alignment: % significant with the usual test, the standard error of r, and the corrected test."""
    p, m, people, found = len(noise), cortex.m["variogram"], root(noise), []
    smooth = np.sqrt(np.trace(noise) / p * (1 - share) / share)
    for _ in range(maps):
        y = people @ rng.standard_normal(p) + smooth * (cortex.roots[rng.integers(2)] @ rng.standard_normal(p))
        result, u = cortex.test["variogram"](y, noise), groupnull.unit(y)
        null, slope = m @ groupnull.ranked(y), (cortex.a - (cortex.a @ u) * u) / np.linalg.norm(y - y.mean())
        known, normal = (null**2).mean(), rng.standard_normal(len(null))
        added = (np.sqrt(slope @ noise @ slope) * normal, np.sqrt((result.lam - 1) * known) * normal)
        found.append([result.p_usual <= 0.05] + [(1 + (np.abs(null + x) >= abs(result.rho)).sum()) / (1 + len(null)) <= 0.05 for x in added])
    return dict(zip(("usual", "standard error of r", "corrected"), (float(v) for v in 100 * np.mean(found, axis=0))))


def main():
    a = program(__doc__, maps=2000, seed=0).parse_args()
    cortex, rng = Cortex(a.data), np.random.default_rng(a.seed)
    rows = []
    for name, size in SIZES.items():
        done = [steps(cortex, s, size, a.maps, rng) for s in RESTING]
        rows.append({"true map": name, **{k: float(np.mean([d[k] for d in done])) for k in done[0]}})
    print(f"Calculated over simulated variance, mean of {len(RESTING)} measures, and false alarms in %")
    show(rows, a.out)
    print("\nWhy not the standard error of r? Maps without alignment that are significant, %")
    sites = groupnull.read_table(cortex.folder / "age_maps" / "noise_abide1_sites.csv.gz")[0]
    y = groupnull.read_map(cortex.folder / "age_maps" / "maps.csv", "abide1_sites")
    share = (np.trace(sites) - sites.sum() / len(sites)) / ((y - y.mean()) ** 2).sum()
    show([{"noise": name, "share of the map": w, **three_tests(cortex, c, w, a.maps, rng)} for name, c, w in (("one pattern, that of people", strongest_pattern(cortex), 0.9), ("average over sites, ABIDE-I", sites, share))])


if __name__ == "__main__":
    main()
