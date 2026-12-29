"""Simulated studies with the noise of real people: how often do the tests find an axis that is not there, or one that is?

A simulated study draws people, averages their maps to a t-map, adds a true map, and is tested against the axis. The real study drew
the people from single maps, which this folder does not hold. By default this program draws normal people with the deposited covariance
instead; with --maps it draws from an array of people's maps, such as those that abide_maps.py and open_cohorts.py make.

  python reproduce/simulations.py                                         100 people, no true map, all 28 sources of noise
  python reproduce/simulations.py --true-map weak --people 30 --lend      a weak true map; also noise borrowed from every other cohort with the same measure
"""

import numpy as np
from cortex import KINDS, SOURCES, TRUE_MAPS, Cortex, People, program, show

import groupnull


def simulate(cortex, people, n, true_map, rngs, lenders=None, calibrated=None):
    """Rates in % of one condition: a row per kind of surrogate axes.

    rngs        one random generator per study
    lenders     {cohort: covariance} of other people, to be used instead of the people of the study
    calibrated  a `groupnull.CalibratedTest` with variogram surrogates (slow)
    """
    p = {k: {"usual": [], "corrected": []} for k in KINDS}
    lam, own_field = {k: [] for k in KINDS}, []
    for rng in rngs:
        t_map, noise, df = groupnull.group_map(people.draw(n, rng))
        y = t_map + cortex.true_map(true_map, rng)
        for k in ("spin", "variogram", "moran"):
            r = cortex.test[k](y, noise, df, rng=rng)
            p[k]["usual"].append(r.p_usual)
            p[k]["corrected"].append(r.p)
            lam[k].append(r.lam)
        for name, covariance in (lenders or {}).items():
            for k in ("spin", "variogram", "moran"):
                p[k].setdefault(f"noise of {name}", []).append(cortex.test[k](y, covariance, rng=rng).p)
        if calibrated:
            c = calibrated(y)
            own_field.append((c, groupnull.correct_p(c, lam["variogram"][-1])))
    rows = []
    for k in KINDS:
        median = float(np.median(lam[k]))
        rows.append({"test": k, **{q: 100 * np.mean(np.array(v) <= 0.05) for q, v in p[k].items()}, "lambda": median, "predicted": 100 * groupnull.false_alarm_rate(median)})
    if calibrated:
        usual, corrected = 100 * (np.array(own_field) <= 0.05).mean(0)
        rows.append({"test": "calibrated", "usual": usual, "corrected": corrected, "lambda": rows[0]["lambda"]})
    return rows


def main():
    parser = program(__doc__, studies=200, people=100, seed=0)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, metavar="NAME", help="names in noise/index.csv (default: all)")
    parser.add_argument("--true-map", nargs="+", default=["none"], choices=list(TRUE_MAPS), help="default: none")
    parser.add_argument("--lend", action="store_true", help="also borrow the noise from every other cohort with the same measure")
    parser.add_argument("--calibrated", action="store_true", help="also the calibrated test (slow)")
    parser.add_argument("--maps", help="people's maps (people x parcels, one source) instead of the deposited covariance")
    a = parser.parse_args()
    cortex, rows = Cortex(a.data), []
    calibrated = groupnull.CalibratedTest(cortex.axis, cortex.surrogates("variogram"), cortex.distance) if a.calibrated else None
    for source in a.sources or SOURCES:
        people = People(groupnull.read_table(a.maps)[0]) if a.maps else People(covariance=cortex.noise(source))
        for j, true_map in enumerate(a.true_map):
            rngs = (np.random.default_rng([a.seed, SOURCES.index(source), j, i]) for i in range(a.studies))
            found = simulate(cortex, people, a.people, true_map, rngs, cortex.lenders(source) if a.lend else None, calibrated)
            rows += [{"source": source, "people": a.people, "true map": true_map, **r} for r in found]
    show(rows, a.out)


if __name__ == "__main__":
    main()
