"""How smooth may a true map be? Maps that have nothing to do with the axis, alone and with the noise of people.

The tests assume that such a map varies as much along the surrogates as along the axis. Of a very smooth map the surrogates catch only
a part, rotated axes least of all. The usual tests then give false alarms without any noise of people, and the correction does not
remove these.

  python reproduce/smooth_maps.py                                 500 maps per condition (about 2 minutes)
  python reproduce/smooth_maps.py --maps 5000                     as precise as the study (about 10 minutes)
  python reproduce/smooth_maps.py --calibrated                    also the calibrated test, on the first 200 maps (about 5 minutes)
"""

import numpy as np
from age_maps import noise_covariance
from cortex import KINDS, RESTING, Cortex, group_maps, program, root, show, test_many
from other_forms import FittedNull

import groupnull

FIELDS = ((0.5, 20), (0.5, 40), (0.5, 80), (1.5, 15), (1.5, 30), (1.5, 50), (2.5, 25), (2.5, 40), (2.5, 60))  # smoothness, range in mm


def caught(cortex, field):
    """Variance of the maps along the surrogates, divided by that along the axis."""
    return {f"{k}, caught": float(((cortex.m[k] @ field) * cortex.m[k]).sum(1).mean() / (cortex.a @ field @ cortex.a)) for k in KINDS}


def false_alarms(cortex, y, noise, rng, calibrated=None):
    """% of the maps (rows) that the usual and the corrected tests call significant: {test: (usual, corrected)}"""
    p = {}
    for k in KINDS:
        *p[k], lam = test_many(cortex.a, cortex.m[k], y, noise, rng)
        if calibrated and k == "variogram":
            own = calibrated(y[:200])
            p["calibrated"] = own, groupnull.correct_p(own, lam[:200])
    return {k: [100 * float(np.mean(q <= 0.05)) for q in v] for k, v in p.items()}


def alone_and_with_noise(cortex, field, size, noises, maps, seed, calibrated):
    """The usual tests on true maps from a field, and the corrected tests on the same kind of maps with `size` times the variance of
    the noise, mean over the kinds of noise."""
    rng, roots, nothing = np.random.default_rng(seed), 2 * [root(field)], np.zeros_like(field)
    alone = false_alarms(cortex, group_maps(field, None, 0, maps, rng), nothing, rng, calibrated)
    noisy = [false_alarms(cortex, group_maps(c, roots, size, maps, rng), c, rng, calibrated) for c in noises]
    return {name: value for k in alone for name, value in ((f"{k}, alone", alone[k][0]), (f"{k}, corrected", float(np.mean([v[k][1] for v in noisy]))))}


def maps_of_the_study(cortex):
    """Name, map and covariance of its noise: 21 t-maps, and two maps of age prediction."""
    for name in groupnull.read_table(cortex.folder / "contrasts/t_maps.csv")[1]:
        noise = groupnull.read_table(cortex.folder / f"contrasts/noise_{name.rpartition('_')[0]}.csv.gz")[0]
        yield name, groupnull.read_map(cortex.folder / "contrasts/t_maps.csv", name), noise
    for name in ("hbn", "abide1"):
        yield f"age, {name}", groupnull.read_map(cortex.folder / "age_maps/maps.csv", name), noise_covariance(cortex, name)


def main():
    parser = program(__doc__, maps=500, seed=0)
    parser.add_argument("--calibrated", action="store_true", help="also the calibrated test (slow)")
    a = parser.parse_args()
    cortex, rows = Cortex(a.data), []
    calibrated = groupnull.CalibratedTest(cortex.axis, cortex.surrogates("variogram"), cortex.distance) if a.calibrated else None
    noises, fields = [cortex.noise(s) for s in RESTING], [groupnull.Field(*f, 0.1) for f in FIELDS]
    for i, f in enumerate(fields):  # a true map with nine times the variance of the noise
        rows.append({"true map": "random field", "smoothness": f.smoothness, "range (mm)": f.length, "true map / noise": 9, **alone_and_with_noise(cortex, f.covariance(cortex.distance), 9, noises, a.maps, [a.seed, i], calibrated)})
    fitted, t_maps = FittedNull(cortex), []
    for i, (name, y, noise) in enumerate(maps_of_the_study(cortex)):  # a smooth true map and the noise of its own people that together describe a map best
        unit = np.trace(noise) / len(noise)
        size, f = fitted.fit(y / np.sqrt(unit), noise / unit)
        rates = alone_and_with_noise(cortex, f.covariance(cortex.distance), size, [noise / unit], a.maps, [a.seed, len(FIELDS), i], calibrated)
        row = {"true map": name, "smoothness": f.smoothness, "range (mm)": f.length, "true map / noise": size, **rates}
        if name.startswith("age"):
            rows.append(row)
        else:
            t_maps.append(row)
    summary = [{"true map": f"t-maps, {k}", **{q: float(of([r[q] for r in t_maps])) for q in rates}} for k, of in (("median", np.median), ("largest", max))]
    rows = rows[:-2] + summary + rows[-2:] + [r | {"true map": f"t-map, {r['true map']}"} for r in t_maps]
    print("Share of the variance along the axis that the surrogates catch")
    show([{"smoothness": f.smoothness, "range (mm)": f.length, **caught(cortex, f.covariance(cortex.distance))} for f in fields])
    print(f"\nFalse alarms, %: usual tests on the true map alone, corrected tests with the noise of people (random fields: mean of {len(noises)} measures)")
    show(rows, a.out)


if __name__ == "__main__":
    main()
