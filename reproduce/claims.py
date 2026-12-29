"""Claims about autism, age, sex and psychopathology in six cohorts, with the noise of the same people and with borrowed noise.

Without people's maps, the program tests the deposited t-maps: 21 of ABIDE-I, and 30 of five open cohorts with six of all their people
together. With a file that abide_maps.py or open_cohorts.py makes, it also permutes the people, so that every significant map is a
false alarm, and checks claims from a part of the people: in the other people of ABIDE-I, or in the four other open cohorts.

  python reproduce/claims.py
  python reproduce/claims.py --people abide1_people.npz --repeats 50
"""

import csv

import numpy as np
from cortex import FIVE, KINDS, RESTING, Cortex, program, show
from other_forms import standard_error

import groupnull


def lent_noise(cortex, measure):
    """Noise of the five open cohorts for a measure of ABIDE-I: the mean of the same measure, if they have it, and of their other measures."""
    five = [s for s in RESTING if not s.startswith("abide1_")]
    groups = {"same measure": [s for s in five if s.endswith(f"_{measure}")], "other measures": [s for s in five if not s.endswith(f"_{measure}")]}
    return {k: np.mean([cortex.noise(s) for s in v], axis=0) for k, v in groups.items() if v}


def one_map(cortex, y, noise, df, lent=None, calibrated=None, rng=None):
    own = {k: cortex.test[k](y, noise, df, rng=rng) for k in KINDS}
    a, row = own["variogram"], {"correlation": own["variogram"].rho}
    for k, r in own.items():
        row |= {k: r.p_usual, f"{k} corrected": r.p}
    if calibrated:
        p = calibrated(y)
        row |= {"calibrated": p, "calibrated corrected": float(groupnull.correct_p(p, a.lam))}
    row |= {"lambda": a.lam, "share of noise": 1 / float(np.var(y))}
    for name, c in (lent or {}).items():
        r = cortex.test["variogram"](y, c, rng=rng)
        row |= {f"noise of {name}": r.p, f"lambda, {name}": r.lam}
    return row


def deposited(cortex, calibrated=None):
    """The t-maps of ABIDE-I, with their own noise and with noise borrowed from the five open cohorts."""
    folder, rows = cortex.folder / "contrasts", []
    for name in groupnull.read_table(folder / "t_maps.csv")[1]:
        measure, contrast = name.split("_")
        y, noise = groupnull.read_map(folder / "t_maps.csv", name), groupnull.read_table(folder / f"noise_{measure}.csv.gz")[0]
        rows.append({"cohort": "abide1", "measure": measure, "contrast": contrast, **one_map(cortex, y, noise, 658, lent_noise(cortex, measure), calibrated)})
    return rows


def deposited_five(cortex, calibrated=None):
    """The t-maps of the five open cohorts, and of all their people together."""
    folder, rows = cortex.folder / "cohorts", []
    with open(folder / "index.csv", newline="") as f:
        df = {r["cohort"]: float(r["degrees_of_freedom"]) for r in csv.DictReader(f)}
    for name in groupnull.read_table(folder / "t_maps.csv")[1]:
        cohort, measure, contrast = name.split("_")
        y, noise = groupnull.read_map(folder / "t_maps.csv", name), groupnull.read_table(folder / f"noise_{cohort}_{measure}.csv.gz")[0]
        rows.append({"cohort": cohort, "measure": measure, "contrast": contrast, **one_map(cortex, y, noise, df[cohort], None, calibrated)})
    return rows


def permuted_people(cortex, people, repeats, seed):
    """No effect exists: % of the maps that every test calls significant, and the rate of the usual test predicted from lambda."""
    rows, x, site = [], people["x"], people["site"]
    for m, measure in enumerate(people["measures"]):
        lent, found = lent_noise(cortex, measure) if people["cohort"] == "abide1" else None, {c: [] for c in people["contrasts"]}
        for i in range(repeats):  # the same permutations for every measure
            shuffled, rng = permuted(x, site, np.random.default_rng([seed, 0, i])), np.random.default_rng([seed, 2, m, i])
            for v, t in zip(found.values(), t_maps(people["maps"][:, m], shuffled, site)):
                v.append(one_map(cortex, *t, lent, rng=rng) | {"standard error of r": standard_error(*t[:2], cortex.a, cortex.m["variogram"], rng)[1]})
        every = [r for v in found.values() for r in v]
        foretold = {k: np.mean([groupnull.false_alarm_rate(np.median([r[k] for r in v])) for v in found.values()]) for k in every[0] if k.startswith("lambda")}
        rates = {k: np.mean([r[k] <= 0.05 for r in every]) for k in every[0] if k not in ("correlation", "share of noise") and not k.startswith("lambda")}
        rows.append({"measure": measure, **{k: 100 * float(v) for k, v in rates.items()}, **{k.replace("lambda", "variogram, predicted"): 100 * float(v) for k, v in foretold.items()}})
    return rows


def t_maps(maps, x, site):
    """t-maps of the first three columns of x with their noise; the other columns, and the mean of every site, are taken into account."""
    design = np.c_[(x - x.mean(0)) / np.maximum(x.std(0), 1e-12), site[:, None] == np.unique(site)].astype(float)
    return [groupnull.group_map(maps, design, np.eye(design.shape[1])[j]) for j in range(3)]


def permuted(x, site, rng):
    """The rows of the design in a new order within every site."""
    x = x.copy()
    for s in np.unique(site):
        j = np.flatnonzero(site == s)
        x[j] = x[rng.permutation(j)]
    return x


def split(people, size, rng):
    """Two parts of the people: this many (0: half) in the proportions of the groups, and the others."""
    part, site, group = [], people["site"], people["group"]
    for g in np.unique(group):
        j = rng.permutation(np.flatnonzero(group == g))
        q = len(j) * (size / len(group) if size else 0.5)
        part.append(j[: int(q) + (rng.random() < q - int(q))])
    part = np.concatenate(part)
    parts = [part, np.setdiff1d(np.arange(len(group)), part)]
    return [k[[(site[k] == s).sum() >= 3 for s in site[k]]] for k in parts]  # without sites of fewer than three people


def direction_elsewhere(cortex, cohort):
    """{(measure, contrast): sign of the correlation in the four other open cohorts, weighted by their people}"""
    with open(cortex.folder / "cohorts" / "index.csv", newline="") as f:
        size = {r["cohort"]: int(r["people"]) for r in csv.DictReader(f)}
    total = {}
    maps, names = groupnull.read_table(cortex.folder / "cohorts" / "t_maps.csv")
    for name, y in zip(names, maps.T):
        other, *key = name.split("_")
        if other in FIVE and other != cohort:
            total[tuple(key)] = total.get(tuple(key), 0) + size[other] * (groupnull.ranked(y) @ cortex.a)
    return {k: np.sign(v) for k, v in total.items()}


def claims_in_parts(cortex, people, size, repeats, seed):
    """Claims per 100 tests in a part of the people, and how many of them point the other way: in the rest of the people of ABIDE-I, or in the four other open cohorts."""
    x, site, elsewhere = people["x"], people["site"], direction_elsewhere(cortex, people["cohort"]) if people["cohort"] in FIVE else None
    found = {k: [] for k in ("variogram", "variogram corrected")}
    for m, measure in enumerate(people["measures"]):
        for i in range(repeats):
            rng = np.random.default_rng([seed, 1, size, m, i])
            parts = split(people, size, rng)[: 1 if elsewhere else 2]
            for contrast, *maps in zip(people["contrasts"], *(t_maps(people["maps"][k, m], x[k], site[k]) for k in parts)):
                r = [one_map(cortex, *t, rng=rng) for t in maps]
                sign = [np.sign(q["correlation"]) for q in r]
                checks = [(r[0], elsewhere[measure, contrast])] if elsewhere else [(r[0], sign[1]), (r[1], sign[0])][: 1 if size else 2]
                for here, there in checks:
                    for k, v in found.items():
                        v.append((here[k] <= 0.05, here[k] <= 0.05 and here["correlation"] * there < 0))
    return [{"part": size or "half", "test": k, "claims": 100 * np.mean([v[0] for v in q]), "in the wrong direction": 100 * np.mean([v[1] for v in q])} for k, q in found.items()]


def main():
    parser = program(__doc__, repeats=20, seed=0)
    parser.add_argument("--people", help="a file that abide_maps.py or open_cohorts.py makes")
    parser.add_argument("--calibrated", action="store_true", help="also the calibrated test")
    a = parser.parse_args()
    cortex = Cortex(a.data)
    calibrated = groupnull.CalibratedTest(cortex.axis, cortex.surrogates("variogram"), cortex.distance) if a.calibrated else None
    first, second = deposited(cortex, calibrated), deposited_five(cortex, calibrated)
    show(first)
    print()
    show(second)
    if a.out:
        show(first + second, a.out, quiet=True)
    for name, rows in (("21 maps of ABIDE-I", first), ("30 maps of five cohorts", [r for r in second if r["cohort"] != "all"])):
        count = {k: [sum(r[k + c] <= 0.05 for r in rows) for c in ("", " corrected")] for k in (*KINDS, "calibrated") if k in rows[0]}
        print(f"\n{name}, significant at 5%, usual and corrected: " + ", ".join(f"{k} {before} and {after}" for k, (before, after) in count.items()))
    if a.people:
        with np.load(a.people) as z:
            people = {k: z[k] if z[k].ndim else str(z[k]) for k in z.files}
        print(f"\nPermuted people of {people['cohort']}: maps called significant, %")
        show(permuted_people(cortex, people, a.repeats, a.seed))
        print("\nClaims per 100 tests")
        sizes = [n for n in (100, 200) if len(people["x"]) > 1.25 * n] if people["cohort"] in FIVE else [0, 100]
        show([r for size in sizes for r in claims_in_parts(cortex, people, size, a.repeats, a.seed)])


if __name__ == "__main__":
    main()
