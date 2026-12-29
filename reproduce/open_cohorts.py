"""People's maps of five open cohorts from public files, as input for claims.py and simulations.py.

The files are those of Reproducible Brain Charts, preprocessed resting-state scans that anybody can fetch without an application. Get
the repositories COHORT_BIDS and COHORT_XCP-D of https://github.com/ReproBrainChart into one folder, for instance with DataLad, where
COHORT is PNC, HBN, NKI, BHRC or CCNP. Needed are only
  - COHORT_BIDS/study-COHORT_desc-participants.tsv
  - COHORT_XCP-D/study-COHORT_desc-func_qc.tsv and study-COHORT_desc-T1_qc.tsv
  - COHORT_XCP-D/sub-*/ses-*/func/*_task-rest*_space-fsLR_seg-4S456Parcels_stat-*_bold.tsv for alff and reho
  - HBN_XCP-D/atlases/atlas-4S456Parcels/atlas-4S456Parcels_dseg.tsv, for the names of the parcels

  python reproduce/open_cohorts.py PNC --folder FOLDER

It writes pnc_people.npz for claims.py (people up to 23 years with known sex, psychopathology and head motion), and one file per
measure for simulations.py --maps, such as pnc_alff.npy (all people). For HBN it also writes the differences between two runs of a
child, such as hbn_runs_alff.npy. These files hold data of single people. Keep them to yourself.
"""

import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

COHORTS, MEASURES = ("PNC", "HBN", "NKI", "BHRC", "CCNP"), ("alff", "reho")
SCORE = "p_factor_mcelroy_harmonized_all_samples"


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def entity(name, key):
    found = re.search(rf"(?:^|_){key}-([^_]+)", name)
    return found[1] if found else ""


def of_session(table, person, session, *columns):
    """The row of this session, or the row without a session, or one of the person's rows if they all agree in these columns."""
    own = table.get(person, {})
    agree = len({tuple(r[c] for c in columns) for r in own.values()}) == 1
    return own.get(session) or own.get("") or (next(iter(own.values())) if agree else None)


def tables(folder, cohort):
    """{person: {session: row}} of the quality of the T1 images and of the participants; and the resting-state runs."""
    out = []
    for path in (folder / f"{cohort}_XCP-D" / f"study-{cohort}_desc-T1_qc.tsv", folder / f"{cohort}_BIDS" / f"study-{cohort}_desc-participants.tsv"):
        table = defaultdict(dict)
        for r in rows(path):
            person, session = (re.sub("^(sub|ses)-", "", str(r.get(k) or "")) for k in ("participant_id" if "participant_id" in r else "participant", "session_id"))
            table[person][session] = r
        out.append(table)
    runs = {Path(r["file_name"]).name.split("_space")[0]: r for r in rows(folder / f"{cohort}_XCP-D" / f"study-{cohort}_desc-func_qc.tsv")}
    return *out, {name: r for name, r in runs.items() if entity(name, "task") == "rest"}


def choose(folder, cohort):
    """One run per person: the first session with a usable run, the most common sequence in it, the first run. Also the second run of
    the same session and sequence, if there is one. Usable: T1 image not failed, little motion, age known."""
    quality, people, runs = tables(folder, cohort)
    usable = defaultdict(lambda: defaultdict(list))
    for name, r in runs.items():
        person, session = entity(name, "sub"), entity(name, "ses")
        image, who = of_session(quality, person, session, "qc_determination"), of_session(people, person, session, "age", "study_site")
        if image and not image["qc_determination"].lower().startswith("fail") and number(r["motion_exclude"]) == 0 and who and np.isfinite(number(who["age"])):
            usable[person, session][re.sub("_run-[^_]+", "", name.split("_task-")[1])].append(name)
    common, chosen = Counter(k for v in usable.values() for k in v), {}
    for person, session in sorted(usable):
        if person in chosen:
            continue
        sequence = max(usable[person, session], key=lambda k: (common[k], k))
        names = sorted(usable[person, session][sequence], key=lambda k: (len(entity(k, "run")), entity(k, "run")))
        order = {int(entity(k, "run") or 1): k for k in names}
        who = of_session(people, person, session, "age", "study_site")
        sure = of_session(people, person, session, "age", "sex", SCORE) or {"sex": "", SCORE: ""}
        chosen[person] = {
            "run": names[0],
            "two": (order[1], order[2]) if 1 in order and 2 in order else None,
            "group": f"{who.get('study_site') or cohort}, {sequence}",
            "age": number(who["age"]),
            "x": [number(who["age"]), {"Male": 1.0, "Female": 0.0}.get(sure["sex"], np.nan), number(sure[SCORE]), np.log(number(runs[names[0]]["mean_fd"]) + 0.01)],
        }
    return chosen


def parcel_names(folder, data):
    """Names in the files of the 400 cortical parcels, in the order of parcels.csv."""
    theirs = {r["label_17network"]: r["label"] for r in rows(folder / "HBN_XCP-D/atlases/atlas-4S456Parcels/atlas-4S456Parcels_dseg.tsv")}
    with open(data / "parcels.csv", newline="") as f:
        return [theirs[r["parcel"]] for r in csv.DictReader(f)]


def path(folder, cohort, run, measure):
    place = folder / f"{cohort}_XCP-D" / f"sub-{entity(run, 'sub')}" / f"ses-{entity(run, 'ses')}" / "func"
    return place / f"{run}_space-fsLR_seg-4S456Parcels_stat-{measure}_bold.tsv"


def read(file, names):
    """The 400 values of a run. A parcel without a signal is missing (NaN)."""
    with open(file, encoding="utf-8-sig", newline="") as f:
        table = [line for line in csv.reader(f, delimiter="\t") if line]
    values = dict(zip(*table)) if len(table) == 2 else {line[0]: line[-1] for line in table[1:]}
    return [number(values.get(k)) for k in names]


def standard(maps):
    """Every person's map with mean zero and variance one over its parcels, and whether at most five are missing."""
    maps = np.where(np.isfinite(maps), maps, np.nan)
    return (maps - np.nanmean(maps, 1, keepdims=True)) / np.nanstd(maps, 1, keepdims=True), np.isnan(maps).sum(1) <= 5


def in_groups(use, group, fewest=5):
    """The people to use whose combination of site and sequence has at least five of them."""
    size = Counter(group[use])
    return use & np.array([size[g] >= fewest for g in group])


def filled(maps, group):
    """A missing parcel gets the mean of the others in the group, so that the person adds no deviation there."""
    maps = maps.copy()
    for g in np.unique(group):
        j = np.flatnonzero(group == g)
        maps[j] = np.where(np.isnan(maps[j]), np.nan_to_num(np.nanmean(maps[j], 0)), maps[j])
    return maps


def residuals(maps, group, age):
    """Without the mean of every group and a linear and a quadratic effect of age."""
    b = age - age.mean()
    design = np.column_stack([group == g for g in np.unique(group)] + [b / b.std(), b**2 / (b**2).std()]).astype(float)
    return maps - design @ np.linalg.lstsq(design, maps, rcond=None)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", choices=COHORTS)
    parser.add_argument("--folder", type=Path, required=True, help="holds the repositories")
    parser.add_argument("--data", type=Path, default=Path("maps_and_noise"), help="the folder maps_and_noise (default: in the working folder)")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the results")
    a = parser.parse_args()
    names, chosen = parcel_names(a.folder, a.data), choose(a.folder, a.cohort)
    there = {k: p for k, p in chosen.items() if all(path(a.folder, a.cohort, p["run"], m).exists() for m in MEASURES)}
    print(f"{a.cohort}: {len(chosen)} people with a usable run, {len(chosen) - len(there)} of them without its files")
    chosen = there
    group, age, x = (np.array([p[k] for p in chosen.values()]) for k in ("group", "age", "x"))
    two = np.array([p["two"] is not None for p in chosen.values()]) & (a.cohort == "HBN")
    claims, note = {}, []
    for m in MEASURES:
        maps, whole = standard(np.array([read(path(a.folder, a.cohort, p["run"], m), names) for p in chosen.values()]))
        k = in_groups(whole, group)
        np.save(a.out / f"{a.cohort.lower()}_{m}.npy", residuals(filled(maps[k], group[k]), group[k], age[k]))
        note.append(f"{k.sum()} people for {m}")
        k = in_groups(whole & np.isfinite(x).all(1) & (age <= 23), group)
        claims[m] = k, filled(maps[k], group[k])
        if two.any():
            (first, one), (second, other) = (standard(np.array([read(path(a.folder, a.cohort, p["two"][j], m), names) for p in chosen.values() if p["two"]])) for j in (0, 1))
            g, k = group[two], in_groups(one & other, group[two])
            np.save(a.out / f"{a.cohort.lower()}_runs_{m}.npy", residuals(filled((second - first)[k], g[k]), g[k], age[two][k]))
            note.append(f"{k.sum()} with two runs")
    k = claims["alff"][0]
    assert (k == claims["reho"][0]).all()
    site = np.unique(group[k], return_inverse=True)[1]
    fields = {"cohort": a.cohort.lower(), "measures": list(MEASURES), "contrasts": ["age", "sex", "psychopathology"]}
    np.savez(a.out / f"{a.cohort.lower()}_people.npz", maps=np.stack([v for _, v in claims.values()], axis=1), x=x[k], site=site, group=site, **fields)
    print(f"{a.cohort}: {', '.join(note)}; {k.sum()} people for the claims")


if __name__ == "__main__":
    main()
