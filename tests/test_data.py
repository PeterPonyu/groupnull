"""Tests with the deposited folder maps_and_noise, which must lie beside the README. They are skipped if it is missing."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

import groupnull

ROOT = Path(__file__).parents[1]
FOLDER = ROOT / "maps_and_noise"
pytestmark = pytest.mark.skipif(not FOLDER.is_dir(), reason="the folder maps_and_noise is not here")


@pytest.fixture(scope="module")
def cortex():
    sys.path.insert(0, str(ROOT / "reproduce"))
    from cortex import SOURCES, Cortex

    cortex = Cortex(FOLDER)
    assert sorted(SOURCES) == cortex.names()
    return cortex


def test_axis_and_surrogates_are_ranks(cortex):
    ranks = np.arange(1, 401)
    assert (np.sort(cortex.axis) == ranks).all()
    for kind in ("variogram", "spin", "moran"):
        assert (np.sort(cortex.surrogates(kind)) == ranks).all()
    spins, given = groupnull.ranked(cortex.axis[cortex.rotations()]), groupnull.ranked(cortex.surrogates("spin"))
    assert (spins * given).sum(1).min() > 0.9999  # they differ only where parcels have the same value


def test_noise_is_stronger_along_the_axis(cortex):
    from cortex import RESTING

    with open(FOLDER / "noise" / "index.csv", newline="") as f:
        index = {r["name"]: r for r in csv.DictReader(f)}
    assert sorted(index) == cortex.names()
    for name, row in index.items():
        c = cortex.noise(name)
        assert np.abs(c - c.T).max() == 0
        assert np.linalg.eigvalsh(c)[0] > 0
        for kind, m in cortex.m.items():
            excess = cortex.a @ c @ cortex.a / ((m @ c) * m).sum(1).mean()
            assert excess == pytest.approx(float(row[f"excess_{kind}"]), abs=0.002)
            assert excess > (1.4 if name in RESTING else 1)


# correlation, lambda, p of the usual and of the corrected variogram test, as the study found them; corrected p: mean over 200 draws of the added noise
CLAIMS = {"alff_autism": (0.650, 1.324, 0.001, 0.002), "degree_autism": (0.390, 1.738, 0.032, 0.112), "falff_age": (-0.279, 1.873, 0.031, 0.127), "lfcd_sex": (0.136, 1.526, 0.417, 0.493)}


@pytest.mark.parametrize("name", CLAIMS)
def test_claims_of_the_study(cortex, name):
    y, noise = groupnull.read_map(FOLDER / "contrasts" / "t_maps.csv", name), groupnull.read_table(FOLDER / "contrasts" / f"noise_{name.split('_')[0]}.csv.gz")[0]
    r = cortex.test["variogram"](y, noise, df=658)
    rho, lam, usual, corrected = CLAIMS[name]
    assert (r.rho, r.lam) == pytest.approx((rho, lam), abs=0.002)
    assert r.p_usual == pytest.approx(usual, abs=0.0015)
    assert r.p == pytest.approx(corrected, abs=0.004)


def test_number_of_claims(cortex):
    from claims import deposited, deposited_five

    def count(rows, *tests):
        return [sum(r[k] <= 0.05 for r in rows) for k in tests]

    rows = deposited(cortex)
    assert count(rows, "variogram", "variogram corrected", "spin", "spin corrected", "moran", "moran corrected") == [6, 3, 4, 3, 3, 2]
    for r in rows:  # with the noise of other people the same maps pass
        assert (r["variogram corrected"] <= 0.05) == (r.get("noise of same measure", r["noise of other measures"]) <= 0.05) == (r["noise of other measures"] <= 0.05)
    assert count([r for r in deposited_five(cortex) if r["cohort"] != "all"], "variogram", "variogram corrected") == [12, 10]


def test_borrowed_noise(cortex):
    assert list(cortex.lenders("abide1_reho")) == ["pnc", "hbn", "nki", "bhrc", "ccnp"]
    assert list(cortex.lenders("hbn_t1")) == ["abide1", "adhd200"]
    assert cortex.lenders("hbn_thickness") == cortex.lenders("hbn_runs_alff") == {}


def test_usual_tests_fail_with_the_noise_of_real_people_and_corrected_ones_do_not(cortex):
    from cortex import People
    from simulations import simulate

    people = People(covariance=cortex.noise("abide1_reho"))
    rates = simulate(cortex, people, 50, "none", [np.random.default_rng([1, i]) for i in range(300)])
    for row in rates:
        assert row["usual"] > 15
        assert row["corrected"] < 8


def test_published_maps(cortex):
    """The counts of the study for 57 maps of the resting brain and 21 maps of disorders."""
    from published_maps import count, disorders, resting

    rest, others = resting(cortex), disorders(FOLDER)
    assert (len(rest), len(others)) == (57, 21)
    assert count(rest) == {"variogram": (21, 5), "spin": (17, 4), "moran": (19, 3)}
    assert count(others) == {"variogram": (4, 3), "spin": (4, 3), "moran": (4, 3)}
    largest = max(r["variogram corrected"] for lender in ("abide1_all", "abide1_raw_scans", "adhd200", "hbn") for r in disorders(FOLDER, lender=lender) if r["map"] in ("bipolar_adults", "depression_adults", "epilepsy_right_temporal"))
    assert largest == pytest.approx(0.034, abs=0.001)  # the three alignments that stay do so with the noise of other people
