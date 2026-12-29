"""Simulated studies on a simulated cortex: how often do the tests find an axis that is not there, or one that is?"""

import numpy as np
import pytest
from simulated_study import SMOOTH, simulated_cortex, simulated_people

import groupnull

STUDIES = 1000


@pytest.fixture(scope="module")
def cortex():
    return simulated_cortex()


def rates(cortex, excess, true_map=0.0, alignment=0.0, people=50, studies=STUDIES, surrogates=None, seed=0):
    """Share of studies that the usual and the corrected test call significant.

    excess      noise along the axis over noise along a surrogate
    true_map    variance of a smooth true map over that of the noise in the t-map
    alignment   correlation of the true map with the axis
    """
    distance, axis, variogram = cortex
    test, rng = groupnull.CorrectedTest(axis, variogram if surrogates is None else surrogates), np.random.default_rng(seed)
    a, found = groupnull.unit(axis), []
    maps = simulated_people(studies * people, excess, distance, axis, variogram, rng).reshape(studies, people, -1)
    true = SMOOTH.draw(distance, studies, rng)
    if alignment:
        true = groupnull.unit(true - np.outer(groupnull.unit(true) @ a, a) * np.linalg.norm(true - true.mean(1, keepdims=True), axis=1)[:, None])
        true = np.sqrt(len(a)) * (alignment * a + np.sqrt(1 - alignment**2) * true)
    for x, u in zip(maps, true):
        t_map, noise, df = groupnull.group_map(x)
        r = test(t_map + np.sqrt(true_map) * u, noise, df)
        found.append((r.p_usual <= 0.05, r.p <= 0.05))
    return np.mean(found, axis=0)


def test_the_usual_test_fails_and_the_corrected_test_holds(cortex):
    usual, corrected = rates(cortex, excess=3)
    assert usual > 0.20
    assert 0.025 < corrected < 0.07


def test_with_a_true_map_that_has_nothing_to_do_with_the_axis(cortex):
    usual, corrected = rates(cortex, excess=3, true_map=1)
    assert usual > 0.10
    assert 0.025 < corrected < 0.07


def test_other_surrogates(cortex):
    """Surrogates that are drawn from a random field instead of matching the variogram."""
    surrogates = SMOOTH.draw(cortex[0], 1000, np.random.default_rng(9))
    usual, corrected = rates(cortex, excess=3, surrogates=surrogates)
    assert usual > 0.15
    assert 0.02 < corrected < 0.07


def test_ordinary_noise_needs_no_correction(cortex):
    usual, corrected = rates(cortex, excess=1)
    assert 0.02 < usual < 0.08
    assert 0.01 < corrected <= usual


def test_strong_alignments_are_still_found(cortex):
    usual, corrected = rates(cortex, excess=3, true_map=20, alignment=0.7, studies=300)
    assert corrected > 0.9 * usual
    assert corrected > 0.8
