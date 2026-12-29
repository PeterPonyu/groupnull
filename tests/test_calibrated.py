import numpy as np
import pytest
from simulated_study import simulated_cortex

import groupnull


@pytest.fixture(scope="module")
def cortex():
    return simulated_cortex()


def test_fit_recovers_the_field(cortex):
    distance, axis, surrogates = cortex
    test = groupnull.CalibratedTest(axis, surrogates, distance, maps=200)
    rng = np.random.default_rng(1)
    lengths = {length: np.median([test.fit(y).length for y in groupnull.Field(1.5, length, 0.1).draw(distance, 40, rng)]) for length in (8, 30)}
    assert 5 < lengths[8] < 12
    assert 18 < lengths[30] < 48


def test_level_for_smooth_maps(cortex):
    distance, axis, surrogates = cortex
    test = groupnull.CalibratedTest(axis, surrogates, distance, maps=400)
    maps = groupnull.Field(2.5, 15, 0.1).draw(distance, 300, np.random.default_rng(2))
    p = test(maps)
    assert p[:3].tolist() == [test(y) for y in maps[:3]]
    assert 0.01 < (p <= 0.05).mean() < 0.10
    assert 0.42 < p.mean() < 0.58


def test_one_sided(cortex):
    distance, axis, surrogates = cortex
    y = -axis + 0.5 * axis.std() * np.random.default_rng(3).normal(size=len(axis))
    p = {side: groupnull.CalibratedTest(axis, surrogates, distance, maps=300, alternative=side)(y) for side in ("less", "greater", "two-sided")}
    assert p["less"] == pytest.approx(1 / 301)
    assert p["greater"] == 1
    assert p["two-sided"] < 0.02
