import numpy as np
import pytest
from simulated_study import SMOOTH, simulated_cortex

import groupnull
from groupnull.surrogates import Variogram


@pytest.fixture(scope="module")
def cortex():
    return simulated_cortex()


def test_surrogates_have_the_values_and_the_variogram_of_the_axis(cortex):
    distance, axis, surrogates = cortex
    assert surrogates.shape == (1000, len(axis))
    assert np.allclose(np.sort(surrogates, axis=1), np.sort(axis))
    variogram = Variogram(distance)
    target, mine = variogram(axis) / axis.var(), variogram(surrogates).mean(0) / axis.var()
    shuffled = variogram(np.array([np.random.default_rng(i).permutation(axis) for i in range(200)])).mean(0) / axis.var()
    near = slice(0, 10)  # neighbouring parcels, where a shuffled axis is much too rough
    assert np.abs(mine - target)[near].mean() < 0.3 * np.abs(shuffled - target)[near].mean()


def test_surrogates_have_no_common_direction(cortex):
    _, axis, surrogates = cortex
    r = groupnull.unit(surrogates) @ groupnull.unit(axis)
    assert abs(r.mean()) < 0.05


def test_same_seed_same_surrogates(cortex):
    distance, axis, surrogates = cortex
    assert np.array_equal(surrogates[:60], groupnull.variogram_surrogates(axis, distance, n=60))
    assert not np.array_equal(surrogates[:60], groupnull.variogram_surrogates(axis, distance, n=60, seed=1))


def test_surrogates_of_a_map(cortex):
    y = SMOOTH.draw(cortex[0], 1, np.random.default_rng(4))[0]
    m = groupnull.variogram_surrogates(y, cortex[0], n=50, neighbours=[3, 6, 12, 25, 50, 100], exact_values=False)
    assert m.shape == (50, len(y))
    assert not np.allclose(np.sort(m[0]), np.sort(y))


def test_moran_surrogates(cortex):
    distance, axis, _ = cortex
    m = groupnull.moran_surrogates(axis, distance, n=300)
    assert m.shape == (300, len(axis))
    assert m.mean(1) == pytest.approx(np.full(300, axis.mean()))
    assert m.var(1) == pytest.approx(np.full(300, axis.var()))
    weight = 1 / (distance + np.diag(np.full(len(axis), np.inf)))
    moran = [(groupnull.unit(x) @ weight * groupnull.unit(x)).sum(-1) for x in (m, axis)]
    assert moran[0] == pytest.approx(np.full(300, moran[1]))  # the same spatial autocorrelation
    assert abs((groupnull.unit(m) @ groupnull.unit(axis)).mean()) < 0.05


def test_wrong_distances(cortex):
    with pytest.raises(ValueError, match="distances between"):
        groupnull.variogram_surrogates(cortex[1], cortex[0][:50, :50])
