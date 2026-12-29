import warnings

import numpy as np
import pytest
from scipy.stats import rankdata, ttest_1samp, ttest_ind

import groupnull


# The next three functions are the code of the simulations in the study. The package must give the same numbers, also when the axis,
# its surrogates or the map have equal values.
def simulation_ranks(m):
    r = np.empty(m.shape)
    np.put_along_axis(r, np.argsort(m, 1), np.arange(m.shape[1]) - (m.shape[1] - 1) / 2.0, 1)
    return r / np.linalg.norm(r[0])


def simulation_inflation(y, people, axis, surrogates):
    """Correlation, null correlations, added variance, lambda. people: standardised residual maps, one row per person."""
    ax, m, r = simulation_ranks(axis[None])[0], simulation_ranks(surrogates), simulation_ranks(y[None])[0]
    s = ((y - y.mean()) ** 2).sum()
    along = lambda rows: ((rows @ people.T) ** 2).sum(1) / (len(people) - 1)
    a = float(along(ax[None])[0]) / s
    k = m @ r
    v = float((k**2).mean())
    x = max(0.0, a + max(0.0, v - float(along(m).mean()) / s) - v)
    return float(r @ ax), k, x, 1 + x / v


def simulation_test(y, people, axis, surrogates, rng):
    rho, k, x, lam = simulation_inflation(y, people, axis, surrogates)
    null = k + np.sqrt(x) * rng.standard_t(len(people) - 1, len(k))
    return rho, lam, (1 + (np.abs(null) >= abs(rho)).sum()) / (1 + len(null))


def short_version(y, noise, df, axis, surrogates, rng):
    """The test in its short form. Equal values share their mean rank."""

    def rank(x):
        x = rankdata(x, axis=-1) - (y.size + 1) / 2
        return x / np.linalg.norm(x, axis=-1, keepdims=True)

    size, a, m = np.sum((y - y.mean()) ** 2), rank(axis), rank(surrogates)
    r, k = rank(y) @ a, m @ rank(y)
    v = np.mean(k**2)
    real, random = a @ noise @ a / size, np.mean(np.sum((m @ noise) * m, axis=1)) / size
    needed = max(v, real, v + real - random)
    k = k + np.sqrt(needed - v) * rng.standard_t(df, len(k))
    return r, needed / v, (1 + np.sum(abs(k) >= abs(r))) / (1 + len(k))


def study(seed, people=40, parcels=100, surrogates=300):
    """A t-map with its covariance and residual maps, an axis with ties, and surrogate axes."""
    rng = np.random.default_rng(seed)
    axis = np.round(np.sort(rng.normal(size=parcels)), 1)
    maps = rng.normal(size=(people, parcels)) + rng.normal(size=(people, 1)) * axis * rng.uniform(0, 1)
    t_map, residuals, df = groupnull.group_map(maps)
    return t_map, axis, np.array([rng.permutation(axis) for _ in range(surrogates)]), residuals, df


@pytest.mark.parametrize("seed", range(12))
def test_same_numbers_as_the_simulation_code_with_ties(seed):
    y, axis, surrogates, residuals, df = study(seed)
    assert len(np.unique(axis)) < len(axis)
    if seed % 2:
        y = np.round(y, 1)
        assert len(np.unique(y)) < len(y)
    people = residuals * np.sqrt(df)
    expected = simulation_test(y, people, axis, surrogates, np.random.default_rng(seed))
    for noise in (residuals, residuals.T @ residuals):
        r = groupnull.corrected_test(y, axis, surrogates, noise, df, rng=np.random.default_rng(seed))
        assert (r.rho, r.lam, r.p) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_same_numbers_as_the_short_version(seed):
    y, axis, surrogates, residuals, df = study(seed)
    y = np.round(y, 1)
    expected = short_version(y, residuals.T @ residuals, df, axis, surrogates, np.random.default_rng(seed))
    r = groupnull.corrected_test(y, axis, surrogates, residuals, df, rng=np.random.default_rng(seed), ties="average")
    assert (r.rho, r.lam, r.p) == pytest.approx(expected, abs=1e-12)


def test_many_equal_values():
    y, axis, surrogates, residuals, df = study(1)
    y = np.where(np.abs(y) < 0.7, 0, y)
    with pytest.warns(UserWarning, match="parcels of the map have the same value"):
        groupnull.corrected_test(y, axis, surrogates, residuals, df)
    r = groupnull.corrected_test(y, axis, surrogates, residuals, df, ties="average")
    assert r.rho == pytest.approx(np.corrcoef(rankdata(y), rankdata(axis))[0, 1])


def test_default_p_is_the_average_over_the_added_noise():
    y, axis, surrogates, residuals, df = study(3)
    drawn = [groupnull.corrected_test(y, axis, surrogates, residuals, df, rng=np.random.default_rng(i)).p for i in range(300)]
    result = groupnull.corrected_test(y, axis, surrogates, residuals, df)
    assert result.lam > 1.2
    assert result.p == pytest.approx(np.mean(drawn), abs=0.003)
    assert result.p == groupnull.corrected_test(y, axis, surrogates, residuals, df).p


def test_residual_maps_and_covariance_give_the_same_result():
    y, axis, surrogates, residuals, df = study(4)
    a, b = (groupnull.corrected_test(y, axis, surrogates, noise, df) for noise in (residuals, residuals.T @ residuals))
    assert (a.rho, a.lam, a.p, a.noise_share, a.excess) == pytest.approx((b.rho, b.lam, b.p, b.noise_share, b.excess))


def test_units_do_not_matter_if_map_and_covariance_share_them():
    y, axis, surrogates, residuals, df = study(5)
    a = groupnull.corrected_test(y, axis, surrogates, residuals.T @ residuals, df)
    b = groupnull.corrected_test(7 * y + 3, axis, surrogates, 49 * residuals.T @ residuals, df)
    assert (a.lam, a.p) == pytest.approx((b.lam, b.p))
    for people in (10, 1000):  # the covariance of people was not divided by their number
        for noise in (residuals, residuals.T @ residuals):
            with pytest.warns(UserWarning, match="same units"):
                groupnull.corrected_test(residuals[0] / np.linalg.norm(residuals[0]) * np.sqrt(len(y) / people), axis, surrogates, noise, df)


def test_without_noise_it_is_the_usual_test():
    y, axis, surrogates, residuals, df = study(6)
    r = groupnull.corrected_test(y, axis, surrogates, 1e-12 * np.eye(len(y)))
    null = simulation_ranks(surrogates) @ simulation_ranks(y[None])[0]
    rho = simulation_ranks(axis[None])[0] @ simulation_ranks(y[None])[0]
    assert r.lam == pytest.approx(1)
    assert r.p == pytest.approx(r.p_usual, abs=0.005)
    assert r.p_usual == pytest.approx((1 + (np.abs(null) >= abs(rho)).sum()) / (1 + len(surrogates)))


def test_missing_parcels_are_left_out():
    y, axis, surrogates, residuals, df = study(7)
    keep = np.ones(len(y), bool)
    keep[[3, 17, 40]] = False
    expected = groupnull.corrected_test(y[keep], axis[keep], surrogates[:, keep], residuals[:, keep], df)
    y[3], axis[17] = np.nan, np.nan
    surrogates[5, 40] = np.nan
    for noise in (residuals, residuals.T @ residuals):
        result = groupnull.corrected_test(y, axis, surrogates, noise, df)
        assert result.parcels == len(y) - 3
        assert result.p == pytest.approx(expected.p)


def test_surrogates_in_columns():
    y, axis, surrogates, residuals, df = study(8)
    a, b = (groupnull.corrected_test(y, axis, m, residuals, df) for m in (surrogates, surrogates.T))
    assert a == b


def test_one_sided():
    y, axis, surrogates, residuals, df = study(9)
    y = y - 3 * axis
    less, greater, both = (groupnull.corrected_test(y, axis, surrogates, residuals, df, side) for side in ("less", "greater", "two-sided"))
    assert less.rho < 0
    assert less.p < both.p < greater.p
    assert less.p + greater.p == pytest.approx(1, abs=0.01)
    flipped = groupnull.corrected_test(-y, axis, surrogates, residuals, df, "greater")
    assert flipped.p == pytest.approx(less.p)


def test_group_map_is_the_usual_t_test():
    rng = np.random.default_rng(1)
    maps, patient = rng.normal(size=(30, 12)), np.arange(30) < 13
    t_map, residuals, df = groupnull.group_map(maps)
    assert t_map == pytest.approx(ttest_1samp(maps, 0).statistic)
    assert residuals.T @ residuals == pytest.approx(np.corrcoef(maps.T))
    assert df == 29
    mean, residuals, _ = groupnull.group_map(maps, statistic="effect")
    assert mean == pytest.approx(maps.mean(0))
    assert residuals.T @ residuals == pytest.approx(np.cov(maps.T) / 30)
    t_map, _, df = groupnull.group_map(maps, design=np.c_[np.ones(30), patient], contrast=[0, 1])
    assert t_map == pytest.approx(ttest_ind(maps[patient], maps[~patient]).statistic)
    assert df == 28


def test_group_map_refuses_a_contrast_that_the_design_cannot_estimate():
    maps, group = np.random.default_rng(2).normal(size=(20, 5)), np.arange(20) < 10
    with pytest.raises(ValueError, match="cannot separate"):
        groupnull.group_map(maps, design=np.c_[np.ones(20), group, ~group], contrast=[0, 1, 0])


def test_error_rate_and_correction_of_a_p_value():
    assert groupnull.false_alarm_rate(np.array([1, 2, 4])) == pytest.approx([0.05, 0.166, 0.327], abs=0.001)
    assert groupnull.correct_p(0.05, 1) == pytest.approx(0.05)
    assert groupnull.correct_p(0.05, 4) == pytest.approx(0.327, abs=0.001)  # what is significant by the usual test alone
    assert groupnull.correct_p(0.025, 4, "less") == pytest.approx(0.327 / 2, abs=0.001)


def test_approximation_from_the_t_map_alone():
    t_map = np.random.default_rng(3).normal(size=400) * np.sqrt(2.3)
    t_map *= np.sqrt(2.3 / t_map.var())
    assert groupnull.approximate_lambda(t_map, 3) == pytest.approx(1 + 2 / 2.3)
    assert groupnull.approximate_lambda(t_map, 0.8) == 1


def test_wrong_shapes_are_explained():
    y, axis, surrogates, residuals, df = study(10)
    with pytest.raises(ValueError, match="surrogates are"):
        groupnull.corrected_test(y, axis, surrogates[:, :50], residuals)
    with pytest.raises(ValueError, match="the map 59"):
        groupnull.corrected_test(y[:59], axis, surrogates, residuals)
    with pytest.raises(ValueError, match="constant"):
        groupnull.corrected_test(0 * y, axis, surrogates, residuals)
    with pytest.raises(ValueError, match="alternative"):
        groupnull.corrected_test(y, axis, surrogates, residuals, alternative="left")


def test_no_warning_in_normal_use():
    y, axis, surrogates, residuals, df = study(11)
    pattern = groupnull.unit(axis)
    one_pattern = np.outer(pattern, pattern) + 1e-4 * np.eye(len(axis))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        print(groupnull.corrected_test(y, axis, surrogates, residuals, df))
        groupnull.corrected_test(0.1 * pattern + 0.001 * y, axis, surrogates, one_pattern)  # a map with one pattern of noise is often that weak
