"""The noise in published maps: of regional means in maps of voxels, and of standardized differences."""

import numpy as np
import pytest

import groupnull


def test_variance_of_a_regional_mean():
    rng = np.random.default_rng(1)
    grid = np.argwhere(np.ones((60, 6, 6))) * 3.0  # ten regions of 6 x 6 x 6 voxels
    regions = (grid[:, 0] // 18).astype(int) + 1
    shared = 0.6  # variance that the voxels of a region share; the rest differs from voxel to voxel
    found, means = [], []
    for _ in range(200):
        noise = np.sqrt(shared) * rng.standard_normal(10)[regions - 1] + np.sqrt(1 - shared) * rng.standard_normal(len(grid))
        true = 0.2 * grid[:, 1] + 0.1 * grid[:, 2]  # a smooth true map, much larger than the noise
        y, variance = groupnull.regional_means(noise + true, regions, grid)
        found.append(variance)
        means.append(y)
    assert np.mean(found) == pytest.approx(shared, abs=0.02)
    assert np.var(means, axis=0).mean() == pytest.approx(shared, abs=0.08)


def test_regions_without_enough_voxels_are_empty():
    regions, centres = np.repeat([1, 2, 3], 100), np.random.default_rng(2).uniform(0, 9, (300, 3))
    values = np.where(np.arange(300) < 180, 1.0, np.nan)
    values[100:180] += np.random.default_rng(3).standard_normal(80)
    y, _ = groupnull.regional_means(values, regions, centres)
    assert np.isfinite(y).tolist() == [True, True, False]


def test_noise_of_a_standardized_difference():
    rng, n1, n2, d = np.random.default_rng(4), 60, 90, 0.8
    a, b = rng.standard_normal((20000, n1)) + d, rng.standard_normal((20000, n2))
    pooled = np.sqrt(((n1 - 1) * a.var(1, ddof=1) + (n2 - 1) * b.var(1, ddof=1)) / (n1 + n2 - 2))
    observed = np.var((a.mean(1) - b.mean(1)) / pooled)
    noise = groupnull.difference_noise([d, d], n1, [n2, n2], np.array([[1, 0.5], [0.5, 1]]))
    assert noise[0, 0] == pytest.approx(observed, rel=0.05)
    assert noise[0, 1] == pytest.approx(noise[0, 0] / 2)
