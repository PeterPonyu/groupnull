"""Published maps whose people are not at hand: what the noise of people is in a map of voxels, and in a map of standardized differences.

The correlation of the noise between regions is borrowed from other people in whom the same quantity was measured. Its size is
read from the publication: from the map itself if it holds t- or z-values of voxels, or from the numbers of people.
"""

import numpy as np


def voxels(map_file, atlas_file):
    """Values of a published map at the voxels of an atlas in the same space (nearest voxel), with the region and position (mm) of
    each. Voxels outside the map are nan. Needs the package nibabel."""
    import nibabel

    image, atlas = nibabel.load(map_file), nibabel.load(atlas_file)
    regions = np.rint(np.asarray(atlas.dataobj)).astype(int)
    index = np.argwhere(regions > 0)
    regions = regions[regions > 0]
    centres = nibabel.affines.apply_affine(atlas.affine, index)
    data = np.squeeze(np.asarray(image.dataobj, dtype=float))
    at = np.rint(nibabel.affines.apply_affine(np.linalg.inv(image.affine), centres)).astype(int)
    inside = ((at >= 0) & (at < np.array(data.shape[:3]))).all(1)
    values = np.full(len(at), np.nan)
    values[inside] = data[tuple(at[inside].T)]
    return np.where(values == 0, np.nan, values), regions, centres


def regional_means(values, regions, centres, covered=0.3):
    """Means of a t- or z-map of voxels in every region, and the variance of the noise in such a mean.

    values    t- or z-value of every voxel; nan where the map has none
    regions   number of the region of every voxel, from 1
    centres   position of every voxel in mm, voxels x 3
    covered   a region with values in a smaller share of its voxels gets nan

    In such a map the noise of a voxel has variance one. The mean of a region has less, because the noise differs from voxel to
    voxel: 1 - s, where s is the variance of the noise within a region. s is read from the map as the variance of the values around
    a plane that is fitted in every region. The plane takes out the smooth true map and a part of the noise with it, so the test
    errs on the strict side. Multiply the correlation of the noise between regions by the second number that is returned.
    """
    values, regions, centres = np.asarray(values, dtype=float), np.asarray(regions).astype(int), np.asarray(centres, dtype=float)
    means, left = np.full(regions.max(), np.nan), np.full(regions.max(), np.nan)
    order = np.argsort(regions, kind="stable")
    for j in np.split(order, np.flatnonzero(np.diff(regions[order])) + 1):
        seen = j[np.isfinite(values[j])]
        if regions[j[0]] < 1 or len(seen) < max(covered * len(j), 4):
            continue
        x = np.c_[np.ones(len(seen)), centres[seen] - centres[seen].mean(0)]
        rest = values[seen] - x @ np.linalg.lstsq(x, values[seen], rcond=None)[0]
        means[regions[j[0]] - 1], left[regions[j[0]] - 1] = values[seen].mean(), np.mean(rest**2)
    return means, max(0.0, 1 - float(np.nanmean(left)))


def difference_noise(d, first, second, correlation):
    """Covariance of the noise in a map of standardized mean differences d (Cohen, Hedges) between two groups of people.

    first, second   numbers of people in the two groups, one for all regions or one per region
    correlation     correlation of the noise between regions, borrowed from people in whom the same quantity was measured
    """
    d, first, second = (np.asarray(x, dtype=float) for x in (d, first, second))
    error = np.sqrt(1 / first + 1 / second + d**2 / (2 * (first + second)))
    return np.asarray(correlation, dtype=float) * np.outer(error, error)
