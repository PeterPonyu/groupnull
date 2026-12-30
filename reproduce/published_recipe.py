"""Can a map that is published voxel by voxel be tested without its people? Simulated studies with maps of single people. Needs nibabel.

A study draws 100 people of ABIDE-I, gives every map a random sign and computes the t-map of the mean over the voxels of the cortex. A
smooth true map without relation to the axis may be added. The test sees this t-map alone: groupnull.regional_means reads the variance of
the noise from it, and another cohort lends the correlation between parcels. Every map that is called significant is a false alarm.

Get these files first (their terms allow no redistribution here):
  - from the Preprocessed Connectomes Project, pipeline dparsf, strategy nofilt_noglobal: maps of alff or reho, of 100 people at least,
    named like CMU_a_0050642_reho.nii.gz
  - from the CBIG repository (GitHub, ThomasYeoLab/CBIG): Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz

The 400 studies per row take about five minutes; the study used 2,000.

  python reproduce/published_recipe.py --maps FOLDER --measure reho --parcels Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz
"""

from pathlib import Path

import numpy as np
from abide_maps import labels_on_grid, load, without_site_means
from cortex import FIVE, KINDS, Cortex, program, show

import groupnull

TRUE = {"none": 0.0, "weak": 1.0, "strong": 3.0}  # standard deviation of the true map over that of the noise in the parcels


def voxel_field(shape, voxel, smoothness, reach, rng):
    """A random field with a Matern covariance on a grid of voxels, by its spectrum."""
    k2 = sum(np.meshgrid(*[(2 * np.pi * np.fft.fftfreq(n, voxel)) ** 2 for n in shape], indexing="ij"))
    return np.fft.ifftn(np.fft.fftn(rng.standard_normal(shape)) * (2 * smoothness / reach**2 + k2) ** (-(smoothness + 1.5) / 2)).real


def one_study(maps, regions, index, centres, kind, n, rng):
    """t-map of the voxels in a study of n people with random signs, and a true map if there is one."""
    people = maps[rng.permutation(len(maps))[:n]] * (rng.integers(0, 2, n) * 2 - 1)[:, None]
    t = np.sqrt(n) * people.mean(0) / people.std(0, ddof=1)
    if TRUE[kind]:
        size = np.bincount(regions - 1)
        noise = np.bincount(regions - 1, weights=t) / size
        smooth, reach = ((1.5, 15), (2.5, 25))[rng.integers(2)]
        u = voxel_field(tuple(index.max(0) + 17), 3.0, smooth, reach, rng)[tuple(index.T)]
        mean = np.bincount(regions - 1, weights=u) / size
        u = (u - mean.mean()) / mean.std() + np.sqrt(1 / 9) * rng.standard_normal(len(size))[regions - 1]  # with 10% white noise
        t = t + TRUE[kind] * noise.std() * u / np.sqrt(1 + 1 / 9)
    return t


def main():
    parser = program(__doc__, measure="reho", people=100, studies=400)
    parser.add_argument("--maps", type=Path, required=True)
    parser.add_argument("--parcels", type=Path, required=True)
    a = parser.parse_args()
    cortex = Cortex(a.data)
    atlas, atlas_affine = load(a.parcels)
    files = sorted(a.maps.glob(f"*_{a.measure}.nii.gz"))
    first, affine = load(files[0])
    labels = labels_on_grid(atlas.astype(int), atlas_affine, first.shape, affine).reshape(first.shape)
    index = np.argwhere(labels > 0)
    regions, centres = labels[labels > 0], index @ affine[:3, :3].T + affine[:3, 3]
    maps = np.array([load(f)[0][labels > 0] for f in files])
    maps = np.where(maps == 0, np.nan, maps)
    maps = np.nan_to_num((maps - np.nanmean(maps, 1, keepdims=True)) / np.nanstd(maps, 1, keepdims=True))  # every person: mean zero, variance one
    maps = without_site_means(maps, np.array([f.name.rsplit("_", 2)[0] for f in files]))
    print(f"{len(maps)} people, {len(regions)} voxels; {a.studies} studies of {a.people} people per row; false alarms in %")
    lenders, rows = {c: cortex.noise(f"{c}_{a.measure}") for c in FIVE}, []
    for kind in TRUE:
        found = {k: {"usual": 0, **dict.fromkeys(lenders, 0)} for k in KINDS}
        for i in range(a.studies):
            y, variance = groupnull.regional_means(one_study(maps, regions, index, centres, kind, a.people, np.random.default_rng([i, *map(ord, kind)])), regions, centres)
            for k in KINDS:
                for c, noise in lenders.items():
                    r = cortex.test[k](y, variance * noise)
                    found[k][c] += r.p <= 0.05
                found[k]["usual"] += r.p_usual <= 0.05
        rows += [{"true map": kind, "test": k} | {c: 100 * n / a.studies for c, n in v.items()} for k, v in found.items()]
    show(rows, a.out)


if __name__ == "__main__":
    main()
