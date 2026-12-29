"""People's maps of ABIDE-I from public files, as input for claims.py and simulations.py. Needs the package nibabel.

Get these files first (their terms allow no redistribution here):
  - from the Preprocessed Connectomes Project, pipeline dparsf, strategy nofilt_noglobal: the folders alff, falff, reho, lfcd,
    degree_weighted, eigenvector_weighted, vmhc and func_mask, and the table Phenotypic_V1_0b_preprocessed1.csv
  - from the CBIG repository (GitHub, ThomasYeoLab/CBIG): Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz

  python reproduce/abide_maps.py --derivatives nofilt_noglobal --phenotypes Phenotypic_V1_0b_preprocessed1.csv --parcels Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz

It writes abide1_people.npz for claims.py (678 people), and one file per measure for simulations.py --maps, such as abide1_reho.npy
(760 people). These files hold data of single people. Keep them to yourself.

By default every person's map gets mean zero and variance one over the parcels. With --scaling mean it is divided by its mean, the
other common choice, and with --scaling none it stays in the units of the scanner. The usual test fails and the corrected test holds
with all three. Three claims pass the corrected test with the first two scalings, and one without scaling.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

MEASURES = {"alff": "alff", "falff": "falff", "reho": "reho", "lfcd": "lfcd", "degree_weighted": "degree", "eigenvector_weighted": "eigenvector", "vmhc": "vmhc"}


def load(path):
    import nibabel

    image = nibabel.load(path)
    return np.nan_to_num(np.asarray(image.dataobj, dtype=float), posinf=0, neginf=0), image.affine


def labels_on_grid(labels, labels_affine, shape, affine):
    """Parcel of every voxel of a coarser grid: the most frequent label among the 27 atlas voxels around its centre."""
    centre = affine[:3, :3] @ np.indices(shape).reshape(3, -1) + affine[:3, 3:]
    to_atlas = np.linalg.inv(labels_affine)
    index = np.rint(to_atlas[:3, :3] @ centre + to_atlas[:3, 3:]).astype(int)
    votes = np.zeros((27, index.shape[1]), dtype=int)
    for v, step in enumerate(np.ndindex(3, 3, 3)):
        k = index + np.array(step)[:, None] - 1
        inside = ((k >= 0) & (k < np.array(labels.shape)[:, None])).all(0)
        votes[v, inside] = labels[tuple(k[:, inside])]
    out = np.zeros(index.shape[1], dtype=int)
    for j in np.flatnonzero(votes.any(0)):
        out[j] = np.bincount(votes[:, j]).argmax()
    return out


def parcel_means(maps, mask, labels, parcels=400):
    """Mean of every map in the masked voxels of every parcel (maps x parcels), and the share of the parcel that the mask covers."""
    inside = np.where(mask.ravel() > 0, labels, 0)
    count = np.bincount(inside, minlength=parcels + 1)[1:]
    means = [np.bincount(inside, weights=m.ravel(), minlength=parcels + 1)[1:] / np.maximum(count, 1) for m in maps]
    return np.array(means), count / np.bincount(labels, minlength=parcels + 1)[1:]


def scaled(maps, coverage, kind="standard"):
    """Each person's map with mean zero and variance one over the parcels ("standard"), divided by its mean ("mean") or as it is
    ("none"). Parcels that are covered by less than 30% get the mean of the map."""
    x = np.where(coverage >= 0.3, maps, np.nan)
    mean = np.nanmean(x, 1, keepdims=True)
    if kind == "standard":
        x = (x - mean) / np.nanstd(x, 1, keepdims=True)
    elif kind == "mean":
        x = x / mean
    return np.where(np.isnan(x), np.nanmean(x, 1, keepdims=True), x)


def without_site_means(maps, site):
    maps = maps.copy()
    for s in np.unique(site):
        maps[site == s] -= maps[site == s].mean(0)
    return maps


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("derivatives", "phenotypes", "parcels"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--scaling", choices=("standard", "mean", "none"), default="standard", help="of every person's map (default: standard)")
    parser.add_argument("--out", type=Path, default=Path("."), help="folder for the results")
    a = parser.parse_args()
    atlas, atlas_affine = load(a.parcels)
    with open(a.phenotypes, newline="") as f:
        rows = {r["FILE_ID"]: r for r in csv.DictReader(f)}
    files = sorted((a.derivatives / "alff").glob("*_alff.nii.gz"))
    maps, coverage, x, site, labels = [], [], [], [], None
    for file in files:
        name = file.name[: -len("_alff.nii.gz")]
        mask, affine = load(a.derivatives / "func_mask" / f"{name}_func_mask.nii.gz")
        if labels is None:
            labels = labels_on_grid(atlas.astype(int), atlas_affine, mask.shape, affine)
        m, c = parcel_means([load(a.derivatives / k / f"{name}_{k}.nii.gz")[0] for k in MEASURES], mask, labels)
        r = rows.get(name, {})
        number = [float(r.get(k) or "nan") for k in ("DX_GROUP", "AGE_AT_SCAN", "SEX", "func_mean_fd")]
        maps.append(m)
        coverage.append(c)
        x.append([number[0] == 1 if number[0] > 0 else np.nan, number[1], number[2] == 1 if number[2] > 0 else np.nan, np.log(number[3] + 0.01)])
        site.append(name.rsplit("_", 1)[0])
    maps, coverage, x, site = np.array(maps), np.array(coverage), np.array(x, dtype=float), np.array(site)

    covered = (coverage < 0.3).sum(1) <= 5
    noise = covered & np.isin(site, [s for s in np.unique(site) if (site[covered] == s).sum() >= 5])
    for j, name in enumerate(MEASURES.values()):
        np.save(a.out / f"abide1_{name}.npy", without_site_means(scaled(maps[noise, j], coverage[noise], a.scaling), site[noise]))
    known = covered & np.isfinite(x).all(1)
    claims = known & np.isin(site, [s for s in np.unique(site) if min(((site == s) & known & (x[:, 0] == g)).sum() for g in (0, 1)) >= 3])
    people = np.stack([scaled(maps[claims, j], coverage[claims], a.scaling) for j in range(len(MEASURES))], axis=1)
    number = np.unique(site[claims], return_inverse=True)[1]
    group = np.unique(np.c_[number, x[claims, 0].astype(int)], axis=0, return_inverse=True)[1].ravel()  # site and diagnosis
    names = {"cohort": "abide1", "measures": list(MEASURES.values()), "contrasts": ["autism", "age", "sex"]}
    np.savez(a.out / "abide1_people.npz", maps=people, x=x[claims], site=number, group=group, **names)
    print(f"{len(files)} people read, {noise.sum()} for the simulations, {claims.sum()} for the claims")


if __name__ == "__main__":
    main()
