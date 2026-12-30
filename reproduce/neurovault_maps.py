"""Regional averages of the published maps of the resting brain, from the images in NeuroVault. Needs the package nibabel.

Get the parcels first: Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz from the CBIG repository (GitHub,
ThomasYeoLab/CBIG). The images are named ID.nii.gz after their number in NeuroVault; --download gets those that are missing (57 images,
about 60 MB). It writes the averages, and the variance of the noise in such an average, as published/resting_maps.csv and
published/resting_index.csv in the folder maps_and_noise have them.

  python reproduce/neurovault_maps.py --parcels Schaefer2018_400Parcels_17Networks_order_FSLMNI152_1mm.nii.gz --images neurovault --download
"""

import json
import shutil
import urllib.request
from pathlib import Path

import numpy as np
from cortex import program, show
from published_maps import index

import groupnull


def download(image, file):
    """The image with this number, by the address that NeuroVault gives for it."""

    def get(address):
        return urllib.request.urlopen(urllib.request.Request(address, headers={"User-Agent": "groupnull"}), timeout=300)

    with get(f"https://neurovault.org/api/images/{image}/?format=json") as r:
        address = json.load(r)["file"].replace("http://", "https://")
    with get(address) as r, open(file, "wb") as f:
        shutil.copyfileobj(r, f)


def main():
    parser = program(__doc__)
    parser.add_argument("--parcels", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=Path("neurovault"), help="folder with the images")
    parser.add_argument("--download", action="store_true", help="get the images that are missing")
    a = parser.parse_args()
    a.images.mkdir(exist_ok=True)
    folder, columns, rows = a.data / "published", {}, []
    for m in index(folder / "resting_index.csv"):
        file = a.images / f"{m['image']}.nii.gz"
        if not file.exists():
            if not a.download:
                raise SystemExit(f"{file} is missing; --download gets it")
            download(m["image"], file)
        y, variance = groupnull.regional_means(*groupnull.voxels(file, a.parcels))
        stored = groupnull.read_map(folder / "resting_maps.csv", m["name"])
        columns[m["name"]] = y
        rows.append({"map": m["name"], "parcels": int(np.isfinite(y).sum()), "noise variance": variance, "deposited": float(m["noise_variance"]), "largest difference of a parcel": float(np.nanmax(np.abs(y - stored)))})
    show(rows)
    if a.out:
        show([{k: float(v[i]) for k, v in columns.items() if np.isfinite(v[i])} for i in range(len(y))], a.out, quiet=True)


if __name__ == "__main__":
    main()
