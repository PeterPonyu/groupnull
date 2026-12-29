"""Maps of how well age is predicted in every parcel, against the axis.

All p are one-sided, for a negative correlation.

  python reproduce/age_maps.py [--calibrated]
"""

import numpy as np
from cortex import Cortex, program, show

import groupnull


def noise_covariance(cortex, name):
    """Covariance of the bootstrap maps, from their correlation and standard errors."""
    folder = cortex.folder / "age_maps"
    error = groupnull.read_map(folder / "maps.csv", f"{name}_se")
    return groupnull.read_table(folder / f"noise_{name}.csv.gz")[0] * np.outer(error, error)


def row(name, y, noise, tests, calibrated=None):
    r, spin = tests["variogram"](y, noise), tests["spin"](y, noise)
    out = {"map": name, "mean R2": float(y.mean()), "correlation": r.rho, "lambda": r.lam, "share of noise": r.noise_share, "p, variogram": r.p_usual, "p, corrected": r.p, "p, spin": spin.p_usual, "p, spin corrected": spin.p}
    if calibrated:
        p = calibrated(y)
        out |= {"p, calibrated": p, "p, calibrated corrected": float(groupnull.correct_p(p, r.lam, "less"))}
    return out


def main():
    parser = program(__doc__)
    parser.add_argument("--calibrated", action="store_true", help="also the calibrated test, with 20,000 simulated maps")
    a = parser.parse_args()
    cortex = Cortex(a.data)
    tests = {k: groupnull.CorrectedTest(cortex.axis, cortex.surrogates(k), "less") for k in ("variogram", "spin")}
    calibrated = groupnull.CalibratedTest(cortex.axis, cortex.surrogates("variogram"), cortex.distance, maps=20000, alternative="less") if a.calibrated else None
    values, names = groupnull.read_table(cortex.folder / "age_maps/maps.csv")
    noise = {k[:-3]: noise_covariance(cortex, k[:-3]) for k in names if k.endswith("_se")}
    rows = [row(k, values[:, names.index(k)], c, tests, calibrated) for k, c in noise.items()]
    print("Features of one frozen network, with the noise of the same people")
    show(rows, a.out)
    values, names = groupnull.read_table(cortex.folder / "age_maps/other_features.csv")
    print("\nOther features of the same scans, with the noise of the map above")
    show([row(k, y, noise[k.split(":")[0]], tests, calibrated) for k, y in zip(names, values.T)])


if __name__ == "__main__":
    main()
