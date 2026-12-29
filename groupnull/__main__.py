"""Test a map from the command line: groupnull MAP --axis AXIS --surrogates SURROGATES --noise NOISE"""

import argparse
import sys
from pathlib import Path

from .correction import corrected_test, group_map
from .data import MapsAndNoise, read_map, read_table


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="groupnull",
        description="Compare a group brain map with a reference axis: correlation, lambda, and the p-value corrected for the noise of the people.",
    )
    parser.add_argument("map", nargs="?", type=Path, help="file with one value per parcel; leave it out if --people is given")
    parser.add_argument("--column", help="name of the column, if the file of the map has several")
    parser.add_argument("--people", type=Path, help="one map per person (people x parcels); tests the t-map of their average")
    parser.add_argument("--axis", type=Path, help="reference axis, one value per parcel (default: the axis of --data)")
    parser.add_argument(
        "--surrogates",
        default="variogram",
        help="file with one surrogate axis per row, or variogram, spin or moran of --data; take moran if the map varies slowly (range of 30 mm or more)",
    )
    parser.add_argument("--noise", help="file with the noise covariance of the map (parcels x parcels), or a name in --data, such as abide1_reho")
    parser.add_argument("--df", type=float, help="degrees of freedom of the noise covariance (leave it out for borrowed noise)")
    parser.add_argument("--data", type=Path, help="the folder maps_and_noise")
    parser.add_argument("--alternative", default="two-sided", choices=("two-sided", "less", "greater"))
    a = parser.parse_args(argv)
    if (a.map is None) == (a.people is None):
        parser.error("give a map, or one map per person with --people")
    if a.people is None and a.noise is None:
        parser.error("a map needs the covariance of its noise: --noise")
    if a.data is None and a.axis is None:
        parser.error("give an axis with --axis, or the folder maps_and_noise with --data")
    try:
        data = MapsAndNoise(a.data) if a.data else None
        axis = read_map(a.axis) if a.axis else data.axis
        if a.surrogates in ("variogram", "spin", "moran"):
            if data is None:
                parser.error("give a file with surrogate axes, or the folder maps_and_noise with --data")
            surrogates = data.surrogates(a.surrogates)
        else:
            surrogates = read_table(a.surrogates)[0]
        if a.people:
            y, noise, df = group_map(read_table(a.people)[0])
        else:
            y, noise, df = read_map(a.map, a.column), None, a.df
        if a.noise:
            noise, df = (read_table(a.noise)[0] if Path(a.noise).is_file() or data is None else data.noise(a.noise)), a.df
        print(corrected_test(y, axis, surrogates, noise, df, a.alternative))
    except (OSError, ValueError) as error:
        sys.exit(f"groupnull: {error}")


if __name__ == "__main__":
    main()
