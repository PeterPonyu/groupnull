"""Spatial null tests of group brain maps, corrected for the noise of the people behind the map."""

from .calibrated import CalibratedTest, Field, matern
from .correction import CorrectedTest, Result, approximate_lambda, correct_p, corrected_test, false_alarm_rate, group_map, ranked, unit
from .data import MapsAndNoise, read_map, read_table
from .published import difference_noise, regional_means, voxels
from .surrogates import distances, moran_surrogates, variogram_surrogates

__version__ = "1.1.0"
__all__ = [
    "CalibratedTest",
    "CorrectedTest",
    "Field",
    "MapsAndNoise",
    "Result",
    "approximate_lambda",
    "correct_p",
    "corrected_test",
    "difference_noise",
    "distances",
    "false_alarm_rate",
    "group_map",
    "matern",
    "moran_surrogates",
    "ranked",
    "read_map",
    "read_table",
    "regional_means",
    "unit",
    "variogram_surrogates",
    "voxels",
]
