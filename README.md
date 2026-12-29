# groupnull

Does a group brain map follow a cortical axis? `groupnull` is a spatial null test that also counts the people behind the map.

A spatial null test compares the correlation of a map with an axis, such as the sensorimotor–association axis, to its correlations with surrogate axes that are as smooth. In maps of groups of people a second source of variance counts: people differ more along the real axis than along a surrogate. `groupnull` adds this variance to the test, which keeps the rate of false alarms at or below the level you choose. It needs

- the **map**, one value per parcel or vertex,
- the **axis**, and **surrogate axes** from any toolbox (variogram, Moran, spin, ...),
- the **covariance of the noise** between parcels, from the people behind the map or from the same measure in other people.

It returns the rank correlation ρ, the corrected *p*, and λ, the factor by which the people behind the map raise the variance of ρ. Nothing is fitted, and a map of 400 parcels takes less than a tenth of a second.

## Start

```bash
pip install .
python examples/simulated_study.py --save my_study
```

Python 3.10 or later, NumPy and SciPy. The example simulates 500 studies in which nothing follows the axis, takes about ten seconds, and writes the maps of one of them to `my_study`:

```text
One of 500 studies in which nothing follows the axis:
correlation with the axis   -0.51
p, usual spatial null test  0.044
noise of people             60% of the map, 2.7 times as strong along the axis as along a surrogate
lambda                      1.36
p, corrected                0.095
```

## Test your own map

Put your own files in the place of those in `my_study`: `people.csv` (one person per row, one parcel per column), `axis.csv` (one value per parcel) and `surrogates.csv.gz` (one surrogate axis per row).

```bash
groupnull --people my_study/people.csv --axis my_study/axis.csv --surrogates my_study/surrogates.csv.gz
```

```python
import groupnull

maps, _ = groupnull.read_table("my_study/people.csv")                 # people x parcels
axis = groupnull.read_map("my_study/axis.csv")
surrogates, _ = groupnull.read_table("my_study/surrogates.csv.gz")    # surrogates x parcels, or its transpose

t_map, noise, df = groupnull.group_map(maps)                          # or group_map(maps, design, contrast)
result = groupnull.corrected_test(t_map, axis, surrogates, noise, df)
print(result)                                                         # result.rho, result.lam, result.p, result.p_usual
```

| Map | Noise covariance (parcels × parcels) |
|---|---|
| *t*-map of a mean, a group difference or a regression | correlation of the residuals; `group_map` returns map, noise and degrees of freedom |
| average, or a regression weight | covariance of people divided by their number; `group_map(..., statistic="effect")` |
| anything else that is computed from people, such as the accuracy of a model in each region | covariance of the maps from a bootstrap of the people |
| published *t*-map without the people | the covariance of the same measure in other people |

Map and covariance must have the same units and the same order of parcels. Bring the maps of all people to the same scale first: mean zero and variance one over the parcels, or divided by their mean.

### If you have only the map

The folder `maps_and_noise` ([Data](#data)) has the sensorimotor–association axis in the 400 parcels of Schaefer et al. (17-network order), 1,000 surrogates of each kind, and the noise of people for 28 sources: resting-state measures, T1-weighted signal, regional brain age and cortical thickness. `noise/later` has 13 more from raw anatomical scans, named as `later/hbn_volume`. This tests a *t*-map with the noise of its measure, degree centrality:

```bash
groupnull maps_and_noise/contrasts/t_maps.csv --column degree_autism --data maps_and_noise --noise abide1_degree
```

Take the noise of the same measure. If several cohorts have it, take the one with the largest `excess_variogram` in `noise/index.csv`. `groupnull.MapsAndNoise("maps_and_noise")` reads the folder in Python. If a publication gives only a *p*-value, `groupnull.correct_p(p, lam)` corrects it for a given λ.

### Which surrogates

Randomise the axis, not the map. `groupnull.variogram_surrogates(axis, distance)` and `groupnull.moran_surrogates(axis, distance)` make two kinds from the distances between parcels, which `groupnull.distances(coordinates)` computes from their centres in mm.

If the map varies slowly over the cortex, with a range of about 30 mm or more, use Moran surrogates (`--surrogates moran`) or the calibrated test (`groupnull.CalibratedTest`). Both allow for a true map that is itself very smooth, which the noise of the people does not cover.

## Reading the result

λ is the variance that ρ has when nothing is aligned, divided by the variance that the surrogates assume.

| λ | False alarms of the usual test at 5% |
|---|---|
| 1 | 5%: it is right |
| 1.5 | 11% |
| 2 | 17% |
| 4 | 33% |

- The corrected test keeps its level: 2 to 4% false alarms at 5% in maps without a true effect.
- Its power grows with the number of people behind the map, because their noise shrinks.
- It answers one question: does the map follow this axis? Choose the axis before looking at the map, and use a separate test for whether the map differs from zero.

## Recompute the results

The programs in `reproduce/` need only the folder `maps_and_noise` in the working folder. Without options they run a small version and say in their first lines how to run the full one. `--out FILE.csv` stores the table.

| Program | What it computes | Minutes |
|---|---|---|
| `simulations.py` | studies with the noise of people: false alarms, detections, λ, borrowed noise | 2 |
| `claims.py` | maps of autism, age, sex and psychopathology in six cohorts | under 1 |
| `ten_tests.py` | ten tests of the same simulated studies | 6 |
| `derivation.py` | every step of the calculation against simulated maps | under 1 |
| `other_axes.py` | ten other maps of the cortex in place of the axis; larger parcels | under 1 |
| `null_maps.py` | randomized maps instead of randomized axes | 3 |
| `smooth_maps.py` | true maps from smooth to very smooth, alone and with the noise of people | 2 |
| `noise.py` | noise along the axis against smooth noise; a covariance from your own people | under 1 |
| `other_forms.py` | two other ways to bring people into the test | 3 |
| `age_maps.py` | maps of how well age is predicted | under 1 |
| `open_cohorts.py`, `abide_maps.py` | rebuild people's maps of five open cohorts and of ABIDE-I from public files, for `claims.py` and `simulations.py` | – |

`pip install ".[test]"` and `python -m pytest` run the tests, which take about a minute.

## Data

- `maps_and_noise`: group maps, surrogate axes and noise covariances, https://doi.org/10.5281/zenodo.25735559
- `source_data`: the numbers behind the results, https://doi.org/10.6084/m9.figshare.35508181

Unpack both next to this file. They describe groups of people; no scan, identifier or value of a single person is included.

## Licence and citation

The code is under the MIT licence, `source_data` under CC BY 4.0, and `maps_and_noise` under CC BY-NC-SA 4.0, as the cohorts behind it require. Please cite the software, https://doi.org/10.5281/zenodo.25735555, and the studies named in the README of the data.
