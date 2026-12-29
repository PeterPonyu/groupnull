"""Surrogate axes that vary over the cortex like the real one. `corrected_test` takes those of any other toolbox as well.

`variogram_surrogates` is the method of Burt et al. (2020), written anew in NumPy: each surrogate starts as a random permutation of
the axis, is smoothed over the nearest neighbours of every parcel, rescaled so that its variogram matches that of the axis, and
given the values of the axis in its own order. `moran_surrogates` is the spectral randomisation of Wagner and Dray (2015).
"""

import numpy as np


def distances(coordinates):
    """Straight distances between parcels from their centres (parcels x 3)."""
    c = np.asarray(coordinates, dtype=float)
    return np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))


class Variogram:
    """Mean of half the squared difference between two parcels as a function of their distance.

    It uses the closest quarter of all pairs and is smoothed with a Gaussian kernel at 25 distances.
    """

    def __init__(self, distance, percent=25, lags=25):
        i, j = np.triu_indices(len(distance), k=1)
        d = distance[i, j]
        far = np.percentile(d, percent)
        self.i, self.j, d = i[d <= far], j[d <= far], d[d <= far]
        self.lags = np.linspace(d.min(), far, lags)
        width = 3 * (self.lags[1] - self.lags[0])
        gap = self.lags[:, None] - d[None]
        weight = np.exp(-0.5 * (2.68349 * gap / width) ** 2) * (np.abs(gap) <= width)
        self.weight = weight / weight.sum(1, keepdims=True)

    def __call__(self, maps):
        """Variogram of one map, or of each row."""
        return (0.5 * (maps[..., self.i] - maps[..., self.j]) ** 2) @ self.weight.T


def smoother(distance, neighbours):
    """Matrix that averages over the nearest neighbours of every parcel with exponentially falling weights."""
    order = np.argsort(distance, axis=1)[:, :neighbours]
    near = np.take_along_axis(distance, order, axis=1)
    weight = np.exp(-near / np.maximum(near[:, -1:], 1e-9))
    out = np.zeros_like(distance)
    np.put_along_axis(out, order, weight / weight.sum(1, keepdims=True), axis=1)
    return out


def variogram_surrogates(values, distance, n=1000, seed=0, neighbours=None, exact_values=True):
    """Surrogates (n x parcels) of an axis or of a map.

    neighbours    sizes of the neighbourhoods to try, in parcels (default: 13 sizes from 10 to 70% of the parcels)
    exact_values  give each surrogate exactly the values of the original; otherwise only its variogram is matched
    """
    values, distance = np.asarray(values, dtype=float), np.asarray(distance, dtype=float)
    parcels = len(values)
    if distance.shape != (parcels, parcels):
        raise ValueError(f"{parcels} values, but distances between {len(distance)} parcels")
    if neighbours is None:
        neighbours = np.unique(np.linspace(0.1 * parcels, 0.7 * parcels, 13).astype(int))
    variogram, rng = Variogram(distance), np.random.default_rng(seed)
    smooth = [smoother(distance, int(np.clip(k, 2, parcels))).T for k in neighbours]
    x = _standard(values)
    target = variogram(x)
    out = []
    for start in range(0, n, 50):
        order, white = zip(*((rng.permutation(parcels), rng.standard_normal(parcels)) for _ in range(min(50, n - start))))
        out.append(_match(x[np.array(order)], np.array(white), target, variogram, smooth))
    out = np.concatenate(out)
    return np.sort(values)[np.argsort(np.argsort(out, axis=1), axis=1)] if exact_values else out


def moran_vectors(distance):
    """Eigenvectors (columns) of the centred spatial weights, one over the distance. Together with the mean they rebuild every map."""
    d = np.array(distance, dtype=float)
    np.fill_diagonal(d, np.inf)
    w = 1 / d
    vectors = np.linalg.eigh(w - w.mean(0) - w.mean(1)[:, None] + w.mean())[1]
    return np.delete(vectors, np.abs(vectors.sum(0)).argmax(), axis=1)  # without the constant one


def moran_surrogates(values, distance, n=1000, seed=0):
    """Surrogates (n x parcels) of an axis or of a map: its part along every spatial eigenvector gets a random sign."""
    values, vectors = np.asarray(values, dtype=float), moran_vectors(distance)
    signs = np.random.default_rng(seed).integers(0, 2, (n, vectors.shape[1])) * 2.0 - 1
    return values.mean() + signs * ((values - values.mean()) @ vectors) @ vectors.T


def _match(shuffled, white, target, variogram, smooth):
    """For each shuffled map, the smoothing whose variogram fits best after scaling and adding white noise."""
    best, out = np.full(len(shuffled), np.inf), np.empty_like(shuffled)
    centred = target - target.mean()
    for s in smooth:
        q = _standard(shuffled @ s)
        g = variogram(q)
        slope = (g - g.mean(1, keepdims=True)) @ centred / ((g - g.mean(1, keepdims=True)) ** 2).sum(1)
        offset = np.abs(target.mean() - slope * g.mean(1))
        slope = np.abs(slope)
        error = ((slope[:, None] * g + offset[:, None] - target) ** 2).sum(1)
        better = error < best
        best[better] = error[better]
        out[better] = (np.sqrt(slope)[:, None] * q + np.sqrt(offset)[:, None] * white)[better]
    return out


def _standard(x):
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)
