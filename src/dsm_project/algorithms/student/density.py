"""DBSCAN: density-based clustering with explicit noise.

Mathematical contract
---------------------
For a radius eps > 0 and a count m >= 1, the eps-neighborhood of a row x_i is

    N(x_i) = { x_j : ||x_i - x_j|| <= eps },

which includes x_i itself. Then:

* x_i is a **core point** if |N(x_i)| >= m;
* x_j is **directly density-reachable** from a core point x_i if
  x_j is in N(x_i);
* a **cluster** is a maximal set of points connected through chains of core
  points, together with every point directly reachable from one of them;
* a point reachable from no core point is **noise**, labeled -1.

Core points determine clusters uniquely. A *border* point (not core, but in a
core point's neighborhood) may be reachable from two clusters. It joins the
cluster discovered first when core points are visited in row order, which
makes the result deterministic (Ester, Kriegel, Sander and Xu, 1996).

Unlike k-means, DBSCAN chooses the number of clusters itself, finds
non-convex shapes, and leaves outliers unassigned. Its weakness is a single
global density scale: clusters of very different densities cannot all be
recovered with one eps. ``k_distance`` supports the usual choice of eps: sort
every point's distance to its (m-1)-th nearest neighbor and look for the
bend.

Distances are Euclidean on standardized features when ``standardize`` is
True. Neighborhoods are computed in blocks, so memory grows with
``block_size * n`` rather than n^2.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._validation import (
    Standardizer,
    check_features,
    check_fitted,
    check_prediction_features,
)

NOISE = -1


def _squared_distances(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> NDArray[np.float64]:
    inner = left @ right.T
    squared = (left**2).sum(axis=1)[:, None] - 2.0 * inner + (right**2).sum(axis=1)
    return np.maximum(squared, 0.0)


def radius_neighborhoods(
    x: NDArray[np.float64], eps: float, block_size: int = 512
) -> list[NDArray[np.int64]]:
    """Return, for every row, the sorted indices within distance ``eps``."""

    limit = eps * eps
    neighborhoods: list[NDArray[np.int64]] = []
    for start in range(0, x.shape[0], block_size):
        block = _squared_distances(x[start : start + block_size], x)
        neighborhoods.extend(np.flatnonzero(row <= limit) for row in block)
    return neighborhoods


def k_distance(features: ArrayLike, k: int, *, standardize: bool = True):
    """Return each row's distance to its k-th nearest other row, sorted.

    With k = min_samples - 1, this is the curve used to choose eps: rows to
    the left of the bend sit in dense regions, and rows after it are
    candidates for noise.
    """

    x = check_features(features)
    if int(k) != k or not 1 <= k < x.shape[0]:
        raise ValueError("k must be an integer between 1 and n_rows - 1")
    z = Standardizer().fit(x).transform(x) if standardize else x
    distances = []
    for start in range(0, z.shape[0], 512):
        block = np.sqrt(_squared_distances(z[start : start + 512], z))
        # Column k of each sorted row is the k-th neighbor; column 0 is the row itself.
        distances.append(np.sort(block, axis=1)[:, int(k)])
    return np.sort(np.concatenate(distances))


class DBSCAN:
    """Density-based spatial clustering of applications with noise.

    Parameters
    ----------
    eps
        Neighborhood radius, in standardized units when ``standardize`` is True.
    min_samples
        Neighborhood size, including the point itself, that makes a core point.
    standardize
        Scale features to unit variance (training statistics) before fitting.
    block_size
        Rows per block when computing neighborhoods.

    Attributes
    ----------
    labels_
        Cluster index for each training row; -1 marks noise.
    core_sample_indices_
        Row indices of the core points.
    components_
        Core points in the (standardized) fitted space.
    n_clusters_
        Number of clusters found.
    """

    def __init__(
        self,
        *,
        eps: float = 0.5,
        min_samples: int = 5,
        standardize: bool = True,
        block_size: int = 512,
    ) -> None:
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be a finite positive number")
        if int(min_samples) != min_samples or min_samples < 1:
            raise ValueError("min_samples must be a positive integer")
        if int(block_size) < 1:
            raise ValueError("block_size must be a positive integer")
        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.standardize = bool(standardize)
        self.block_size = int(block_size)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Find core points and grow clusters; ``targets`` is ignored."""

        del targets
        x = check_features(features)
        self.scaler_ = Standardizer().fit(x) if self.standardize else None
        z = self.scaler_.transform(x) if self.scaler_ else x
        neighborhoods = radius_neighborhoods(z, self.eps, self.block_size)
        is_core = np.array([n.size >= self.min_samples for n in neighborhoods])
        labels = np.full(z.shape[0], NOISE, dtype=np.int64)
        cluster = 0
        for seed in range(z.shape[0]):
            if labels[seed] != NOISE or not is_core[seed]:
                continue
            # Depth-first expansion: every reached point joins the cluster,
            # and only core points pass the expansion on to their neighbors.
            stack = [seed]
            while stack:
                point = stack.pop()
                if labels[point] != NOISE:
                    continue
                labels[point] = cluster
                if is_core[point]:
                    stack.extend(
                        int(j) for j in neighborhoods[point] if labels[j] == NOISE
                    )
            cluster += 1
        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = z[is_core]
        self.core_labels_ = labels[is_core]
        self.n_clusters_ = cluster
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, features: ArrayLike, targets: ArrayLike | None = None):
        """Fit and return the training labels."""

        return self.fit(features, targets).labels_

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign new rows to the cluster of the nearest core point within eps.

        Rows farther than eps from every core point are noise (-1). This is
        the border rule applied to new points; it never creates clusters.
        """

        check_fitted(self, "labels_")
        x = check_prediction_features(features, self.n_features_in_)
        z = self.scaler_.transform(x) if self.scaler_ else x
        if self.components_.shape[0] == 0:
            return np.full(z.shape[0], NOISE, dtype=np.int64)
        squared = _squared_distances(z, self.components_)
        nearest = squared.argmin(axis=1)
        inside = squared[np.arange(z.shape[0]), nearest] <= self.eps**2
        return np.where(inside, self.core_labels_[nearest], NOISE).astype(np.int64)
