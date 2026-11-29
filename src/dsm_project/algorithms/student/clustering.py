"""k-means clustering with k-means++ seeding and Lloyd iterations.

Mathematical contract
---------------------
Given rows x_1, ..., x_n and a number of clusters k, k-means seeks centers
mu_1, ..., mu_k and an assignment c(i) that minimize the within-cluster sum of
squares (inertia)

    W = sum_i ||x_i - mu_{c(i)}||^2.

**Lloyd's algorithm** alternates two steps, each of which can only lower W:

    assignment:  c(i) = argmin_j ||x_i - mu_j||^2,
    update:      mu_j = mean of the rows assigned to j.

W is bounded below and there are finitely many assignments, so the iteration
reaches a fixed point, usually a local minimum. It stops when no assignment
changes or the centers move less than ``tol``.

**k-means++ seeding** (Arthur and Vassilvitskii, 2007) picks the first center
uniformly. Each later center is drawn with probability proportional to D(x)^2,
the squared distance to the nearest center already chosen, which is
O(log k)-competitive in expectation. ``n_init`` independent restarts keep the
lowest-inertia solution. If a cluster ever empties, its center moves to the
row that currently contributes most to W.

Features are standardized with training statistics when ``standardize`` is
True, so no single unit (for example square feet) dominates the distance.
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


def squared_distances(
    x: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the (n, k) matrix of squared Euclidean distances."""

    inner = x @ centers.T
    squared = (x**2).sum(axis=1)[:, None] - 2.0 * inner + (centers**2).sum(axis=1)
    return np.maximum(squared, 0.0)


def kmeans_plus_plus(
    x: NDArray[np.float64], k: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Return k initial centers chosen by D^2 sampling."""

    centers = [x[rng.integers(x.shape[0])]]
    closest = squared_distances(x, np.array(centers))[:, 0]
    for _ in range(1, k):
        total = closest.sum()
        if total <= 0:
            # Every row coincides with a center; any row is as good as another.
            index = int(rng.integers(x.shape[0]))
        else:
            index = int(rng.choice(x.shape[0], p=closest / total))
        centers.append(x[index])
        closest = np.minimum(closest, squared_distances(x, x[index][None, :])[:, 0])
    return np.array(centers)


def lloyd(
    x: NDArray[np.float64],
    centers: NDArray[np.float64],
    max_iter: int,
    tol: float,
) -> tuple[NDArray[np.float64], NDArray[np.int64], float, int]:
    """Run Lloyd iterations; return (centers, labels, inertia, iterations)."""

    centers = centers.copy()
    labels = np.full(x.shape[0], -1)
    iteration = 0
    for _ in range(max_iter):
        iteration += 1
        distances = squared_distances(x, centers)
        new_labels = distances.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(centers.shape[0]):
            members = new_labels == j
            if members.any():
                new_centers[j] = x[members].mean(axis=0)
            else:
                worst = int(distances[np.arange(x.shape[0]), new_labels].argmax())
                new_centers[j] = x[worst]
        shift = float(((new_centers - centers) ** 2).sum())
        unchanged = np.array_equal(new_labels, labels)
        centers, labels = new_centers, new_labels
        if unchanged or shift <= tol:
            break
    distances = squared_distances(x, centers)
    labels = distances.argmin(axis=1)
    inertia = float(distances[np.arange(x.shape[0]), labels].sum())
    return centers, labels.astype(np.int64), inertia, iteration


class KMeans:
    """k-means++ seeded Lloyd clustering with restarts.

    Parameters
    ----------
    n_clusters
        Number of clusters k.
    n_init
        Independent seeded restarts; the lowest-inertia run is kept.
    max_iter, tol
        Lloyd iteration cap and squared center-shift tolerance.
    standardize
        Scale features to unit variance (training statistics) before fitting.
    random_state
        Seed for the k-means++ draws.

    Attributes
    ----------
    cluster_centers_
        Centers in the standardized space, shape ``(k, p)``.
    labels_, inertia_, n_iter_
        Training assignments, final W, and iterations of the kept run.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 4,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-8,
        standardize: bool = True,
        random_state: int | None = 0,
    ) -> None:
        for name, value in (("n_clusters", n_clusters), ("n_init", n_init)):
            if int(value) != value or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least 1")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be a finite nonnegative number")
        self.n_clusters = int(n_clusters)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.standardize = bool(standardize)
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Cluster the rows; ``targets`` is accepted and ignored."""

        del targets
        x = check_features(features)
        if self.n_clusters > x.shape[0]:
            raise ValueError("n_clusters cannot exceed the number of rows")
        self.scaler_ = Standardizer().fit(x) if self.standardize else None
        z = self.scaler_.transform(x) if self.scaler_ else x
        rng = np.random.default_rng(self.random_state)
        best = None
        for _ in range(self.n_init):
            start = kmeans_plus_plus(z, self.n_clusters, rng)
            run = lloyd(z, start, self.max_iter, self.tol)
            if best is None or run[2] < best[2]:
                best = run
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = x.shape[1]
        return self

    def _scaled(self, features: ArrayLike) -> NDArray[np.float64]:
        check_fitted(self, "cluster_centers_")
        x = check_prediction_features(features, self.n_features_in_)
        return self.scaler_.transform(x) if self.scaler_ else x

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return Euclidean distances to each center (standardized space)."""

        return np.sqrt(squared_distances(self._scaled(features), self.cluster_centers_))

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Assign each row to its nearest center."""

        distances = squared_distances(self._scaled(features), self.cluster_centers_)
        return distances.argmin(axis=1).astype(np.int64)

    def fit_predict(self, features: ArrayLike, targets: ArrayLike | None = None):
        return self.fit(features, targets).labels_
