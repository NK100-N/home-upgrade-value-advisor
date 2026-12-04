"""k-nearest-neighbor regression and classification.

Mathematical contract
---------------------
After standardizing features with training statistics, the distance between a
query q and a training row x_i is the Euclidean norm d_i = ||q - x_i||. Let
N_k(q) be the indices of the k smallest distances (ties broken by training
order, so results are deterministic). With weights

    uniform:   v_i = 1
    distance:  v_i = 1 / d_i    (if some d_i = 0, only exact matches count)

the regression prediction is the weighted mean sum v_i y_i / sum v_i and the
classification probability for label c is sum_{y_i = c} v_i / sum v_i.

The method has no training objective; fitting stores the (scaled) data. Its
bias-variance trade-off is set by k: small k follows local noise, large k
averages over dissimilar homes. Standardization matters because otherwise
living area in square feet would dominate counts such as bedrooms.

``kneighbors`` exposes the neighbor indices and distances so the product can
show the comparable homes that produced an estimate.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._validation import (
    Standardizer,
    check_binary_labels,
    check_features,
    check_fitted,
    check_prediction_features,
    check_targets,
)

_WEIGHTS = ("uniform", "distance")


class _NeighborsBase:
    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        weights: str = "uniform",
        standardize: bool = True,
    ) -> None:
        if int(n_neighbors) != n_neighbors or n_neighbors < 1:
            raise ValueError("n_neighbors must be a positive integer")
        if weights not in _WEIGHTS:
            raise ValueError(f"weights must be one of {_WEIGHTS}")
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.standardize = bool(standardize)

    def _store(self, x: NDArray[np.float64]) -> None:
        if self.n_neighbors > x.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training rows")
        self.scaler_ = Standardizer().fit(x) if self.standardize else None
        self.train_ = self.scaler_.transform(x) if self.scaler_ else x
        self.n_features_in_ = x.shape[1]

    def kneighbors(
        self, features: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Return (distances, indices) of the k nearest training rows, nearest first."""

        check_fitted(self, "train_")
        q = check_prediction_features(features, self.n_features_in_)
        q = self.scaler_.transform(q) if self.scaler_ else q
        # ||q - x||^2 = ||q||^2 - 2 q.x + ||x||^2, clipped at 0 for round-off.
        squared = (
            (q**2).sum(axis=1)[:, None]
            - 2.0 * q @ self.train_.T
            + (self.train_**2).sum(axis=1)[None, :]
        )
        distances = np.sqrt(np.maximum(squared, 0.0))
        order = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
        return np.take_along_axis(distances, order, axis=1), order

    def _neighbor_weights(self, distances: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.weights == "uniform":
            return np.ones_like(distances)
        exact = distances == 0.0
        with np.errstate(divide="ignore"):
            inverse = 1.0 / distances
        # Rows with an exact match put all weight on the matching neighbors.
        return np.where(exact.any(axis=1, keepdims=True), exact.astype(float), inverse)


class KNeighborsRegressor(_NeighborsBase):
    """Predict the (weighted) mean target of the k nearest training rows."""

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        x = check_features(features)
        self.targets_ = check_targets(targets, x.shape[0])
        self._store(x)
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        distances, indices = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        return (weights * self.targets_[indices]).sum(axis=1) / weights.sum(axis=1)


class KNeighborsClassifier(_NeighborsBase):
    """Binary classifier voting among the k nearest training rows."""

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        x = check_features(features)
        self.labels_ = check_binary_labels(labels, x.shape[0])
        self._store(x)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return an (n, 2) array of weighted neighbor vote shares."""

        distances, indices = self.kneighbors(features)
        weights = self._neighbor_weights(distances)
        positive = (weights * self.labels_[indices]).sum(axis=1) / weights.sum(axis=1)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return the majority label; an exact tie goes to class 0."""

        return (self.predict_proba(features)[:, 1] > 0.5).astype(np.int64)
