"""Principal component analysis by singular value decomposition.

Mathematical contract
---------------------
Let Z be the centered (and, if ``standardize``, unit-variance) n x p data
matrix with thin SVD Z = U S V^T. The columns of V are the principal
directions: v_1 maximizes the variance of Z v over unit vectors, and each
later v_j does the same subject to orthogonality with the earlier ones. The
variance captured by direction j is

    lambda_j = s_j^2 / (n - 1),

the j-th eigenvalue of the sample covariance Z^T Z / (n - 1), and the
explained-variance ratio is lambda_j / sum_l lambda_l.

Keeping the first q directions V_q gives scores T = Z V_q and the
reconstruction Z_hat = T V_q^T. By the Eckart-Young theorem this is the best
rank-q approximation in Frobenius norm, with squared error
sum_{j > q} s_j^2. ``reconstruction_error`` reports the mean of that error
per row on any data.

Singular vectors are defined only up to sign. Each component is flipped so
that its largest-magnitude loading is positive, which makes the output
deterministic.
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


class PCA:
    """Linear dimensionality reduction onto the leading principal directions.

    Parameters
    ----------
    n_components
        Number of directions q to keep (at most min(n, p)). ``None`` keeps all.
    standardize
        Scale columns to unit variance before decomposing (correlation PCA).

    Attributes
    ----------
    components_
        Principal directions as rows, shape ``(q, p)``.
    explained_variance_, explained_variance_ratio_
        lambda_j and lambda_j / sum lambda for the kept directions.
    singular_values_
        s_j for the kept directions.
    """

    def __init__(self, *, n_components: int | None = 2, standardize: bool = True):
        if n_components is not None and (
            int(n_components) != n_components or n_components < 1
        ):
            raise ValueError("n_components must be a positive integer or None")
        self.n_components = None if n_components is None else int(n_components)
        self.standardize = bool(standardize)

    def fit(self, features: ArrayLike, targets: ArrayLike | None = None) -> Self:
        """Decompose the training rows; ``targets`` is accepted and ignored."""

        del targets
        x = check_features(features)
        rows, columns = x.shape
        if rows < 2:
            raise ValueError("PCA needs at least two rows")
        limit = min(rows, columns)
        q = limit if self.n_components is None else self.n_components
        if q > limit:
            raise ValueError("n_components cannot exceed min(n_rows, n_features)")
        self.scaler_ = Standardizer().fit(x) if self.standardize else None
        z = self.scaler_.transform(x) if self.scaler_ else x
        self.mean_ = z.mean(axis=0)
        _, singular, vt = np.linalg.svd(z - self.mean_, full_matrices=False)
        signs = np.sign(vt[np.arange(vt.shape[0]), np.abs(vt).argmax(axis=1)])
        vt = vt * np.where(signs == 0, 1.0, signs)[:, None]
        variance = singular**2 / (rows - 1)
        self.components_ = vt[:q]
        self.singular_values_ = singular[:q]
        self.explained_variance_ = variance[:q]
        self.explained_variance_ratio_ = variance[:q] / variance.sum()
        self.n_features_in_ = columns
        return self

    def _scaled(self, features: ArrayLike) -> NDArray[np.float64]:
        check_fitted(self, "components_")
        x = check_prediction_features(features, self.n_features_in_)
        return (self.scaler_.transform(x) if self.scaler_ else x) - self.mean_

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return principal-component scores T = Z V_q."""

        return self._scaled(features) @ self.components_.T

    def fit_transform(self, features: ArrayLike, targets: ArrayLike | None = None):
        return self.fit(features, targets).transform(features)

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        """Map scores back to the original feature units."""

        check_fitted(self, "components_")
        z = np.asarray(scores, dtype=float) @ self.components_ + self.mean_
        if self.scaler_:
            z = z * self.scaler_.scale_ + self.scaler_.mean_
        return z

    def reconstruction_error(self, features: ArrayLike) -> float:
        """Return the mean squared rank-q reconstruction error per row.

        The error is measured in the (standardized) space PCA was fitted in.
        """

        centered = self._scaled(features)
        residual = centered - centered @ self.components_.T @ self.components_
        return float((residual**2).sum(axis=1).mean())
