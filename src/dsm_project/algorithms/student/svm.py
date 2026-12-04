"""Soft-margin support vector classification with kernels, solved by SMO.

Mathematical contract
---------------------
With labels s_i = 2 y_i - 1 in {-1, +1} and a kernel K, the soft-margin SVM
finds the decision function f(x) = sum_i a_i s_i K(x_i, x) + b by solving the
dual problem

    minimize   (1/2) a^T Q a - sum_i a_i,     Q_ij = s_i s_j K(x_i, x_j),
    subject to 0 <= a_i <= C  and  sum_i s_i a_i = 0.

This is the Lagrange dual of minimizing (1/2)||w||^2 + C sum_i hinge_i with
hinge_i = max(0, 1 - s_i f(x_i)). Rows with a_i > 0 are support vectors: they
lie on or inside the margin. C trades margin width against violations.

Kernels:

    linear:  K(u, v) = u . v
    rbf:     K(u, v) = exp(-gamma ||u - v||^2),  gamma = 1 / (p var(X)) by default.

**Solver.** Sequential minimal optimization updates two multipliers at a time
so the equality constraint stays satisfied, and the two-variable subproblem
has a closed-form solution clipped to the box. Pairs are chosen by the
second-order working-set rule of Fan, Chen and Lin (2005), the rule used by
LIBSVM. With gradient G = Q a - 1, define for each row the score -s_t G_t.
Optimality holds when max over I_up of that score minus min over I_low is at
most ``tol``, where I_up and I_low are the rows that can still move up or
down. The intercept is the average of s_t G_t over free support vectors.

**Probabilities.** An SVM score is not a probability. With
``probability=True`` the model fits Platt's sigmoid P(y=1 | f) =
sigmoid(A f + B) to out-of-fold decision values from an internal
cross-validation on the training rows only. The decision rule itself is
unchanged.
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
)
from dsm_project.algorithms.student.logistic import LogisticRegression, sigmoid

_KERNELS = ("linear", "rbf")
_TAU = 1e-12


def kernel_matrix(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    kernel: str,
    gamma: float,
) -> NDArray[np.float64]:
    """Return the Gram matrix K(left_i, right_j)."""

    inner = left @ right.T
    if kernel == "linear":
        return inner
    squared = (left**2).sum(axis=1)[:, None] - 2.0 * inner + (right**2).sum(axis=1)
    return np.exp(-gamma * np.maximum(squared, 0.0))


def smo_solve(
    gram: NDArray[np.float64],
    signs: NDArray[np.float64],
    c: float,
    tol: float,
    max_iter: int,
) -> tuple[NDArray[np.float64], float, int, bool]:
    """Solve the SVM dual; return (alphas, intercept, iterations, converged)."""

    n = signs.size
    q = gram * np.outer(signs, signs)
    diagonal = np.diag(q).copy()
    alpha = np.zeros(n)
    gradient = -np.ones(n)
    converged = False
    iteration = 0
    for iteration in range(1, max_iter + 1):
        score = -signs * gradient
        up = ((signs > 0) & (alpha < c)) | ((signs < 0) & (alpha > 0))
        low = ((signs < 0) & (alpha < c)) | ((signs > 0) & (alpha > 0))
        i = int(np.flatnonzero(up)[np.argmax(score[up])])
        candidates = low & (score < score[i])
        if not candidates.any() or score[i] - score[low].min() <= tol:
            converged = True
            iteration -= 1
            break
        # Second-order choice of j: largest guaranteed decrease of the dual.
        curvature = diagonal[i] + diagonal - 2.0 * signs[i] * signs * q[i]
        curvature = np.where(curvature > 0, curvature, _TAU)
        gain = np.where(candidates, -((score[i] - score) ** 2) / curvature, np.inf)
        j = int(np.argmin(gain))

        old_i, old_j = alpha[i], alpha[j]
        if signs[i] != signs[j]:
            quad = max(diagonal[i] + diagonal[j] + 2.0 * q[i, j], _TAU)
            delta = (-gradient[i] - gradient[j]) / quad
            diff = old_i - old_j
            alpha[i] += delta
            alpha[j] += delta
            if diff > 0 and alpha[j] < 0:
                alpha[j], alpha[i] = 0.0, diff
            elif diff <= 0 and alpha[i] < 0:
                alpha[i], alpha[j] = 0.0, -diff
            if diff > 0 and alpha[i] > c:
                alpha[i], alpha[j] = c, c - diff
            elif diff <= 0 and alpha[j] > c:
                alpha[j], alpha[i] = c, c + diff
        else:
            quad = max(diagonal[i] + diagonal[j] - 2.0 * q[i, j], _TAU)
            delta = (gradient[i] - gradient[j]) / quad
            total = old_i + old_j
            alpha[i] -= delta
            alpha[j] += delta
            if total > c and alpha[i] > c:
                alpha[i], alpha[j] = c, total - c
            elif total <= c and alpha[j] < 0:
                alpha[j], alpha[i] = 0.0, total
            if total > c and alpha[j] > c:
                alpha[j], alpha[i] = c, total - c
            elif total <= c and alpha[i] < 0:
                alpha[i], alpha[j] = 0.0, total
        gradient += q[:, i] * (alpha[i] - old_i) + q[:, j] * (alpha[j] - old_j)

    signed_gradient = signs * gradient
    free = (alpha > 0) & (alpha < c)
    if free.any():
        rho = float(signed_gradient[free].mean())
    else:
        at_upper = alpha >= c
        upper_side = (at_upper & (signs < 0)) | (~at_upper & (signs > 0))
        lower_side = ~upper_side
        upper = signed_gradient[upper_side].min() if upper_side.any() else np.inf
        lower = signed_gradient[lower_side].max() if lower_side.any() else -np.inf
        rho = float((upper + lower) / 2.0)
    return alpha, -rho, iteration, converged


class SupportVectorClassifier:
    """Binary soft-margin SVM with a linear or RBF kernel.

    Parameters
    ----------
    c
        Positive box constraint (inverse regularization strength).
    kernel
        ``"rbf"`` or ``"linear"``.
    gamma
        RBF width; ``"scale"`` uses 1 / (p * var(X)) on the fitted features.
    standardize
        Scale features to unit variance (training statistics) before fitting.
    probability
        Fit a Platt sigmoid on internal out-of-fold scores for ``predict_proba``.
    calibration_folds
        Number of internal folds used for Platt scaling.
    tol, max_iter
        SMO optimality tolerance and iteration cap.
    random_state
        Seed for the internal calibration folds.
    """

    def __init__(
        self,
        *,
        c: float = 1.0,
        kernel: str = "rbf",
        gamma: float | str = "scale",
        standardize: bool = True,
        probability: bool = False,
        calibration_folds: int = 3,
        tol: float = 1e-3,
        max_iter: int = 100_000,
        random_state: int | None = 0,
    ) -> None:
        if not np.isfinite(c) or c <= 0:
            raise ValueError("c must be a finite positive number")
        if kernel not in _KERNELS:
            raise ValueError(f"kernel must be one of {_KERNELS}")
        if gamma != "scale" and (
            isinstance(gamma, str) or not np.isfinite(gamma) or gamma <= 0
        ):
            raise ValueError("gamma must be 'scale' or a finite positive number")
        if int(calibration_folds) < 2:
            raise ValueError("calibration_folds must be at least 2")
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("tol must be a finite positive number")
        if int(max_iter) < 1:
            raise ValueError("max_iter must be at least 1")
        self.c = float(c)
        self.kernel = kernel
        self.gamma = gamma
        self.standardize = bool(standardize)
        self.probability = bool(probability)
        self.calibration_folds = int(calibration_folds)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.random_state = random_state

    def _clone(self) -> SupportVectorClassifier:
        return SupportVectorClassifier(
            c=self.c,
            kernel=self.kernel,
            gamma=self.gamma,
            standardize=self.standardize,
            probability=False,
            tol=self.tol,
            max_iter=self.max_iter,
        )

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        """Solve the dual problem, then optionally calibrate probabilities."""

        x = check_features(features)
        y = check_binary_labels(labels, x.shape[0])
        if np.unique(y).size < 2:
            raise ValueError("labels must contain both classes")
        self.scaler_ = Standardizer().fit(x) if self.standardize else None
        z = self.scaler_.transform(x) if self.scaler_ else x
        variance = float(z.var())
        self.gamma_ = (
            (1.0 / (z.shape[1] * variance) if variance > 0 else 1.0)
            if self.gamma == "scale"
            else float(self.gamma)
        )
        signs = 2.0 * y - 1.0
        gram = kernel_matrix(z, z, self.kernel, self.gamma_)
        alpha, intercept, iterations, converged = smo_solve(
            gram, signs, self.c, self.tol, self.max_iter
        )
        support = alpha > 0
        self.support_ = np.flatnonzero(support)
        self.support_vectors_ = z[support]
        self.dual_coef_ = alpha[support] * signs[support]
        self.intercept_ = intercept
        self.n_iter_ = iterations
        self.converged_ = converged
        self.n_features_in_ = x.shape[1]
        self.classes_ = np.array([0, 1])
        if self.probability:
            self._calibrate(x, y)
        return self

    def _calibrate(self, x: NDArray[np.float64], y: NDArray[np.int64]) -> None:
        rng = np.random.default_rng(self.random_state)
        folds = np.array_split(rng.permutation(y.size), self.calibration_folds)
        scores = np.empty(y.size)
        for held_out in folds:
            train = np.setdiff1d(np.arange(y.size), held_out)
            if np.unique(y[train]).size < 2:
                scores[held_out] = 0.0
                continue
            model = self._clone().fit(x[train], y[train])
            scores[held_out] = model.decision_function(x[held_out])
        platt = LogisticRegression(alpha=1e-6, standardize=False).fit(
            scores[:, None], y
        )
        self.platt_ = (float(platt.coef_[0]), float(platt.intercept_))

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return f(x) = sum_i a_i s_i K(x_i, x) + b; positive means class 1."""

        check_fitted(self, "dual_coef_")
        x = check_prediction_features(features, self.n_features_in_)
        z = self.scaler_.transform(x) if self.scaler_ else x
        gram = kernel_matrix(z, self.support_vectors_, self.kernel, self.gamma_)
        return gram @ self.dual_coef_ + self.intercept_

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return 1 where the decision value is positive."""

        return (self.decision_function(features) > 0).astype(np.int64)

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return Platt-calibrated [P(y=0), P(y=1)]; needs ``probability=True``."""

        if not self.probability:
            raise RuntimeError("predict_proba requires probability=True")
        check_fitted(self, "platt_")
        slope, offset = self.platt_
        positive = sigmoid(slope * self.decision_function(features) + offset)
        return np.column_stack([1.0 - positive, positive])
