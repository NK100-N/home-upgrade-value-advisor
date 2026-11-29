"""Random forests and gradient boosting built on the student CART trees.

Mathematical contract
---------------------
**Random forest (bagging).** Each of B trees is grown on a bootstrap sample
(n rows drawn with replacement) and examines a random subset of features at
every node. The forest predicts the average tree output

    f(x) = (1 / B) sum_b T_b(x).

If each tree has variance s^2 and pairwise correlation rho, the average has
variance rho s^2 + (1 - rho) s^2 / B. Bootstrapping and feature subsampling
lower rho, which is why a forest of deep, individually noisy trees
generalizes better than one tree. Rows left out of a tree's bootstrap sample
("out of bag") give an honest estimate of error without extra data.

**Gradient boosting.** Boosting builds an additive model F_M = F_0 +
nu sum_m h_m, with shrinkage nu in (0, 1], by functional gradient descent on a
loss L(y, F). At stage m a shallow regression tree h_m is fitted to the
negative gradient r_i = -dL/dF evaluated at F_{m-1}(x_i):

    squared error, L = (y - F)^2 / 2:          r = y - F,
    log-loss, L = log(1 + e^F) - y F:          r = y - sigmoid(F).

For squared error the tree's leaf means are already optimal. For log-loss
each leaf value is replaced by one Newton step on the rows R in that leaf,

    gamma = sum_R r_i / sum_R p_i (1 - p_i),      p_i = sigmoid(F_{m-1}(x_i)),

and F_0 is the base-rate log-odds (the mean for squared error). ``subsample``
below 1 fits each stage on a random fraction of rows (stochastic boosting).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from dsm_project.algorithms.student._validation import (
    check_binary_labels,
    check_features,
    check_fitted,
    check_prediction_features,
    check_targets,
)
from dsm_project.algorithms.student.logistic import sigmoid
from dsm_project.algorithms.student.tree import DecisionTreeRegressor


def _check_count(value: int, name: str) -> int:
    if int(value) != value or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class _ForestBase:
    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = _check_count(n_estimators, "n_estimators")
        # Constructing one tree validates the shared tree parameters early.
        DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
        )
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bool(bootstrap)
        self.random_state = random_state

    def _grow(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        rng = np.random.default_rng(self.random_state)
        rows = x.shape[0]
        self.estimators_: list[DecisionTreeRegressor] = []
        out_of_bag_sum = np.zeros(rows)
        out_of_bag_count = np.zeros(rows)
        for _ in range(self.n_estimators):
            sample = (
                rng.integers(0, rows, size=rows) if self.bootstrap else np.arange(rows)
            )
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=int(rng.integers(2**32)),
            ).fit(x[sample], y[sample])
            self.estimators_.append(tree)
            if self.bootstrap:
                unused = np.ones(rows, dtype=bool)
                unused[sample] = False
                if unused.any():
                    out_of_bag_sum[unused] += tree.predict(x[unused])
                    out_of_bag_count[unused] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            # NaN marks rows that were in every bootstrap sample.
            self.oob_prediction_ = out_of_bag_sum / out_of_bag_count
        importances = np.mean([t.feature_importances_ for t in self.estimators_], 0)
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = x.shape[1]

    def _average(self, features: ArrayLike) -> NDArray[np.float64]:
        check_fitted(self, "estimators_")
        x = check_prediction_features(features, self.n_features_in_)
        return np.mean([tree.predict(x) for tree in self.estimators_], axis=0)


class RandomForestRegressor(_ForestBase):
    """Bootstrap-aggregated regression trees with per-node feature sampling.

    The default ``max_features=1/3`` follows the usual regression heuristic.
    """

    def __init__(
        self, *, max_features: int | float | str | None = 1.0 / 3.0, **kwargs
    ) -> None:
        super().__init__(max_features=max_features, **kwargs)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        x = check_features(features)
        self._grow(x, check_targets(targets, x.shape[0]))
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        return self._average(features)


class RandomForestClassifier(_ForestBase):
    """Forest of probability trees; predicts the mean positive-class share."""

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        x = check_features(features)
        self._grow(x, check_binary_labels(labels, x.shape[0]).astype(float))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        positive = self._average(features)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        return (self._average(features) > 0.5).astype(np.int64)


class _BoostingBase:
    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = _check_count(n_estimators, "n_estimators")
        if not np.isfinite(learning_rate) or not 0.0 < learning_rate <= 1.0:
            raise ValueError("learning_rate must lie in (0, 1]")
        if not np.isfinite(subsample) or not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must lie in (0, 1]")
        DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=min_samples_leaf)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.random_state = random_state

    def _initial(self, y: NDArray[np.float64]) -> float:
        raise NotImplementedError

    def _residual(
        self, y: NDArray[np.float64], score: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        raise NotImplementedError

    def _adjust_leaves(
        self,
        tree: DecisionTreeRegressor,
        leaves: NDArray[np.int64],
        residual: NDArray[np.float64],
        score: NDArray[np.float64],
    ) -> None:
        """Hook for losses whose optimal leaf value is not the residual mean."""

    def _boost(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        rng = np.random.default_rng(self.random_state)
        rows = x.shape[0]
        self.init_ = self._initial(y)
        score = np.full(rows, self.init_)
        self.estimators_: list[DecisionTreeRegressor] = []
        self.train_loss_ = np.empty(self.n_estimators)
        for stage in range(self.n_estimators):
            if self.subsample < 1.0:
                size = max(1, int(round(self.subsample * rows)))
                sample = np.sort(rng.choice(rows, size=size, replace=False))
            else:
                sample = np.arange(rows)
            residual = self._residual(y[sample], score[sample])
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(x[sample], residual)
            self._adjust_leaves(tree, tree.apply(x[sample]), residual, score[sample])
            score += self.learning_rate * tree.predict(x)
            self.estimators_.append(tree)
            self.train_loss_[stage] = self._loss(y, score)
        self.n_features_in_ = x.shape[1]

    def _loss(self, y: NDArray[np.float64], score: NDArray[np.float64]) -> float:
        raise NotImplementedError

    def staged_decision_function(
        self, features: ArrayLike
    ) -> Iterator[NDArray[np.float64]]:
        """Yield the additive score after each boosting stage."""

        check_fitted(self, "estimators_")
        x = check_prediction_features(features, self.n_features_in_)
        score = np.full(x.shape[0], self.init_)
        for tree in self.estimators_:
            score = score + self.learning_rate * tree.predict(x)
            yield score

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return F_M(x), the final additive score."""

        *_, last = self.staged_decision_function(features)
        return last


class GradientBoostingRegressor(_BoostingBase):
    """Least-squares gradient boosting of shallow regression trees."""

    def _initial(self, y: NDArray[np.float64]) -> float:
        return float(y.mean())

    def _residual(self, y, score):
        return y - score

    def _loss(self, y, score) -> float:
        return float(0.5 * np.mean((y - score) ** 2))

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        x = check_features(features)
        self._boost(x, check_targets(targets, x.shape[0]))
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        return self.decision_function(features)


class GradientBoostingClassifier(_BoostingBase):
    """Log-loss gradient boosting with Newton-step leaf values."""

    def _initial(self, y: NDArray[np.float64]) -> float:
        rate = float(y.mean())
        return float(np.log(rate / (1.0 - rate)))

    def _residual(self, y, score):
        return y - sigmoid(score)

    def _loss(self, y, score) -> float:
        return float(np.mean(np.logaddexp(0.0, score) - y * score))

    def _adjust_leaves(self, tree, leaves, residual, score) -> None:
        p = sigmoid(score)
        numerator = np.bincount(leaves, residual, minlength=tree.node_count)
        denominator = np.bincount(leaves, p * (1.0 - p), minlength=tree.node_count)
        used = np.unique(leaves)
        tree.value_[used] = np.where(
            denominator[used] > 1e-150,
            numerator[used] / np.maximum(denominator[used], 1e-150),
            0.0,
        )

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        x = check_features(features)
        y = check_binary_labels(labels, x.shape[0]).astype(float)
        if np.unique(y).size < 2:
            raise ValueError("labels must contain both classes")
        self._boost(x, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        positive = sigmoid(self.decision_function(features))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)
