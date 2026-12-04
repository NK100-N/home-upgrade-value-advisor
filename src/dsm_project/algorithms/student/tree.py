"""CART decision trees for regression and binary classification.

Mathematical contract
---------------------
A tree recursively partitions feature space with axis-aligned questions
"is x_j <= t?". At a node holding rows S, a split sends S_L = {x_j <= t} left
and S_R right. The split chosen minimizes the summed squared error

    C(j, t) = sum_{i in S_L} (y_i - ybar_L)^2 + sum_{i in S_R} (y_i - ybar_R)^2,

over all features j and all thresholds t halfway between consecutive distinct
sorted values. With prefix sums s1 = sum y and s2 = sum y^2 on the sorted
rows, each side costs s2 - s1^2 / n, so a feature is scanned in O(n) after
sorting.

For binary labels y in {0, 1}, y^2 = y and the squared error of a node with n
rows and m positives is m (n - m) / n, which is exactly half of the weighted
Gini impurity n * 2 p (1 - p) with p = m / n. Minimizing squared error is
therefore the same as minimizing Gini, so one split search serves both tasks.
A leaf predicts its mean target: a price for regression, the positive-class
share (a probability) for classification.

Growth stops at ``max_depth``, when a node has fewer than
``min_samples_split`` rows, is pure, or has no split that leaves
``min_samples_leaf`` rows on each side and reduces the error. Feature
importance is the total error reduction attributed to each feature,
normalized to sum to one.

``max_features`` samples a random subset of features at every node; random
forests use it to decorrelate trees.
"""

from __future__ import annotations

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

LEAF = -1


def features_per_node(max_features: int | float | str | None, columns: int) -> int:
    """Return how many candidate features each node examines."""

    if max_features is None:
        return columns
    if max_features == "sqrt":
        return max(1, int(np.sqrt(columns)))
    if isinstance(max_features, float):
        return max(1, int(max_features * columns))
    return min(int(max_features), columns)


def best_split(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    features: NDArray[np.int64],
    min_leaf: int,
) -> tuple[int, float, float]:
    """Return (feature, threshold, cost) of the best split, or (-1, nan, inf)."""

    n = y.size
    if n < 2 * min_leaf:
        return LEAF, float("nan"), float("inf")
    # All candidate features are scanned at once: column k of each matrix
    # below holds feature features[k] sorted, with targets in the same order.
    columns = x[:, features]
    order = np.argsort(columns, axis=0, kind="stable")
    values = np.take_along_axis(columns, order, axis=0)
    targets = y[order]
    s1, s2 = np.cumsum(targets, axis=0), np.cumsum(targets**2, axis=0)
    left_sizes = np.arange(1, n, dtype=float)[:, None]
    right_sizes = n - left_sizes
    left = s2[:-1] - s1[:-1] ** 2 / left_sizes
    right_s1, right_s2 = s1[-1] - s1[:-1], s2[-1] - s2[:-1]
    right = right_s2 - right_s1**2 / right_sizes
    allowed = (left_sizes >= min_leaf) & (right_sizes >= min_leaf)
    valid = allowed & (values[1:] > values[:-1])
    cost = np.where(valid, left + right, np.inf)
    positions = np.argmin(cost, axis=0)
    column_best = cost[positions, np.arange(features.size)]
    # argmin returns the first minimum, so ties go to the lowest candidate
    # feature and then the lowest threshold.
    k = int(np.argmin(column_best))
    if not np.isfinite(column_best[k]):
        return LEAF, float("nan"), float("inf")
    position = int(positions[k])
    lower, upper = values[position, k], values[position + 1, k]
    threshold = 0.5 * (lower + upper)
    # Guard against a midpoint that rounds onto the right-hand value.
    if threshold == upper:
        threshold = lower
    return int(features[k]), float(threshold), float(column_best[k])


class _TreeBase:
    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        if max_depth is not None and (int(max_depth) != max_depth or max_depth < 0):
            raise ValueError("max_depth must be a nonnegative integer or None")
        if int(min_samples_split) < 2:
            raise ValueError("min_samples_split must be at least 2")
        if int(min_samples_leaf) < 1:
            raise ValueError("min_samples_leaf must be at least 1")
        if isinstance(max_features, str) and max_features != "sqrt":
            raise ValueError("max_features must be None, 'sqrt', an int, or a float")
        if isinstance(max_features, float) and not 0.0 < max_features <= 1.0:
            raise ValueError("a float max_features must lie in (0, 1]")
        if isinstance(max_features, int) and max_features < 1:
            raise ValueError("an integer max_features must be positive")
        self.max_depth = None if max_depth is None else int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = random_state

    def _grow(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> None:
        rng = np.random.default_rng(self.random_state)
        rows, columns = x.shape
        per_node = features_per_node(self.max_features, columns)
        nodes: list[dict[str, float | int]] = [{}]
        importance = np.zeros(columns)
        # Each stack entry: (row indices, depth, node id).
        stack = [(np.arange(rows), 0, 0)]
        while stack:
            index, depth, node = stack.pop()
            targets = y[index]
            mean = float(targets.mean())
            error = float(((targets - mean) ** 2).sum())
            nodes[node] = {
                "feature": LEAF,
                "threshold": float("nan"),
                "left": LEAF,
                "right": LEAF,
                "value": mean,
                "count": int(index.size),
            }
            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or index.size < self.min_samples_split
                or error <= 1e-12 * max(1.0, float((targets**2).sum()))
            ):
                continue
            candidates = (
                np.arange(columns)
                if per_node == columns
                else np.sort(rng.choice(columns, size=per_node, replace=False))
            )
            j, t, cost = best_split(
                x[index], targets, candidates, self.min_samples_leaf
            )
            if j == LEAF or cost >= error * (1.0 - 1e-12):
                continue
            importance[j] += error - cost
            goes_left = x[index, j] <= t
            nodes[node].update(feature=j, threshold=t)
            for side, mask in (("left", goes_left), ("right", ~goes_left)):
                child = len(nodes)
                nodes.append({})
                nodes[node][side] = child
                stack.append((index[mask], depth + 1, child))

        def column(key: str, dtype: type) -> NDArray:
            return np.array([entry[key] for entry in nodes], dtype=dtype)

        self.feature_ = column("feature", np.int64)
        self.threshold_ = column("threshold", float)
        self.left_ = column("left", np.int64)
        self.right_ = column("right", np.int64)
        self.value_ = column("value", float)
        self.n_node_samples_ = column("count", np.int64)
        total = importance.sum()
        self.feature_importances_ = importance / total if total > 0 else importance
        self.n_features_in_ = columns

    @property
    def node_count(self) -> int:
        check_fitted(self, "value_")
        return int(self.value_.size)

    def get_depth(self) -> int:
        """Return the length of the longest root-to-leaf path."""

        check_fitted(self, "value_")
        depth = np.zeros(self.node_count, dtype=np.int64)
        # Children are always created after their parent, so one pass suffices.
        for node in range(self.node_count):
            if self.feature_[node] != LEAF:
                depth[self.left_[node]] = depth[self.right_[node]] = depth[node] + 1
        return int(depth.max())

    def apply(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return the leaf id reached by each row."""

        check_fitted(self, "value_")
        x = check_prediction_features(features, self.n_features_in_)
        node = np.zeros(x.shape[0], dtype=np.int64)
        active = self.feature_[node] != LEAF
        while active.any():
            rows = np.flatnonzero(active)
            current = node[rows]
            go_left = x[rows, self.feature_[current]] <= self.threshold_[current]
            node[rows] = np.where(go_left, self.left_[current], self.right_[current])
            active = self.feature_[node] != LEAF
        return node

    def _leaf_values(self, features: ArrayLike) -> NDArray[np.float64]:
        # Route rows first so the fitted check runs before value_ is read.
        leaves = self.apply(features)
        return self.value_[leaves]


class DecisionTreeRegressor(_TreeBase):
    """Regression tree predicting the mean target of each leaf."""

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        x = check_features(features)
        self._grow(x, check_targets(targets, x.shape[0]))
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        return self._leaf_values(features)


class DecisionTreeClassifier(_TreeBase):
    """Binary classification tree; leaves hold the positive-class share."""

    def fit(self, features: ArrayLike, labels: ArrayLike) -> Self:
        x = check_features(features)
        self._grow(x, check_binary_labels(labels, x.shape[0]).astype(float))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        positive = self._leaf_values(features)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, features: ArrayLike) -> NDArray[np.int64]:
        """Return the majority label of each leaf; a 50/50 leaf gives 0."""

        return (self._leaf_values(features) > 0.5).astype(np.int64)
