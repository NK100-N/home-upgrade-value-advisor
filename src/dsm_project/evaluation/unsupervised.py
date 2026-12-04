"""Evidence for unsupervised models on development rows only.

Clusters are judged by internal geometry (silhouette) and by stability under
resampling, never by agreement with price. Both are computed on development
rows only, so the sealed final-test year stays unseen.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import adjusted_rand_score, silhouette_score

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.data.splits import time_partition


def development_features(
    dataset: ProjectDataset, config: ProjectConfig, task_name: str = "unsupervised"
) -> NDArray[np.float64]:
    """Return the unsupervised feature matrix for development rows."""

    task = dataset.tasks[task_name]
    development = time_partition(dataset.observations, config).development
    return development.loc[:, list(task.feature_columns)].to_numpy(dtype=float)


def bootstrap_stability(
    make_model: Callable[[], Any],
    features: NDArray[np.float64],
    *,
    resamples: int = 20,
    seed: int = 438,
) -> NDArray[np.float64]:
    """Return the adjusted Rand index of each bootstrap refit against the full fit.

    Each refit is trained on rows drawn with replacement and then labels every
    row, so the partitions are compared on the same rows. An ARI near 1 means
    the segments do not depend on which homes happened to be sampled.
    """

    reference = make_model().fit(features).predict(features)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(resamples):
        sample = rng.integers(0, features.shape[0], size=features.shape[0])
        labels = make_model().fit(features[sample]).predict(features)
        scores.append(adjusted_rand_score(reference, labels))
    return np.asarray(scores)


def clustering_report(
    make_model: Callable[[int], Any],
    features: NDArray[np.float64],
    cluster_counts: tuple[int, ...] = (2, 3, 4, 5, 6, 8),
    *,
    resamples: int = 20,
    seed: int = 438,
) -> pd.DataFrame:
    """Tabulate inertia, silhouette, and bootstrap stability for each k."""

    rows = []
    for k in cluster_counts:
        model = make_model(k).fit(features)
        scaled = model.scaler_.transform(features) if model.scaler_ else features
        stability = bootstrap_stability(
            lambda k=k: make_model(k), features, resamples=resamples, seed=seed
        )
        rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette": float(silhouette_score(scaled, model.labels_)),
                "stability_ari_mean": float(stability.mean()),
                "stability_ari_min": float(stability.min()),
            }
        )
    return pd.DataFrame(rows)
