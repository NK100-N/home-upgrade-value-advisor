"""Hand-computed, differential, and stability tests for k-means and PCA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.cluster import KMeans as ReferenceKMeans
from sklearn.decomposition import PCA as ReferencePCA
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms import create_student_algorithm
from dsm_project.algorithms.student.clustering import KMeans, lloyd
from dsm_project.algorithms.student.decomposition import PCA
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation.unsupervised import (
    bootstrap_stability,
    clustering_report,
    development_features,
)

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def blobs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    centers = np.array([[0.0, 0.0, 0.0], [6.0, 0.0, 1.0], [0.0, 6.0, -1.0]])
    truth = np.repeat(np.arange(3), 50)
    return centers[truth] + rng.normal(scale=0.7, size=(150, 3)), truth


@pytest.fixture
def correlated() -> np.ndarray:
    rng = np.random.default_rng(1)
    latent = rng.normal(size=(200, 2))
    mixing = np.array([[2.0, 1.0, 0.5, 0.0], [0.0, 0.5, 1.0, 2.0]])
    return latent @ mixing + rng.normal(scale=0.1, size=(200, 4))


def test_hand_computed_lloyd_step() -> None:
    x = np.array([[0.0], [1.0], [9.0], [10.0]])
    centers, labels, inertia, _ = lloyd(x, np.array([[0.0], [1.0]]), 50, 0.0)
    np.testing.assert_allclose(np.sort(centers[:, 0]), [0.5, 9.5])
    assert inertia == pytest.approx(4 * 0.25)
    assert labels[0] == labels[1] != labels[2] == labels[3]


def test_recovers_well_separated_blobs(blobs) -> None:
    x, truth = blobs
    model = KMeans(n_clusters=3, standardize=False).fit(x)
    assert adjusted_rand_score(truth, model.labels_) == pytest.approx(1.0)


def test_inertia_matches_trusted_kmeans(blobs) -> None:
    x, _ = blobs
    ours = KMeans(n_clusters=3, standardize=False, n_init=10).fit(x)
    reference = ReferenceKMeans(n_clusters=3, n_init=10, random_state=0).fit(x)
    assert ours.inertia_ == pytest.approx(reference.inertia_, rel=1e-8)
    assert adjusted_rand_score(ours.labels_, reference.labels_) == pytest.approx(1.0)


def test_lloyd_never_increases_inertia(blobs) -> None:
    x, _ = blobs
    rng = np.random.default_rng(5)
    start = x[rng.choice(len(x), 4, replace=False)]
    previous = np.inf
    for steps in range(1, 8):
        _, _, inertia, _ = lloyd(x, start, steps, 0.0)
        assert inertia <= previous + 1e-9
        previous = inertia


def test_more_restarts_never_worsen_inertia(blobs) -> None:
    x, _ = blobs
    one = KMeans(n_clusters=6, n_init=1, random_state=2).fit(x).inertia_
    many = KMeans(n_clusters=6, n_init=10, random_state=2).fit(x).inertia_
    assert many <= one + 1e-9


def test_predict_matches_training_labels_and_transform(blobs) -> None:
    x, _ = blobs
    model = KMeans(n_clusters=3).fit(x)
    np.testing.assert_array_equal(model.predict(x), model.labels_)
    np.testing.assert_array_equal(model.transform(x).argmin(axis=1), model.labels_)


def test_duplicate_rows_do_not_break_seeding() -> None:
    x = np.ones((6, 2))
    model = KMeans(n_clusters=3, standardize=False).fit(x)
    assert model.inertia_ == pytest.approx(0.0)


def test_bootstrap_stability_is_high_for_real_structure(blobs) -> None:
    x, _ = blobs
    scores = bootstrap_stability(lambda: KMeans(n_clusters=3), x, resamples=5)
    assert scores.min() > 0.95


def test_pca_matches_trusted_decomposition(correlated) -> None:
    ours = PCA(n_components=3, standardize=False).fit(correlated)
    reference = ReferencePCA(n_components=3).fit(correlated)
    np.testing.assert_allclose(
        ours.explained_variance_, reference.explained_variance_, rtol=1e-10
    )
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, reference.explained_variance_ratio_, rtol=1e-10
    )
    # Directions agree up to sign.
    np.testing.assert_allclose(
        np.abs(ours.components_ @ reference.components_.T), np.eye(3), atol=1e-8
    )


def test_components_are_orthonormal_and_ordered(correlated) -> None:
    model = PCA(n_components=None).fit(correlated)
    np.testing.assert_allclose(
        model.components_ @ model.components_.T, np.eye(4), atol=1e-10
    )
    assert np.all(np.diff(model.explained_variance_) <= 0)
    assert model.explained_variance_ratio_.sum() == pytest.approx(1.0)


def test_two_latent_factors_explain_nearly_everything(correlated) -> None:
    model = PCA(n_components=2).fit(correlated)
    assert model.explained_variance_ratio_.sum() > 0.97


def test_reconstruction_error_equals_discarded_variance(correlated) -> None:
    full = PCA(n_components=None, standardize=False).fit(correlated)
    for q in (1, 2, 3, 4):
        model = PCA(n_components=q, standardize=False).fit(correlated)
        discarded = full.singular_values_[q:] ** 2 / len(correlated)
        assert model.reconstruction_error(correlated) == pytest.approx(
            discarded.sum(), abs=1e-10
        )


def test_inverse_transform_with_all_components_is_lossless(correlated) -> None:
    model = PCA(n_components=None).fit(correlated)
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(correlated)), correlated, atol=1e-10
    )


def test_signs_are_deterministic(correlated) -> None:
    model = PCA(n_components=2).fit(correlated)
    largest = model.components_[np.arange(2), np.abs(model.components_).argmax(axis=1)]
    assert (largest > 0).all()


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (KMeans, {"n_clusters": 0}),
        (KMeans, {"n_init": 0}),
        (KMeans, {"tol": -1.0}),
        (PCA, {"n_components": 0}),
    ],
)
def test_rejects_invalid_parameters(factory, parameters) -> None:
    with pytest.raises(ValueError):
        factory(**parameters)


def test_rejects_bad_inputs_and_use_before_fit(correlated) -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        KMeans().predict(correlated)
    with pytest.raises(RuntimeError, match="fit must be called"):
        PCA().transform(correlated)
    with pytest.raises(ValueError, match="cannot exceed"):
        KMeans(n_clusters=5).fit(correlated[:3])
    with pytest.raises(ValueError, match="cannot exceed"):
        PCA(n_components=5).fit(correlated)
    model = PCA().fit(correlated)
    with pytest.raises(ValueError, match="expected 4 features"):
        model.transform(correlated[:, :3])


def test_registry_and_development_only_report() -> None:
    assert isinstance(create_student_algorithm("kmeans", n_clusters=2), KMeans)
    assert isinstance(create_student_algorithm("pca"), PCA)
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    features = development_features(dataset, config)
    final_year = dataset.observations["yr_sold"].isin([2010]).sum()
    assert features.shape[0] == len(dataset.observations) - final_year
    report = clustering_report(
        lambda k: KMeans(n_clusters=k, n_init=3), features, (2, 3), resamples=3
    )
    assert list(report["k"]) == [2, 3]
    assert report["silhouette"].between(-1, 1).all()
