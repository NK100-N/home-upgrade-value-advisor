"""Train, persist, load, and exercise the reference and advisor services locally."""

from __future__ import annotations

from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from dsm_project.artifacts import save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import fit_supervised_candidate
from dsm_project.experiments.selection import Candidate
from dsm_project.product import build_advisor, save_advisor
from dsm_project.service import create_app
from dsm_project.service.advisor_app import create_advisor_app


def main() -> None:
    """Run one bounded system path without opening a network port."""

    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    with TemporaryDirectory() as directory:
        save_bundle(result, dataset, config, directory)
        client = TestClient(create_app(directory))
        assert client.get("/health").status_code == 200
        row = dataset.observations.loc[0, result.feature_names].tolist()
        response = client.post("/predict", json={"rows": [row]})
        response.raise_for_status()
        assert len(response.json()["predictions"]) == 1
    advisor_path()
    print("System smoke test passed.")


def advisor_path() -> None:
    """Build the advisor on the constructed fixture and request one estimate."""

    config = load_config("configs/ames_fixture.toml")
    dataset = load_project_dataset(config)
    candidate = Candidate(
        task="regression",
        family="ridge",
        algorithm="ridge_regression",
        parameters={"alpha": 10.0},
        log_target=True,
    )
    advisor, evidence = build_advisor(dataset, config, candidate, bootstrap=3)
    with TemporaryDirectory() as directory:
        save_advisor(advisor, evidence, dataset, config, directory)
        client = TestClient(create_advisor_app(directory))
        assert client.get("/health").status_code == 200
        request = {"house": {}, "neighborhood": "NAmes", "upgrade": "add_full_bath"}
        response = client.post("/advise", json=request)
        response.raise_for_status()
        assert response.json()["after"]["estimate"] > 0


if __name__ == "__main__":
    main()
