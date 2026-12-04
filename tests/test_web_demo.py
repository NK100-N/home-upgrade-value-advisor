"""The browser demo builds from a bundle and exports no individual sale."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.selection import Candidate
from dsm_project.product import build_advisor, save_advisor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from build_web_demo import build_page, export_payload  # noqa: E402

BOOSTING = Candidate(
    task="regression",
    family="gradient_boosting",
    algorithm="gradient_boosting_regressor",
    parameters={"n_estimators": 5, "max_depth": 2},
    complexity=4,
    log_target=True,
)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory) -> Path:
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    advisor, evidence = build_advisor(dataset, config, BOOSTING, bootstrap=2)
    return save_advisor(
        advisor, evidence, dataset, config, tmp_path_factory.mktemp("b")
    )


def test_payload_contains_models_and_aggregates_only(bundle: Path) -> None:
    payload = export_payload(bundle)
    assert len(payload["bootstrap"]) == 2
    assert len(payload["main"]["trees"]) == 5
    assert set(payload["defaults"]) == set(payload["structure"])
    text = json.dumps(payload)
    for field in ("sale_price", "yr_sold", "order", "comparable"):
        assert field not in text


def test_page_is_assembled(bundle: Path) -> None:
    page = build_page(bundle)
    assert "__MODEL__" not in page and "__ENGINE__" not in page
    assert "function advise(" in page
    assert "<title>Home Upgrade Value Advisor</title>" in page


def test_non_tree_models_are_rejected(tmp_path: Path) -> None:
    config = load_config(ROOT / "configs" / "ames_fixture.toml")
    dataset = load_project_dataset(config)
    ridge = Candidate(
        task="regression",
        family="ridge",
        algorithm="ridge_regression",
        parameters={"alpha": 1.0},
        log_target=True,
    )
    advisor, evidence = build_advisor(dataset, config, ridge, bootstrap=2)
    save_advisor(advisor, evidence, dataset, config, tmp_path)
    with pytest.raises(ValueError, match="gradient-boosting"):
        export_payload(tmp_path)
