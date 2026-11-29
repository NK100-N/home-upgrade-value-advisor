"""Advisor behavior, bundle round trip, and API contract on the constructed fixture."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments.selection import Candidate
from dsm_project.product import (
    build_advisor,
    load_advisor,
    save_advisor,
    upgrade_catalog,
)
from dsm_project.service.advisor_app import create_advisor_app

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "configs" / "ames_fixture.toml"
RIDGE = Candidate(
    task="regression",
    family="ridge",
    algorithm="ridge_regression",
    parameters={"alpha": 10.0},
    complexity=1,
    log_target=True,
)


@pytest.fixture(scope="module")
def built():
    config = load_config(FIXTURE)
    dataset = load_project_dataset(config)
    advisor, evidence = build_advisor(dataset, config, RIDGE, bootstrap=5)
    return advisor, evidence, dataset, config


@pytest.fixture(scope="module")
def bundle(built, tmp_path_factory) -> Path:
    advisor, evidence, dataset, config = built
    return save_advisor(
        advisor, evidence, dataset, config, tmp_path_factory.mktemp("advisor")
    )


def _house(advisor, **changes):
    return {**advisor.defaults_, **changes}


def test_advice_has_the_promised_parts(built) -> None:
    advisor = built[0]
    result = advisor.advise(
        _house(advisor, kitchen_qual=3.0), "NAmes", "quality:kitchen_qual:5"
    )
    assert result["upgrade"]["changes"] == {"kitchen_qual": {"from": 3.0, "to": 5.0}}
    for part in ("before", "after", "difference"):
        assert result[part]["low"] <= result[part]["high"]
    assert (
        result["before"]["low"]
        <= result["before"]["estimate"]
        <= result["before"]["high"]
    )
    assert len(result["comparables_before"]) == len(result["comparables_after"]) == 5
    assert "not an appraisal" in result["disclaimer"]
    assert "order" not in result["comparables_before"][0]


def test_difference_is_after_minus_before(built) -> None:
    advisor = built[0]
    result = advisor.advise(_house(advisor), "NAmes", "add_full_bath")
    gap = result["after"]["estimate"] - result["before"]["estimate"]
    assert result["difference"]["estimate"] == pytest.approx(gap, abs=1.0)


def test_upgrade_already_present_changes_nothing(built) -> None:
    advisor = built[0]
    result = advisor.advise(
        _house(advisor, kitchen_qual=5.0), "NAmes", "quality:kitchen_qual:4"
    )
    assert result["no_change"] is True
    assert result["difference"]["estimate"] == 0.0


def test_garage_bay_adds_typical_area(built) -> None:
    advisor = built[0]
    house = _house(advisor, garage_cars=1.0, garage_area=300.0)
    upgraded = upgrade_catalog()["add_garage_bay"].apply(house, advisor.context_)
    assert upgraded["garage_cars"] == 2.0
    assert upgraded["garage_area"] == pytest.approx(
        300.0 + advisor.context_["area_per_car"]
    )


def test_house_without_basement_cannot_upgrade_it(built) -> None:
    advisor = built[0]
    with pytest.raises(ValueError, match="no basement"):
        advisor.advise(_house(advisor, bsmt_qual=0.0), "NAmes", "quality:bsmt_qual:5")


def test_unknown_neighborhood_uses_the_pooled_group(built) -> None:
    advisor = built[0]
    result = advisor.advise(_house(advisor), "Atlantis", "central_air")
    assert result["neighborhood_used"] == "Other"


def test_out_of_range_attributes_are_flagged(built) -> None:
    advisor = built[0]
    huge = advisor.ranges_["gr_liv_area"][1] * 2
    result = advisor.advise(_house(advisor, gr_liv_area=huge), "NAmes", "add_deck")
    assert "gr_liv_area" in result["out_of_range"]


def test_interval_evidence_is_recorded(built) -> None:
    evidence = built[1]
    assert 0.0 < evidence["held_out_coverage"] <= 1.0
    low, high = evidence["interval_log_quantiles"]
    assert low < 0 < high


def test_bundle_round_trip_and_metadata_check(built, bundle: Path) -> None:
    advisor, metadata = load_advisor(bundle)
    assert metadata["model_name"] == "ridge(alpha=10.0)"
    assert metadata["dataset"]["sha256"]
    house = _house(advisor)
    assert advisor.advise(house, "NAmes", "add_deck") == built[0].advise(
        house, "NAmes", "add_deck"
    )
    broken = json.loads((bundle / "metadata.json").read_text())
    broken["feature_names"] = broken["feature_names"][:-1]
    copy = bundle.parent / "broken"
    copy.mkdir()
    (copy / "advisor.joblib").write_bytes((bundle / "advisor.joblib").read_bytes())
    (copy / "metadata.json").write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="do not match"):
        load_advisor(copy)


def test_api_contract(bundle: Path, caplog) -> None:
    client = TestClient(create_advisor_app(bundle))
    assert client.get("/health").json()["status"] == "ok"
    assert "Home Upgrade Value Advisor" in client.get("/").text
    schema = client.get("/schema").json()
    assert "kitchen_qual" in schema["attributes"]
    assert "add_full_bath" in schema["upgrades"]

    with caplog.at_level(logging.INFO, logger="dsm_project.advisor"):
        response = client.post(
            "/advise",
            json={
                "house": {"gr_liv_area": 1777.0},
                "neighborhood": "NAmes",
                "upgrade": "add_deck",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert {"request_id", "before", "after", "difference", "comparables_before"} <= set(
        body
    )
    assert "1777" not in caplog.text

    bad_attribute = {
        "house": {"pool": 1.0},
        "neighborhood": "NAmes",
        "upgrade": "add_deck",
    }
    assert client.post("/advise", json=bad_attribute).status_code == 422
    bad_upgrade = {"house": {}, "neighborhood": "NAmes", "upgrade": "add_moat"}
    assert client.post("/advise", json=bad_upgrade).status_code == 422
    extra = {
        "house": {},
        "neighborhood": "NAmes",
        "upgrade": "add_deck",
        "address": "x",
    }
    assert client.post("/advise", json=extra).status_code == 422

    metrics = client.get("/metrics").json()
    assert metrics["requests"] == 3
    assert metrics["errors"] == 2
    assert metrics["upgrade_counts"] == {"add_deck": 1}
    assert client.get("/model").json()["model_name"] == "ridge(alpha=10.0)"


def test_promote_command_uses_the_recorded_selection(tmp_path) -> None:
    from dsm_project.cli import run_promotion

    selection = {"regression": {"candidate": {**RIDGE.__dict__}}}
    (tmp_path / "selection.json").write_text(json.dumps(selection))
    output = run_promotion(str(FIXTURE), tmp_path, tmp_path / "bundle", bootstrap=2)
    _, metadata = load_advisor(output)
    assert metadata["bootstrap_refits"] == 2
