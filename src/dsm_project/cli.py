"""Command-line interface for reproducible project operations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from dsm_project.artifacts import save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.evaluation import baseline_report
from dsm_project.experiments import (
    fit_supervised_candidate,
    run_clustering_example,
    run_pca_example,
)
from dsm_project.experiments.selection import (
    Candidate,
    Selection,
    open_final_test,
    select,
)
from dsm_project.monitoring import configure_logging
from dsm_project.product import build_advisor, save_advisor
from dsm_project.service import create_app
from dsm_project.service.advisor_app import create_advisor_app


def verify(config_path: str) -> dict[str, object]:
    """Exercise data, supervised, and unsupervised paths without deployment."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    regression = fit_supervised_candidate(
        dataset,
        config,
        task_name="regression",
        model_name="linear_regression",
    )
    classification = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    clustering = run_clustering_example(dataset, config)
    representation = run_pca_example(dataset)
    return {
        "dataset": dataset.provenance.name,
        "rows": len(dataset.observations),
        "regression_rmse": regression.metric_value,
        "classification_balanced_accuracy": classification.metric_value,
        "clustering_silhouette": clustering.silhouette,
        "pca_retained_variance": float(representation.explained_variance_ratio.sum()),
    }


def run_selection(config_path: str, reports: Path) -> dict[str, object]:
    """Select one candidate per supervised task and write the evidence."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    reports.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task_name in ("regression", "classification"):
        selection, _ = select(dataset, config, task_name)
        table = selection.table.round(5)
        table.to_csv(reports / f"candidates_{task_name}.csv", index=False)
        summary[task_name] = selection.to_dict()
        print(f"[{task_name}] selected {selection.candidate.label}")
        print(table.to_string(index=False))
    (reports / "selection.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def run_final_test(
    config_path: str,
    reports: Path,
    predictions: Path = Path("artifacts") / "final_test" / "predictions.csv",
) -> dict[str, object]:
    """Score the recorded selections on the sealed final test exactly once."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    recorded = json.loads((reports / "selection.json").read_text())
    selections = {
        task: Selection(task, Candidate(**entry["candidate"]), entry["best_mean"], None)
        for task, entry in recorded.items()
    }
    report = open_final_test(
        dataset,
        config,
        selections,
        reports / "final_test.json",
        predictions_path=predictions,
    )
    for task, entry in report["tasks"].items():
        print(task, entry["selected"], json.dumps(entry["metrics"]))
    return report


def run_promotion(
    config_path: str, reports: Path, output: Path, *, bootstrap: int = 20
) -> Path:
    """Build and save the advisor from the recorded regression selection."""

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    recorded = json.loads((reports / "selection.json").read_text())
    candidate = Candidate(**recorded["regression"]["candidate"])
    advisor, evidence = build_advisor(dataset, config, candidate, bootstrap=bootstrap)
    final_test = reports / "final_test.json"
    if final_test.is_file():
        evidence["final_test"] = json.loads(final_test.read_text())["tasks"][
            "regression"
        ]["metrics"]
    return save_advisor(advisor, evidence, dataset, config, output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dsm-project")
    parser.add_argument("--config", default="configs/example.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="verify the complete reference path")
    commands.add_parser(
        "baselines", help="cross-validate baselines on development rows only"
    )
    choose = commands.add_parser(
        "select", help="cross-validate candidates and apply the selection rule"
    )
    choose.add_argument("--reports", default="reports")
    final = commands.add_parser(
        "final-test", help="open the sealed final test once for the selected models"
    )
    final.add_argument("--reports", default="reports")
    promote = commands.add_parser(
        "promote", help="build the advisor bundle from the selected price model"
    )
    promote.add_argument("--reports", default="reports")
    promote.add_argument("--output", default="artifacts/advisor")
    promote.add_argument("--bootstrap", type=int, default=20)
    advisor = commands.add_parser("serve-advisor", help="serve the advisor bundle")
    advisor.add_argument("--artifact", default="artifacts/advisor")
    advisor.add_argument("--host", default="127.0.0.1")
    advisor.add_argument("--port", type=int, default=8000)
    train = commands.add_parser("train-example", help="write an example model bundle")
    train.add_argument("--model", default="logistic_regression")
    train.add_argument("--output", default="artifacts/example-classifier")
    serve = commands.add_parser("serve", help="serve an approved model bundle")
    serve.add_argument("--artifact", default="artifacts/example-classifier")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main() -> None:
    """Execute one explicit project operation."""

    arguments = build_parser().parse_args()
    configure_logging()
    if arguments.command == "verify":
        print(json.dumps(verify(arguments.config), indent=2, sort_keys=True))
        return
    if arguments.command == "baselines":
        config = load_config(arguments.config)
        report = baseline_report(load_project_dataset(config), config)
        print(report.dropna(axis=1, how="all").round(4).to_string(index=False))
        return
    if arguments.command == "select":
        run_selection(arguments.config, Path(arguments.reports))
        return
    if arguments.command == "final-test":
        run_final_test(arguments.config, Path(arguments.reports))
        return
    if arguments.command == "promote":
        output = run_promotion(
            arguments.config,
            Path(arguments.reports),
            Path(arguments.output),
            bootstrap=arguments.bootstrap,
        )
        print(f"Saved advisor bundle: {output}")
        return
    if arguments.command == "serve-advisor":
        uvicorn.run(
            create_advisor_app(arguments.artifact),
            host=arguments.host,
            port=arguments.port,
        )
        return
    if arguments.command == "train-example":
        config = load_config(arguments.config)
        dataset = load_project_dataset(config)
        result = fit_supervised_candidate(
            dataset,
            config,
            task_name="classification",
            model_name=arguments.model,
        )
        output = save_bundle(result, dataset, config, Path(arguments.output))
        print(f"Saved model bundle: {output}")
        return
    app = create_app(arguments.artifact)
    uvicorn.run(app, host=arguments.host, port=arguments.port)


if __name__ == "__main__":
    main()
