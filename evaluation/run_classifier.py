"""Choose the ticket classifier's settings on train folds, then score the chosen model once on validation.

`select` reads train tickets only. `score` fits the selected model on all train tickets and scores it on
validation; it refuses to run again once its report exists. The grid and success rule are fixed in
configs/classifier-v1.yaml and docs/evidence.md.
"""

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from statistics import fmean

import yaml

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.datasets.manifest import eligible_records, load_records, validate_development
from egy_ticket_serving.evaluation.baselines import KeywordBaseline
from egy_ticket_serving.evaluation.classifier import (
    TASK_LABELS, ClassifierConfig, Settings, choose_settings, fit_classifier, labels_for, macro_f1_of,
    out_of_fold_predictions, train_folds,
)
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from evaluation.compare_training_size import tickets_close_to_train
from evaluation.quality_audit import bootstrap, confusion, high_recall, macro_f1, paired_difference


CLASSIFIER, KEYWORD, PROMPT = "classifier", "keyword_233", "prompt_v1_zero_shot"
WATCHED = {"routing": "BILLING", "urgency": "HIGH"}


def billing_recall(predictions: Sequence[Prediction]) -> float | None:
    billing = [row for row in predictions if row.gold_label == "BILLING"]
    return sum(row.valid and row.predicted_label == "BILLING" for row in billing) / len(billing) if billing else None


METRICS = {
    "urgency_macro_f1": ("urgency", macro_f1), "high_recall": ("urgency", high_recall),
    "routing_macro_f1": ("routing", macro_f1), "billing_recall": ("routing", billing_recall),
}


def meets_success_rule(against_keyword: Mapping[str, dict]) -> dict[str, bool]:
    """A task succeeds if its whole 95% interval against the keyword list is above zero.

    Urgency also fails if HIGH recall is clearly worse, meaning its whole interval is below zero.
    """
    low = {metric: result["ci95"][0] for metric, result in against_keyword.items()}
    return {
        "urgency": low["urgency_macro_f1"] > 0 and against_keyword["high_recall"]["ci95"][1] >= 0,
        "routing": low["routing_macro_f1"] > 0,
    }


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _load_config(path: Path) -> ClassifierConfig:
    return ClassifierConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _recall(gold: Sequence[str], predicted: Sequence[str], label: str) -> float:
    return sum(a == b == label for a, b in zip(gold, predicted, strict=True)) / gold.count(label)


def _fold_summary(gold: Sequence[str], repeats: Sequence[Sequence[str]], task: str) -> dict:
    label = WATCHED[task]
    return {
        "macro_f1": fmean(macro_f1_of(gold, predicted, task) for predicted in repeats),
        f"{label.lower()}_recall": fmean(_recall(gold, predicted, label) for predicted in repeats),
    }


def _keyword_on_folds(train: Sequence[ScenarioRecord], task: str, config: ClassifierConfig) -> list[list[str]]:
    folds, repeats = list(train_folds(train, config)), []
    for start in range(0, len(folds), config.folds):
        predicted = [""] * len(train)
        for fit, held_out in folds[start:start + config.folds]:
            baseline = KeywordBaseline()
            baseline.fit([train[index] for index in fit])
            for index, label in zip(held_out, baseline.predict_labels([train[i] for i in held_out], task), strict=True):
                predicted[index] = str(label)
        repeats.append(predicted)
    return repeats


def select(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    records = load_records(args.data)
    manifest = DatasetManifest.model_validate_json(args.manifest.read_text(encoding="utf-8"))
    if errors := validate_development(records, manifest, args.data, args.splits, Path("configs/sources-v1.yaml")):
        raise ValueError("invalid development manifest: " + "; ".join(errors))
    train = eligible_records(records, Split.TRAIN)
    with ProcessPoolExecutor() as pool:
        results = {task: choose_settings(train, task, config, pool.map) for task in TASK_LABELS}
    family_scores = {family: fmean(results[task][family]["macro_f1"] for task in TASK_LABELS) for family in config.families}
    chosen = max(family_scores, key=family_scores.get)
    summary = {}
    for task in TASK_LABELS:
        gold = labels_for(train, task)
        summary[task] = {"keyword": _fold_summary(gold, _keyword_on_folds(train, task, config), task)}
        for family in config.families:
            best = _settings(results[task][family]["best"])
            summary[task][family] = _fold_summary(gold, out_of_fold_predictions(train, task, best, config), task)
    _write_new(args.output, {
        "kind": "train_folds_only", "dataset_version": manifest.dataset_version,
        "n_train_tickets": len(train), "n_train_scenarios": len({record.scenario_id for record in train}),
        "folds": {"method": "GroupKFold", "group": "scenario_id", "n_splits": config.folds, "shuffle_seeds": config.fold_seeds},
        "chosen_family": chosen, "mean_macro_f1_over_tasks": family_scores,
        "chosen_settings": {task: results[task][chosen]["best"] for task in TASK_LABELS},
        "fold_summary": summary, "grid_results": results,
        "sha256": {"data": _digest(args.data), "config": _digest(args.config)},
        "packages": {package: version(package) for package in ("scikit-learn", "scipy", "numpy")},
    })
    for task, rows in summary.items():
        for name, values in rows.items():
            settings = results[task][name]["best"] if name in results[task] else "-"
            print(task, name, {metric: round(value, 3) for metric, value in values.items()}, settings)
    print(f"train={len(train)} chosen_family={chosen} mean_macro_f1=" + str({k: round(v, 3) for k, v in family_scores.items()}))


def _settings(raw: Mapping) -> Settings:
    return Settings(raw["family"], tuple(raw["ngram_range"]), raw["C"])


def _saved_rows(path: Path, key: str, name: str) -> dict[str, list[Prediction]]:
    fields, tasks = set(Prediction.model_fields), {task: [] for task in TASK_LABELS}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row[key] == name and row["task"] in tasks:
            tasks[row["task"]].append(Prediction.model_validate({k: v for k, v in row.items() if k in fields}))
    return tasks


def score(args: argparse.Namespace) -> None:
    config = _load_config(args.config)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection["sha256"] != {"data": _digest(args.data), "config": _digest(args.config)}:
        raise ValueError("the selection was made with a different dataset or grid")
    contract = yaml.safe_load(args.evaluation_contract.read_text(encoding="utf-8"))
    resamples, seed = contract["bootstrap_resamples"], contract["bootstrap_seed"]
    records = load_records(args.data)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)

    systems = {
        CLASSIFIER: {}, KEYWORD: _saved_rows(args.keyword_predictions, "model", "keyword"),
        PROMPT: _saved_rows(args.prompt_predictions, "candidate", "zero_shot"),
    }
    for task in TASK_LABELS:
        model = fit_classifier(train, task, _settings(selection["chosen_settings"][task]), config)
        predicted = model.predict([record.text for record in validation])
        systems[CLASSIFIER][task] = [
            Prediction(
                scenario_id=record.scenario_id, surface_id=record.surface_id, script=record.script, task=task,
                predicted_label=str(label), gold_label=getattr(record, task).value, needs_review=record.needs_review,
                predicted_needs_review=False, review_reason=record.review_reason.value)
            for record, label in zip(validation, predicted, strict=True)
        ]
        gold = {record.scenario_id: getattr(record, task).value for record in validation}
        for name, tasks in systems.items():
            if len(tasks[task]) != len(gold) or {row.scenario_id: row.gold_label for row in tasks[task]} != gold:
                raise ValueError(f"{name}/{task} is not scored on the same tickets and labels")

    close = set(tickets_close_to_train(train, validation))
    with ProcessPoolExecutor() as pool:
        scores = {
            (name, metric): pool.submit(bootstrap, tasks[task], statistic, resamples, seed)
            for name, tasks in systems.items() for metric, (task, statistic) in METRICS.items()
        }
        paired = {
            (other, metric): pool.submit(
                paired_difference, systems[CLASSIFIER][task], systems[other][task], statistic, resamples, seed)
            for other in (KEYWORD, PROMPT) for metric, (task, statistic) in METRICS.items()
        }
        differences = {
            f"{CLASSIFIER} - {other}": {metric: paired[other, metric].result() for metric in METRICS}
            for other in (KEYWORD, PROMPT)
        }
        report_systems = {
            name: {
                **{metric: scores[name, metric].result() for metric in METRICS},
                "correct": {task: sum(row.valid and row.predicted_label == row.gold_label for row in rows)
                            for task, rows in tasks.items()},
                "per_class": {task: quality_metrics(rows)["per_class"] for task, rows in tasks.items()},
                "confusion": {task: confusion(rows, task) for task, rows in tasks.items()},
                "macro_f1_by_script": {
                    task: {script: values["macro_f1"]["value"] for script, values in quality_metrics(rows)["per_script"].items()}
                    for task, rows in tasks.items()},
                "without_tickets_close_to_train": {
                    metric: statistic([row for row in tasks[task] if row.scenario_id not in close])
                    for metric, (task, statistic) in METRICS.items()},
            }
            for name, tasks in systems.items()
        }
    success = meets_success_rule(differences[f"{CLASSIFIER} - {KEYWORD}"])
    _write_new(args.output, {
        "kind": "validation_not_frozen_test", "n_train_scenarios": len(train), "n_validation_scenarios": len(validation),
        "chosen_family": selection["chosen_family"], "chosen_settings": selection["chosen_settings"],
        "bootstrap": {"unit": "scenario_id", "paired": True, "resamples": resamples, "seed": seed, "interval": "percentile 2.5/97.5"},
        "success": success, "differences": differences, "systems": report_systems,
        "tickets_close_to_train": sorted(close),
        "sha256": {path.as_posix(): _digest(path) for path in (
            args.data, args.config, args.selection, args.keyword_predictions, args.prompt_predictions, args.evaluation_contract)},
    })
    with args.predictions.open("x", encoding="utf-8", newline="\n") as output:
        for rows in systems[CLASSIFIER].values():
            for row in rows:
                output.write(json.dumps({"model": CLASSIFIER, **row.model_dump(mode="json")}, ensure_ascii=False) + "\n")

    def shown(result: dict) -> str:
        return f"{result['point']:.3f} [{result['ci95'][0]:.3f}, {result['ci95'][1]:.3f}]"

    for name, values in (report_systems | differences).items():
        print(f"{name}: " + " | ".join(f"{metric} {shown(values[metric])}" for metric in METRICS))
    print(f"success={success}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    choosing = commands.add_parser("select", help="Choose settings with grouped folds of train.")
    choosing.add_argument("--manifest", required=True, type=Path)
    choosing.add_argument("--splits", required=True, type=Path)
    scoring = commands.add_parser("score", help="Score the selected model once on validation.")
    scoring.add_argument("--selection", required=True, type=Path)
    scoring.add_argument("--keyword-predictions", type=Path, default=Path("artifacts/public/baseline-validation-v4.jsonl"))
    scoring.add_argument("--prompt-predictions", type=Path, default=Path("artifacts/public/prompt-validation-v3.jsonl"))
    scoring.add_argument("--evaluation-contract", type=Path, default=Path("configs/evaluation-v1.yaml"))
    scoring.add_argument("--predictions", required=True, type=Path, help="New file; an existing file is refused.")
    for command in (choosing, scoring):
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path, help="New report; an existing file is refused.")
    args = parser.parse_args(argv)
    outputs = [args.output] + ([args.predictions] if args.command == "score" else [])
    if existing := [str(path) for path in outputs if path.exists()]:
        parser.error(f"refusing to run again: {existing} already exist")
    (select if args.command == "select" else score)(args)


if __name__ == "__main__":
    main()
