"""Quality-track audit: label counts, confusion matrices, HIGH cases, baselines with bootstrap CIs.

Reads only committed data and prediction evidence; changes no serving code.

    python -m evaluation.quality_audit --output artifacts/public/quality-audit-v1.json

Every model and baseline is scored with the same metric code
(``egy_ticket_serving.evaluation.metrics.quality_metrics``) on the same 20 reviewed
validation scenarios. Confidence intervals: percentile bootstrap over scenario_id
(10,000 resamples, seed 2026, from configs/evaluation-v1.yaml).
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, run_baselines
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics


LABELS = {"routing": [label.value for label in RoutingLabel], "urgency": [label.value for label in UrgencyLabel]}


def label_counts(records) -> dict:
    result = {}
    for split in (Split.TRAIN, Split.VALIDATION):
        rows = [record for record in records if record.split is split]
        result[split.value] = {
            "records": len(rows),
            "routing": dict(sorted(Counter(record.routing.value for record in rows).items())),
            "urgency": dict(sorted(Counter(record.urgency.value for record in rows).items())),
            "needs_review": dict(sorted(Counter(str(record.needs_review).lower() for record in rows).items())),
            "review_reason": dict(sorted(Counter(record.review_reason.value or "none" for record in rows).items())),
            "script": dict(sorted(Counter(record.script.value for record in rows).items())),
        }
    return result


def confusion(predictions: list[Prediction], task: str) -> dict:
    labels = LABELS[task]
    matrix = {gold: {predicted: 0 for predicted in labels + ["INVALID"]} for gold in labels}
    for row in predictions:
        matrix[row.gold_label][row.predicted_label if row.valid and row.predicted_label else "INVALID"] += 1
    return {"rows_gold_columns_predicted": matrix}


def model_predictions(path: Path, candidate: str) -> list[Prediction]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    fields = set(Prediction.model_fields)
    return [Prediction.model_validate({key: value for key, value in row.items() if key in fields}) for row in rows if row["candidate"] == candidate]


def macro_f1(predictions: list[Prediction]) -> float:
    return quality_metrics(predictions)["macro_f1"]["value"]


def high_recall(predictions: list[Prediction]) -> float | None:
    return quality_metrics(predictions)["high_recall"]["value"]


def bootstrap(predictions: list[Prediction], statistic, resamples: int, seed: int) -> dict:
    by_scenario = {}
    for row in predictions:
        by_scenario.setdefault(row.scenario_id, []).append(row)
    scenarios = sorted(by_scenario)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        sample = [row for scenario in rng.choices(scenarios, k=len(scenarios)) for row in by_scenario[scenario]]
        value = statistic(sample)
        if value is not None:
            values.append(value)
    values.sort()
    return {
        "point": statistic(predictions),
        "ci95": [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None,
        "resamples_with_defined_value": len(values),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/development-v1.draft.json"))
    parser.add_argument("--model-predictions", type=Path, default=Path("artifacts/public/prompt-validation-v2.jsonl"))
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baselines-v1.yaml"))
    parser.add_argument("--evaluation-contract", type=Path, default=Path("configs/evaluation-v1.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = yaml.safe_load(args.evaluation_contract.read_text(encoding="utf-8"))
    resamples, seed = contract["bootstrap_resamples"], contract["bootstrap_seed"]
    records = load_records(args.data)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)
    validation_by_id = {record.scenario_id: record for record in validation}

    systems = {}
    baselines = run_baselines(train, validation, BaselineConfig.model_validate(yaml.safe_load(args.baseline_config.read_text(encoding="utf-8"))))
    for name, report in baselines.items():
        systems[f"baseline_{name}"] = {task: [row for row in report.predictions if row.task == task] for task in ("routing", "urgency")}
    for candidate in ("zero_shot", "few_shot"):
        rows = model_predictions(args.model_predictions, candidate)
        systems[f"model_{candidate}_constrained"] = {task: [row for row in rows if row.task == task] for task in ("routing", "urgency")}
    for name, tasks in systems.items():
        for task, rows in tasks.items():
            if sorted(row.scenario_id for row in rows) != sorted(validation_by_id):
                raise ValueError(f"{name}/{task} is not scored on the same validation scenarios")

    comparison = {}
    for name, tasks in systems.items():
        comparison[name] = {
            "routing_macro_f1": bootstrap(tasks["routing"], macro_f1, resamples, seed),
            "urgency_macro_f1": bootstrap(tasks["urgency"], macro_f1, resamples, seed),
            "high_recall": bootstrap(tasks["urgency"], high_recall, resamples, seed),
            "confusion": {task: confusion(tasks[task], task) for task in ("routing", "urgency")},
        }

    high_cases = []
    for record in validation:
        if record.urgency.value != "HIGH":
            continue
        predicted = {name: next(row.predicted_label for row in tasks["urgency"] if row.scenario_id == record.scenario_id) for name, tasks in systems.items()}
        high_cases.append({"scenario_id": record.scenario_id, "script": record.script.value, "text": record.text,
                           "gold": {"urgency": record.urgency.value, "routing": record.routing.value, "needs_review": record.needs_review, "review_reason": record.review_reason.value},
                           "predicted_urgency": predicted})

    report = {
        "kind": "quality_audit_validation_not_test",
        "n_validation_scenarios": len(validation),
        "bootstrap": {"unit": "scenario_id", "resamples": resamples, "seed": seed, "interval": "percentile 2.5/97.5"},
        "label_counts": label_counts(records),
        "systems": comparison,
        "high_validation_cases": high_cases,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, values in comparison.items():
        print(name, {metric: (round(values[metric]["point"], 4) if values[metric]["point"] is not None else None,
                              [round(v, 4) for v in values[metric]["ci95"]] if values[metric]["ci95"] else None)
                     for metric in ("routing_macro_f1", "urgency_macro_f1", "high_recall")})
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
