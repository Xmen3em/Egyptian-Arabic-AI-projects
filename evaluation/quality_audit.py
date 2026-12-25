"""Quality-track audit: label counts, confusion matrices, HIGH cases, baselines with bootstrap CIs.

Reads only committed data and prediction evidence; changes no serving code.

    python -m evaluation.quality_audit --output artifacts/public/quality-audit-v1.json

Every model and baseline is scored with the same metric code
(``egy_ticket_serving.evaluation.metrics.quality_metrics``) on the same reviewed
validation scenarios. Confidence intervals: percentile bootstrap over scenario_id
(10,000 resamples, seed 2026, from configs/evaluation-v1.yaml). Differences between two
systems resample the same scenarios for both.
"""

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, run_baselines
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics


# Chosen before any 2.0.0 score was seen. The first pair answers the main question; the rest are secondary.
COMPARISONS = (
    ("model_few_shot_constrained", "model_zero_shot_constrained"),
    ("model_zero_shot_constrained", "baseline_keyword"),
    ("model_few_shot_constrained", "baseline_keyword"),
)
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


METRICS = {
    "routing_macro_f1": ("routing", macro_f1),
    "urgency_macro_f1": ("urgency", macro_f1),
    "high_recall": ("urgency", high_recall),
}


def _by_scenario(predictions: Sequence[Prediction]) -> dict[str, list[Prediction]]:
    grouped: dict[str, list[Prediction]] = {}
    for row in predictions:
        grouped.setdefault(row.scenario_id, []).append(row)
    return grouped


def _resamples(scenarios: Sequence[str], resamples: int, seed: int) -> Iterator[list[str]]:
    rng = random.Random(seed)
    for _ in range(resamples):
        yield rng.choices(scenarios, k=len(scenarios))


def _interval(point: float | None, values: list[float]) -> dict:
    values.sort()
    return {
        "point": point,
        "ci95": [values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]] if values else None,
        "resamples_with_defined_value": len(values),
    }


def bootstrap(predictions: Sequence[Prediction], statistic: Callable, resamples: int, seed: int) -> dict:
    grouped = _by_scenario(predictions)
    values = []
    for sample in _resamples(sorted(grouped), resamples, seed):
        value = statistic([row for scenario in sample for row in grouped[scenario]])
        if value is not None:
            values.append(value)
    return _interval(statistic(predictions), values)


def paired_difference(
    first: Sequence[Prediction], second: Sequence[Prediction], statistic: Callable, resamples: int, seed: int
) -> dict:
    """First minus second. Both systems are scored on the same scenarios in every resample."""
    one, two = _by_scenario(first), _by_scenario(second)
    if one.keys() != two.keys():
        raise ValueError("a paired comparison needs the same scenarios for both systems")
    values = []
    for sample in _resamples(sorted(one), resamples, seed):
        a = statistic([row for scenario in sample for row in one[scenario]])
        b = statistic([row for scenario in sample for row in two[scenario]])
        if a is not None and b is not None:
            values.append(a - b)
    return _interval(statistic(first) - statistic(second), values)


def split_by_origin(predictions: Sequence[Prediction], origins: Mapping[str, str]) -> dict[str, list[Prediction]]:
    """Group rows by how their ticket was written and labelled (generation_method)."""
    groups: dict[str, list[Prediction]] = {}
    for row in predictions:
        groups.setdefault(origins[row.scenario_id], []).append(row)
    return groups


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

    origins = {record.scenario_id: record.generation_method for record in validation}
    with ProcessPoolExecutor() as pool:
        overall = {
            (name, metric): pool.submit(bootstrap, systems[name][task], statistic, resamples, seed)
            for name in systems for metric, (task, statistic) in METRICS.items()
        }
        by_origin = {
            (origin, name, metric): pool.submit(bootstrap, rows, statistic, resamples, seed)
            for name in systems for metric, (task, statistic) in METRICS.items()
            for origin, rows in split_by_origin(systems[name][task], origins).items()
        }
        paired = {
            (first, second, metric): pool.submit(
                paired_difference, systems[first][task], systems[second][task], statistic, resamples, seed)
            for first, second in COMPARISONS for metric, (task, statistic) in METRICS.items()
        }
        comparison = {
            name: {
                **{metric: overall[name, metric].result() for metric in METRICS},
                "confusion": {task: confusion(tasks[task], task) for task in ("routing", "urgency")},
            }
            for name, tasks in systems.items()
        }
        origin_scores = {
            origin: {
                "n_validation_scenarios": count,
                "systems": {name: {metric: by_origin[origin, name, metric].result() for metric in METRICS} for name in systems},
            }
            for origin, count in sorted(Counter(origins.values()).items())
        }
        differences = {
            f"{first} - {second}": {metric: paired[first, second, metric].result() for metric in METRICS}
            for first, second in COMPARISONS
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
        "paired_differences": differences,
        "systems_by_label_origin": origin_scores,
        "high_validation_cases": high_cases,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    origin_rows = {f"{origin} | {name}": values for origin, group in origin_scores.items() for name, values in group["systems"].items()}
    for name, values in (comparison | differences | origin_rows).items():
        print(name, {metric: (round(values[metric]["point"], 4) if values[metric]["point"] is not None else None,
                              [round(v, 4) for v in values[metric]["ci95"]] if values[metric]["ci95"] else None)
                     for metric in METRICS})
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
