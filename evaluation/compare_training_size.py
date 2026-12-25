"""Compare baselines trained on the small and large train splits with each other and with the served prompt.

The pairs and metrics below were committed before the retrained baselines were scored. Nothing here
changes a default; the result is the score a trained model would have to beat.
"""

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from evaluation.draft_scenarios import NEAR_DUPLICATE_SIMILARITY, duplicate_report
from evaluation.quality_audit import METRICS, bootstrap, confusion, paired_difference


TASKS = ("routing", "urgency")
SERVED_PROMPT = "prompt_zero_shot"
RETRAINED = ("keyword", "tfidf")


def comparison_pairs() -> list[tuple[str, str]]:
    return [(f"{name}_large", other) for name in RETRAINED for other in (f"{name}_small", SERVED_PROMPT)]


def load_systems(
    *, small: Path, large: Path, prompts: Path, gold: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, list[Prediction]]]:
    """Read saved predictions and refuse any that do not cover exactly the gold tickets and labels."""
    systems: dict[str, dict[str, list[Prediction]]] = {}
    fields = set(Prediction.model_fields)
    for path, key, name in ((small, "model", "{}_small"), (large, "model", "{}_large"), (prompts, "candidate", "prompt_{}")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["task"] in TASKS:
                system = systems.setdefault(name.format(row[key]), {task: [] for task in TASKS})
                system[row["task"]].append(Prediction.model_validate({k: v for k, v in row.items() if k in fields}))
    for name, tasks in systems.items():
        for task, rows in tasks.items():
            expected = {scenario: labels[task] for scenario, labels in gold.items()}
            if len(rows) != len(gold) or {row.scenario_id: row.gold_label for row in rows} != expected:
                raise ValueError(f"{name}/{task} is not scored on the same tickets and labels")
    return systems


def tickets_close_to_train(train: Sequence[ScenarioRecord], validation: Sequence[ScenarioRecord]) -> list[str]:
    """Validation tickets spelled like a train ticket. A trained baseline could get these right by memory."""
    texts = {record.scenario_id: record.text for record in train}
    return [record.scenario_id for record in validation if any(duplicate_report([record], {"train": texts}).values())]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="Dataset with the large train split.")
    parser.add_argument("--small", required=True, type=Path, help="Baseline predictions from the small train split.")
    parser.add_argument("--large", required=True, type=Path, help="Baseline predictions from the large train split.")
    parser.add_argument("--prompts", required=True, type=Path, help="Version 1 prompt predictions.")
    parser.add_argument("--evaluation-contract", type=Path, default=Path("configs/evaluation-v1.yaml"))
    parser.add_argument("--output", required=True, type=Path, help="New report; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    contract = yaml.safe_load(args.evaluation_contract.read_text(encoding="utf-8"))
    resamples, seed = contract["bootstrap_resamples"], contract["bootstrap_seed"]
    records = load_records(args.data)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)
    gold = {record.scenario_id: {task: getattr(record, task).value for task in TASKS} for record in validation}
    systems = load_systems(small=args.small, large=args.large, prompts=args.prompts, gold=gold)
    close = set(tickets_close_to_train(train, validation))

    with ProcessPoolExecutor() as pool:
        scores = {
            (name, metric): pool.submit(bootstrap, tasks[task], statistic, resamples, seed)
            for name, tasks in systems.items() for metric, (task, statistic) in METRICS.items()
        }
        pairs = {
            (first, second, metric): pool.submit(
                paired_difference, systems[first][task], systems[second][task], statistic, resamples, seed)
            for first, second in comparison_pairs() for metric, (task, statistic) in METRICS.items()
        }
        differences = {
            f"{first} - {second}": {metric: pairs[first, second, metric].result() for metric in METRICS}
            for first, second in comparison_pairs()
        }
        report_systems = {}
        for name, tasks in systems.items():
            report_systems[name] = {
                **{metric: scores[name, metric].result() for metric in METRICS},
                "correct": {task: sum(row.predicted_label == row.gold_label for row in rows) for task, rows in tasks.items()},
                "high_recall_counts": quality_metrics(tasks["urgency"])["high_recall"],
                "per_class": {task: quality_metrics(rows)["per_class"] for task, rows in tasks.items()},
                "confusion": {task: confusion(rows, task) for task, rows in tasks.items()},
                "without_tickets_close_to_train": {
                    metric: statistic([row for row in tasks[task] if row.scenario_id not in close])
                    for metric, (task, statistic) in METRICS.items()
                },
            }
    report = {
        "kind": "validation_not_frozen_test",
        "n_train_scenarios": len(train), "n_validation_scenarios": len(validation),
        "bootstrap": {"unit": "scenario_id", "paired": True, "resamples": resamples, "seed": seed, "interval": "percentile 2.5/97.5"},
        "tickets_close_to_train": {"similarity_threshold": NEAR_DUPLICATE_SIMILARITY, "scenario_ids": sorted(close)},
        "differences": differences, "systems": report_systems,
        "sha256": {path.as_posix(): sha256(path.read_bytes()).hexdigest()
                   for path in (args.data, args.small, args.large, args.prompts, args.evaluation_contract)},
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")

    def shown(result: dict) -> str:
        return f"{result['point']:.3f} [{result['ci95'][0]:.3f}, {result['ci95'][1]:.3f}]"

    for name, values in report_systems.items():
        high = values["high_recall_counts"]
        print(f"{name}: " + " ".join(f"{metric} {shown(values[metric])}" for metric in ("routing_macro_f1", "urgency_macro_f1"))
              + f" correct {values['correct']} high {high['numerator']}/{high['denominator']}")
    for name, values in differences.items():
        print(f"{name}: " + " ".join(f"{metric} {shown(values[metric])}" for metric in METRICS))
    print(f"validation tickets close to train: {len(close)}")


if __name__ == "__main__":
    main()
