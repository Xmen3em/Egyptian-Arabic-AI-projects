"""Compare the version 2 urgency prompt with version 1 on the same validation tickets, and decide the default.

The rule below was committed before any version 2 answer was generated:

- The served default is version 1 zero-shot. Each version 2 candidate is compared with it.
- The deciding score is urgency macro-F1, with a paired bootstrap over whole scenarios.
- Version 1 stays the default unless the 95% interval of the difference is entirely above zero.
- If both version 2 candidates pass, the one with the larger difference wins.

HIGH recall, the other pairs and the keyword baseline are reported but do not decide.
"""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, run_baselines
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from evaluation.quality_audit import (
    bootstrap, confusion, high_recall, macro_f1, model_predictions, paired_difference, split_by_origin,
)


DEFAULT = "v1_zero_shot"
CANDIDATES = ("v2_zero_shot", "v2_few_shot")
DECIDING_METRIC = "urgency_macro_f1"
METRICS = {"urgency_macro_f1": macro_f1, "high_recall": high_recall}
DECIDING_PAIRS = tuple((candidate, DEFAULT) for candidate in CANDIDATES)
OTHER_PAIRS = (
    ("v2_few_shot", "v1_few_shot"),
    ("v2_few_shot", "v2_zero_shot"),
    ("v2_zero_shot", "baseline_keyword"),
    ("v2_few_shot", "baseline_keyword"),
)


def decide_default(differences: Mapping[str, dict]) -> str:
    """Take each candidate's difference from the default; return the system that should be the default."""
    better = {name: result["point"] for name, result in differences.items() if result["ci95"][0] > 0}
    return max(better, key=better.get) if better else DEFAULT


def _urgency(path: Path, candidate: str) -> list[Prediction]:
    return [row for row in model_predictions(path, candidate) if row.task == "urgency"]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--v1-predictions", required=True, type=Path)
    parser.add_argument("--v2-predictions", required=True, type=Path)
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baselines-v1.yaml"))
    parser.add_argument("--evaluation-contract", type=Path, default=Path("configs/evaluation-v1.yaml"))
    parser.add_argument("--output", required=True, type=Path, help="New report; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    contract = yaml.safe_load(args.evaluation_contract.read_text(encoding="utf-8"))
    resamples, seed = contract["bootstrap_resamples"], contract["bootstrap_seed"]
    records = load_records(args.data)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)
    baseline = run_baselines(
        train, validation, BaselineConfig.model_validate(yaml.safe_load(args.baseline_config.read_text(encoding="utf-8")))
    )["keyword"]
    systems = {
        "v1_zero_shot": _urgency(args.v1_predictions, "zero_shot"),
        "v1_few_shot": _urgency(args.v1_predictions, "few_shot"),
        "v2_zero_shot": _urgency(args.v2_predictions, "zero_shot"),
        "v2_few_shot": _urgency(args.v2_predictions, "few_shot"),
        "baseline_keyword": [row for row in baseline.predictions if row.task == "urgency"],
    }
    gold = {record.scenario_id: record.urgency.value for record in validation}
    for name, rows in systems.items():
        if len(rows) != len(gold) or {row.scenario_id: row.gold_label for row in rows} != gold:
            raise ValueError(f"{name} is not scored on the same tickets and labels as {args.data}")

    origins = {record.scenario_id: record.generation_method for record in validation}
    with ProcessPoolExecutor() as pool:
        scores = {
            (name, metric): pool.submit(bootstrap, rows, statistic, resamples, seed)
            for name, rows in systems.items() for metric, statistic in METRICS.items()
        }
        pairs = {
            (first, second, metric): pool.submit(paired_difference, systems[first], systems[second], statistic, resamples, seed)
            for first, second in DECIDING_PAIRS + OTHER_PAIRS for metric, statistic in METRICS.items()
        }
        differences = {
            f"{first} - {second}": {metric: pairs[first, second, metric].result() for metric in METRICS}
            for first, second in DECIDING_PAIRS + OTHER_PAIRS
        }
        report_systems = {}
        for name, rows in systems.items():
            metrics = quality_metrics(rows)
            report_systems[name] = {
                **{metric: scores[name, metric].result() for metric in METRICS},
                "accuracy": sum(row.valid and row.predicted_label == row.gold_label for row in rows) / len(rows),
                "valid_predictions": metrics["valid_predictions"],
                "high_recall_counts": metrics["high_recall"],
                "review_recall": metrics["review_recall"], "review_precision": metrics["review_precision"],
                "per_class": metrics["per_class"], "confusion": confusion(rows, "urgency"),
                "predicted_counts": dict(sorted(Counter(row.predicted_label or "INVALID" for row in rows).items())),
                "macro_f1_by_script": {script: values["macro_f1"]["value"] for script, values in metrics["per_script"].items()},
                "macro_f1_by_label_origin": {
                    origin: macro_f1(group) for origin, group in sorted(split_by_origin(rows, origins).items())},
            }
    default = decide_default({name: differences[f"{name} - {DEFAULT}"][DECIDING_METRIC] for name in CANDIDATES})
    report = {
        "kind": "validation_not_frozen_test",
        "n_validation_scenarios": len(validation),
        "bootstrap": {"unit": "scenario_id", "paired": True, "resamples": resamples, "seed": seed, "interval": "percentile 2.5/97.5"},
        "decision": {
            "rule": "v1_zero_shot stays the default unless the 95% interval of the urgency macro-F1 difference is entirely above zero",
            "deciding_pairs": [f"{first} - {second}" for first, second in DECIDING_PAIRS],
            "default": default, "changed": default != DEFAULT,
        },
        "differences": differences, "systems": report_systems,
        "sha256": {str(path.as_posix()): sha256(path.read_bytes()).hexdigest()
                   for path in (args.data, args.v1_predictions, args.v2_predictions, args.evaluation_contract, args.baseline_config)},
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")

    def shown(result: dict) -> str:
        return f"{result['point']:+.3f} [{result['ci95'][0]:+.3f}, {result['ci95'][1]:+.3f}]"

    for name, values in report_systems.items():
        counts = values["high_recall_counts"]
        print(f"{name}: macro_f1 {shown(values['urgency_macro_f1'])} high {counts['numerator']}/{counts['denominator']} "
              f"accuracy {values['accuracy']:.3f} predicted {values['predicted_counts']}")
    for name, values in differences.items():
        print(f"{name}: macro_f1 {shown(values['urgency_macro_f1'])} high_recall {shown(values['high_recall'])}")
    print(f"default={default} changed={default != DEFAULT}")


if __name__ == "__main__":
    main()
