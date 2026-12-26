"""Explain why the classifier scores higher on validation than on held-out train folds.

A diagnostic run after the single validation scoring. It changes no setting and chooses nothing.
"""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from statistics import fmean, quantiles

import yaml

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.classifier import (
    TASK_LABELS, ClassifierConfig, Settings, fit_classifier, labels_for, macro_f1_of, train_folds,
)
from evaluation.draft_scenarios import _trigrams


def closest_similarity(records: Sequence[ScenarioRecord], others: Sequence[ScenarioRecord]) -> list[float]:
    """For each record, the character-trigram overlap with its most similar other ticket."""
    grams = {record.scenario_id: _trigrams(record.text) for record in [*records, *others]}

    def overlap(first: str, second: str) -> float:
        return 2 * len(grams[first] & grams[second]) / (len(grams[first]) + len(grams[second]))

    return [
        max((overlap(record.scenario_id, other.scenario_id) for other in others if other.scenario_id != record.scenario_id),
            default=0.0)
        for record in records
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--data", "--config", "--selection", "--predictions", "--output"):
        parser.add_argument(name, required=True, type=Path)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    config = ClassifierConfig.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    records = load_records(args.data)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)
    predicted = {}
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        predicted[row["task"], row["scenario_id"]] = row["predicted_label"]

    report = {"kind": "diagnostic_after_scoring", "closest_ticket_similarity_quartiles": {
        "validation_to_train": quantiles(closest_similarity(validation, train), n=4),
        "train_to_other_train": quantiles(closest_similarity(train, train), n=4),
    }, "tasks": {}}
    texts = [record.text for record in validation]
    for task in TASK_LABELS:
        raw = selection["chosen_settings"][task]
        settings = Settings(raw["family"], tuple(raw["ngram_range"]), raw["C"])
        gold = labels_for(validation, task)
        fewer = [
            macro_f1_of(gold, [str(label) for label in fit_classifier([train[i] for i in fit], task, settings, config).predict(texts)], task)
            for fit, _ in train_folds(train, config)
        ]
        origins: dict[str, list[bool]] = {}
        for record, label in zip(validation, gold, strict=True):
            origins.setdefault(record.generation_method, []).append(predicted[task, record.scenario_id] == label)
        report["tasks"][task] = {
            "train_fold_macro_f1": selection["fold_summary"][task][selection["chosen_family"]]["macro_f1"],
            "validation_macro_f1_fitted_on_fold_sized_train": fmean(fewer),
            "validation_macro_f1": macro_f1_of(gold, [predicted[task, record.scenario_id] for record in validation], task),
            "validation_correct_by_origin": {name: [sum(hits), len(hits)] for name, hits in sorted(origins.items())},
        }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
