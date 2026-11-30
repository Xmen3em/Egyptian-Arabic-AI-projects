"""Run deterministic baselines only after complete development review."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, run_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    args = parser.parse_args()
    records = load_records(args.data)
    train = eligible_records(records, Split.TRAIN)
    validation = eligible_records(records, Split.VALIDATION)
    if len(records) != 40 or len(train) != 20 or len(validation) != 20:
        raise ValueError("quality baselines require 40 reviewed records: 20 train / 20 validation")
    config = BaselineConfig.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))
    reports = run_baselines(train, validation, config)
    payload = {
        "kind": "validation_not_frozen_test",
        "reviewer_count": 1,
        "reviewed_train": len(train),
        "reviewed_validation": len(validation),
        "data_sha256": sha256(args.data.read_bytes()).hexdigest(),
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "models": {name: report.metrics for name, report in reports.items()},
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with args.predictions.open("w", encoding="utf-8", newline="\n") as output:
        for model, report in reports.items():
            for prediction in report.predictions:
                output.write(json.dumps({"model": model, **prediction.model_dump(mode="json")}, ensure_ascii=False) + "\n")
    print(f"reviewed_train={len(train)} reviewed_validation={len(validation)} models={len(reports)}")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
