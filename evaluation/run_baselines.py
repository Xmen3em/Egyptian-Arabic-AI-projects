"""Run deterministic baselines only after complete development review."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.datasets.manifest import validate_development
import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, run_baselines


def generate_baseline_evidence(
    data: Path, manifest_path: Path, config_path: Path, output_path: Path, predictions_path: Path,
    splits_path: Path = Path("configs/development-splits-v1.json"), *, final_test: bool = False,
) -> dict:
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    records = load_records(data, final_test=final_test)
    errors = validate_development(
        records, manifest, data, splits_path, Path("configs/sources-v1.yaml"),
    )
    if errors:
        raise ValueError("baseline evidence requires a valid active manifest: " + "; ".join(errors))
    train = eligible_records(records, Split.TRAIN)
    validation = eligible_records(records, Split.VALIDATION)
    if len(train) + len(validation) != len(records):
        raise ValueError(f"quality baselines require all {len(records)} reviewed records")
    config = BaselineConfig.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    reports = run_baselines(train, validation, config)
    payload = {
        "kind": "validation_not_frozen_test",
        "reviewer_count": manifest.reviewer_count,
        "reviewed_train": len(train),
        "reviewed_validation": len(validation),
        "data_sha256": sha256(data.read_bytes()).hexdigest(),
        "manifest_sha256": sha256(manifest_path.read_bytes()).hexdigest(),
        "config_sha256": sha256(config_path.read_bytes()).hexdigest(),
        "packages": {package: version(package) for package in ("scikit-learn", "scipy", "numpy")},
        "models": {name: report.metrics for name, report in reports.items()},
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with predictions_path.open("w", encoding="utf-8", newline="\n") as output:
        for model, report in reports.items():
            for prediction in report.predictions:
                output.write(json.dumps({"model": model, **prediction.model_dump(mode="json")}, ensure_ascii=False) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path("configs/development-splits-v1.json"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--final-test", action="store_true",
                        help="Unlock test tickets. Only for the one final evaluation, never while tuning.")
    args = parser.parse_args()
    payload = generate_baseline_evidence(
        args.data, args.manifest, args.config, args.output, args.predictions, args.splits,
        final_test=args.final_test)
    print(f"reviewed_train={payload['reviewed_train']} reviewed_validation={payload['reviewed_validation']} models={len(payload['models'])}")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
