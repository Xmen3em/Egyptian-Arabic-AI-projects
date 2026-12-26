"""Add human-approved candidates to a new development dataset version. Existing versions are never edited."""

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
from pathlib import Path

from egy_ticket_serving.contracts.dataset import CandidateRecord, ScenarioRecord, Split, validate_records
from egy_ticket_serving.contracts.policy import ReviewStatus
from egy_ticket_serving.datasets.manifest import build_manifest, dump_records, load_records


# The reviewer saw a model's proposed label. This stays on the record so results can be reported separately.
APPROVED_NOT_BLIND = "model_drafted_human_approved_not_blind"


def promote(
    base: Sequence[ScenarioRecord], candidates: Sequence[CandidateRecord], split: Split
) -> list[ScenarioRecord]:
    """Return the base plus every reviewed candidate of one split. Rejected candidates are left out."""
    selected = [record for record in candidates if record.split is split]
    if drafts := sum(record.reviewer_status is ReviewStatus.DRAFT for record in selected):
        raise ValueError(f"{drafts} {split} candidates are still draft")
    added = [
        ScenarioRecord.model_validate(
            record.model_dump(include=set(ScenarioRecord.model_fields)) | {"generation_method": APPROVED_NOT_BLIND}
        )
        for record in selected if record.reviewer_status is ReviewStatus.REVIEWED
    ]
    records = [*base, *added]
    if errors := validate_records(records, known_source_ids=set()):
        raise ValueError("; ".join(errors))
    return records


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=[Split.TRAIN.value, Split.VALIDATION.value])
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--output", required=True, type=Path, help="New record file; an existing file is refused.")
    parser.add_argument("--splits-output", required=True, type=Path, help="New split file; an existing file is refused.")
    parser.add_argument("--manifest", required=True, type=Path, help="New manifest; an existing file is refused.")
    parser.add_argument("--sources", type=Path, default=Path("configs/sources-v1.yaml"))
    args = parser.parse_args(argv)
    if existing := [str(path) for path in (args.output, args.splits_output, args.manifest) if path.exists()]:
        parser.error(f"refusing to overwrite {existing}")

    records = promote(load_records(args.base), load_records(args.candidates, CandidateRecord), Split(args.split))
    splits = {record.scenario_id: record.split.value for record in records}
    args.output.write_text(dump_records(records), encoding="utf-8", newline="\n")
    args.splits_output.write_text(json.dumps(splits, indent=2) + "\n", encoding="utf-8", newline="\n")
    manifest = build_manifest(
        args.output, args.splits_output, args.sources, datetime.now(timezone.utc).isoformat(), args.dataset_version
    )
    args.manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"dataset_version={args.dataset_version} "
          + " ".join(f"{split}={list(splits.values()).count(split)}" for split in (Split.TRAIN, Split.VALIDATION, Split.TEST)))


if __name__ == "__main__":
    main()
