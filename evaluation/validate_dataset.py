"""Validate a dataset fixture without making network requests."""

import argparse
import json
from pathlib import Path
from collections import Counter

from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.datasets.manifest import build_manifest, load_records, validate_development


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--incomplete", action="store_true", help="Declare the dataset is not a complete four-variant release.")
    parser.add_argument("--manifest", type=Path, help="Validate a development source against its active manifest.")
    parser.add_argument("--write-manifest", type=Path, help="Write a development manifest before validating it.")
    parser.add_argument("--splits", type=Path, default=Path("configs/development-splits-v1.json"))
    parser.add_argument("--sources", type=Path, default=Path("configs/sources-v1.yaml"))
    parser.add_argument("--final-test", action="store_true",
                        help="Unlock test tickets. Only for the one final evaluation, never while tuning.")
    parser.add_argument("--created-at", default="2026-11-30T00:00:00Z")
    args = parser.parse_args()
    records = load_records(args.path, final_test=args.final_test)
    errors = []
    if not args.incomplete and not args.manifest:
        errors.append("release manifest required for complete dataset validation; use --incomplete for a partial fixture")
    if args.manifest:
        manifest_path = args.write_manifest or args.manifest
        if args.write_manifest:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest = build_manifest(args.path, args.splits, args.sources, args.created_at)
            manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        errors.extend(validate_development(records, DatasetManifest.model_validate(manifest), args.path, args.splits, args.sources))
    counts = Counter(record.reviewer_status.value for record in records)
    print(" ".join(f"{key}={counts[key]}" for key in ("reviewed", "draft", "rejected")))
    print(" ".join(f"{key}={sum(record.split.value == key for record in records)}" for key in ("train", "validation", "test")))
    for error in errors:
        print(f"ERROR: {error}")
    print(f"surface_forms={len(records)} scenarios={len({row.scenario_id for row in records})}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
