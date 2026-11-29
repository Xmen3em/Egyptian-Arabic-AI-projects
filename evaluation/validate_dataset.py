"""Validate a dataset fixture without making network requests."""

import argparse
import json
from pathlib import Path

from egy_ticket_serving.contracts.dataset import ScenarioRecord, validate_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--incomplete", action="store_true", help="Declare the dataset is not a complete four-variant release.")
    args = parser.parse_args()
    records = [ScenarioRecord.model_validate(row) for row in json.loads(args.path.read_text(encoding="utf-8"))]
    errors = validate_records(records)
    if not args.incomplete:
        errors.append("release manifest required for complete dataset validation; use --incomplete for a partial fixture")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"surface_forms={len(records)} scenarios={len({row.scenario_id for row in records})}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
