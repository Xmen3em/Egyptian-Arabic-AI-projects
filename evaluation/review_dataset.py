"""Apply explicit user-approved dataset review decisions; never infer approval."""

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from egy_ticket_serving.contracts.dataset import CandidateRecord
from egy_ticket_serving.datasets.manifest import build_manifest, load_records
from egy_ticket_serving.datasets.review import apply_review_decisions


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Apply explicit user-approved review decisions. Draft schema validity is not approval."
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--manifest", type=Path, help="Gold manifest to write; required without --candidates.")
    parser.add_argument("--dataset-version", default="1.0.0", help="Version to write in the gold manifest.")
    parser.add_argument("--candidates", action="store_true",
                        help="Review a model-assisted candidate file. Never writes a gold manifest.")
    parser.add_argument("--splits", type=Path, default=Path("configs/development-splits-v1.json"))
    parser.add_argument("--sources", type=Path, default=Path("configs/sources-v1.yaml"))
    args = parser.parse_args(argv)
    if args.candidates == bool(args.manifest):
        parser.error("give --manifest for gold data, or --candidates without --manifest")
    if args.candidates:
        apply_review_decisions(args.source, args.decisions, args.history, CandidateRecord)
        counts = Counter(record.reviewer_status.value for record in load_records(args.source, CandidateRecord))
        print("surface_forms: " + " ".join(f"{status}={counts[status]}" for status in ("reviewed", "draft", "rejected")))
        return
    summary = apply_review_decisions(args.source, args.decisions, args.history)
    manifest = build_manifest(
        args.source, args.splits, args.sources, datetime.now(timezone.utc).isoformat(), args.dataset_version
    )
    args.manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(summary.model_dump_json())
    print(f"manifest written: {args.manifest}")


if __name__ == "__main__":
    main()
