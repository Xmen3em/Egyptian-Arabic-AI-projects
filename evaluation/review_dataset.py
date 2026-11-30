"""Apply explicit user-approved dataset review decisions; never infer approval."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from egy_ticket_serving.datasets.manifest import build_manifest
from egy_ticket_serving.datasets.review import apply_review_decisions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply explicit user-approved review decisions. Draft schema validity is not approval."
    )
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--decisions", required=True, type=Path)
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--splits", type=Path, default=Path("configs/development-splits-v1.json"))
    parser.add_argument("--sources", type=Path, default=Path("configs/sources-v1.yaml"))
    args = parser.parse_args()
    summary = apply_review_decisions(args.source, args.decisions, args.history)
    manifest = build_manifest(
        args.source, args.splits, args.sources, datetime.now(timezone.utc).isoformat()
    )
    args.manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(summary.model_dump_json())
    print(f"manifest written: {args.manifest}")


if __name__ == "__main__":
    main()
