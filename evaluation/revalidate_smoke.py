"""Revalidate preserved raw model text without running model generation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluation.smoke import parse_routing, parse_urgency


PARSER_VERSION = "review-reason-v1"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("artifacts/public/smoke-v1.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/public/smoke-v1-revalidation.json"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    outcomes = []
    for row in rows:
        parse = parse_routing if row["task"] == "routing" else parse_urgency
        try:
            parsed = parse(row["raw_text"])
            error = None
        except (ValueError, TypeError) as exc:
            parsed = None
            error = str(exc)
        outcomes.append({"id": row["id"], "valid": parsed is not None, "error": error})
    valid = sum(outcome["valid"] for outcome in outcomes)
    reasons = Counter(outcome["error"] for outcome in outcomes if outcome["error"])
    report = {
        "kind": "parser_revalidation_no_model_generation",
        "parser_version": PARSER_VERSION,
        "source_artifact": str(args.input),
        "source_records": len(rows),
        "valid": valid,
        "invalid": len(rows) - valid,
        "revalidated_at": datetime.now(timezone.utc).isoformat(),
        "outcomes": outcomes,
        "note": "Historical initial-parser JSONL is unchanged. These counts use the frozen review-reason-v1 parser.",
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"parser={PARSER_VERSION} valid={valid} invalid={len(rows) - valid}")
    print(f"revalidation written: {args.output}")


if __name__ == "__main__":
    main()
