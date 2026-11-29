"""Validate policy cases without treating draft review status as malformed."""

import argparse
from collections import Counter
from pathlib import Path

from egy_ticket_serving.contracts.policy import load_policy_cases, validate_policy_cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    cases = load_policy_cases(args.path)
    errors = validate_policy_cases(cases)
    for error in errors:
        print(f"ERROR: {error}")
    counts = Counter(case.review_status.value for case in cases)
    print(
        f"cases={len(cases)} reviewed={counts['reviewed']} "
        f"draft={counts['draft']} rejected={counts['rejected']}"
    )
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
