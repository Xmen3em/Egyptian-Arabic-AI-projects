"""Validate the frozen comparison contract."""

import argparse
from pathlib import Path

from egy_ticket_serving.contracts.evaluation import load_evaluation_contract, validate_contract


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    contract = load_evaluation_contract(args.path)
    errors = validate_contract(contract)
    for error in errors:
        print(f"ERROR: {error}")
    print(f"evaluation_contract={contract.version} seed={contract.seed} test_reporting={contract.test_reporting}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
