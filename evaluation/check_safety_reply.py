"""Count which tickets get the safety reply, by the sorting alone and with the danger word list.

The list was written from general knowledge and train tickets, so its train counts are optimistic.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

from egy_ticket_serving.assistant.assist import Assistance, load_store_assistant
from egy_ticket_serving.assistant.danger import DANGER_WORDS
from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.frozen_classifier import MANIFEST as CLASSIFIER, ROOT
from egy_ticket_serving.review_rule import MANIFEST as REVIEW_RULE


DATA = ROOT / "data" / "development-v3.json"
# No order is picked, so the day changes nothing in the result.
ANY_DAY = date(2026, 12, 30)


def _by_sorting(answer: Assistance) -> bool:
    return answer.urgency is UrgencyLabel.HIGH and answer.team is not RoutingLabel.BILLING


def _is_safety(answer: Assistance) -> bool:
    return [policy.id for policy in answer.cited_policies] == ["SAFE"]


def _strongest_warning(answer: Assistance) -> str:
    return answer.warnings[0].kind if answer.warnings else "none"


def count(records: Sequence[ScenarioRecord], answers: Sequence[Assistance]) -> dict:
    pairs = list(zip(records, answers, strict=True))
    danger = [pair for pair in pairs if pair[0].review_reason == ReviewReason.SAFETY_HAZARD]
    other = [pair for pair in pairs if pair[0].review_reason != ReviewReason.SAFETY_HAZARD]

    def counts(group: Sequence[tuple[ScenarioRecord, Assistance]]) -> dict:
        return {
            "tickets": len(group),
            "safety_reply_by_sorting_alone": sum(_by_sorting(answer) for _, answer in group),
            "safety_reply_with_the_list": sum(_is_safety(answer) for _, answer in group),
        }

    return {
        "danger": counts(danger) | {"missed": [record.scenario_id for record, answer in danger if not _is_safety(answer)]},
        "other": counts(other) | {"false_alarms": [record.scenario_id for record, answer in other if _is_safety(answer)]},
        "warnings": dict(Counter(_strongest_warning(answer) for answer in answers)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", required=True, type=Path, help="New report; an existing file is refused.")
    parser.add_argument(
        "--list-changed-after-validation", action="store_true",
        help="Say so in the report when the list was changed after a validation result was seen.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    assistant, records = load_store_assistant(), load_records(DATA)
    report: dict = {
        "kind": "validation_not_frozen_test",
        "danger_label": "review_reason safety_hazard",
        "list_changed_after_validation": args.list_changed_after_validation,
    }
    for split in (Split.VALIDATION, Split.TRAIN):
        chosen = eligible_records(records, split)
        report[split.value] = count(chosen, [assistant.assist(record.text, None, ANY_DAY) for record in chosen])
    report["sha256"] = {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for path in (DATA, DANGER_WORDS, CLASSIFIER, REVIEW_RULE)}
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    for split in (Split.VALIDATION, Split.TRAIN):
        for group in ("danger", "other"):
            counted = report[split.value][group]
            print(f"{split.value} {group}: tickets={counted['tickets']} by_sorting_alone={counted['safety_reply_by_sorting_alone']} "
                  f"with_the_list={counted['safety_reply_with_the_list']}")
    print(f"validation warnings: {report['validation']['warnings']}")


if __name__ == "__main__":
    main()
