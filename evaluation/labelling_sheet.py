"""Write a local page for labelling candidate tickets blind: it shows the text, never the drafted labels.

A downloaded label file is raw human input. It approves nothing until it is compared with the
drafts and applied through evaluation.review_dataset.
"""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from egy_ticket_serving.contracts.dataset import CandidateRecord, Split
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import load_records


CANDIDATES = Path("data/development-v2.candidates.json")
TEMPLATE = Path(__file__).with_name("labelling_sheet.html")
SHEET_DATA = "__SHEET_DATA__"
# A test scenario has four variants that must share one label, which this one-ticket page cannot enforce.
SPLITS = (Split.VALIDATION, Split.TRAIN)

# Short forms of docs/support-policy.md, shown beside each choice.
ROUTING_HELP = {
    RoutingLabel.BILLING: "Duplicate, missing, unrecognized or incorrect charge; payment status; invoice question.",
    RoutingLabel.DELIVERY: "Shipping or tracking, late or missing parcel, delivery attempt, address or appointment.",
    RoutingLabel.RETURNS: "Return or exchange request, return pickup, wrong or damaged item they want to send back.",
    RoutingLabel.PRODUCT: "Specifications, availability, usage, warranty or condition question; safety hazard.",
    RoutingLabel.OTHER: "Out of scope, general feedback, or no supported request.",
}
URGENCY_HELP = {
    UrgencyLabel.HIGH: "Reported duplicate or unrecognized charge; payment taken with no order; immediate safety hazard.",
    UrgencyLabel.NORMAL: "Late or missing delivery, wrong or damaged product, return or exchange, other service failure.",
    UrgencyLabel.LOW: "Question, ordinary tracking, general feedback, or out-of-scope request.",
}
REVIEW_HELP = {
    ReviewReason.NONE: "Clear enough to handle. HIGH urgency alone is not a reason for review.",
    ReviewReason.MULTIPLE_INTENTS: "Separate requests that need different teams.",
    ReviewReason.INSUFFICIENT_INFORMATION: "Missing information would change the route.",
    ReviewReason.OUTSIDE_POLICY: "Unsupported, or unsafe to automate.",
    ReviewReason.SAFETY_HAZARD: "The product is an immediate danger.",
}


def _choices(help_by_label: dict) -> list[dict[str, str]]:
    return [{"value": label.value, "help": text} for label, text in help_by_label.items()]


def build_sheet(records: Sequence[CandidateRecord], split: Split) -> dict:
    """Only text and its hash leave the draft. Hash order hides the source order, which groups similar labels."""
    selected = sorted((record for record in records if record.split is split), key=lambda record: record.content_sha256)
    return {
        "split": split.value,
        "policy_versions": sorted({record.policy_version for record in selected}),
        "choices": {
            "routing": _choices(ROUTING_HELP),
            "urgency": _choices(URGENCY_HELP),
            "review_reason": _choices(REVIEW_HELP),
        },
        "tickets": [{"content_sha256": record.content_sha256, "text": record.text} for record in selected],
    }


def render_page(sheet: dict) -> str:
    embedded = json.dumps(sheet, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(SHEET_DATA, embedded)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", type=Path, default=CANDIDATES)
    parser.add_argument("--split", required=True, choices=[split.value for split in SPLITS])
    parser.add_argument("--output", required=True, type=Path, help="New HTML file; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    sheet = build_sheet(load_records(args.candidates, CandidateRecord), Split(args.split))
    if not sheet["tickets"]:
        parser.error(f"no {args.split} tickets in {args.candidates}")
    with args.output.open("x", encoding="utf-8", newline="\n") as page:
        page.write(render_page(sheet))
    print(f"tickets={len(sheet['tickets'])} split={args.split} written: {args.output}")


if __name__ == "__main__":
    main()
