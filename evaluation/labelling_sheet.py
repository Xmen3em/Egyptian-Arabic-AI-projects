"""Write a local page where a human labels candidate tickets.

By default the page is blind: it shows the text, never the drafted labels. With --agent-labels it
shows the draft and a second model's label for approval instead, so its results are not blind.
External tickets are only ever shown blind.
Either way, a downloaded file is raw human input. It changes no record until its decisions are
applied through evaluation.review_dataset.
"""

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from egy_ticket_serving.contracts.dataset import CandidateRecord, ExternalTicket, Split
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import load_records
from evaluation.import_external import load_external


CANDIDATES = Path("data/development-v2.candidates.json")
EXTERNAL_TICKETS = Path("data/external-v1.json")
TEMPLATE = Path(__file__).with_name("labelling_sheet.html")
SHEET_DATA = "__SHEET_DATA__"
# A test scenario has four variants that must share one label, which this one-ticket page cannot enforce.
SPLITS = (Split.VALIDATION, Split.TRAIN, Split.EXTERNAL)
LABEL_FIELDS = ("routing", "urgency", "review_reason")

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


class AgentLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content_sha256: str
    routing: RoutingLabel
    urgency: UrgencyLabel
    review_reason: ReviewReason
    note: str


class AgentLabels(BaseModel):
    """Labels from a second model. label_source keeps them from being mistaken for a human's."""

    model_config = ConfigDict(extra="forbid")

    split: Split
    label_source: Literal["model"]
    model: str = Field(min_length=1)
    labels: list[AgentLabel]


def load_agent_labels(path: Path, split: Split) -> dict[str, dict[str, str]]:
    parsed = AgentLabels.model_validate_json(path.read_text(encoding="utf-8"))
    if parsed.split is not split:
        raise ValueError(f"agent labels are for {parsed.split}, not {split}")
    return {label.content_sha256: label.model_dump(mode="json", exclude={"content_sha256"}) for label in parsed.labels}


def _choices(help_by_label: dict) -> list[dict[str, str]]:
    return [{"value": label.value, "help": text} for label, text in help_by_label.items()]


def _in_split[Ticket: CandidateRecord | ExternalTicket](records: Sequence[Ticket], split: Split) -> list[Ticket]:
    """Hash order hides the source order, which groups similar labels."""
    return sorted((record for record in records if record.split is split), key=lambda record: record.content_sha256)


def _sheet(basis: str, split: Split, records: Sequence[CandidateRecord | ExternalTicket], tickets: list[dict]) -> dict:
    return {
        "basis": basis,
        "split": split.value,
        "policy_versions": sorted({record.policy_version for record in records}),
        "choices": {
            "routing": _choices(ROUTING_HELP),
            "urgency": _choices(URGENCY_HELP),
            "review_reason": _choices(REVIEW_HELP),
        },
        "tickets": tickets,
    }


def build_sheet(records: Sequence[CandidateRecord | ExternalTicket], split: Split) -> dict:
    """A blind sheet: only the text and its hash leave the source file."""
    selected = _in_split(records, split)
    tickets = [{"content_sha256": record.content_sha256, "text": record.text} for record in selected]
    return _sheet("blind", split, selected, tickets)


def build_approval_sheet(
    records: Sequence[CandidateRecord], split: Split, agent_labels: Mapping[str, dict[str, str]]
) -> dict:
    """Show the draft beside the agent's label: disagreements first, then agreed HIGH, then the rest."""
    selected = _in_split(records, split)
    if {record.content_sha256 for record in selected} != set(agent_labels):
        raise ValueError(f"agent labels do not match the {split} tickets one to one")
    tickets = []
    for record in selected:
        draft = {field: getattr(record, field).value for field in LABEL_FIELDS} | {"note": record.notes}
        agent = agent_labels[record.content_sha256]
        tickets.append({
            "content_sha256": record.content_sha256, "text": record.text, "draft": draft, "agent": agent,
            "differs": [field for field in LABEL_FIELDS if draft[field] != agent[field]],
        })
    tickets.sort(key=lambda ticket: (not ticket["differs"], ticket["draft"]["urgency"] != UrgencyLabel.HIGH))
    return _sheet("model_proposals_shown", split, selected, tickets)


def render_page(sheet: dict) -> str:
    embedded = json.dumps(sheet, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(SHEET_DATA, embedded)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidates", type=Path, help="Ticket file; the default depends on the split.")
    parser.add_argument("--split", required=True, choices=[split.value for split in SPLITS])
    parser.add_argument("--agent-labels", type=Path, help="Second model's labels; shows proposals, so not blind.")
    parser.add_argument("--output", required=True, type=Path, help="New HTML file; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    split = Split(args.split)
    if split is Split.EXTERNAL and args.agent_labels:
        parser.error("external tickets must be labelled blind; --agent-labels is not allowed")
    source = args.candidates or (EXTERNAL_TICKETS if split is Split.EXTERNAL else CANDIDATES)
    records = load_external(source) if split is Split.EXTERNAL else load_records(source, CandidateRecord)
    if args.agent_labels:
        sheet = build_approval_sheet(records, split, load_agent_labels(args.agent_labels, split))
        differs = [ticket["differs"] for ticket in sheet["tickets"]]
        print(f"differ={sum(map(bool, differs))} "
              + " ".join(f"{field}={sum(field in fields for fields in differs)}" for field in LABEL_FIELDS))
    else:
        sheet = build_sheet(records, split)
    if not sheet["tickets"]:
        parser.error(f"no {args.split} tickets in {source}")
    with args.output.open("x", encoding="utf-8", newline="\n") as page:
        page.write(render_page(sheet))
    print(f"tickets={len(sheet['tickets'])} split={args.split} written: {args.output}")


if __name__ == "__main__":
    main()
