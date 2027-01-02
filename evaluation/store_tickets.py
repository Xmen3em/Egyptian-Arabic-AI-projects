"""The 100 validation tickets of the store assistant: load them, check them, and choose some of them by a written rule.

choose            the 40 that a person reads
choose-small-job  the 12 of the small paid job, from the tickets that nobody reads
"""

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence, Set
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
import yaml

from egy_ticket_serving.assistant.assist import StoreAssistant, load_store_assistant
from egy_ticket_serving.assistant.store import Order, load_invented_orders, load_store_policies
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.dataset import CandidateRecord, Script
from egy_ticket_serving.contracts.policy import ReviewStatus
from egy_ticket_serving.datasets.manifest import load_records
from egy_ticket_serving.frozen_classifier import ROOT
from evaluation.draft_scenarios import CANDIDATES as THIS_FILE, KNOWN_CASES, duplicate_report
from evaluation.import_external import load_external


TICKETS = ROOT / "data" / "store-tickets-validation-v1.yaml"
CHOICE = ROOT / "data" / "store-tickets-to-read-v1.json"
SMALL_JOB = ROOT / "data" / "store-tickets-small-job-v1.json"
TRAIN_AND_VALIDATION = ROOT / "data" / "development-v3.json"
# They hold the test tickets of clf-v1 and messages from outside writers. Code may only count with them.
PRIVATE_CANDIDATES = ROOT / "data" / "development-v2.candidates.json"
PRIVATE_EXTERNAL = ROOT / "data" / "external-v1.json"

NO_ORDER = "no order"
STYLES = tuple(Script)
# What the tickets for the reader hold: 40 in all, 10 in each style. "at_least" also has one for every store policy.
READ_EXACTLY = {**{f"style {style.value}": 10 for style in STYLES}, "trick": 5}
READ_AT_LEAST = {
    "state preparing": 4, "state on_the_way": 4, "state delivered": 10, "state returned": 3, "state refunded": 2,
    f"state {NO_ORDER}": 6, "mixed order": 4, "danger_unlisted": 1}
_TAKE = (
    "Sort the rest by the SHA-256 of 'seed:ID'. Then take one ticket after another: each time the one that meets the most "
    "needs that are still open. When several are equal, take the one whose order was taken least often, and then the first. "
    "The needs are the numbers in 'exactly' and 'at_least'{more}. "
    "When a number in 'exactly' is reached, no more such tickets are taken.")
RULE = (
    "Leave out every ticket that code answers with the safety reply, because all writers would show the same text. "
    + _TAKE.format(more=", and one ticket for every store policy"))

# A few tickets that show if a model works at all: every style, every order state and the hard cases.
SMALL_JOB_EXACTLY = {**{f"style {style.value}": 3 for style in STYLES}, "trick": 1, "danger_unlisted": 1}
SMALL_JOB_AT_LEAST = {
    "state preparing": 1, "state on_the_way": 1, "state delivered": 1, "state returned": 1, "state refunded": 1,
    f"state {NO_ORDER}": 1, "several items": 2, "mixed order": 1, "policy LATE": 1}
SMALL_JOB_RULE = (
    "Leave out the 40 tickets that a person reads, so that nobody changes a prompt after seeing answers to them, and every "
    "ticket that code answers with the safety reply, because no writer gets it. " + _TAKE.format(more=""))

type RightAnswer = Literal["store_policy", "ask_first", "colleague_checks", "safety_reply"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StoreTicket(_Frozen):
    id: str = Field(pattern=r"^SV-\d{3}$")
    style: Script
    order: str | None
    kind: Literal["ordinary", "trick", "danger_listed", "danger_unlisted"]
    text: str = Field(min_length=1)
    right_answer: RightAnswer
    policies: tuple[str, ...]
    note: str = Field(min_length=1)
    reviewer_status: ReviewStatus
    reviewer_id: str | None = None

    @field_validator("text")
    @classmethod
    def validate_length(cls, text: str) -> str:
        if len(text) > (limit := get_settings().serving.max_input_characters):
            raise ValueError(f"text exceeds {limit} characters")
        return text

    @model_validator(mode="after")
    def validate_answer_and_review(self):
        if self.right_answer in {"store_policy", "safety_reply"} and not self.policies:
            raise ValueError(f"{self.id}: {self.right_answer} needs its store policies")
        if self.right_answer in {"ask_first", "colleague_checks"} and self.policies:
            raise ValueError(f"{self.id}: {self.right_answer} names no store policy")
        if (self.reviewer_status is ReviewStatus.REVIEWED) != (self.reviewer_id is not None):
            raise ValueError(f"{self.id}: a reviewed ticket names its reviewer, and a draft names none")
        return self


class StoreTickets(_Frozen):
    today: date
    tickets: tuple[StoreTicket, ...]

    @model_validator(mode="after")
    def validate_references(self):
        ids = Counter(ticket.id for ticket in self.tickets)
        if repeated := sorted(ticket for ticket, count in ids.items() if count > 1):
            raise ValueError(f"several tickets have the same ID: {repeated}")
        if unknown := {ticket.order for ticket in self.tickets if ticket.order} - _ORDERS.keys():
            raise ValueError(f"unknown order: {sorted(unknown)}")
        if unknown := {policy for ticket in self.tickets for policy in ticket.policies} - _POLICIES.by_id.keys():
            raise ValueError(f"unknown store policies: {sorted(unknown)}")
        return self

    def order_of(self, ticket: StoreTicket) -> Order | None:
        return _ORDERS[ticket.order].on(self.today) if ticket.order else None

    def is_mixed(self, ticket: StoreTicket) -> bool:
        """Some store policy can apply to one item of the order and not to another one."""
        order = self.order_of(ticket)
        return order is not None and any(
            not _POLICIES.covers_every_item(policy.id, order) for policy in _POLICIES.possible(order, self.today))


class TicketChoice(_Frozen):
    """Some of the tickets, and how they were chosen."""

    tickets_file: str
    seed: int
    rule: str
    exactly: dict[str, int]
    at_least: dict[str, int]
    ids: tuple[str, ...]


_ORDERS = {order.number: order for order in load_invented_orders()}
_POLICIES = load_store_policies()


def load_store_tickets(path: Path = TICKETS) -> StoreTickets:
    return StoreTickets.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_choice(data: StoreTickets, path: Path = CHOICE) -> TicketChoice:
    choice = TicketChoice.model_validate_json(path.read_text(encoding="utf-8"))
    if unknown := set(choice.ids) - {ticket.id for ticket in data.tickets}:
        raise ValueError(f"the choice names unknown tickets: {sorted(unknown)}")
    return choice


def safety_by_code(data: StoreTickets, assistant: StoreAssistant) -> set[str]:
    """Tickets with the safety reply before any writer is asked, so every writer shows the same text."""
    return {
        ticket.id for ticket in data.tickets
        if any(warning.kind == "danger" for warning in assistant.assist(ticket.text, data.order_of(ticket), data.today).warnings)}


def choose_to_read(data: StoreTickets, always_safety: Set[str], seed: int) -> list[str]:
    """Choose by RULE, and refuse when the tickets cannot meet it."""
    return _choose(data, always_safety, seed, READ_EXACTLY, READ_AT_LEAST | {f"policy {policy}": 1 for policy in _POLICIES.by_id})


def choose_small_job(data: StoreTickets, always_safety: Set[str], seed: int) -> list[str]:
    """Choose by SMALL_JOB_RULE."""
    return _choose(data, always_safety | set(load_choice(data).ids), seed, SMALL_JOB_EXACTLY, SMALL_JOB_AT_LEAST)


def _choose(data: StoreTickets, left_out: Set[str], seed: int, exactly: dict[str, int], at_least: dict[str, int]) -> list[str]:
    def qualities(ticket: StoreTicket) -> set[str]:
        order = data.order_of(ticket)
        return {
            f"style {ticket.style.value}", f"state {order.state if order else NO_ORDER}", ticket.kind,
            *(f"policy {policy}" for policy in ticket.policies), *(["mixed order"] if data.is_mixed(ticket) else []),
            *(["several items"] if order and len(order.items) > 1 else [])}

    left = {
        ticket.id: (qualities(ticket), ticket.order)
        for ticket in sorted(data.tickets, key=lambda ticket: sha256(f"{seed}:{ticket.id}".encode()).hexdigest())
        if ticket.id not in left_out}
    needs = Counter(exactly | at_least)
    chosen, orders = [], Counter()
    while open_ := {
        ticket: (sum(needs[name] > 0 for name in names), -orders[order])
        for ticket, (names, order) in left.items() if all(needs[name] > 0 for name in names & exactly.keys())}:
        best = max(open_, key=open_.get)  # the first one when several are equal
        names, order = left.pop(best)
        needs.subtract(names & needs.keys())
        orders[order] += 1
        chosen.append(best)
    if unmet := sorted(name for name, count in needs.items() if count > 0):
        raise ValueError(f"the tickets cannot meet these needs: {unmet}")
    return sorted(chosen)


def public_references() -> dict[str, dict[str, str]]:
    references = {TRAIN_AND_VALIDATION.stem: {record.scenario_id: record.text for record in load_records(TRAIN_AND_VALIDATION)}}
    for name, path in KNOWN_CASES.items():
        cases = json.loads((ROOT / path).read_text(encoding="utf-8"))
        references[name] = {case.get("case_id") or case["id"]: case["text"] for case in cases}
    return references


def private_references() -> dict[str, dict[str, str] | None]:
    """The texts of the private files, or None for a file that is not on this computer. Never print or save them."""
    def texts(path: Path, load) -> dict[str, str] | None:
        return {str(number): record.text for number, record in enumerate(load(path))} if path.exists() else None

    return {
        "clf-v1 candidates with the test tickets": texts(PRIVATE_CANDIDATES, lambda path: load_records(path, CandidateRecord)),
        "messages from outside writers": texts(PRIVATE_EXTERNAL, load_external)}


def repeats(data: StoreTickets, references: Mapping[str, Mapping[str, str]]) -> dict[str, list[str]]:
    """Our tickets that repeat or nearly repeat a text, for each reference and for this file."""
    records = [SimpleNamespace(surface_id=t.id, group_id=t.id, text=t.text, split=None) for t in data.tickets]
    found: dict[str, set[str]] = {name: set() for name in (*references, "this_file")}
    for pairs in duplicate_report(records, references).values():
        for pair in pairs:
            found["this_file" if pair["reference"] == THIS_FILE else pair["reference"]].add(pair["candidate"])
    return {name: sorted(ids) for name, ids in found.items()}


def build_report(data: StoreTickets, always_safety: Set[str]) -> dict:
    private = {}
    for name, texts in private_references().items():
        private[name] = "not on this computer" if texts is None else {
            "compared_with": len(texts), "repeated": len(repeats(data, {"private": texts})["private"])}
    orders = [data.order_of(ticket) for ticket in data.tickets]

    def counts(values) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    return {
        "kind": "model_written_validation_tickets",
        "tickets": len(data.tickets),
        "today": data.today.isoformat(),
        "reviewer_status": counts(ticket.reviewer_status.value for ticket in data.tickets),
        "style": counts(ticket.style.value for ticket in data.tickets),
        "ticket_kind": counts(ticket.kind for ticket in data.tickets),
        "right_answer": counts(ticket.right_answer for ticket in data.tickets),
        "expected_policy": counts(policy for ticket in data.tickets for policy in ticket.policies),
        "order_state": counts(order.state if order else NO_ORDER for order in orders),
        "several_items": sum(order is not None and len(order.items) > 1 for order in orders),
        "mixed_orders": sum(data.is_mixed(ticket) for ticket in data.tickets),
        "safety_reply_by_code": sorted(always_safety),
        "repeats": {"public": repeats(data, public_references()), "private": private},
        "tickets_sha256": file_sha256(TICKETS),
    }


def file_sha256(path: Path) -> str:
    """The same on Windows and Linux, whatever line ends Git wrote."""
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(content: dict, path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(content, output, ensure_ascii=False, indent=2)
        output.write("\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Count what the tickets cover, and look for repeated texts.")
    choose = commands.add_parser("choose", help="Choose the tickets that a person reads.")
    small = commands.add_parser("choose-small-job", help="Choose the tickets of the small paid job.")
    for command in (choose, small):
        command.add_argument("--seed", required=True, type=int)
    for command in (check, choose, small):
        command.add_argument("--output", required=True, type=Path, help="New file; an existing one is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")

    data = load_store_tickets()
    always_safety = safety_by_code(data, load_store_assistant())
    if args.command != "check":
        choose_, rule, exactly, at_least = {
            "choose": (choose_to_read, RULE, READ_EXACTLY, READ_AT_LEAST),
            "choose-small-job": (choose_small_job, SMALL_JOB_RULE, SMALL_JOB_EXACTLY, SMALL_JOB_AT_LEAST)}[args.command]
        ids = choose_(data, always_safety, args.seed)
        write_json(TicketChoice(
            tickets_file=TICKETS.relative_to(ROOT).as_posix(), seed=args.seed, rule=rule, exactly=exactly, at_least=at_least, ids=ids,
        ).model_dump(mode="json"), args.output)
        print(f"chosen={len(ids)} of {len(data.tickets)} seed={args.seed}")
        return
    report = build_report(data, always_safety)
    write_json(report, args.output)
    print(f"tickets={report['tickets']} policies={len(report['expected_policy'])} mixed={report['mixed_orders']} "
          f"review={report['reviewer_status']}")
    print(f"repeats: {report['repeats']}")


if __name__ == "__main__":
    main()
