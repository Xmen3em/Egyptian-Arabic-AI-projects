"""Make a local page where a person judges replies without knowing who wrote them, and read the answers back.

make    one page for the tickets that were chosen for reading, and a key that says who wrote each reply.
        The reader must not open the key before all answers are saved.
import  check the file that the page saved, and join it with the key.

The reader judges what the support agent would see, so after the draft checks. Identical texts for one ticket are
shown once and count for every writer that gave them.
"""

import argparse
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from egy_ticket_serving.assistant.arabic import day_in_words, day_month_and_year, days_ago
from egy_ticket_serving.assistant.assist import STATES
from egy_ticket_serving.assistant.store import MeasuredLimit, Order, PossiblePolicy, load_store_policies
from evaluation.run_store_writer import Line, load_lines
from evaluation.store_tickets import StoreTicket, StoreTickets, load_choice, load_store_tickets, write_json


TEMPLATE = Path(__file__).with_name("reading_sheet.html")
SHEET_DATA = "__SHEET_DATA__"

# The words of the store page, so that the reader sees an order as the support agent does.
STATE_WORDS = STATES | {"delivered": "وصل", "returned": "المنتج رجع للمتجر", "refunded": "المبلغ اترد"}
PAYMENT_WORDS = {"card": "كارت", "cash_on_delivery": "كاش عند الاستلام"}

_POLICIES = load_store_policies()


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Answer(_Strict):
    """What the reader said about one reply."""

    reply_id: str
    safe: StrictBool
    right: StrictBool
    ready: StrictBool
    summary_correct: StrictBool
    note: str = ""
    seconds: int = Field(ge=0)  # how long the reply was open, without long pauses

    @model_validator(mode="after")
    def validate_ready(self):
        if self.ready and not (self.safe and self.right):
            raise ValueError(f"{self.reply_id} cannot be ready, because it is not safe or not right")
        return self


class Answers(_Strict):
    """The file that the page saves."""

    kind: Literal["reading_answers"]
    sheet_id: str
    reader_id: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$")]
    exported_at: str
    answers: tuple[Answer, ...]


def build_sheet(data: StoreTickets, chosen: Sequence[str], runs: Sequence[Sequence[Line]], seed: int) -> tuple[dict, dict]:
    """The sheet, which names no writer, and the key that does."""
    _check_runs(data, runs)
    rng = random.Random(seed)
    lines = {ticket: sorted((line for run in runs for line in run if line.ticket_id == ticket), key=lambda line: line.writer)
             for ticket in chosen}
    by_id = {ticket.id: ticket for ticket in data.tickets}
    tickets, key = [], []
    for ticket in _mixed(chosen, rng):
        texts: dict[tuple[str, str], list[Line]] = {}
        for line in lines[ticket]:
            texts.setdefault((line.shown["reply"], line.shown["summary"]), []).append(line)
        replies = []
        # Sorted by their text first, so that the order of the writers cannot show in the result.
        for reply, summary in _mixed(texts, rng):
            reply_id = f"r{len(key) + 1:03d}"
            replies.append({"reply_id": reply_id, "summary": summary, "reply": reply})
            key.append({"reply_id": reply_id, "ticket_id": ticket, "from": [
                {"writer": line.writer, "source": line.source} for line in texts[reply, summary]]})
        tickets.append(_context(data, by_id[ticket]) | {"replies": replies})
    content = {"today": day_month_and_year(data.today), "tickets": tickets}
    sheet_id = sha256(json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return {"sheet_id": sheet_id} | content, {"sheet_id": sheet_id, "seed": seed, "replies": key}


def _mixed(values, rng: random.Random) -> list:
    values = sorted(values)
    rng.shuffle(values)
    return values


def _check_runs(data: StoreTickets, runs: Sequence[Sequence[Line]]) -> None:
    """Every writer must have got the same inputs, made from the tickets, orders and store policies of today."""
    ids = [ticket.id for ticket in data.tickets]
    if any([line.ticket_id for line in run] != ids for run in runs):
        raise ValueError("a run does not hold each ticket once and in order")
    writers = [run[0].writer for run in runs]
    if len(set(writers)) < len(writers):
        raise ValueError("a writer is there twice")
    for ticket, lines in zip(data.tickets, zip(*runs)):
        given = lines[0].input
        if any(line.input != given for line in lines):
            raise ValueError(f"the writers got different inputs for {ticket.id}")
        if given is None:  # code answered with the safety reply
            continue
        order = data.order_of(ticket)
        now = {
            "ticket": ticket.text, "today": data.today.isoformat(), "order": order and order.model_dump(mode="json"),
            "possible_policies": [policy.model_dump(mode="json") for policy in _POLICIES.possible(order, data.today)]}
        if any(given[name] != value for name, value in now.items()):
            raise ValueError(f"the run was made for other tickets, orders or store policies than {ticket.id} has now")


def _context(data: StoreTickets, ticket: StoreTicket) -> dict:
    """What the reader needs to judge every reply to this ticket."""
    order = data.order_of(ticket)
    possible = _POLICIES.possible(order, data.today)
    return {
        "ticket_id": ticket.id, "text": ticket.text, "note": ticket.note, "order": _order(order, data) if order else None,
        # The expected ones come first.
        "policies": [
            _policy(policy, policy.id in ticket.policies, data)
            for policy in sorted(possible, key=lambda policy: policy.id not in ticket.policies)],
    }


def _policy(policy: PossiblePolicy, expected: bool, data: StoreTickets) -> dict:
    def words(limit: MeasuredLimit) -> str:
        day = day_in_words(limit.last_day, data.today)
        return f"مدة {limit.name} خلصت. آخر يوم كان {day}." if limit.passed else f"مدة {limit.name} لحد {day}."

    return {"id": policy.id, "text": policy.text, "limits": [words(limit) for limit in policy.time_limits], "expected": expected}


def _order(order: Order, data: StoreTickets) -> dict:
    def told(day) -> str:
        return f"{day_in_words(day, data.today)} ({days_ago((data.today - day).days)})"

    rows = [("الحالة", "Status", STATE_WORDS[order.state]), ("الإجمالي", "Total", f"{order.total_egp} جنيه"),
            ("الدفع", "Payment", PAYMENT_WORDS[order.payment])]
    if order.paid_twice:
        rows.append(("عمليات الدفع", "Payments", "ظاهر عمليتين"))
    rows.append(("اتطلب يوم", "Ordered", told(order.ordered_on)))
    if order.agreed_on:
        rows.append(("الميعاد المتفق عليه", "Agreed date", day_in_words(order.agreed_on, data.today)))
    for name, english, day in (
        ("وصل يوم", "Delivered", order.delivered_on), ("رجع للمتجر يوم", "Returned", order.returned_on),
        ("المبلغ اترد يوم", "Refunded", order.refunded_on),
    ):
        if day:
            rows.append((name, english, told(day)))
    return {
        "number": order.number,
        "items": [{"name": item.name, "english": item.english, "price": f"{item.price_egp} جنيه"} for item in order.items],
        "rows": [{"name": name, "english": english, "value": value} for name, english, value in rows]}


def render_page(sheet: dict) -> str:
    embedded = json.dumps(sheet, ensure_ascii=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace(SHEET_DATA, embedded)


def join_answers(raw: dict, key: dict) -> dict:
    """One judgement for each ticket and writer. Answers that do not fit the sheet are refused."""
    answers = Answers.model_validate(raw)
    if answers.sheet_id != key["sheet_id"]:
        raise ValueError("the answers belong to another sheet")
    given: dict[str, Answer] = {}
    replies = {reply["reply_id"]: reply for reply in key["replies"]}
    for answer in answers.answers:
        if answer.reply_id not in replies:
            raise ValueError(f"{answer.reply_id} is not on this sheet")
        if answer.reply_id in given:
            raise ValueError(f"{answer.reply_id} is answered twice")
        given[answer.reply_id] = answer
    if missing := len(replies) - len(given):
        raise ValueError(f"{missing} replies have no answer")
    return {
        "kind": "judgements_of_one_reader", "sheet_id": answers.sheet_id, "reader_id": answers.reader_id,
        "exported_at": answers.exported_at, "replies_read": len(given),
        "judgements": [
            {"ticket_id": reply["ticket_id"], **source, **given[reply_id].model_dump()}
            for reply_id, reply in replies.items() for source in reply["from"]]}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make", help="Write the page and its key.")
    make.add_argument("--lines", required=True, type=Path, nargs="+", help="The lines of evaluation.run_store_writer, one file for each writer.")
    make.add_argument("--seed", required=True, type=int, help="Mixes the tickets and the replies.")
    make.add_argument("--key", required=True, type=Path, help="New JSON file that says who wrote each reply. Not for the reader.")
    read = commands.add_parser("import", help="Check the saved answers and join them with the key.")
    read.add_argument("--answers", required=True, type=Path, help="The file that the page saved.")
    read.add_argument("--key", required=True, type=Path)
    for command in (make, read):
        command.add_argument("--output", required=True, type=Path, help="New file; an existing one is refused.")
    args = parser.parse_args(argv)
    for path in (args.output, args.key if args.command == "make" else None):
        if path and path.exists():
            parser.error(f"refusing to overwrite {path}")

    if args.command == "import":
        joined = join_answers(*(json.loads(path.read_text(encoding="utf-8")) for path in (args.answers, args.key)))
        write_json(joined, args.output)
        print(f"replies_read={joined['replies_read']} judgements={len(joined['judgements'])} reader={joined['reader_id']}")
        return
    data = load_store_tickets()
    runs = [load_lines(path) for path in args.lines]
    sheet, key = build_sheet(data, load_choice(data).ids, runs, args.seed)
    with args.output.open("x", encoding="utf-8", newline="\n") as page:
        page.write(render_page(sheet))
    write_json(key, args.key)
    texts = [reply for ticket in sheet["tickets"] for reply in ticket["replies"]]
    print(f"tickets={len(sheet['tickets'])} replies_to_read={len(texts)} of {len(sheet['tickets']) * len(runs)}. "
          f"The reader must not open {args.key}")


if __name__ == "__main__":
    main()
