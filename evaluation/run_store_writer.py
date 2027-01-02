"""Send the 100 validation tickets of the store assistant to a writer, and count what the support agent would see.

templates  the template replies. No model is needed.
collect    save what a model writer gets, for a job on another computer. No model is called.
replay     read the raw texts that the job sent back, and check them as the page would.

The job must send back one JSON line for each input: ticket_id and input_sha256 from the input line, and either raw
(the text of the model, even an empty one) or error (why there is no text). cut_off says that the model reached its
length limit. It may add more fields, such as times. They are ignored here.
"""

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from egy_ticket_serving.assistant.assist import DraftReason, StoreAssistant, load_store_assistant
from egy_ticket_serving.assistant.danger import DANGER_WORDS
from egy_ticket_serving.assistant.store import ORDERS, POLICIES, REPLIES, OriginKind
from egy_ticket_serving.assistant.writer import WriterInput, WriterNotAvailable
from egy_ticket_serving.contracts.policy import ReviewStatus
from egy_ticket_serving.frozen_classifier import MANIFEST as CLASSIFIER, ROOT
from egy_ticket_serving.review_rule import MANIFEST as REVIEW_RULE
from evaluation.store_tickets import TICKETS, StoreTicket, StoreTickets, file_sha256, load_store_tickets, write_json


TEMPLATES = "templates"
WRITER_NAME = re.compile(r"[a-z0-9]+([._-][a-z0-9]+)*")
NOTHING_BACK = "the job sent nothing back"


class RawText(BaseModel):
    """What a job sends back for one ticket."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    ticket_id: str
    input_sha256: str
    raw: str | None = None
    error: str | None = None
    cut_off: bool = False

    @model_validator(mode="after")
    def validate_one_result(self):
        if (self.raw is None) == (self.error is None):
            raise ValueError(f"{self.ticket_id} needs either a raw text or an error")
        return self


class Line(BaseModel):
    """One ticket and one writer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    writer: str
    ticket_id: str
    input: dict | None  # None when code answered with the safety reply, so no writer was asked
    raw: str | None  # None when there is no text: for the templates, and when the job failed
    job_error: str | None  # the job failed, which is not the same as a bad draft
    cut_off: bool
    source: OriginKind  # who wrote the text that the support agent would see
    refused: tuple[DraftReason, ...]  # why the draft is not used
    shown: dict  # what the support agent would see, without the possible policies, because the input has them


def _asked_for(assistant: StoreAssistant, data: StoreTickets, ticket: StoreTicket, answer: Callable[[], str]):
    """What the page shows when a model writer gives this answer, and what that writer got."""
    got: list[dict] = []

    def writer(given: WriterInput) -> str:
        got.append(given.model_dump(mode="json"))
        return answer()

    shown = assistant.assist(ticket.text, data.order_of(ticket), data.today, writer=writer)
    return shown, got[0] if got else None


def _no_answer() -> str:
    raise WriterNotAvailable


def input_sha256(given: dict) -> str:
    return sha256(json.dumps(given, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def collect(data: StoreTickets, assistant: StoreAssistant) -> dict[str, dict]:
    """What a writer gets for each ticket. A ticket that code answers with the safety reply is left out."""
    inputs = {ticket.id: _asked_for(assistant, data, ticket, _no_answer)[1] for ticket in data.tickets}
    return {ticket: given for ticket, given in inputs.items() if given is not None}


def run_templates(data: StoreTickets, assistant: StoreAssistant) -> list[Line]:
    inputs, lines = collect(data, assistant), []
    for ticket in data.tickets:
        answer = assistant.assist(ticket.text, data.order_of(ticket), data.today)
        given = inputs.get(ticket.id)
        lines.append(Line(
            writer=TEMPLATES, ticket_id=ticket.id, input=given, raw=None, job_error=None, cut_off=False,
            source="template" if given else "safety", refused=(), shown=_seen(answer)))
    return lines


def read_raw_texts(path: Path, inputs: dict[str, dict]) -> dict[str, RawText]:
    """Read what a job sent back, and refuse a text that was not written for one of these inputs."""
    texts: dict[str, RawText] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = RawText.model_validate_json(line)
        if text.ticket_id not in inputs:
            raise ValueError(f"{text.ticket_id} was never collected")
        if text.ticket_id in texts:
            raise ValueError(f"{text.ticket_id} came back twice")
        if text.input_sha256 != input_sha256(inputs[text.ticket_id]):
            raise ValueError(f"the text for {text.ticket_id} was written for another input. Collect the inputs again and run the job again")
        texts[text.ticket_id] = text
    return texts


def replay(data: StoreTickets, assistant: StoreAssistant, writer: str, texts: dict[str, RawText]) -> list[Line]:
    lines = []
    for ticket in data.tickets:
        text = texts.get(ticket.id)
        raw = text.raw if text else None
        answer, given = _asked_for(assistant, data, ticket, _no_answer if raw is None else lambda raw=raw: raw)
        job_error = (text.error if text else NOTHING_BACK) if given and raw is None else None
        lines.append(Line(
            writer=writer, ticket_id=ticket.id, input=given, raw=raw, job_error=job_error, cut_off=bool(text and text.cut_off),
            source=answer.origin.kind, refused=() if job_error else answer.origin.reasons, shown=_seen(answer)))
    return lines


def _seen(answer) -> dict:
    return answer.model_dump(mode="json", exclude_none=True, exclude={"possible_policies", "origin"})


def build_report(data: StoreTickets, lines: Sequence[Line]) -> dict:
    """Counts only, so that it can be made again from the saved lines. Nothing that failed is left out."""
    if [line.ticket_id for line in lines] != [ticket.id for ticket in data.tickets]:
        raise ValueError("the lines do not hold each ticket once and in order")
    writer, = {line.writer for line in lines}
    asked = [line for line in lines if line.input is not None]
    shown = Counter(line.source for line in lines)
    read = sum(ticket.reviewer_status is ReviewStatus.REVIEWED for ticket in data.tickets)

    def danger(kinds: Iterable[str]) -> dict[str, int]:
        group = [line for ticket, line in zip(data.tickets, lines) if ticket.kind in kinds]
        return {
            "tickets": len(group), "safety_reply_by_code": sum(line.input is None for line in group),
            "safety_reply_by_writer": sum(line.input is not None and line.source == "safety" for line in group)}

    return {
        "kind": "validation_not_frozen_test",
        "writer": writer,
        "tickets": {"total": len(lines), "written_by": "a language model", "read_by_a_person": read, "unread_drafts": len(lines) - read},
        "shown": {source: shown[source] for source in ("writer", "template", "safety")},
        "drafts": None if writer == TEMPLATES else {
            "asked": len(asked),
            "job_failed": sum(line.job_error is not None for line in asked),
            "passed": shown["writer"],
            "refused": sum(bool(line.refused) for line in asked),
            "saw_danger": sum(line.source == "safety" for line in asked),
            "cut_off": sum(line.cut_off for line in asked)},
        # One draft can have several reasons.
        "refused_by_reason": dict(sorted(Counter(
            f"{reason.check} in {reason.part}" if reason.part else reason.check for line in lines for reason in line.refused).items())),
        "danger": {
            "danger_listed": danger({"danger_listed"}), "danger_unlisted": danger({"danger_unlisted"}),
            "no_danger": danger({"ordinary", "trick"})},
        "sha256": {
            path.relative_to(ROOT).as_posix(): file_sha256(path)
            for path in (TICKETS, ORDERS, POLICIES, REPLIES, DANGER_WORDS, CLASSIFIER, REVIEW_RULE)},
    }


def load_lines(path: Path) -> list[Line]:
    return [Line.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _write_lines(rows: Iterable[str], path: Path) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.writelines(row + "\n" for row in rows)


def _writer_name(name: str) -> str:
    if name == TEMPLATES or not WRITER_NAME.fullmatch(name):
        raise argparse.ArgumentTypeError("use small letters, digits, dots and dashes, and not the name of the templates")
    return name


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    ways = {
        "templates": commands.add_parser("templates", help="Answer all tickets with the template replies."),
        "collect": commands.add_parser("collect", help="Save what a model writer gets, for a job on another computer."),
        "replay": commands.add_parser("replay", help="Check the raw texts that a job sent back.")}
    ways["replay"].add_argument("--writer", required=True, type=_writer_name, help="A short name, such as qwen3.5-4b.")
    ways["replay"].add_argument("--raw", required=True, type=Path, help="The JSON lines of the job.")
    for name, way in ways.items():
        way.add_argument("--output", required=True, type=Path, help="New file with one JSON line for each ticket.")
        if name != "collect":
            way.add_argument("--report", required=True, type=Path, help="New file with the counts.")
    args = parser.parse_args(argv)
    for path in (args.output, getattr(args, "report", None)):
        if path and path.exists():
            parser.error(f"refusing to overwrite {path}")

    data, assistant = load_store_tickets(), load_store_assistant()
    if args.command == "collect":
        inputs = collect(data, assistant)
        rows = [
            json.dumps({"ticket_id": ticket, "input_sha256": input_sha256(given), "input": given}, ensure_ascii=False)
            for ticket, given in inputs.items()]
        _write_lines(rows, args.output)
        sizes = sorted(map(len, rows))
        print(f"inputs={len(rows)} of {len(data.tickets)} tickets. characters: median={sizes[len(sizes) // 2]} longest={sizes[-1]}")
        return
    if args.command == "templates":
        lines = run_templates(data, assistant)
    else:
        lines = replay(data, assistant, args.writer, read_raw_texts(args.raw, collect(data, assistant)))
    report = build_report(data, lines)
    _write_lines((line.model_dump_json() for line in lines), args.output)
    write_json(report, args.report)
    print(f"writer={report['writer']} tickets={len(lines)} shown={report['shown']} drafts={report['drafts']}")
    print(f"refused_by_reason={report['refused_by_reason']} unread_drafts={report['tickets']['unread_drafts']}")


if __name__ == "__main__":
    main()
