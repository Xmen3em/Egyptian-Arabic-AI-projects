"""Turn messages from outside writers into one locked file of unlabelled external tickets.

Each writer has one text file in the source folder, such as writer_a.txt, with one message per line.
Problems are reported by file and line, never by showing the message. Nothing here labels or scores.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import re

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.dataset import ExternalTicket, Split, content_hash, normalize_for_duplicate
from egy_ticket_serving.datasets.manifest import load_records
from evaluation.draft_scenarios import KNOWN_CASES, NEAR_DUPLICATE_SIMILARITY, _trigrams


SOURCE_DIR = Path("data/external-v1.source")
PROJECT_DATA = Path("data/development-v3.json")
WANTED_TICKETS = (50, 100)
PERSONAL_DATA = {
    "phone number": re.compile(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}(?!\d)"),
    "email address": re.compile(r"[\w.+-]+@[\w-]+\.\w+"),
    "card or ID number": re.compile(r"(?<!\d)\d{14,19}(?!\d)"),
}


def personal_data(text: str) -> list[str]:
    """Kinds of personal data found. Names and addresses cannot be detected and need a human check."""
    latin_digits = "".join(str(int(letter)) if letter.isdecimal() else letter for letter in text)
    joined = re.sub(r"(?<=\d)[\s-]+(?=\d)", "", latin_digits)
    return [kind for kind, pattern in PERSONAL_DATA.items() if pattern.search(joined)]


def read_messages(directory: Path) -> list[tuple[str, str, str]]:
    """Return (writer, place, text) for every non-empty line."""
    return [
        (path.stem, f"{path.name} line {number}", line.strip())
        for path in sorted(directory.glob("*.txt"))
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1) if line.strip()
    ]


def project_texts() -> list[str]:
    """Texts a writer could have copied. Test drafts are left out: this tool must not read them."""
    texts = [record.text for record in load_records(PROJECT_DATA)]
    for path in KNOWN_CASES.values():
        texts += [case["text"] for case in json.loads(path.read_text(encoding="utf-8"))]
    return texts


def find_problems(messages: Sequence[tuple[str, str, str]], known: Sequence[str]) -> list[str]:
    limit = get_settings().serving.max_input_characters
    seen = {normalize_for_duplicate(text): "a project ticket" for text in known}
    problems = []
    for _, place, text in messages:
        problems += [f"{place}: {kind}" for kind in personal_data(text)]
        if len(text) > limit:
            problems.append(f"{place}: longer than {limit} characters")
        key = normalize_for_duplicate(text)
        if key in seen:
            problems.append(f"{place}: same message as {seen[key]}")
        seen.setdefault(key, place)
    return problems


def close_to_project(messages: Sequence[tuple[str, str, str]], known: Sequence[str]) -> list[str]:
    grams = [_trigrams(text) for text in known]
    return [
        place for _, place, text in messages
        if any(2 * len(own & other) / (len(own) + len(other)) >= NEAR_DUPLICATE_SIMILARITY for own in [_trigrams(text)] for other in grams)
    ]


def build_tickets(messages: Sequence[tuple[str, str, str]]) -> list[ExternalTicket]:
    """Number tickets in hash order, so an ID says nothing about the writer or their order."""
    ordered = sorted((content_hash(text), writer, text) for writer, _, text in messages)
    return [
        ExternalTicket(ticket_id=f"external_{number:03d}", writer=writer, text=text, content_sha256=digest,
                       split=Split.EXTERNAL, policy_version="1.0.0")
        for number, (digest, writer, text) in enumerate(ordered, 1)
    ]


def load_external(path: Path) -> list[ExternalTicket]:
    return [ExternalTicket.model_validate(row) for row in json.loads(path.read_text(encoding="utf-8"))]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output", required=True, type=Path, help="New ticket file; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    messages = read_messages(args.source_dir)
    if not messages:
        parser.error(f"no messages in {args.source_dir}; add one .txt file per writer")
    known = project_texts()
    if problems := find_problems(messages, known):
        for problem in problems:
            print(f"ERROR: {problem}")
        raise SystemExit(1)

    tickets = build_tickets(messages)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump([ticket.model_dump(mode="json") for ticket in tickets], output, ensure_ascii=False, indent=2)
        output.write("\n")
    writers = Counter(ticket.writer for ticket in tickets)
    print(f"tickets={len(tickets)} " + " ".join(f"{writer}={count}" for writer, count in sorted(writers.items())))
    for place in close_to_project(messages, known):
        print(f"CHECK: {place} is worded close to a project ticket")
    low, high = WANTED_TICKETS
    if not low <= len(tickets) <= high:
        print(f"NOTE: the plan asks for {low} to {high} tickets")
    print("Read every message once for real names and addresses. This tool cannot detect them.")


if __name__ == "__main__":
    main()
