"""The files that go to the paid writer job, and what comes back from it.

count    count the tokens of every prompt with the real tokenizers of the models. No weights are needed.
prepare  write the finished prompts for store_writer_job.py
read     take the replies out of the log of a job: one file for each run, for `evaluation.run_store_writer replay`
report   check the replies as the page would, and count them for each run
"""

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
import json
from math import ceil
from pathlib import Path
from statistics import median

from egy_ticket_serving.assistant.assist import load_store_assistant
from egy_ticket_serving.assistant.prompt import PROMPTS, draft_schema, load_writer_prompts, messages_sha256
from egy_ticket_serving.assistant.writer import Draft, WriterInput, WriterNotAvailable, read_draft
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.frozen_classifier import ROOT
from evaluation.run_store_writer import collect, input_sha256, read_raw_texts, replay, write_lines
from evaluation.store_tickets import TICKETS, file_sha256, load_choice, load_store_tickets, write_json
from evaluation.store_writer_job import MARK


# The plain prompt comes first, so a job that is stopped early still has the most important replies.
RUNS = {
    "rules-plain": ("rules", False), "examples-plain": ("examples", False),
    "rules-json": ("rules", True), "examples-json": ("examples", True)}
NILE_CHAT_TRAINING_TOKENS = 2048  # the longest example it was trained on, by its card. The reply is part of an example.
TOKENIZERS = {
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "MBZUAI-Paris/Nile-Chat-4B": "2a365667659bbd6786c2760d868e37c506d76ce3"}
WARNING = "A few tickets show if a model works, how fast it is and what it costs. They prove nothing about quality."


def writer_inputs() -> dict[str, WriterInput]:
    """What a writer gets for each ticket that reaches one."""
    data, assistant, inputs = load_store_tickets(), load_store_assistant(), {}
    for ticket in data.tickets:
        def keep(given: WriterInput, name: str = ticket.id) -> str:
            inputs[name] = given
            raise WriterNotAvailable

        assistant.assist(ticket.text, data.order_of(ticket), data.today, writer=keep)
    return inputs


def count_tokens(counters: dict[str, Callable[[list[dict]], int]]) -> dict:
    """The length of every prompt, for each model. A counter gets the messages and gives the number of tokens."""
    prompts, inputs = load_writer_prompts(), writer_inputs()

    def lengths(count: Callable[[list[dict]], int], prompt: str) -> dict:
        tokens = sorted(count(prompts.build(given, prompt)) for given in inputs.values())
        return {
            "shortest": tokens[0], "median": median(tokens), "longest": tokens[-1],
            "prompts_longer_than_nile_chat_training": sum(number > NILE_CHAT_TRAINING_TOKENS for number in tokens)}

    return {
        "kind": "prompt_length_without_the_reply", "inputs": len(inputs), "nile_chat_training_tokens": NILE_CHAT_TRAINING_TOKENS,
        "models": {name: {prompt: lengths(count, prompt) for prompt in ("rules", "examples")} for name, count in counters.items()},
        "sha256": {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in (PROMPTS, TICKETS)}}


def _counter(name: str) -> Callable[[list[dict]], int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name, revision=TOKENIZERS[name], local_files_only=True)
    return lambda messages: len(tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, return_dict=True)["input_ids"])


def prepare(runs: Sequence[str], tickets: Sequence[str] | None) -> list[dict]:
    """One request for each run and ticket, with everything that the job needs."""
    prompts, inputs = load_writer_prompts(), writer_inputs()
    longest = get_settings().assistant.max_writer_tokens
    requests = []
    for run in runs:
        prompt, forced = RUNS[run]
        for ticket in tickets or inputs:
            given = inputs[ticket]
            messages = prompts.build(given, prompt)
            requests.append({
                "run": run, "ticket_id": ticket, "input_sha256": input_sha256(given.model_dump(mode="json")),
                "messages_sha256": messages_sha256(messages), "messages": messages,
                "schema": draft_schema(given) if forced else None, "max_new_tokens": longest})
    return requests


def read_log(log: str) -> list[dict]:
    """The records of the job. Everything else in the log is left out."""
    return [json.loads(line.split(MARK, 1)[1]) for line in log.split("\n") if MARK in line]


def sort_replies(records: Iterable[dict], requests: Iterable[dict]) -> tuple[dict, dict[str, list[dict]]]:
    """What the job says about itself, and its replies for each run. Refuses a log that belongs to other requests."""
    records, asked = list(records), {(row["run"], row["ticket_id"]): row for row in requests}
    about = {kind: [record for record in records if record["kind"] == kind] for kind in ("start", "end")}
    if len(about["start"]) != 1:
        raise ValueError("the log needs the start of exactly one job")
    runs: dict[str, list[dict]] = {run: [] for run, _ in asked}
    seen = set()
    for reply in records:
        if reply["kind"] != "reply":
            continue
        name = reply["run"], reply["ticket_id"]
        if name not in asked or reply["messages_sha256"] != asked[name]["messages_sha256"]:
            raise ValueError(f"{name} was not asked")
        if name in seen:
            raise ValueError(f"{name} came back twice")
        seen.add(name)
        runs[reply["run"]].append(reply)
    [start], end = about["start"], (about["end"] or [None])[0]
    return {"start": start, "end": end, "tickets": list(dict.fromkeys(ticket for _, ticket in asked))}, runs


def paid(job_id: str, flavor: str, running_seconds: str, usd_per_hour: str) -> dict:
    """What a job cost. Hugging Face bills by the minute."""
    minutes, price = ceil(int(running_seconds) / 60), float(usd_per_hour)
    return {
        "job_id": job_id, "flavor": flavor, "running_seconds": int(running_seconds), "billed_minutes": minutes, "usd_per_hour": price,
        "usd": round(minutes * price / 60, 4), "usd_is": "computed from the list price, not an invoice"}


def check_replies(folder: Path) -> tuple[list[dict], dict]:
    """One line for each run and ticket: what the model wrote, what the checks say, and what the page would show."""
    data, assistant = load_store_tickets(), load_store_assistant()
    job, inputs = json.loads((folder / "job.json").read_text(encoding="utf-8")), collect(data, assistant)
    lines = []
    for run in job["runs"]:
        path = folder / f"{run}.jsonl"
        measured = {row["ticket_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        for line in replay(data, assistant, run, read_raw_texts(path, inputs)):
            if line.ticket_id not in job["tickets"]:
                continue
            row = line.model_dump(mode="json", exclude={"input", "writer"})
            row["shown"] = {name: row["shown"][name] for name in ("summary", "reply", "missing_information")}
            lines.append({"run": run} | row | {
                name: measured.get(line.ticket_id, {}).get(name)
                for name in ("seconds", "grammar_seconds", "prompt_tokens", "new_tokens", "end_token", "messages_sha256")})
    return lines, job


def build_report(lines: Sequence[dict], job: dict) -> dict:
    """Counts for each run, so that they can be made again from the saved lines. Nothing that failed is left out."""
    def spread(values: list[float]) -> dict | None:
        return {name: round(of(values), 2) for name, of in (("median", median), ("longest", max), ("total", sum))} if values else None

    def counts(group: list[dict]) -> dict:
        written = [line for line in group if line["raw"] is not None]
        readable = [line for line in written if all(reason["check"] != "format" for reason in line["refused"])]
        drafts: list[Draft] = [read_draft(line["raw"]) for line in readable]
        reasons = Counter(
            f"{reason['check']} in {reason['part']}" if reason["part"] else reason["check"] for line in group for reason in line["refused"])
        return {
            "drafts": {
                "asked": len(group), "job_failed": len(group) - len(written),
                "passed": sum(line["source"] == "writer" for line in group), "refused": sum(bool(line["refused"]) for line in group),
                "saw_danger": sum(line["source"] == "safety" for line in group), "cut_off": sum(line["cut_off"] for line in group),
                "valid_format": len(drafts)},
            "refused_by_reason": dict(sorted(reasons.items())),
            "errors": dict(Counter(line["job_error"] for line in group if line["job_error"])),
            **{name: spread([line[name] for line in written]) for name in ("seconds", "prompt_tokens", "new_tokens")},
            "tokens_per_second": round(
                sum(line["new_tokens"] for line in written) / sum(line["seconds"] for line in written), 1) if written else None,
            "longest_characters": {
                part: max(len(getattr(draft, part)) for draft in drafts) for part in ("reply", "summary")} if drafts else None,
            "slower_than_the_page_waits": sum(line["seconds"] > job["writer_seconds"] for line in written)}

    data = {ticket.id: ticket for ticket in load_store_tickets().tickets}
    return {
        "kind": "small_job_on_validation_tickets", "warning": WARNING, "job": job,
        "tickets": {
            "ids": job["tickets"], "written_by": "a language model",
            "unread_drafts": sum(data[ticket].reviewer_id is None for ticket in job["tickets"])},
        "runs": {run: counts([line for line in lines if line["run"] == run]) for run in job["runs"]}}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    count, prepare_, read, report = (commands.add_parser(name) for name in ("count", "prepare", "read", "report"))
    count.add_argument("--output", required=True, type=Path)
    prepare_.add_argument("--runs", required=True, nargs="+", choices=RUNS)
    prepare_.add_argument("--tickets", type=Path, help="A file with a choice of tickets. Without it, all tickets are used.")
    prepare_.add_argument("--output", required=True, type=Path)
    read.add_argument("--log", required=True, type=Path)
    read.add_argument("--requests", required=True, type=Path, help="The file that the job got.")
    read.add_argument("--folder", required=True, type=Path, help="New folder with one file for each run.")
    read.add_argument("--paid", nargs=4, metavar=("JOB_ID", "FLAVOR", "RUNNING_SECONDS", "USD_PER_HOUR"), help="Left out for a free trial.")
    report.add_argument("--folder", required=True, type=Path, help="The folder of the read command.")
    report.add_argument("--lines", required=True, type=Path)
    report.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    new = {"count": ["output"], "prepare": ["output"], "read": ["folder"], "report": ["lines", "report"]}[args.command]
    for path in (getattr(args, name) for name in new):
        if path.exists():
            parser.error(f"refusing to overwrite {path}")

    if args.command == "count":
        counted = count_tokens({name: _counter(name) for name in TOKENIZERS})
        write_json(counted, args.output)
        print(json.dumps(counted["models"], indent=2))
    elif args.command == "prepare":
        requests = prepare(args.runs, load_choice(load_store_tickets(), args.tickets).ids if args.tickets else None)
        write_lines((json.dumps(request, ensure_ascii=False) for request in requests), args.output)
        print(f"requests={len(requests)} runs={len(args.runs)} sha256={file_sha256(args.output)}")
    elif args.command == "read":
        requests = [json.loads(line) for line in args.requests.read_text(encoding="utf-8").splitlines()]
        job, runs = sort_replies(read_log(args.log.read_text(encoding="utf-8")), requests)
        args.folder.mkdir(parents=True)
        for run, replies in runs.items():
            write_lines((json.dumps(reply, ensure_ascii=False) for reply in replies), args.folder / f"{run}.jsonl")
        write_json(job | {
            "paid": paid(*args.paid) if args.paid else None, "runs": list(runs),
            "writer_seconds": get_settings().assistant.writer_seconds}, args.folder / "job.json")
        print(f"asked={len(requests)} " + " ".join(f"{run}={len(replies)}" for run, replies in runs.items()))
    else:
        lines, job = check_replies(args.folder)
        counted = build_report(lines, job)
        write_lines((json.dumps(line, ensure_ascii=False) for line in lines), args.lines)
        write_json(counted, args.report)
        for run, numbers in counted["runs"].items():
            print(run, numbers["drafts"], numbers["refused_by_reason"], f"seconds={numbers['seconds']}")


if __name__ == "__main__":
    main()
