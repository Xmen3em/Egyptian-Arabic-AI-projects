"""Turn hand-written synthetic tickets into a candidate file for human review.

The output is never gold: every record is a model-assisted draft in its own file, which the
gold loader rejects. Quotas follow docs/quality-audit.md section 3 and count scenarios, so
the four variants of a test scenario count once.
"""

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import re
import sys

from egy_ticket_serving.contracts.dataset import (
    CandidateRecord,
    Script,
    Split,
    content_hash,
    normalize_for_duplicate,
    validate_records,
)
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import arabic_fold, dump_records, load_records


SOURCE_DIR = Path("data/development-v2.source")
GOLD = Path("data/development-v1.draft.json")
KNOWN_CASES = {"policy_cases": Path("data/policy_cases.json"), "smoke_prompts": Path("evaluation/smoke_prompts.json")}
CANDIDATES = "candidates"

HIGH_TOPICS = ("duplicate_charge", "unrecognized_charge", "payment_without_order", "safety_hazard")
NEAR_MISS_TOPICS = ("overcharge", "refund_delay", "double_charge_not_reported")
AUTHORED_TAGS = {"polite_duplicate_charge", "sarcasm", "typo"}

MINIMUM_SCENARIOS = {Split.TRAIN: 200, Split.VALIDATION: 100, Split.TEST: 100}
DRAFTED_SPLITS = tuple(MINIMUM_SCENARIOS)
MINIMUM_HIGH = 20
MINIMUM_PER_ROUTE = 15
MINIMUM_PER_REASON = 10
# Section 3 names these categories without a number; three is the smallest count that is not anecdotal.
MINIMUM_PER_TOPIC = 3
MINIMUM_PER_CONSTRUCTION = 3
MINIMUM_PER_SCRIPT_AND_ROUTE = 2
MINIMUM_PER_SCRIPT_AND_REASON = 1

# Dice overlap of character trigrams. A listed pair is a prompt for human review, not a verdict.
NEAR_DUPLICATE_SIMILARITY = 0.5

DIALECTS = {
    Script.EGYPTIAN_ARABIC: "egyptian",
    Script.MSA: "msa",
    Script.CODE_SWITCH: "egyptian_english",
    Script.ARABIZI: "arabizi_latin",
}
ARABIC_LETTER = re.compile(r"[ء-ي]")
LATIN_LETTER = re.compile(r"[A-Za-z]")
EGYPTIAN_MARKER = re.compile(
    r"\b(?:مش|عايز|عايزة|عاوز|عاوزة|لسه|ده|دي|اللي|بتاع|بتاعي|إيه|ايه|كده|دلوقتي|النهارده|امبارح|فين|ليه|إزاي|ازاي|خلاص|مفيش)\b"
)

WANT = r"(?:عايز|عايزة|عاوز|عاوزة)"
WANT_LATIN = r"(?:3ayez|3ayz|3ayza|3awez|3awz|3awza)"
CONSTRUCTIONS = {
    "negation_ma_sh": re.compile(
        r"\b(?!(?:مش|معلش|مفرش|منعش|مشمش)\b)[وف]?م\w+ش\b|\bما \w+ش\b|\b(?!mafrash\b)ma\w+sh\b", re.IGNORECASE
    ),
    "negation_mish": re.compile(r"\b[وف]?مش\b|\b(?:mesh|mish|msh)\b", re.IGNORECASE),
    "lessa": re.compile(r"\b[وف]?لس[هة]\b|\bless?a\b", re.IGNORECASE),
    "khalas": re.compile(r"\b[وف]?خلا+ص\b|\bkhala+s\b", re.IGNORECASE),
    "arabic_digits": re.compile(r"[٠-٩]"),
    "latin_digits": re.compile(r"(?<![A-Za-z0-9])[0-9]+(?![A-Za-z0-9])"),
    "repeated_letters": re.compile(r"([^\W\d_])\1{2,}"),
    "wants_cancel": re.compile(
        rf"(?<!مش ){WANT} [أا]لغي\b|(?<!mesh )(?<!mish )(?<!msh )\b{WANT_LATIN} alghi\b", re.IGNORECASE
    ),
    "rejects_cancel": re.compile(rf"مش {WANT} [أا]لغي\b|\b(?:mesh|mish|msh) {WANT_LATIN} alghi\b", re.IGNORECASE),
}


def detect_constructions(text: str) -> set[str]:
    return {name for name, pattern in CONSTRUCTIONS.items() if pattern.search(text)}


def _check_script(script: Script, text: str) -> None:
    has_arabic, has_latin = bool(ARABIC_LETTER.search(text)), bool(LATIN_LETTER.search(text))
    expected = {
        Script.EGYPTIAN_ARABIC: (True, False),
        Script.MSA: (True, False),
        Script.CODE_SWITCH: (True, True),
        Script.ARABIZI: (False, True),
    }[script]
    if (has_arabic, has_latin) != expected:
        raise ValueError(f"{script} text uses the wrong letters: {text}")
    if script is Script.MSA and (marker := EGYPTIAN_MARKER.search(text)):
        raise ValueError(f"msa text contains the Egyptian word {marker.group()}: {text}")


def _tags_for(raw_tags: str, script: Script) -> set[str]:
    """Read `sarcasm` as every variant and `typo@arabizi` as that variant only."""
    tags = set()
    for raw in filter(None, raw_tags.split(",")):
        name, _, only = raw.partition("@")
        if name not in AUTHORED_TAGS:
            raise ValueError(f"unknown tag: {raw}")
        if only in ("", script.value):
            tags.add(name)
    return tags


def _surfaces(row: Mapping[str, str], split: Split) -> dict[Script, str]:
    if "script" in row:
        if split is Split.TEST:
            raise ValueError("test scenarios need four matched variants, not one script per row")
        return {Script(row["script"]): row["text"]}
    missing = [script.value for script in Script if not row[script.value].strip()]
    if missing:
        raise ValueError(f"missing variants {missing}: {row}")
    return {script: row[script.value] for script in Script}


def _draft(group_id: str, split: Split, script: Script, text: str, row: Mapping[str, str]) -> CandidateRecord:
    _check_script(script, text)
    return CandidateRecord(
        scenario_id=group_id,
        group_id=group_id,
        surface_id=f"{group_id}_{script.value}",
        text=text,
        script=script,
        dialect=DIALECTS[script],
        routing=row["route"],
        urgency=row["urgency"],
        needs_review=bool(row["reason"]),
        review_reason=row["reason"],
        split=split,
        provenance="original_synthetic",
        generation_method="model_assisted_draft",
        label_source="model_assisted",
        reviewer_status="draft",
        policy_version="1.0.0",
        content_sha256=content_hash(text),
        topic=row["topic"],
        constructions=sorted(detect_constructions(text) | _tags_for(row["tags"], script)),
        notes=row["note"],
    )


def read_source(path: Path, split: Split) -> list[CandidateRecord]:
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="|", quoting=csv.QUOTE_NONE))
    records = []
    for number, row in enumerate(rows, start=1):
        if None in row or None in row.values():
            raise ValueError(f"{path.name} row {number} has the wrong number of columns: {row}")
        if (row["urgency"] == UrgencyLabel.HIGH) != (row["topic"] in HIGH_TOPICS):
            raise ValueError(f"{path.name} row {number}: HIGH needs a HIGH-rule topic, and the reverse: {row}")
        group_id = f"v2_{split.value}_{number:03d}"
        records.extend(_draft(group_id, split, script, text, row) for script, text in _surfaces(row, split).items())
    return records


def read_all_sources(directory: Path) -> list[CandidateRecord]:
    return [record for split in DRAFTED_SPLITS for record in read_source(directory / f"{split.value}.psv", split)]


def _requirements() -> Iterator[tuple[str, Callable[[CandidateRecord], bool], int]]:
    reasons = [reason for reason in ReviewReason if reason is not ReviewReason.NONE]
    yield "urgency HIGH", lambda record: record.urgency is UrgencyLabel.HIGH, MINIMUM_HIGH
    for route in RoutingLabel:
        yield f"route {route}", lambda record, route=route: record.routing is route, MINIMUM_PER_ROUTE
    for reason in reasons:
        yield f"review reason {reason}", lambda record, reason=reason: record.review_reason is reason, MINIMUM_PER_REASON
    for topic in (*HIGH_TOPICS, *NEAR_MISS_TOPICS):
        yield f"topic {topic}", lambda record, topic=topic: record.topic == topic, MINIMUM_PER_TOPIC
    for name in (*CONSTRUCTIONS, *sorted(AUTHORED_TAGS)):
        yield f"construction {name}", lambda record, name=name: name in record.constructions, MINIMUM_PER_CONSTRUCTION
    for script, route in product(Script, RoutingLabel):
        yield (
            f"{script} route {route}",
            lambda record, script=script, route=route: record.script is script and record.routing is route,
            MINIMUM_PER_SCRIPT_AND_ROUTE,
        )
    for script, reason in product(Script, reasons):
        yield (
            f"{script} review reason {reason}",
            lambda record, script=script, reason=reason: record.script is script and record.review_reason is reason,
            MINIMUM_PER_SCRIPT_AND_REASON,
        )


def quota_errors(records: Sequence[CandidateRecord]) -> list[str]:
    errors = []
    for split, minimum in MINIMUM_SCENARIOS.items():
        group = [record for record in records if record.split is split]
        total = len({record.group_id for record in group})
        if total < minimum:
            errors.append(f"{split}: {total} scenarios, need {minimum}")
        for label, matches, needed in _requirements():
            found = len({record.group_id for record in group if matches(record)})
            if found < needed:
                errors.append(f"{split}: {label} has {found} scenarios, need {needed}")
    return errors


def _trigrams(text: str) -> set[str]:
    letters = " ".join(re.sub(r"[^\w\s]", " ", arabic_fold(text)).split())
    return {letters[index:index + 3] for index in range(max(1, len(letters) - 2))}


def duplicate_report(
    records: Sequence[CandidateRecord], references: Mapping[str, Mapping[str, str]]
) -> dict[str, list[dict]]:
    """Compare every draft with each reference text and with drafts from other groups."""
    known = [
        (name, identifier, text, _trigrams(text), None)
        for name, texts in references.items() for identifier, text in texts.items()
    ]
    drafts = [(CANDIDATES, record.surface_id, record.text, _trigrams(record.text), record) for record in records]
    report: dict[str, list[dict]] = {"exact": [], "normalized": [], "near": []}
    for index, (_, candidate, text, grams, record) in enumerate(drafts):
        for reference, identifier, other_text, other_grams, other in [*known, *drafts[index + 1:]]:
            if other is not None and other.group_id == record.group_id:
                continue
            similarity = 2 * len(grams & other_grams) / (len(grams) + len(other_grams))
            if text == other_text:
                kind = "exact"
            elif normalize_for_duplicate(text) == normalize_for_duplicate(other_text):
                kind = "normalized"
            elif similarity >= NEAR_DUPLICATE_SIMILARITY:
                kind = "near"
            else:
                continue
            pair = {"candidate": candidate, "reference": reference, "match": identifier, "similarity": round(similarity, 3)}
            if other is not None:
                pair["cross_split"] = other.split is not record.split
            report[kind].append(pair)
    for pairs in report.values():
        pairs.sort(key=lambda pair: -pair["similarity"])
    return report


def write_candidates(records: Sequence[CandidateRecord], output: Path) -> None:
    """Create the file; refuse to replace one, because it may hold review decisions."""
    with output.open("x", encoding="utf-8", newline="\n") as candidates:
        candidates.write(dump_records(records))


def count_table(records: Sequence[CandidateRecord]) -> list[dict]:
    cells = Counter((record.split, record.routing, record.urgency, record.script) for record in records)
    groups = Counter(
        key for key, _ in {((record.split, record.routing, record.urgency), record.group_id) for record in records}
    )
    return [
        {"split": split.value, "route": route.value, "urgency": urgency.value, "scenarios": groups[split, route, urgency]}
        | {script.value: cells[split, route, urgency, script] for script in Script}
        for split, route, urgency in product(Split, RoutingLabel, UrgencyLabel) if groups[split, route, urgency]
    ]


def _scenario_counts(records: Sequence[CandidateRecord], field: str) -> dict[str, dict[str, int]]:
    counts = {}
    for split in DRAFTED_SPLITS:
        scenarios = {(record.group_id, str(getattr(record, field))) for record in records if record.split is split}
        counts[split.value] = dict(sorted(Counter(value or "none" for _, value in scenarios).items()))
    return counts


def _construction_counts(records: Sequence[CandidateRecord]) -> dict[str, dict[str, int]]:
    return {
        split.value: {
            name: len({record.group_id for record in records if record.split is split and name in record.constructions})
            for name in (*CONSTRUCTIONS, *sorted(AUTHORED_TAGS))
        }
        for split in DRAFTED_SPLITS
    }


def build_report(records: Sequence[CandidateRecord], duplicates: dict, output: Path, source_dir: Path) -> dict:
    """Aggregate counts and IDs only: ticket text stays out of the public artifact."""
    return {
        "kind": "unreviewed_model_assisted_candidates",
        "candidates_file": output.as_posix(),
        "candidates_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "source_sha256": {
            split.value: hashlib.sha256((source_dir / f"{split.value}.psv").read_bytes()).hexdigest() for split in DRAFTED_SPLITS
        },
        "reviewer_status": dict(Counter(record.reviewer_status.value for record in records)),
        "surface_forms": len(records),
        "scenarios": {split.value: len({r.group_id for r in records if r.split is split}) for split in DRAFTED_SPLITS},
        "by_split_route_urgency_script": count_table(records),
        "review_reasons": _scenario_counts(records, "review_reason"),
        "topics": _scenario_counts(records, "topic"),
        "constructions": _construction_counts(records),
        "near_duplicate_similarity": NEAR_DUPLICATE_SIMILARITY,
        "duplicates": duplicates,
    }


def _load_references() -> dict[str, dict[str, str]]:
    references = {"development-v1": {record.scenario_id: record.text for record in load_records(GOLD)}}
    for name, path in KNOWN_CASES.items():
        cases = json.loads(path.read_text(encoding="utf-8"))
        references[name] = {case.get("case_id") or case["id"]: case["text"] for case in cases}
    return references


def _print_summary(records: Sequence[CandidateRecord], duplicates: dict, references: Mapping) -> None:
    print(f"{'split':<11}{'route':<10}{'urgency':<8}{'scenarios':>9}" + "".join(f"{s.value:>17}" for s in Script))
    for row in count_table(records):
        print(f"{row['split']:<11}{row['route']:<10}{row['urgency']:<8}{row['scenarios']:>9}"
              + "".join(f"{row[script.value]:>17}" for script in Script))
    for title, counts in (
        ("review reasons", _scenario_counts(records, "review_reason")),
        ("constructions", _construction_counts(records)),
    ):
        for split, found in counts.items():
            print(f"{title} {split}: " + " ".join(f"{name}={count}" for name, count in found.items()))
    texts = {CANDIDATES: {record.surface_id: record.text for record in records}, **references}
    print(" ".join(f"{kind}_duplicates={len(pairs)}" for kind, pairs in duplicates.items()))
    for kind, pairs in duplicates.items():
        for pair in pairs:
            print(f"{kind} {pair['similarity']:.3f} {pair['candidate']} ~ {pair['reference']}/{pair['match']}")
            print(f"    {texts[CANDIDATES][pair['candidate']]}\n    {texts[pair['reference']][pair['match']]}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--output", required=True, type=Path, help="New candidate file; an existing file is refused.")
    parser.add_argument("--report", required=True, type=Path, help="New aggregate report; an existing file is refused.")
    args = parser.parse_args(argv)
    if existing := [str(path) for path in (args.output, args.report) if path.exists()]:
        parser.error(f"refusing to overwrite {existing}")

    records = read_all_sources(args.source_dir)
    references = _load_references()
    duplicates = duplicate_report(records, references)
    _print_summary(records, duplicates, references)
    errors = quota_errors(records) + validate_records(records, known_source_ids=set())
    errors += [f"{kind} duplicate: {pair}" for kind in ("exact", "normalized") for pair in duplicates[kind]]
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        raise SystemExit(1)

    write_candidates(records, args.output)
    with args.report.open("x", encoding="utf-8", newline="\n") as report:
        json.dump(build_report(records, duplicates, args.output, args.source_dir), report, ensure_ascii=False, indent=2)
        report.write("\n")
    print(f"surface_forms={len(records)} scenarios={len({record.group_id for record in records})} all draft, none reviewed")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
