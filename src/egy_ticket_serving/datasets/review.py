"""Explicit, atomic dataset review decisions with append-only correction history."""

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from egy_ticket_serving.contracts.dataset import ScenarioRecord, content_hash, validate_records
from egy_ticket_serving.datasets.manifest import load_records


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    decision: Literal["reviewed", "rejected", "correct"]
    reviewer_id: str = Field(min_length=1)
    corrections: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def correction_fields_are_explicit(self):
        if self.decision == "correct" and not self.corrections:
            raise ValueError("correct decision requires explicit corrections")
        if self.decision != "correct" and self.corrections:
            raise ValueError("corrections require the correct decision")
        return self


class ReviewSummary(BaseModel):
    reviewed: int
    rejected: int
    corrected: int


def _correct_record(record: ScenarioRecord, corrections: dict[str, Any]) -> ScenarioRecord:
    allowed = {"text", "routing", "urgency", "needs_review", "review_reason", "script", "dialect"}
    if not set(corrections).issubset(allowed):
        raise ValueError("corrections cannot alter identity, split, provenance, or review metadata")
    changes = dict(corrections)
    if "text" in changes:
        changes["content_sha256"] = content_hash(changes["text"])
    updated = record.model_dump(mode="json") | changes
    updated.update({"reviewer_status": "draft", "reviewer_id": None})
    return ScenarioRecord.model_validate(updated)


def _apply_decision(record: ScenarioRecord, decision: ReviewDecision) -> ScenarioRecord:
    if decision.decision == "correct":
        return _correct_record(record, decision.corrections)
    updated = record.model_dump(mode="json")
    updated.update({"reviewer_status": decision.decision, "reviewer_id": decision.reviewer_id})
    return ScenarioRecord.model_validate(updated)


def _history_entry(before: ScenarioRecord, after: ScenarioRecord, decision: ReviewDecision) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "scenario_id": before.scenario_id,
        "decision": decision.decision,
        "reviewer_id": decision.reviewer_id,
        "changed_fields": [
            field for field in type(before).model_fields
            if getattr(before, field) != getattr(after, field)
        ],
        "before": before.model_dump(mode="json"),
        "after": after.model_dump(mode="json"),
    }


def apply_review_decisions(source: Path, decisions: Path, history: Path) -> ReviewSummary:
    records = load_records(source)
    raw_decisions = json.loads(decisions.read_text(encoding="utf-8"))
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise ValueError("review decisions must be a nonempty JSON array")
    parsed = [ReviewDecision.model_validate(row) for row in raw_decisions]
    if len({decision.scenario_id for decision in parsed}) != len(parsed):
        raise ValueError("review decisions must not repeat a scenario ID")
    by_id = {record.scenario_id: record for record in records}
    unknown = {decision.scenario_id for decision in parsed} - set(by_id)
    if unknown:
        raise ValueError(f"unknown scenario IDs: {sorted(unknown)}")
    selected = {decision.scenario_id: decision for decision in parsed}
    new_records = [
        _apply_decision(record, selected[record.scenario_id])
        if record.scenario_id in selected else record
        for record in records
    ]
    updated = {record.scenario_id: record for record in new_records}
    errors = validate_records(new_records, known_source_ids=set())
    if errors:
        raise ValueError("reviewed dataset violates active-source constraints: " + "; ".join(errors))
    entries = [
        _history_entry(record, updated[record.scenario_id], decision)
        for record in records for decision in parsed
        if decision.scenario_id == record.scenario_id
    ]
    serialized = "[\n" + ",\n".join("  " + record.model_dump_json() for record in new_records) + "\n]\n"
    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a", encoding="utf-8", newline="\n") as output:
        for entry in entries:
            output.write(json.dumps(entry, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())
    temporary = source.with_name(source.name + ".review-tmp")
    temporary.write_text(serialized, encoding="utf-8", newline="\n")
    os.replace(temporary, source)
    counts = Counter(decision.decision for decision in parsed)
    return ReviewSummary(reviewed=counts["reviewed"], rejected=counts["rejected"], corrected=counts["correct"])
