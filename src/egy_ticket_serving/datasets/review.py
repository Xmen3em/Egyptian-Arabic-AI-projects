"""Explicit, atomic dataset review decisions with append-only correction history."""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from egy_ticket_serving.contracts.dataset import ScenarioRecord, content_hash, validate_records
from egy_ticket_serving.datasets.manifest import dump_records, load_records


SURFACE_FIELDS = {"text", "script", "dialect"}
LABEL_FIELDS = {"routing", "urgency", "needs_review", "review_reason"}


class ReviewDecision(BaseModel):
    """One decision for a scenario, or for one of its variants when surface_id is given."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    surface_id: str | None = None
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
    allowed = SURFACE_FIELDS | LABEL_FIELDS | {"notes"}
    if not set(corrections).issubset(allowed):
        raise ValueError("corrections cannot alter identity, split, provenance, or review metadata")
    changes = dict(corrections)
    if "text" in changes:
        changes["content_sha256"] = content_hash(changes["text"])
    updated = record.model_dump(mode="json") | changes
    updated.update({"reviewer_status": "draft", "reviewer_id": None})
    return type(record).model_validate(updated)


def _apply_decision(record: ScenarioRecord, decision: ReviewDecision) -> ScenarioRecord:
    if decision.decision == "correct":
        return _correct_record(record, decision.corrections)
    updated = record.model_dump(mode="json")
    updated.update({"reviewer_status": decision.decision, "reviewer_id": decision.reviewer_id})
    return type(record).model_validate(updated)


def _select_decisions(
    records: Sequence[ScenarioRecord], decisions: Sequence[ReviewDecision]
) -> dict[str, ReviewDecision]:
    """Map each surface_id to its decision, refusing unknown, repeated or ambiguous targets."""
    selected: dict[str, ReviewDecision] = {}
    for decision in decisions:
        targets = [
            record.surface_id for record in records
            if record.scenario_id == decision.scenario_id
            and decision.surface_id in (None, record.surface_id)
        ]
        if not targets:
            raise ValueError(f"unknown scenario or surface ID: {decision.scenario_id} {decision.surface_id or ''}")
        if len(targets) > 1 and SURFACE_FIELDS & set(decision.corrections):
            raise ValueError(f"text, script and dialect corrections need a surface_id: {decision.scenario_id}")
        if repeated := selected.keys() & set(targets):
            raise ValueError(f"review decisions must not repeat a record: {sorted(repeated)}")
        selected.update(dict.fromkeys(targets, decision))
    return selected


def _group_label_errors(records: Sequence[ScenarioRecord]) -> list[str]:
    labels: dict[str, set] = {}
    for record in records:
        labels.setdefault(record.scenario_id, set()).add(
            tuple(getattr(record, field) for field in sorted(LABEL_FIELDS))
        )
    return [
        f"variants of {scenario_id} must keep the same labels; correct the scenario without surface_id"
        for scenario_id, found in labels.items() if len(found) > 1
    ]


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


def apply_review_decisions(
    source: Path, decisions: Path, history: Path, record_type: type[ScenarioRecord] = ScenarioRecord
) -> ReviewSummary:
    records = load_records(source, record_type)
    raw_decisions = json.loads(decisions.read_text(encoding="utf-8"))
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise ValueError("review decisions must be a nonempty JSON array")
    parsed = [ReviewDecision.model_validate(row) for row in raw_decisions]
    selected = _select_decisions(records, parsed)
    new_records = [
        _apply_decision(record, selected[record.surface_id])
        if record.surface_id in selected else record
        for record in records
    ]
    errors = validate_records(new_records, known_source_ids=set()) + _group_label_errors(new_records)
    if errors:
        raise ValueError("reviewed dataset violates active-source constraints: " + "; ".join(errors))
    entries = [
        _history_entry(before, after, selected[before.surface_id])
        for before, after in zip(records, new_records, strict=True)
        if before.surface_id in selected
    ]
    history.parent.mkdir(parents=True, exist_ok=True)
    with history.open("a", encoding="utf-8", newline="\n") as output:
        for entry in entries:
            output.write(json.dumps(entry, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())
    temporary = source.with_name(source.name + ".review-tmp")
    temporary.write_text(dump_records(new_records), encoding="utf-8", newline="\n")
    os.replace(temporary, source)
    counts = Counter(decision.decision for decision in parsed)
    return ReviewSummary(reviewed=counts["reviewed"], rejected=counts["rejected"], corrected=counts["correct"])
