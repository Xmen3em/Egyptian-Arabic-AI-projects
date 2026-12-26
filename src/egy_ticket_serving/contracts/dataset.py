"""Dataset records, raw content identity, and scenario-level leakage checks."""

from collections import defaultdict
from collections.abc import Sequence
from enum import StrEnum
import hashlib
from typing import Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator

from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.contracts.policy import ReviewReason, ReviewStatus, RoutingLabel, UrgencyLabel


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"
    # Written by people outside the project, to check scores that the project's own tickets may flatter.
    EXTERNAL = "external"


class Script(StrEnum):
    EGYPTIAN_ARABIC = "egyptian_arabic"
    MSA = "msa"
    CODE_SWITCH = "code_switch"
    ARABIZI = "arabizi"


class Provenance(StrEnum):
    ORIGINAL_SYNTHETIC = "original_synthetic"
    INTERNET_DERIVED = "internet_derived"
    PUBLIC_BENCHMARK = "public_benchmark"


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_for_duplicate(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


class ScenarioRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    surface_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    text: str
    script: Script
    dialect: str = Field(min_length=1)
    routing: RoutingLabel
    urgency: UrgencyLabel
    needs_review: bool
    review_reason: ReviewReason
    split: Split
    provenance: Provenance
    generation_method: str = Field(min_length=1)
    reviewer_status: ReviewStatus
    reviewer_id: str | None = None
    policy_version: str
    source_id: str | None = None
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_identity_and_review(self):
        if not self.text.strip():
            raise ValueError("text must not be empty")
        if self.content_sha256 != content_hash(self.text):
            raise ValueError("content_sha256 must hash the exact raw text")
        if self.needs_review and self.review_reason is ReviewReason.NONE:
            raise ValueError("needs_review=true requires a policy review_reason")
        if not self.needs_review and self.review_reason is not ReviewReason.NONE:
            raise ValueError("needs_review=false requires an empty review_reason")
        if self.reviewer_status is ReviewStatus.REVIEWED and not self.reviewer_id:
            raise ValueError("reviewed records require reviewer_id")
        if self.provenance is Provenance.ORIGINAL_SYNTHETIC and self.source_id:
            raise ValueError("original synthetic records must not claim an Internet source")
        if self.provenance is not Provenance.ORIGINAL_SYNTHETIC and not self.source_id:
            raise ValueError("external records require source_id")
        return self


class CandidateRecord(ScenarioRecord):
    """A model-assisted draft awaiting human review. ScenarioRecord forbids the extra
    fields, so gold loaders reject a candidate file instead of reading it as gold."""

    label_source: Literal["model_assisted"]
    group_id: str
    topic: str = Field(pattern=r"^[a-z][a-z_]+$")
    constructions: list[str] = Field(default_factory=list)
    notes: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_group(self):
        if self.group_id != self.scenario_id:
            raise ValueError("group_id must equal scenario_id, the unit that is split and resampled")
        return self


class ExternalTicket(BaseModel):
    """A message from an outside writer. It has no label fields, so nothing can score it."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(pattern=r"^external_\d{3}$")
    writer: str = Field(pattern=r"^writer_[a-z0-9]+$")
    text: str = Field(min_length=1)
    split: Literal[Split.EXTERNAL]
    policy_version: str
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def validate_hash(self):
        if self.content_sha256 != content_hash(self.text):
            raise ValueError("content_sha256 must hash the exact raw text")
        return self


def validate_records(
    records: Sequence[ScenarioRecord],
    *,
    manifest: DatasetManifest | None = None,
    known_source_ids: set[str] | None = None,
) -> list[str]:
    errors: list[str] = []
    surfaces: dict[str, ScenarioRecord] = {}
    groups: dict[str, Split] = {}
    scenario_texts: set[tuple[str, str]] = set()
    normalized: dict[str, ScenarioRecord] = {}
    variants: dict[str, set[Script]] = defaultdict(set)

    for record in records:
        variants[record.scenario_id].add(record.script)
        if record.surface_id in surfaces:
            errors.append(f"duplicate surface_id: {record.surface_id}")
        surfaces[record.surface_id] = record
        previous_split = groups.setdefault(record.scenario_id, record.split)
        if previous_split is not record.split:
            errors.append(f"scenario split mismatch: {record.scenario_id}")
            errors.append(f"duplicate scenario_id across splits: {record.scenario_id}")
        identity = (record.scenario_id, record.content_sha256)
        if identity in scenario_texts:
            errors.append(f"duplicate scenario_id and content: {record.scenario_id}")
        scenario_texts.add(identity)
        key = normalize_for_duplicate(record.text)
        previous = normalized.get(key)
        if previous and previous.scenario_id != record.scenario_id:
            errors.append(
                f"normalized duplicate across scenarios: {previous.surface_id} / {record.surface_id}"
            )
        normalized.setdefault(key, record)
        if record.source_id and known_source_ids is not None and record.source_id not in known_source_ids:
            errors.append(f"unknown source_id: {record.source_id}")

    if manifest and "test" in manifest.complete_splits:
        expected = set(Script)
        for scenario_id, scripts in variants.items():
            if groups[scenario_id] is Split.TEST and scripts != expected:
                errors.append(f"test scenario missing script variants: {scenario_id}")
        test_records = [record for record in records if record.split is Split.TEST]
        by_group: dict[str, list[ScenarioRecord]] = defaultdict(list)
        for record in test_records:
            by_group[record.scenario_id].append(record)
        for scenario_id, group in by_group.items():
            surfaces = {(record.script, record.surface_id) for record in group}
            if len(surfaces) != len(group) or len(group) != len(expected):
                errors.append(f"test scenario requires exactly one surface per script: {scenario_id}")
            labels = {(record.routing, record.urgency, record.needs_review, record.review_reason) for record in group}
            if len(labels) > 1:
                errors.append(f"test scenario inconsistent labels: {scenario_id}")
    return errors
