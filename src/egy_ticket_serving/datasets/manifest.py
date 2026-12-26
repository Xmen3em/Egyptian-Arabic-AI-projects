"""Active-source manifests and reviewed-record eligibility for development data."""

from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import unicodedata

import yaml

from egy_ticket_serving.contracts.dataset import (
    Provenance,
    ScenarioRecord,
    Split,
    normalize_for_duplicate,
    validate_records,
)
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.contracts.policy import ReviewReason, ReviewStatus, RoutingLabel, UrgencyLabel


# Scenario counts each published version must have, so a lost or added record is caught.
EXPECTED_SCENARIOS = {
    "1.0.0": {Split.TRAIN: 20, Split.VALIDATION: 20},
    "2.0.0": {Split.TRAIN: 20, Split.VALIDATION: 149},
    "3.0.0": {Split.TRAIN: 233, Split.VALIDATION: 149},
}


def load_records[Record: ScenarioRecord](
    path: Path, record_type: type[Record] = ScenarioRecord, *, final_test: bool = False
) -> list[Record]:
    """Load a dataset. Gold files that hold test tickets are refused unless final_test is set.
    External tickets are always refused: no scoring of them has been agreed yet.

    Candidate files are exempt: a human has to review test drafts, and no scoring code can read
    that format as gold.
    """
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("dataset source must be a JSON array")
    records = [record_type.model_validate(row) for row in rows]
    if external := sum(record.split is Split.EXTERNAL for record in records):
        raise ValueError(f"{path} holds {external} external ticket(s), which are locked until their one evaluation")
    locked = sum(record.split is Split.TEST for record in records)
    if locked and not final_test and record_type is ScenarioRecord:
        raise ValueError(f"{path} holds {locked} test ticket(s); pass --final-test only for the one final evaluation")
    return records


def dump_records(records: Sequence[ScenarioRecord]) -> str:
    return "[\n" + ",\n".join("  " + record.model_dump_json() for record in records) + "\n]\n"


def eligible_records(records: Sequence[ScenarioRecord], split: Split) -> list[ScenarioRecord]:
    return [
        record for record in records
        if record.split is split and record.reviewer_status is ReviewStatus.REVIEWED
    ]


def arabic_fold(text: str) -> str:
    normalized = unicodedata.normalize("NFC", normalize_for_duplicate(text))
    return normalized.translate(str.maketrans("أإآٱةى", "ااااهي"))


def _near_duplicate_candidates(records: Sequence[ScenarioRecord]) -> list[dict[str, str]]:
    folded: dict[str, ScenarioRecord] = {}
    candidates = []
    for record in records:
        key = arabic_fold(record.text)
        previous = folded.get(key)
        if previous and previous.scenario_id != record.scenario_id:
            candidates.append({
                "first_surface_id": previous.surface_id,
                "second_surface_id": record.surface_id,
                "reason": "normalized_arabic_orthography_requires_human_review",
            })
        folded.setdefault(key, record)
    return candidates


def build_manifest(
    records_path: Path, splits_path: Path, sources_path: Path, created_at: str, dataset_version: str = "1.0.0"
) -> DatasetManifest:
    records = load_records(records_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    expected = {record.scenario_id: record.split.value for record in records}
    if splits != expected:
        raise ValueError("split manifest must exactly match active scenario assignments")
    source_registry = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    if not isinstance(source_registry, dict) or set(source_registry) != {"sources"} or source_registry["sources"] != []:
        raise ValueError("development data requires an empty approved-source registry")
    if len(records) != len(expected):
        raise ValueError("active dataset must have unique scenario IDs")
    reviewer_count = len({record.reviewer_id for record in records if record.reviewer_status == "reviewed"})
    complete_splits = []
    for split in (Split.TRAIN, Split.VALIDATION):
        group = [record for record in records if record.split is split]
        if group and all(record.reviewer_status == "reviewed" for record in group):
            complete_splits.append(split.value)
    return DatasetManifest(
        dataset_version=dataset_version,
        policy_version="1.0.0",
        records_sha256=hashlib.sha256(records_path.read_bytes()).hexdigest(),
        split_manifest_sha256=hashlib.sha256(splits_path.read_bytes()).hexdigest(),
        source_registry_sha256=hashlib.sha256(sources_path.read_bytes()).hexdigest(),
        created_at=created_at,
        reviewer_count=reviewer_count,
        complete_splits=complete_splits,
        scenario_splits=expected,
        near_duplicate_candidates=_near_duplicate_candidates(records),
    )


def _coverage_errors(records: Sequence[ScenarioRecord], dataset_version: str) -> list[str]:
    if dataset_version not in EXPECTED_SCENARIOS:
        return [f"unknown dataset_version: {dataset_version}"]
    errors = []
    for split, expected in EXPECTED_SCENARIOS[dataset_version].items():
        group = [record for record in records if record.split is split]
        if len(group) != expected:
            errors.append(f"{split.value} must contain exactly {expected} scenarios")
        if {record.routing for record in group} != set(RoutingLabel):
            errors.append(f"{split.value} must cover every route")
        if {record.urgency for record in group} != set(UrgencyLabel):
            errors.append(f"{split.value} must cover every urgency")
        if {record.review_reason for record in group if record.needs_review} != set(ReviewReason) - {ReviewReason.NONE}:
            errors.append(f"{split.value} must cover every review reason")
        if len({record.script for record in group}) != 4:
            errors.append(f"{split.value} must cover all four scripts")
    return errors


def validate_development(
    records: Sequence[ScenarioRecord],
    manifest: DatasetManifest,
    records_path: Path,
    splits_path: Path,
    sources_path: Path,
) -> list[str]:
    errors = validate_records(records, manifest=manifest, known_source_ids=set())
    active_hash = hashlib.sha256(records_path.read_bytes()).hexdigest()
    if active_hash != manifest.records_sha256:
        errors.append("records_sha256 does not bind the active source bytes")
    if hashlib.sha256(splits_path.read_bytes()).hexdigest() != manifest.split_manifest_sha256:
        errors.append("split_manifest_sha256 does not bind the active split file")
    if hashlib.sha256(sources_path.read_bytes()).hexdigest() != manifest.source_registry_sha256:
        errors.append("source_registry_sha256 does not bind the active source registry")
    expected_splits = {record.scenario_id: record.split.value for record in records}
    if manifest.scenario_splits != expected_splits:
        errors.append("scenario_splits does not match active source")
    if any(record.split is Split.TEST for record in records):
        errors.append("development source must not contain frozen-test records")
    if any(record.provenance is not Provenance.ORIGINAL_SYNTHETIC for record in records):
        errors.append("development source must contain only original synthetic records")
    if manifest.reviewer_count != len({record.reviewer_id for record in records if record.reviewer_status == "reviewed"}):
        errors.append("manifest reviewer_count does not match active source")
    return [*errors, *_coverage_errors(records, manifest.dataset_version)]
