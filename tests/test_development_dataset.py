import hashlib
import json
from pathlib import Path

from egy_ticket_serving.contracts.dataset import Provenance, Split, normalize_for_duplicate
from egy_ticket_serving.contracts.policy import ReviewReason, ReviewStatus, RoutingLabel, UrgencyLabel
from egy_ticket_serving.datasets.manifest import (
    _near_duplicate_candidates,
    build_manifest,
    eligible_records,
    load_records,
    validate_development,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "development-v1.draft.json"
SPLITS = ROOT / "configs" / "development-splits-v1.json"
SOURCES = ROOT / "configs" / "sources-v1.yaml"


def test_development_source_has_forty_distinct_coverage_records():
    records = load_records(DATA)
    assert len(records) == 40
    assert len({record.scenario_id for record in records}) == 40
    assert len({record.surface_id for record in records}) == 40
    assert all(
        (record.reviewer_status is ReviewStatus.DRAFT and record.reviewer_id is None)
        or (record.reviewer_status is ReviewStatus.REVIEWED and record.reviewer_id == "initial_user")
        for record in records
    )
    assert all(record.provenance is Provenance.ORIGINAL_SYNTHETIC for record in records)
    assert not [record for record in records if record.split is Split.TEST]
    for split in (Split.TRAIN, Split.VALIDATION):
        group = [record for record in records if record.split is split]
        assert len(group) == 20
        assert {record.routing for record in group} == set(RoutingLabel)
        assert {record.urgency for record in group} == set(UrgencyLabel)
        assert {record.script for record in group} == {
            "egyptian_arabic", "msa", "code_switch", "arabizi",
        }
        assert {record.review_reason for record in group if record.needs_review} == {
            reason for reason in ReviewReason if reason is not ReviewReason.NONE
        }


def test_development_text_does_not_copy_policy_or_smoke_cases():
    records = load_records(DATA)
    policy = json.loads((ROOT / "data" / "policy_cases.json").read_text(encoding="utf-8"))
    smoke = json.loads((ROOT / "evaluation" / "smoke_prompts.json").read_text(encoding="utf-8"))
    existing = {normalize_for_duplicate(case["text"]) for case in [*policy, *smoke]}
    assert not existing.intersection(normalize_for_duplicate(record.text) for record in records)


def test_only_reviewed_records_in_requested_split_are_eligible():
    records = load_records(DATA)[:3]
    drafts = [record.model_copy(update={"reviewer_status": ReviewStatus.DRAFT, "reviewer_id": None}) for record in records]
    approved = drafts[0].model_copy(update={"reviewer_status": ReviewStatus.REVIEWED, "reviewer_id": "initial_user"})
    rejected = drafts[1].model_copy(update={"reviewer_status": ReviewStatus.REJECTED, "reviewer_id": "initial_user"})
    eligible = eligible_records([approved, rejected, drafts[2]], Split.TRAIN)
    assert [record.scenario_id for record in eligible] == [approved.scenario_id]


def test_manifest_binds_exact_active_source_and_split_assignments():
    manifest = build_manifest(DATA, SPLITS, SOURCES, "2026-11-30T00:00:00Z")
    assert validate_development(load_records(DATA), manifest, DATA, SPLITS, SOURCES) == []
    assert manifest.reviewer_count == 1
    assert manifest.complete_splits == ["train", "validation"]
    changed = manifest.model_copy(update={"records_sha256": "0" * 64})
    assert any("records_sha256" in error for error in validate_development(load_records(DATA), changed, DATA, SPLITS, SOURCES))
    changed_splits = manifest.model_copy(update={"split_manifest_sha256": "0" * 64})
    changed_sources = manifest.model_copy(update={"source_registry_sha256": "0" * 64})
    assert any("split_manifest_sha256" in error for error in validate_development(load_records(DATA), changed_splits, DATA, SPLITS, SOURCES))
    assert any("source_registry_sha256" in error for error in validate_development(load_records(DATA), changed_sources, DATA, SPLITS, SOURCES))


def test_near_duplicate_is_a_review_candidate_not_semantic_equivalence():
    records = load_records(DATA)
    duplicate = records[20].model_copy(update={
        "scenario_id": "scenario_near_duplicate",
        "surface_id": "surface_near_duplicate",
        "text": records[0].text.replace("أوردر", "اوردر", 1),
        "content_sha256": hashlib.sha256(records[20].text.replace("أوردر", "اوردر", 1).encode()).hexdigest(),
    })
    assert normalize_for_duplicate(records[20].text) != normalize_for_duplicate(duplicate.text)
    assert "أوردر" in records[20].text
    variant_records = [records[0], duplicate]
    candidates = _near_duplicate_candidates(variant_records)
    assert candidates == [{
        "first_surface_id": records[0].surface_id,
        "second_surface_id": duplicate.surface_id,
        "reason": "normalized_arabic_orthography_requires_human_review",
    }]



def test_near_duplicate_candidate_detection_does_not_change_source(tmp_path):
    source = tmp_path / "records.json"
    source.write_text(DATA.read_text(encoding="utf-8"), encoding="utf-8")
    manifest = build_manifest(source, SPLITS, SOURCES, "2026-11-30T00:00:00Z")
    assert isinstance(manifest.near_duplicate_candidates, list)
    assert len(load_records(source)) == 40
