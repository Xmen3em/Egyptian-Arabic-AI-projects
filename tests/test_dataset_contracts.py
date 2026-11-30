import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Script, Split, validate_records
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.contracts.provenance import SourceApproval, approved_for_fetch


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load(name: str) -> list[ScenarioRecord]:
    return [ScenarioRecord.model_validate(row) for row in json.loads((FIXTURES / name).read_text(encoding="utf-8"))]


def test_valid_two_scenario_fixture():
    records = load("scenarios_valid.json")
    assert len({row.scenario_id for row in records}) == 2
    assert validate_records(records, known_source_ids=set()) == []


def test_variants_cannot_cross_splits():
    records = load("scenarios_leaky.json")
    assert any("scenario split mismatch" in error for error in validate_records(records))


def test_normalized_duplicate_across_splits_is_rejected():
    records = load("scenarios_valid.json")
    changed = records[2].model_copy(update={
        "scenario_id": "scenario_delivery_02",
        "surface_id": "surface_duplicate_03",
        "text": "  أنا عايز أعرف الشحنة فين  ",
        "content_sha256": hashlib.sha256("  أنا عايز أعرف الشحنة فين  ".encode()).hexdigest(),
    })
    errors = validate_records([records[0], records[1], changed])
    assert any("normalized duplicate across scenarios" in error for error in errors)


def test_same_group_variant_with_new_id_is_allowed():
    records = load("scenarios_valid.json")
    variant = records[0].model_copy(update={
        "surface_id": "surface_arabizi_03", "script": Script.ARABIZI,
        "text": "3ayz a3raf el shohna fen",
        "content_sha256": hashlib.sha256("3ayz a3raf el shohna fen".encode()).hexdigest(),
    })
    assert validate_records([*records, variant]) == []


def test_moved_record_cannot_join_scenario_in_another_split():
    records = load("scenarios_valid.json")
    moved = records[2].model_copy(update={
        "scenario_id": "scenario_delivery_01", "surface_id": "surface_moved_03",
        "split": Split.VALIDATION,
    })
    errors = validate_records([records[0], moved])
    assert any("scenario split mismatch" in error for error in errors)


def test_duplicate_surface_id_is_rejected():
    records = load("scenarios_valid.json")
    duplicate = records[0].model_copy(update={"scenario_id": "scenario_other_03"})
    errors = validate_records([records[0], duplicate])
    assert any("duplicate surface_id" in error for error in errors)


def test_duplicate_scenario_content_with_new_surface_id_is_rejected():
    records = load("scenarios_valid.json")
    duplicate = records[2].model_copy(update={"surface_id": "surface_new_04"})
    errors = validate_records([records[2], duplicate])
    assert any("duplicate scenario_id" in error for error in errors)


def test_same_split_duplicate_scenarios_are_rejected():
    records = load("scenarios_valid.json")
    duplicate = records[0].model_copy(update={"scenario_id": "scenario_unrelated", "surface_id": "surface_unrelated"})
    errors = validate_records([records[0], duplicate])
    assert any("normalized duplicate across scenarios" in error for error in errors)


def test_unknown_source_is_rejected():
    records = load("scenarios_valid.json")
    internet = records[0].model_copy(update={"source_id": "unregistered"})
    errors = validate_records([internet], known_source_ids=set())
    assert any("unknown source_id" in error for error in errors)


def test_source_approval_is_explicit():
    source = SourceApproval(
        source_id="public_reviews",
        url="https://example.com/reviews",
        owner="Example",
        license="CC-BY-4.0",
        redistribution="allowed",
        approved=False,
        approval_note="Terms inspected; awaiting project approval.",
    )
    assert approved_for_fetch(source) is False
    assert approved_for_fetch(source.model_copy(update={"approved": True})) is True
    assert approved_for_fetch(source.model_copy(update={"license": "unknown", "approved": True})) is False
    assert approved_for_fetch(source.model_copy(update={"license": "no derivatives", "approved": True})) is False


def test_incomplete_test_forms_require_explicit_declaration():
    records = load("scenarios_valid.json")
    incomplete = DatasetManifest(
        dataset_version="0.1.0",
        policy_version="1.0.0",
        records_sha256="a" * 64,
        split_manifest_sha256="b" * 64,
        source_registry_sha256="c" * 64,
        created_at="2026-11-29T00:00:00Z",
        reviewer_count=0,
        complete_splits=[],
    )
    test_text = "المنتج متوفر باللون الأسود؟"
    test_record = records[0].model_copy(update={
        "scenario_id": "scenario_test_03",
        "surface_id": "surface_test_03",
        "text": test_text,
        "split": Split.TEST,
        "content_sha256": hashlib.sha256(test_text.encode()).hexdigest(),
    })
    records = [test_record]
    assert validate_records(records, manifest=incomplete) == []
    complete = incomplete.model_copy(update={"complete_splits": ["test"]})
    assert any("missing script variants" in error for error in validate_records(records, manifest=complete))
    other_split = incomplete.model_copy(update={"complete_splits": ["validation"]})
    assert validate_records(records, manifest=other_split) == []
    duplicate_script = records[0].model_copy(update={"surface_id": "surface_test_04"})
    assert any("exactly one" in error for error in validate_records([*records, duplicate_script], manifest=complete))
    mismatched = records[0].model_copy(update={"script": Script.MSA, "surface_id": "surface_test_msa", "urgency": "HIGH"})
    assert any("inconsistent labels" in error for error in validate_records([records[0], mismatched], manifest=complete))


def test_review_reason_must_follow_policy_vocabulary():
    raw = json.loads((FIXTURES / "scenarios_valid.json").read_text(encoding="utf-8"))[0]
    raw["review_reason"] = "free form explanation"
    with pytest.raises(ValidationError, match="review_reason"):
        ScenarioRecord.model_validate(raw)
    raw["review_reason"] = "insufficient_information"
    with pytest.raises(ValidationError, match="needs_review=false"):
        ScenarioRecord.model_validate(raw)


def test_reviewed_record_requires_reviewer():
    raw = json.loads((FIXTURES / "scenarios_valid.json").read_text(encoding="utf-8"))[0]
    raw["reviewer_status"] = "reviewed"
    with pytest.raises(ValidationError, match="reviewer_id"):
        ScenarioRecord.model_validate(raw)


def test_wrong_raw_hash_is_rejected():
    raw = json.loads((FIXTURES / "scenarios_valid.json").read_text(encoding="utf-8"))[0]
    raw["content_sha256"] = "0" * 64
    with pytest.raises(ValidationError, match="content_sha256"):
        ScenarioRecord.model_validate(raw)


def test_leaky_fixture_is_not_a_valid_dataset():
    assert validate_records(load("scenarios_leaky.json"))
