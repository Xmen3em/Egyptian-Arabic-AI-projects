"""Promoting human-approved candidates into a new dataset version, without touching the old one."""

import json
from pathlib import Path

import pytest

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.contracts.policy import ReviewStatus
from egy_ticket_serving.datasets.manifest import build_manifest, load_records, validate_development
from evaluation.draft_scenarios import read_source, write_candidates
from evaluation.promote_candidates import APPROVED_NOT_BLIND, main, promote


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "development-v1.draft.json"
V1_SPLITS = ROOT / "configs" / "development-splits-v1.json"
SOURCES = ROOT / "configs" / "sources-v1.yaml"
V2 = ROOT / "data" / "development-v2.json"
V2_SPLITS = ROOT / "configs" / "development-splits-v2.json"
V2_MANIFEST = ROOT / "artifacts" / "public" / "development-manifest-v2.json"

HEADER = "route|urgency|reason|topic|tags|script|text|note"
ROWS = [
    "PRODUCT|LOW||specification||egyptian_arabic|الخلاط الجديد ده كام وات؟|Note.",
    "DELIVERY|NORMAL||late_delivery||egyptian_arabic|طرد النجفة متأخر بقاله أسبوع|Note.",
    "RETURNS|NORMAL||return_request||egyptian_arabic|عايز أرجع النجفة عشان لونها مش عاجبني|Note.",
]


def candidates(tmp_path, *statuses, split=Split.VALIDATION):
    path = tmp_path / f"{split}.psv"
    path.write_text("\n".join([HEADER, *ROWS[:len(statuses)]]) + "\n", encoding="utf-8")
    return [
        record.model_copy(update={
            "reviewer_status": ReviewStatus(status),
            "reviewer_id": None if status == "draft" else "initial_user",
        })
        for record, status in zip(read_source(path, split), statuses, strict=True)
    ]


def test_only_reviewed_records_are_added_after_an_unchanged_base(tmp_path):
    base = load_records(V1)
    reviewed, rejected = candidates(tmp_path, "reviewed", "rejected")
    promoted = promote(base, [reviewed, rejected], Split.VALIDATION)
    assert promoted[:len(base)] == base
    (added,) = promoted[len(base):]
    assert type(added) is ScenarioRecord
    assert (added.scenario_id, added.text, added.routing) == (reviewed.scenario_id, reviewed.text, reviewed.routing)
    assert (added.reviewer_status, added.reviewer_id) == (ReviewStatus.REVIEWED, "initial_user")


def test_promoted_records_say_they_were_not_labelled_blind(tmp_path):
    (added,) = promote([], candidates(tmp_path, "reviewed"), Split.VALIDATION)
    assert added.generation_method == APPROVED_NOT_BLIND
    assert APPROVED_NOT_BLIND not in {record.generation_method for record in load_records(V1)}


def test_a_partly_reviewed_split_is_refused(tmp_path):
    with pytest.raises(ValueError, match="still draft"):
        promote([], candidates(tmp_path, "reviewed", "draft"), Split.VALIDATION)


def test_drafts_in_other_splits_neither_block_nor_enter(tmp_path):
    train = candidates(tmp_path, "draft", split=Split.TRAIN)
    promoted = promote([], candidates(tmp_path, "reviewed") + train, Split.VALIDATION)
    assert [record.split for record in promoted] == [Split.VALIDATION]


def test_a_text_already_in_the_base_is_refused(tmp_path):
    (record,) = candidates(tmp_path, "reviewed")
    base = [ScenarioRecord.model_validate(
        load_records(V1)[0].model_dump() | {"text": record.text, "content_sha256": record.content_sha256})]
    with pytest.raises(ValueError, match="duplicate"):
        promote(base, [record], Split.VALIDATION)


def test_command_writes_bound_files_and_refuses_to_overwrite(tmp_path):
    source = tmp_path / "candidates.json"
    write_candidates(candidates(tmp_path, "reviewed", "reviewed"), source)
    outputs = {name: tmp_path / name for name in ("records.json", "splits.json", "manifest.json")}
    arguments = [
        "--base", str(V1), "--candidates", str(source), "--split", "validation", "--dataset-version", "2.0.0",
        "--output", str(outputs["records.json"]), "--splits-output", str(outputs["splits.json"]),
        "--manifest", str(outputs["manifest.json"]), "--sources", str(SOURCES),
    ]
    main(arguments)
    manifest = DatasetManifest.model_validate_json(outputs["manifest.json"].read_text(encoding="utf-8"))
    assert manifest.dataset_version == "2.0.0"
    errors = validate_development(
        load_records(outputs["records.json"]), manifest, outputs["records.json"], outputs["splits.json"], SOURCES)
    assert errors == ["validation must contain exactly 149 scenarios"]

    before = {name: path.read_bytes() for name, path in outputs.items()}
    outputs["records.json"].unlink()
    with pytest.raises(SystemExit) as refused:
        main(arguments)
    assert refused.value.code == 2
    assert not outputs["records.json"].exists()
    assert outputs["splits.json"].read_bytes() == before["splits.json"]


def test_expected_size_comes_from_the_dataset_version():
    records = load_records(V1)
    manifest = build_manifest(V1, V1_SPLITS, SOURCES, "2026-11-30T00:00:00Z")
    relabelled = manifest.model_copy(update={"dataset_version": "2.0.0"})
    unknown = manifest.model_copy(update={"dataset_version": "9.9.9"})
    assert validate_development(records, manifest, V1, V1_SPLITS, SOURCES) == []
    assert validate_development(records, relabelled, V1, V1_SPLITS, SOURCES) == [
        "validation must contain exactly 149 scenarios"]
    assert "unknown dataset_version: 9.9.9" in validate_development(records, unknown, V1, V1_SPLITS, SOURCES)


def test_published_v2_is_v1_plus_the_approved_validation_scenarios():
    records = load_records(V2)
    manifest = DatasetManifest.model_validate(json.loads(V2_MANIFEST.read_text(encoding="utf-8")))
    assert validate_development(records, manifest, V2, V2_SPLITS, SOURCES) == []
    assert manifest.dataset_version == "2.0.0"

    base = load_records(V1)
    changed = {old.scenario_id: new for old, new in zip(base, records) if old != new}
    assert list(changed) == ["dev_validation_017"]
    assert changed["dev_validation_017"].urgency == "NORMAL"
    added = records[len(base):]
    assert len(added) == 129
    assert {(record.split, record.generation_method, record.reviewer_id) for record in added} == {
        (Split.VALIDATION, APPROVED_NOT_BLIND, "initial_user")}


def test_published_v3_adds_only_reviewed_train_scenarios_to_v2():
    path, splits = ROOT / "data" / "development-v3.json", ROOT / "configs" / "development-splits-v3.json"
    manifest = DatasetManifest.model_validate_json(
        (ROOT / "artifacts" / "public" / "development-manifest-v3.json").read_text(encoding="utf-8"))
    records = load_records(path)
    assert validate_development(records, manifest, path, splits, SOURCES) == []
    assert manifest.dataset_version == "3.0.0"
    base = load_records(V2)
    added = records[len(base):]
    assert records[:len(base)] == base
    assert len(added) == 213
    assert {(record.split, record.generation_method, record.reviewer_id) for record in added} == {
        (Split.TRAIN, APPROVED_NOT_BLIND, "initial_user")}
