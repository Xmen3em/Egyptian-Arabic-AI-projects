import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import build_manifest, eligible_records, load_records
from egy_ticket_serving.datasets.review import apply_review_decisions


ROOT = Path(__file__).resolve().parents[1]


def source_copy(tmp_path):
    source = tmp_path / "development.json"
    source.write_text((ROOT / "data" / "development-v1.draft.json").read_text(encoding="utf-8"), encoding="utf-8")
    records = load_records(source)
    source.write_text(json.dumps([
        record.model_dump(mode="json") | {"reviewer_status": "draft", "reviewer_id": None}
        for record in records
    ], ensure_ascii=False), encoding="utf-8")
    return source


def write_decisions(tmp_path, rows):
    path = tmp_path / "decisions.json"
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return path


def decision(scenario_id="dev_train_001", action="reviewed", **updates):
    return {"scenario_id": scenario_id, "decision": action, "reviewer_id": "initial_user", **updates}


def test_explicit_review_changes_only_selected_draft_records(tmp_path):
    source = source_copy(tmp_path)
    decisions = write_decisions(tmp_path, [decision(), decision("dev_train_002", "rejected")])
    summary = apply_review_decisions(source, decisions, tmp_path / "history.jsonl")
    records = load_records(source)
    assert summary.reviewed == 1 and summary.rejected == 1
    assert records[0].reviewer_status == "reviewed"
    assert records[0].reviewer_id == "initial_user"
    assert records[1].reviewer_status == "rejected"
    assert records[2].reviewer_status == "draft"
    assert [record.scenario_id for record in eligible_records(records, Split.TRAIN)] == ["dev_train_001"]
    assert not eligible_records([records[1]], Split.TRAIN)


@pytest.mark.parametrize("updates", [
    {"scenario_id": "unknown_scenario"},
    {"reviewer_id": None},
    {"corrections": {"routing": "UNKNOWN"}},
    {"corrections": {"scenario_id": "renamed"}},
    {"corrections": {"split": "test"}},
    {"corrections": {"provenance": "internet_derived"}},
])
def test_invalid_decisions_leave_source_and_history_unchanged(tmp_path, updates):
    source = source_copy(tmp_path)
    original = source.read_bytes()
    decisions = write_decisions(tmp_path, [decision(**updates)])
    history = tmp_path / "history.jsonl"
    with pytest.raises((ValueError, ValidationError)):
        apply_review_decisions(source, decisions, history)
    assert source.read_bytes() == original
    assert not history.exists()


def test_correction_preserves_history_and_requires_second_review(tmp_path):
    source = source_copy(tmp_path)
    history = tmp_path / "history.jsonl"
    decisions = write_decisions(tmp_path, [decision(action="correct", corrections={
        "text": "ظهر خصمان متطابقان في كشف الحساب لطلب واحد.",
    })])
    summary = apply_review_decisions(source, decisions, history)
    corrected = load_records(source)[0]
    assert summary.corrected == 1
    assert corrected.reviewer_status == "draft"
    assert corrected.reviewer_id is None
    assert corrected.content_sha256 != "0" * 64
    entries = [json.loads(line) for line in history.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1
    assert entries[0]["changed_fields"] == ["text", "content_sha256"]
    assert entries[0]["before"]["text"] != entries[0]["after"]["text"]
    assert entries[0]["reviewer_id"] == "initial_user"
    assert entries[0]["timestamp"].endswith("+00:00")
    old_manifest = build_manifest(
        ROOT / "data" / "development-v1.draft.json",
        ROOT / "configs" / "development-splits-v1.json",
        ROOT / "configs" / "sources-v1.yaml",
        "2026-11-30T00:00:00Z",
    )
    new_manifest = build_manifest(
        source,
        ROOT / "configs" / "development-splits-v1.json",
        ROOT / "configs" / "sources-v1.yaml",
        "2026-11-30T00:00:00Z",
    )
    assert old_manifest.records_sha256 != new_manifest.records_sha256
    review = write_decisions(tmp_path, [decision()])
    apply_review_decisions(source, review, history)
    assert load_records(source)[0].reviewer_status == "reviewed"
    assert len(history.read_text(encoding="utf-8").splitlines()) == 2


def test_empty_decision_batch_is_rejected(tmp_path):
    source = source_copy(tmp_path)
    decisions = write_decisions(tmp_path, [])
    with pytest.raises(ValueError, match="decision"):
        apply_review_decisions(source, decisions, tmp_path / "history.jsonl")
