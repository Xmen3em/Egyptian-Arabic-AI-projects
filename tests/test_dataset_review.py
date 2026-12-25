import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from egy_ticket_serving.contracts.dataset import CandidateRecord, Split, content_hash
from egy_ticket_serving.datasets.manifest import build_manifest, dump_records, eligible_records, load_records
from egy_ticket_serving.datasets.review import apply_review_decisions
from evaluation.review_dataset import main as review_command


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


CANDIDATE_LABELS = {"routing": "RETURNS", "urgency": "NORMAL", "needs_review": False, "review_reason": ""}
CANDIDATE_TEXTS = {
    "egyptian_arabic": "عايز أرجع الغلاية",
    "msa": "أريد إرجاع الغلاية",
    "code_switch": "عايز أعمل return للغلاية",
    "arabizi": "3ayez aragga3 el ghallaya",
}


def candidate_source(tmp_path):
    records = [CandidateRecord(
        scenario_id="v2_test_001", group_id="v2_test_001", surface_id=f"v2_test_001_{script}",
        text=text, script=script, dialect=script, split="test", provenance="original_synthetic",
        generation_method="model_assisted_draft", label_source="model_assisted", reviewer_status="draft",
        policy_version="1.0.0", content_sha256=content_hash(text), topic="return_request",
        notes="Return request.", **CANDIDATE_LABELS,
    ) for script, text in CANDIDATE_TEXTS.items()]
    source = tmp_path / "candidates.json"
    source.write_text(dump_records(records), encoding="utf-8")
    return source


def review_candidates(tmp_path, source, *rows):
    decisions = write_decisions(tmp_path, list(rows))
    apply_review_decisions(source, decisions, tmp_path / "history.jsonl", CandidateRecord)
    return load_records(source, CandidateRecord)


def test_group_decision_covers_every_variant_and_logs_each_one(tmp_path):
    source = candidate_source(tmp_path)
    records = review_candidates(tmp_path, source, decision("v2_test_001"))

    assert {(record.reviewer_status, record.reviewer_id) for record in records} == {("reviewed", "initial_user")}
    entries = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [entry["after"]["surface_id"] for entry in entries] == [record.surface_id for record in records]


def test_text_fix_changes_only_the_named_variant(tmp_path):
    source = candidate_source(tmp_path)
    records = review_candidates(tmp_path, source, decision(
        "v2_test_001", "correct", surface_id="v2_test_001_msa", corrections={"text": "أرغب في إرجاع الغلاية"},
    ))

    assert {str(record.script): record.text for record in records} == CANDIDATE_TEXTS | {"msa": "أرغب في إرجاع الغلاية"}


@pytest.mark.parametrize("updates, message", [
    ({"corrections": {"text": "نص واحد"}}, "surface_id"),
    ({"surface_id": "v2_test_001_msa", "corrections": {"urgency": "LOW"}}, "same labels"),
    ({"surface_id": "v2_test_001_french", "corrections": {"text": "نص"}}, "unknown"),
])
def test_fixes_that_would_break_a_matched_group_are_refused(tmp_path, updates, message):
    source = candidate_source(tmp_path)
    original = source.read_bytes()
    with pytest.raises(ValueError, match=message):
        review_candidates(tmp_path, source, decision("v2_test_001", "correct", **updates))
    assert source.read_bytes() == original


def test_candidate_command_reviews_without_writing_a_gold_manifest(tmp_path, capsys):
    source = candidate_source(tmp_path)
    decisions = write_decisions(tmp_path, [decision("v2_test_001")])
    arguments = ["--candidates", "--source", str(source), "--decisions", str(decisions),
                 "--history", str(tmp_path / "history.jsonl")]
    review_command(arguments)
    assert "surface_forms: reviewed=4 draft=0 rejected=0" in capsys.readouterr().out

    with pytest.raises(SystemExit):
        review_command([*arguments, "--manifest", str(tmp_path / "manifest.json")])
    assert not (tmp_path / "manifest.json").exists()
