import json
from pathlib import Path

import pytest

from egy_ticket_serving.datasets.manifest import build_manifest, load_records
from evaluation.run_baselines import generate_baseline_evidence


ROOT = Path(__file__).resolve().parents[1]


def fixture_paths(tmp_path):
    source = tmp_path / "development.json"
    source.write_text((ROOT / "data" / "development-v1.draft.json").read_text(encoding="utf-8"), encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    manifest = build_manifest(
        source, ROOT / "configs" / "development-splits-v1.json",
        ROOT / "configs" / "sources-v1.yaml", "2026-11-30T00:00:00Z",
    )
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    return source, manifest_path


def test_draft_records_fail_before_quality_report_or_predictions(tmp_path):
    source, manifest = fixture_paths(tmp_path)
    records = load_records(source)
    source.write_text(json.dumps([
        record.model_dump(mode="json") | {"reviewer_status": "draft", "reviewer_id": None}
        for record in records
    ], ensure_ascii=False), encoding="utf-8")
    manifest.write_text(build_manifest(
        source, ROOT / "configs" / "development-splits-v1.json",
        ROOT / "configs" / "sources-v1.yaml", "2026-11-30T00:00:00Z",
    ).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="all 40 reviewed"):
        generate_baseline_evidence(
            source, manifest, ROOT / "configs" / "baselines-v1.yaml",
            tmp_path / "report.json", tmp_path / "predictions.jsonl",
        )
    assert not (tmp_path / "report.json").exists()
    assert not (tmp_path / "predictions.jsonl").exists()


def test_reviewed_copy_report_has_hashes_counts_and_package_versions(tmp_path):
    source, manifest_path = fixture_paths(tmp_path)
    records = load_records(source)
    source.write_text(json.dumps([
        record.model_dump(mode="json") | {"reviewer_status": "reviewed", "reviewer_id": "initial_user"}
        for record in records
    ], ensure_ascii=False), encoding="utf-8")
    manifest = build_manifest(
        source, ROOT / "configs" / "development-splits-v1.json",
        ROOT / "configs" / "sources-v1.yaml", "2026-11-30T00:00:00Z",
    )
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    report = generate_baseline_evidence(
        source, manifest_path, ROOT / "configs" / "baselines-v1.yaml",
        tmp_path / "report.json", tmp_path / "predictions.jsonl",
    )
    assert report["kind"] == "validation_not_frozen_test"
    assert report["reviewed_train"] == 20 and report["reviewed_validation"] == 20
    assert report["reviewer_count"] == 1
    assert len(report["data_sha256"]) == 64
    assert len(report["manifest_sha256"]) == 64
    assert len(report["config_sha256"]) == 64
    assert report["packages"]["scikit-learn"] == "1.9.1"
    assert set(report["models"]) == {"majority", "keyword", "tfidf"}
    assert len((tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 180
    assert "test_records" not in report


def test_baseline_evidence_is_labeled_validation_not_frozen_test():
    report = json.loads((ROOT / "artifacts" / "public" / "prompt-validation-v1.json").read_text(encoding="utf-8"))
    assert report["kind"] == "validation_not_frozen_test"
    assert report["reviewed_train"] == 20 and report["reviewed_validation"] == 20
    results = (ROOT / "docs" / "baseline-results.md").read_text(encoding="utf-8")
    assert "There are **zero test records**" in results


def test_baselines_accept_dataset_v2_with_its_own_split_file(tmp_path):
    report = generate_baseline_evidence(
        ROOT / "data" / "development-v2.json", ROOT / "artifacts" / "public" / "development-manifest-v2.json",
        ROOT / "configs" / "baselines-v1.yaml", tmp_path / "report.json", tmp_path / "predictions.jsonl",
        ROOT / "configs" / "development-splits-v2.json",
    )
    assert (report["reviewed_train"], report["reviewed_validation"]) == (20, 149)
    assert len((tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) == 149 * 3 * 3
