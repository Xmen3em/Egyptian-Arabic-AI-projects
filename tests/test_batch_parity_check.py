"""Admission budget and stop-reason reporting in evaluation/check_batch_parity.py."""

import json
from pathlib import Path

import pytest

from egy_ticket_serving.config import get_settings, override_settings
from evaluation.check_batch_parity import build_report, resolve_budget, run_identity, stop_reason_counts


IDENTITY_KEYS = {"model_id", "model_revision", "model_manifest", "model_file_sha256", "environment"}
ENVIRONMENT_KEYS = {"python", "torch", "transformers", "dtype", "device", "attn_implementation", "torch_num_threads"}


def test_budget_defaults_to_the_configured_max_batch_tokens():
    assert resolve_budget(None) == get_settings().serving.max_batch_tokens
    with override_settings(serving={"max_batch_tokens": 999}):
        assert resolve_budget(None) == 999


def test_explicit_budget_wins():
    assert resolve_budget(6336) == 6336


def test_stop_reasons_are_counted_so_a_cap_stop_is_visible():
    outputs = {"a": {"stop_reason": "eos"}, "b": {"stop_reason": "eos"}, "c": {"stop_reason": "max_new_tokens"},
               "d": {"stop_reason": None}}
    assert stop_reason_counts(outputs) == {"None": 1, "eos": 2, "max_new_tokens": 1}


def test_identity_is_read_from_the_pinned_manifest_and_environment_records():
    manifest = json.loads(Path("configs/model-manifest.json").read_text(encoding="utf-8"))
    identity = run_identity()
    assert set(identity) == IDENTITY_KEYS
    assert set(identity["environment"]) == ENVIRONMENT_KEYS
    assert identity["model_revision"] == manifest["revision"] == get_settings().model.revision
    assert identity["model_file_sha256"] == manifest["file_sha256"]


def test_report_carries_the_identity_block(tmp_path):
    data = tmp_path / "data.json"
    data.write_text("[]", encoding="utf-8")
    report = build_report(batch_size=8, budget=2048, explicit_budget=False, data_path=data, summary=[], mismatches=[])
    assert IDENTITY_KEYS <= set(report)
    assert {key: report[key] for key in IDENTITY_KEYS} == run_identity()


@pytest.mark.parametrize("name", ["batch-parity-v2.json", "batch-parity-v2-budget6336.json"])
def test_committed_v2_parity_artifacts_carry_the_identity_block(name):
    report = json.loads((Path("artifacts/public") / name).read_text(encoding="utf-8"))
    assert {key: report[key] for key in IDENTITY_KEYS} == run_identity()
    assert "added" in report["identity_added_note"] and "without re-running" in report["identity_added_note"]
