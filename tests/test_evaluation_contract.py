from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from egy_ticket_serving.contracts.evaluation import (
    EvaluationContract,
    MetricDefinition,
    Workload,
    load_evaluation_contract,
    load_workloads,
    validate_contract,
)


ROOT = Path(__file__).resolve().parents[1]


def test_frozen_metrics_seeds_and_test_custody():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    assert validate_contract(contract) == []
    assert contract.seed == 42
    assert contract.do_sample is False
    assert contract.tuning_split == "validation"
    assert contract.paired_unit == "scenario_id"
    assert contract.bootstrap_seed == 2026
    assert contract.bootstrap_resamples == 10000
    assert contract.test_reporting == "aggregate_only"
    assert contract.metrics["high_recall"].denominator == "reviewed_gold_urgency_high"
    assert contract.metrics["review_coverage"].denominator == "all_evaluated_surface_forms"
    assert contract.metrics["review_recall"].denominator == "reviewed_gold_needs_review_true"
    assert contract.metrics["review_precision"].denominator == "predicted_needs_review_true"
    assert contract.metrics["review_conditional_accuracy"].denominator == "reviewed_gold_needs_review_false"
    assert contract.preserve_full_baseline_on_adapter_failure is True
    assert contract.smoke_prompts != contract.test_manifest


def test_frozen_workload_grid():
    workload = load_workloads(ROOT / "configs" / "workloads-v1.yaml")
    assert workload.prompt_lengths == [32, 128, 256]
    assert workload.output_budgets == [8, 32, 64]
    assert workload.concurrency == [1, 2, 4, 8]
    assert workload.repetitions == 5
    assert workload.cold_start_separate is True
    assert workload.task_workload != workload.stress_workload


def test_sampling_and_test_tuning_are_rejected():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    sampled = contract.model_copy(update={"do_sample": True})
    tuned_test = contract.model_copy(update={"tuning_split": "test"})
    assert "greedy" in " ".join(validate_contract(sampled))
    assert "validation" in " ".join(validate_contract(tuned_test))


def test_evidence_does_not_claim_future_work():
    text = (ROOT / "docs" / "evidence.md").read_text(encoding="utf-8")
    for phase in range(9):
        assert f"P{phase}" in text
    assert "single-reviewer" in text
    assert "Blocked" in text
    assert "17 / 20" in text


def test_evaluation_contract_rejects_missing_denominator():
    raw = yaml.safe_load((ROOT / "configs" / "evaluation-v1.yaml").read_text(encoding="utf-8"))
    del raw["metrics"]["high_recall"]["denominator"]
    with pytest.raises(ValidationError, match="denominator"):
        EvaluationContract.model_validate(raw)


def test_workload_rejects_four_repetitions():
    raw = yaml.safe_load((ROOT / "configs" / "workloads-v1.yaml").read_text(encoding="utf-8"))
    raw["repetitions"] = 4
    with pytest.raises(ValidationError, match="repetitions"):
        Workload.model_validate(raw)


def test_missing_required_metric_returns_validation_error():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    metrics = dict(contract.metrics)
    del metrics["high_recall"]
    invalid = contract.model_copy(update={"metrics": metrics})
    assert any("metric set" in error for error in validate_contract(invalid))


def test_editing_a_frozen_metric_definition_returns_validation_error():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    metrics = dict(contract.metrics)
    metrics["json_validity"] = MetricDefinition(
        numerator="only_successful_examples", denominator="only_successful_examples"
    )
    invalid = contract.model_copy(update={"metrics": metrics})
    assert any("metric definitions" in error for error in validate_contract(invalid))


def test_unlisted_review_metric_returns_validation_error():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    metrics = dict(contract.metrics)
    metrics["review_false_positive_rate"] = MetricDefinition(
        numerator="incorrect_review_flags", denominator="reviewed_gold_needs_review_false"
    )
    invalid = contract.model_copy(update={"metrics": metrics})
    assert any("metric set" in error for error in validate_contract(invalid))


def test_unsupported_numeric_success_threshold_is_rejected():
    contract = load_evaluation_contract(ROOT / "configs" / "evaluation-v1.yaml")
    invalid = contract.model_copy(update={"success_criteria": {"macro_f1": ">0.99 baseline"}})
    assert any("unsupported" in error for error in validate_contract(invalid))
