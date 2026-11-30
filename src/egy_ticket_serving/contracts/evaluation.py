"""Frozen evaluation and workload contracts."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml


class MetricDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    numerator: str = Field(min_length=1)
    denominator: str = Field(min_length=1)


class EvaluationContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal["1.0.0"]
    seed: Literal[42]
    do_sample: bool
    tuning_split: Literal["train", "validation", "test"]
    paired_unit: Literal["scenario_id"]
    split_unit: Literal["scenario_id"]
    bootstrap_seed: Literal[2026]
    bootstrap_resamples: Literal[10000]
    test_reporting: Literal["aggregate_only"]
    metrics: dict[str, MetricDefinition]
    preserve_full_baseline_on_adapter_failure: Literal[True]
    smoke_prompts: str
    test_manifest: str
    success_criteria: dict[str, str]


class Workload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_lengths: Literal[[32, 128, 256]]
    output_budgets: Literal[[8, 32, 64]]
    concurrency: Literal[[1, 2, 4, 8]]
    repetitions: Literal[5]
    cold_start_separate: Literal[True]
    task_workload: Literal["real_short_label_routing_and_urgency_requests"]
    stress_workload: Literal["separate_synthetic_long_generation_requests"]


FROZEN_METRICS = {
    name: MetricDefinition(numerator=numerator, denominator=denominator)
    for name, numerator, denominator in (
        ("routing_macro_f1", "macro_average_of_per_route_f1_over_all_surface_forms", "five_policy_route_classes_with_zero_division_reported"),
        ("urgency_macro_f1", "macro_average_of_per_urgency_f1_over_all_surface_forms", "three_policy_urgency_classes_with_zero_division_reported"),
        ("high_recall", "correctly_predicted_high_on_reviewed_gold_high", "reviewed_gold_urgency_high"),
        ("json_validity", "responses_valid_against_exact_task_json_schema", "all_evaluated_surface_forms"),
        ("review_coverage", "predicted_needs_review_true", "all_evaluated_surface_forms"),
        ("review_recall", "correctly_predicted_needs_review_true", "reviewed_gold_needs_review_true"),
        ("review_precision", "correctly_predicted_needs_review_true", "predicted_needs_review_true"),
        ("review_conditional_accuracy", "correct_task_labels_on_reviewed_gold_needs_review_false", "reviewed_gold_needs_review_false"),
    )
}


def load_evaluation_contract(path: Path) -> EvaluationContract:
    return EvaluationContract.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_workloads(path: Path) -> Workload:
    return Workload.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def validate_contract(contract: EvaluationContract) -> list[str]:
    errors = []
    if contract.do_sample:
        errors.append("evaluation must use greedy decoding, not sampling")
    if contract.tuning_split != "validation":
        errors.append("tuning is restricted to validation, not train or test")
    if contract.split_unit != contract.paired_unit:
        errors.append("split and paired comparison units must match")
    if contract.smoke_prompts == contract.test_manifest:
        errors.append("smoke fixture must not be the frozen test manifest")
    required = {
        "routing_macro_f1", "urgency_macro_f1", "high_recall", "json_validity",
        "review_coverage", "review_recall", "review_precision", "review_conditional_accuracy",
    }
    if set(contract.metrics) != required:
        errors.append(f"metric set must be exactly {sorted(required)}")
    elif contract.metrics != FROZEN_METRICS:
        errors.append("metric definitions must match the frozen formulas and denominators")
    expected_criteria = {
        "adapter_quality": "paired_scenario_bootstrap_evidence_against_best_frozen_validation_prompt",
        "serving_performance": "repeated_matched_environment_evidence_against_full_baseline",
    }
    if contract.success_criteria != expected_criteria:
        errors.append("unsupported success criteria without frozen baseline evidence")
    return errors
