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

    prompt_lengths: list[int]
    output_budgets: list[int]
    concurrency: list[int]
    repetitions: Literal[5]
    cold_start_separate: Literal[True]
    task_workload: str
    stress_workload: str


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
        "routing_macro_f1", "urgency_macro_f1", "high_recall", "json_validity", "review_coverage"
    }
    if set(contract.metrics) != required:
        errors.append(f"metric set must be exactly {sorted(required)}")
    if contract.metrics["high_recall"].denominator != "reviewed_gold_urgency_high":
        errors.append("HIGH recall denominator must be reviewed gold HIGH examples")
    for name, criterion in contract.success_criteria.items():
        if "baseline" not in criterion and "evidence" not in criterion:
            errors.append(f"unsupported success threshold without baseline evidence: {name}")
    return errors
