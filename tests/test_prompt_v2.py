"""Prompt version 2: new urgency rules beside an unchanged version 1, and a pre-set rule for the default."""

from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.prompts import ROUTING_SYSTEM, URGENCY_SYSTEM, URGENCY_SYSTEM_V2, build_prompt_messages
from evaluation import run_prompt_baselines
from evaluation.compare_prompts import decide_default
from evaluation.run_prompt_baselines import load_prompt_config, select_demonstrations, validate_prompt_identity


ROOT = Path(__file__).resolve().parents[1]
V1_CONFIG, V2_CONFIG = ROOT / "configs" / "prompts-v1.yaml", ROOT / "configs" / "prompts-v2.yaml"


def records():
    return load_records(ROOT / "data" / "development-v2.json")


def test_version_1_prompts_are_unchanged_and_remain_the_default():
    pinned = yaml.safe_load(V1_CONFIG.read_text(encoding="utf-8"))
    assert sha256(ROUTING_SYSTEM.encode()).hexdigest() == pinned["routing_system_sha256"]
    assert sha256(URGENCY_SYSTEM.encode()).hexdigest() == pinned["urgency_system_sha256"]
    ticket = eligible_records(records(), Split.VALIDATION)[0]
    assert build_prompt_messages(ticket, "urgency", (), False)[0]["content"] == URGENCY_SYSTEM


def test_version_2_changes_urgency_only():
    ticket = eligible_records(records(), Split.VALIDATION)[0]
    assert build_prompt_messages(ticket, "urgency", (), False, "2.0.0")[0]["content"] == URGENCY_SYSTEM_V2
    assert build_prompt_messages(ticket, "routing", (), False, "2.0.0")[0]["content"] == ROUTING_SYSTEM


def test_version_2_checks_high_before_normal_before_low_and_keeps_the_output_format():
    assert URGENCY_SYSTEM_V2.index("1. HIGH") < URGENCY_SYSTEM_V2.index("2. NORMAL") < URGENCY_SYSTEM_V2.index("3. LOW")
    for line in URGENCY_SYSTEM.splitlines():
        if line.startswith(("Return only", "Use needs_review", "review_reason", "Example output")):
            assert line in URGENCY_SYSTEM_V2


def test_version_2_demonstrations_are_reviewed_train_tickets_with_at_least_two_high():
    config = load_prompt_config(V2_CONFIG)
    validate_prompt_identity(config)
    demonstrations = select_demonstrations(records(), config.demonstration_ids)
    assert {(record.split, record.reviewer_status) for record in demonstrations} == {(Split.TRAIN, "reviewed")}
    urgencies = [record.urgency.value for record in demonstrations]
    assert urgencies.count("HIGH") >= 2
    assert set(urgencies) == {"HIGH", "NORMAL", "LOW"}


def test_config_version_must_match_its_prompt_text(tmp_path):
    raw = yaml.safe_load(V2_CONFIG.read_text(encoding="utf-8")) | {"version": "1.0.0"}
    path = tmp_path / "mislabelled.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="urgency_system_sha256"):
        validate_prompt_identity(load_prompt_config(path))


def test_runner_sends_the_configured_prompt_version_for_the_chosen_task_only(monkeypatch):
    sent = []

    def fake_generate(model, tokenizer, messages, config, constrained=False, task="routing"):
        sent.append((task, messages[0]["content"]))
        return '{"urgency":"HIGH","needs_review":false,"review_reason":""}', 1

    monkeypatch.setattr(run_prompt_baselines, "_generate", fake_generate)
    config = load_prompt_config(V2_CONFIG)
    validation = eligible_records(records(), Split.VALIDATION)[:2]
    results = run_prompt_baselines.evaluate_candidates(
        None, lambda: None, validation, select_demonstrations(records(), config.demonstration_ids), config,
        constrained=True, workers=1, write_row=lambda row: None, tasks=("urgency",))
    assert sent == [("urgency", URGENCY_SYSTEM_V2)] * 4
    assert {name: set(tasks) for name, tasks in results.items()} == {"zero_shot": {"urgency"}, "few_shot": {"urgency"}}


def difference(point, low, high):
    return {"point": point, "ci95": [low, high]}


@pytest.mark.parametrize("zero_shot, few_shot, expected", [
    (difference(0.10, -0.01, 0.20), difference(0.05, 0.00, 0.10), "v1_zero_shot"),
    (difference(-0.10, -0.20, -0.01), difference(-0.20, -0.30, -0.10), "v1_zero_shot"),
    (difference(0.10, 0.01, 0.20), difference(0.20, -0.01, 0.40), "v2_zero_shot"),
    (difference(0.10, 0.01, 0.20), difference(0.15, 0.02, 0.30), "v2_few_shot"),
])
def test_version_1_stays_default_unless_the_whole_interval_is_above_zero(zero_shot, few_shot, expected):
    assert decide_default({"v2_zero_shot": zero_shot, "v2_few_shot": few_shot}) == expected


def test_published_comparison_recounts_from_the_raw_answers_and_keeps_version_1():
    report = json.loads((ROOT / "artifacts/public/urgency-prompt-comparison-v1.json").read_text(encoding="utf-8"))
    gold = {record.scenario_id: record.urgency.value for record in eligible_records(records(), Split.VALIDATION)}
    for version, name in (("v1", "prompt-validation-v3.jsonl"), ("v2", "prompt-validation-v4.jsonl")):
        rows = [json.loads(line) for line in (ROOT / "artifacts/public" / name).read_text(encoding="utf-8").splitlines()]
        for candidate in ("zero_shot", "few_shot"):
            answers = {row["scenario_id"]: json.loads(row["raw_text"])["urgency"]
                       for row in rows if row["candidate"] == candidate and row["task"] == "urgency"}
            published = report["systems"][f"{version}_{candidate}"]
            assert answers.keys() == gold.keys()
            assert published["accuracy"] == sum(answers[key] == gold[key] for key in gold) / 149
            assert published["high_recall_counts"]["numerator"] == sum(
                answers[key] == gold[key] == "HIGH" for key in gold)
    deciding = {name: report["differences"][f"{name} - v1_zero_shot"]["urgency_macro_f1"]
                for name in ("v2_zero_shot", "v2_few_shot")}
    assert report["decision"]["default"] == decide_default(deciding) == "v1_zero_shot"
