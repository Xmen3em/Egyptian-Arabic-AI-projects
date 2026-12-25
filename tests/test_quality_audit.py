"""Paired comparison and per-origin scores used to compare systems on one validation set."""

import json
from pathlib import Path

from egy_ticket_serving.contracts.dataset import Script, Split
from egy_ticket_serving.datasets.manifest import load_records
from egy_ticket_serving.evaluation.metrics import Prediction
from evaluation.quality_audit import high_recall, macro_f1, paired_difference, split_by_origin


def prediction(number, gold, predicted):
    return Prediction(
        scenario_id=f"scenario_{number}", surface_id=f"surface_{number}", script=Script.MSA, task="urgency",
        predicted_label=predicted, gold_label=gold, needs_review=False, predicted_needs_review=False, review_reason="",
    )


GOLD = ["HIGH", "NORMAL", "LOW"] * 10
PERFECT = [prediction(number, gold, gold) for number, gold in enumerate(GOLD)]
ALWAYS_LOW = [prediction(number, gold, "LOW") for number, gold in enumerate(GOLD)]


def test_a_system_does_not_differ_from_itself_on_any_resample():
    result = paired_difference(ALWAYS_LOW, list(reversed(ALWAYS_LOW)), macro_f1, 200, 2026)
    assert (result["point"], result["ci95"]) == (0, [0, 0])


def test_difference_is_first_minus_second_on_the_same_resampled_scenarios():
    result = paired_difference(PERFECT, ALWAYS_LOW, high_recall, 200, 2026)
    assert (result["point"], result["ci95"]) == (1, [1, 1])
    assert paired_difference(ALWAYS_LOW, PERFECT, high_recall, 200, 2026)["point"] == -1


def test_scores_are_split_by_how_each_ticket_was_labelled():
    origins = {row.scenario_id: "blind" if index < 3 else "approved" for index, row in enumerate(PERFECT)}
    groups = split_by_origin(PERFECT, origins)
    assert {origin: len(rows) for origin, rows in groups.items()} == {"blind": 3, "approved": 27}


def test_published_v2_dataset_scores_recount_from_the_raw_answers():
    root = Path(__file__).resolve().parents[1]
    audit = json.loads((root / "artifacts/public/quality-audit-v3.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (root / "artifacts/public/prompt-validation-v3.jsonl").read_text(encoding="utf-8").splitlines()]
    gold = {record.scenario_id: record for record in load_records(root / "data/development-v2.json")
            if record.split is Split.VALIDATION}
    assert len(rows) == len(gold) * 2 * 2 == 596
    for candidate in ("zero_shot", "few_shot"):
        answers = {}
        for row in (row for row in rows if row["candidate"] == candidate):
            answer = json.loads(row["raw_text"])
            answers[row["task"], row["scenario_id"]] = answer["route" if row["task"] == "routing" else "urgency"]
        high = [answers["urgency", key] == "HIGH" for key, record in gold.items() if record.urgency == "HIGH"]
        published = audit["systems"][f"model_{candidate}_constrained"]
        assert published["high_recall"]["point"] == sum(high) / 34
        for task in ("routing", "urgency"):
            matrix = published["confusion"][task]["rows_gold_columns_predicted"]
            correct = sum(answers[task, key] == getattr(record, task).value for key, record in gold.items())
            assert sum(matrix[label][label] for label in matrix) == correct
