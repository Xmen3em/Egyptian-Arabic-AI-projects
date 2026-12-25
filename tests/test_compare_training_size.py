"""Does more labelled train data help the simple baselines, and do they beat the served prompt?"""

import json

import pytest

from egy_ticket_serving.contracts.dataset import Script
from egy_ticket_serving.evaluation.metrics import Prediction
from evaluation.compare_training_size import SERVED_PROMPT, comparison_pairs, load_systems


def row(number, task, gold, predicted, **extra):
    return Prediction(
        scenario_id=f"scenario_{number}", surface_id=f"surface_{number}", script=Script.MSA, task=task,
        predicted_label=predicted, gold_label=gold, needs_review=False, predicted_needs_review=False, review_reason="",
    ).model_dump(mode="json") | extra


GOLD = {"scenario_0": {"routing": "BILLING", "urgency": "HIGH"}, "scenario_1": {"routing": "OTHER", "urgency": "LOW"}}


def write_predictions(path, key, names, urgency="LOW", scenarios=2):
    rows = [
        row(number, task, GOLD[f"scenario_{number}"][task], urgency if task == "urgency" else "OTHER", **{key: name})
        for name in names for number in range(scenarios) for task in ("routing", "urgency")
    ]
    path.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
    return path


def files(tmp_path, **changes):
    return {
        "small": write_predictions(tmp_path / "small.jsonl", "model", ["majority", "keyword", "tfidf"]),
        "large": write_predictions(tmp_path / "large.jsonl", "model", ["majority", "keyword", "tfidf"], **changes),
        "prompts": write_predictions(tmp_path / "prompts.jsonl", "candidate", ["zero_shot", "few_shot"]),
    }


def test_each_retrained_baseline_is_compared_with_its_old_self_and_the_served_prompt():
    assert SERVED_PROMPT == "prompt_zero_shot"
    assert comparison_pairs() == [
        ("keyword_large", "keyword_small"), ("keyword_large", "prompt_zero_shot"),
        ("tfidf_large", "tfidf_small"), ("tfidf_large", "prompt_zero_shot"),
    ]


def test_systems_keep_training_sizes_apart(tmp_path):
    systems = load_systems(**files(tmp_path, urgency="HIGH"), gold=GOLD)
    assert {item.predicted_label for item in systems["tfidf_small"]["urgency"]} == {"LOW"}
    assert {item.predicted_label for item in systems["tfidf_large"]["urgency"]} == {"HIGH"}
    assert set(systems) == {
        "majority_small", "keyword_small", "tfidf_small", "majority_large", "keyword_large", "tfidf_large",
        "prompt_zero_shot", "prompt_few_shot"}


def test_predictions_for_other_tickets_or_labels_are_refused(tmp_path):
    with pytest.raises(ValueError, match="_large/routing is not scored on the same tickets and labels"):
        load_systems(**files(tmp_path, scenarios=1), gold=GOLD)
    changed = {**GOLD, "scenario_1": {"routing": "OTHER", "urgency": "NORMAL"}}
    with pytest.raises(ValueError, match="same tickets and labels"):
        load_systems(**files(tmp_path), gold=changed)
