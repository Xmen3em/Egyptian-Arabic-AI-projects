"""Known-denominator task and human-review quality metrics."""

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from egy_ticket_serving.contracts.dataset import Script
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    surface_id: str
    script: Script
    task: Literal["routing", "urgency", "review"]
    predicted_label: str | None
    gold_label: str | None
    needs_review: bool
    predicted_needs_review: bool
    review_reason: str
    predicted_review_reason: str | None = None
    valid: bool = True


def ratio(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _per_class(predictions: Sequence[Prediction], labels: Sequence[str]) -> dict:
    scores = {}
    for label in labels:
        true_positive = sum(
            row.valid and row.predicted_label == label and row.gold_label == label
            for row in predictions
        )
        false_positive = sum(row.valid and row.predicted_label == label and row.gold_label != label for row in predictions)
        false_negative = sum(row.gold_label == label and (not row.valid or row.predicted_label != label) for row in predictions)
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0
        scores[label] = {
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
            "support": sum(row.gold_label == label for row in predictions),
        }
    return scores


def quality_metrics(predictions: Sequence[Prediction]) -> dict:
    if not predictions:
        return {"support": 0}
    task = predictions[0].task
    if any(row.task != task for row in predictions):
        raise ValueError("quality_metrics accepts one task at a time")
    labels = {
        "routing": [label.value for label in RoutingLabel],
        "urgency": [label.value for label in UrgencyLabel],
        "review": ["false", "true"],
    }[task]
    per_class = _per_class(predictions, labels)
    no_review = [row for row in predictions if not row.needs_review]
    correct_conditional = sum(row.valid and row.predicted_label == row.gold_label for row in no_review)
    result = {
        "support": len(predictions),
        "valid_predictions": sum(row.valid for row in predictions),
        "macro_f1": None if task == "review" else {
            "numerator": sum(scores["f1"] for scores in per_class.values()),
            "denominator": len(labels),
            "value": sum(scores["f1"] for scores in per_class.values()) / len(labels),
        },
        "review_macro_f1": {
            "numerator": sum(scores["f1"] for scores in per_class.values()),
            "denominator": len(labels),
            "value": sum(scores["f1"] for scores in per_class.values()) / len(labels),
        } if task == "review" else None,
        "review_coverage": ratio(sum(row.predicted_needs_review for row in predictions), len(predictions)),
        "review_recall": ratio(sum(row.needs_review and row.predicted_needs_review for row in predictions), sum(row.needs_review for row in predictions)),
        "review_precision": ratio(sum(row.needs_review and row.predicted_needs_review for row in predictions), sum(row.predicted_needs_review for row in predictions)),
        "conditional_accuracy": ratio(correct_conditional, len(no_review)),
        "review_reason_accuracy": None,
        "per_class": per_class,
        "per_script": {},
    }
    if task == "urgency":
        result["high_recall"] = ratio(
            sum(row.valid and row.predicted_label == "HIGH" and row.gold_label == "HIGH" for row in predictions),
            sum(row.gold_label == "HIGH" for row in predictions),
        )
    by_script = defaultdict(list)
    for row in predictions:
        by_script[row.script].append(row)
    result["per_script"] = {
        script: {
            "support": len(rows),
            "macro_f1": {
                "numerator": sum(scores["f1"] for scores in _per_class(rows, labels).values()),
                "denominator": len(labels),
                "value": sum(scores["f1"] for scores in _per_class(rows, labels).values()) / len(labels) if task != "review" else None,
            },
            "conditional_accuracy": ratio(
                sum(row.valid and row.predicted_label == row.gold_label for row in rows if not row.needs_review),
                sum(not row.needs_review for row in rows),
            ),
        }
        for script, rows in sorted(by_script.items(), key=lambda pair: pair[0].value)
    }
    return result
