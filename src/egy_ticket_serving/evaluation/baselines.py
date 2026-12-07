"""Deterministic train-only baselines for routing, urgency, and review."""

from collections import Counter
from collections.abc import Sequence
import re

from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics


class BaselineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ngram_min: int = 1
    ngram_max: int = 2
    lowercase: bool = False
    max_iter: int = 1000


class BaselineReport(BaseModel):
    predictions: list[Prediction]
    metrics: dict[str, dict]


def _gold_label(record: ScenarioRecord, task: str) -> str | bool:
    if task == "routing":
        return record.routing.value
    if task == "urgency":
        return record.urgency.value
    return record.needs_review


def _prediction(record: ScenarioRecord, task: str, label: str | bool, review: bool) -> Prediction:
    return Prediction(
        scenario_id=record.scenario_id, surface_id=record.surface_id, script=record.script,
        task=task, predicted_label=str(label).lower() if isinstance(label, bool) else label,
        gold_label=str(_gold_label(record, task)).lower() if isinstance(_gold_label(record, task), bool) else _gold_label(record, task),
        needs_review=record.needs_review, predicted_needs_review=review,
        review_reason=record.review_reason.value,
    )


class TfidfBaseline:
    def __init__(self, config: BaselineConfig):
        self.config = config
        self.vectorizer = TfidfVectorizer(
            lowercase=config.lowercase, ngram_range=(config.ngram_min, config.ngram_max),
            analyzer="word", token_pattern=r"(?u)\b\w+\b", norm="l2",
        )
        self.classifiers = {}

    def fit(self, train: Sequence[ScenarioRecord]) -> None:
        matrix = self.vectorizer.fit_transform([record.text for record in train])
        for task in ("routing", "urgency", "review"):
            classifier = LogisticRegression(max_iter=self.config.max_iter, random_state=42)
            classifier.fit(matrix, [_gold_label(record, task) for record in train])
            self.classifiers[task] = classifier

    def transform(self, texts: Sequence[str]):
        return self.vectorizer.transform(texts)

    def predict_labels(self, records: Sequence[ScenarioRecord], task: str) -> list[str | bool]:
        return self.classifiers[task].predict(self.transform([record.text for record in records])).tolist()


def _majority(train: Sequence[ScenarioRecord], task: str):
    counts = Counter(_gold_label(record, task) for record in train)
    return min(counts, key=lambda label: (-counts[label], str(label)))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class KeywordBaseline:
    """Keywords learned from reviewed train text only.

    A token is a keyword for a label when it occurs in at least one train record with that
    label and in no train record with any other label. Prediction counts distinct keyword
    hits per label; ties and no-hit records fall back to the train majority order.
    ``fit`` rejects any non-train record, so no other split can contribute a keyword.
    """

    def __init__(self) -> None:
        self.keywords: dict[str, dict[str | bool, frozenset[str]]] = {}
        self.label_order: dict[str, list[str | bool]] = {}

    def fit(self, train: Sequence[ScenarioRecord]) -> None:
        non_train = sorted(record.scenario_id for record in train if record.split is not Split.TRAIN)
        if non_train:
            raise ValueError(f"keyword baseline accepts train records only, got: {non_train}")
        for task in ("routing", "urgency", "review"):
            by_label: dict[str | bool, set[str]] = {}
            for record in train:
                by_label.setdefault(_gold_label(record, task), set()).update(_tokens(record.text))
            self.keywords[task] = {
                label: frozenset(tokens - set().union(*(other for key, other in by_label.items() if key != label)))
                for label, tokens in by_label.items()
            }
            counts = Counter(_gold_label(record, task) for record in train)
            self.label_order[task] = sorted(counts, key=lambda label: (-counts[label], str(label)))

    def predict_labels(self, records: Sequence[ScenarioRecord], task: str) -> list[str | bool]:
        order = self.label_order[task]
        predicted = []
        for record in records:
            tokens = _tokens(record.text)
            hits = {label: len(self.keywords[task][label] & tokens) for label in order}
            predicted.append(max(order, key=lambda label: (hits[label], -order.index(label))))
        return predicted


def _model_predictions(
    train: Sequence[ScenarioRecord], validation: Sequence[ScenarioRecord], model: str, config: BaselineConfig
) -> list[Prediction]:
    if model in ("tfidf", "keyword"):
        baseline = TfidfBaseline(config) if model == "tfidf" else KeywordBaseline()
        baseline.fit(train)
        predicted = {task: baseline.predict_labels(validation, task) for task in ("routing", "urgency", "review")}
    else:
        predicted = {task: [_majority(train, task) for _ in validation] for task in ("routing", "urgency", "review")}
    return [
        _prediction(record, task, predicted[task][index], predicted["review"][index])
        for index, record in enumerate(validation) for task in ("routing", "urgency", "review")
    ]


def run_baselines(
    train: Sequence[ScenarioRecord], validation: Sequence[ScenarioRecord], config: BaselineConfig
) -> dict[str, BaselineReport]:
    if not train or not validation:
        raise ValueError("reviewed train and validation records are required")
    reports = {}
    for model in ("majority", "keyword", "tfidf"):
        predictions = _model_predictions(train, validation, model, config)
        reports[model] = BaselineReport(
            predictions=predictions,
            metrics={task: quality_metrics([row for row in predictions if row.task == task]) for task in ("routing", "urgency", "review")},
        )
    return reports
