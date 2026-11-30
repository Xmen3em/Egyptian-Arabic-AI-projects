"""Deterministic train-only baselines for routing, urgency, and review."""

from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from egy_ticket_serving.contracts.dataset import ScenarioRecord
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


def _keyword_labels(record: ScenarioRecord) -> dict[str, str | bool]:
    text = record.text
    if any(word in text for word in ("خصم", "خصمين", "فاتورة", "إيصال", "اِيصال", "refund")):
        route = "BILLING"
    elif any(word in text for word in ("شحن", "مندوب", "التوصيل", "shipment", "delivery", "الكابتن")):
        route = "DELIVERY"
    elif any(word in text for word in ("إرجاع", "ارجاع", "أستبدل", "استبدال", "return", "أبدل")):
        route = "RETURNS"
    elif any(word in text for word in ("منتج", "سماعة", "موبايل", "ساعة", "ضمان", "headphone", "mouse", "الذكية")):
        route = "PRODUCT"
    else:
        route = "OTHER"
    urgent = any(word in text for word in ("خصمين", "ماطلبتش", "معرفش سببها", "احتراق", "شرر"))
    failure = any(word in text for word in ("متأخر", "مكسور", "كسر", "مختلف", "إرجاع", "ارجاع", "أستبدل", "أبدل", "عدى", "لسه عند"))
    urgency = "HIGH" if urgent else "NORMAL" if failure else "LOW"
    review = any(word in text for word in ("احتراق", "شرر", "معرفش", "mesh 3aref", "كمان", "شخصي"))
    return {"routing": route, "urgency": urgency, "review": review}


def _model_predictions(
    train: Sequence[ScenarioRecord], validation: Sequence[ScenarioRecord], model: str, config: BaselineConfig
) -> list[Prediction]:
    if model == "tfidf":
        baseline = TfidfBaseline(config)
        baseline.fit(train)
        predicted = {task: baseline.predict_labels(validation, task) for task in ("routing", "urgency", "review")}
    else:
        predicted = {
            task: [_keyword_labels(record)[task] if model == "keyword" else _majority(train, task) for record in validation]
            for task in ("routing", "urgency", "review")
        }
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
