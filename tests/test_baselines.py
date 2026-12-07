from pathlib import Path

import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, KeywordBaseline, TfidfBaseline, _tokens, run_baselines


ROOT = Path(__file__).resolve().parents[1]


def reviewed_records(split):
    records = load_records(ROOT / "data" / "development-v1.draft.json")
    return [record.model_copy(update={"reviewer_status": "reviewed", "reviewer_id": "initial_user"}) for record in records if record.split is split]


def test_tfidf_fit_is_deterministic_and_independent_of_validation():
    train = reviewed_records(Split.TRAIN)
    validation = reviewed_records(Split.VALIDATION)
    model = TfidfBaseline(BaselineConfig())
    model.fit(train)
    first = model.transform([validation[0].text]).toarray()
    model.fit(list(reversed(train)))
    second = model.transform([validation[0].text]).toarray()
    assert first.tolist() == second.tolist()
    assert model.predict_labels(validation, "routing") != []


def test_keyword_baseline_rejects_non_train_records():
    train, validation = reviewed_records(Split.TRAIN), reviewed_records(Split.VALIDATION)
    with pytest.raises(ValueError, match="train records only"):
        KeywordBaseline().fit([*train, validation[0]])


def test_keyword_vocabulary_comes_only_from_train_text():
    train, validation = reviewed_records(Split.TRAIN), reviewed_records(Split.VALIDATION)
    model = KeywordBaseline()
    model.fit(train)
    train_tokens = set().union(*(_tokens(record.text) for record in train))
    validation_only = set().union(*(_tokens(record.text) for record in validation)) - train_tokens
    keywords = {word for labels in model.keywords.values() for words in labels.values() for word in words}
    assert keywords and keywords <= train_tokens
    assert not keywords & validation_only
    # Terms the previous hand-written list took from validation tickets only.
    assert not keywords & {"خصمين", "ماطلبتش", "شرر", "شخصي", "عدى"}


def test_keyword_predictions_do_not_depend_on_other_validation_records():
    train, validation = reviewed_records(Split.TRAIN), reviewed_records(Split.VALIDATION)
    model = KeywordBaseline()
    model.fit(train)
    for task in ("routing", "urgency", "review"):
        together = model.predict_labels(validation, task)
        alone = [model.predict_labels([record], task)[0] for record in validation]
        assert together == alone


def test_run_baselines_emits_separate_review_and_task_predictions():
    report = run_baselines(reviewed_records(Split.TRAIN), reviewed_records(Split.VALIDATION), BaselineConfig())
    assert set(report) == {"majority", "keyword", "tfidf"}
    for model_report in report.values():
        assert {prediction.task for prediction in model_report.predictions} == {"routing", "urgency", "review"}
        assert len(model_report.predictions) == 60
        assert all(prediction.predicted_review_reason is None for prediction in model_report.predictions)
        assert set(model_report.metrics) == {"routing", "urgency", "review"}
