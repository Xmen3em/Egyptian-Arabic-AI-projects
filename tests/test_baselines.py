from pathlib import Path

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import load_records
from egy_ticket_serving.evaluation.baselines import BaselineConfig, TfidfBaseline, run_baselines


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


def test_run_baselines_emits_separate_review_and_task_predictions():
    report = run_baselines(reviewed_records(Split.TRAIN), reviewed_records(Split.VALIDATION), BaselineConfig())
    assert set(report) == {"majority", "keyword", "tfidf"}
    for model_report in report.values():
        assert {prediction.task for prediction in model_report.predictions} == {"routing", "urgency", "review"}
        assert len(model_report.predictions) == 60
        assert all(prediction.predicted_review_reason is None for prediction in model_report.predictions)
        assert set(model_report.metrics) == {"routing", "urgency", "review"}
