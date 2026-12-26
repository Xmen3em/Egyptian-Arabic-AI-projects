"""Character n-gram classifier: settings come from train folds only, and validation is scored once."""

import json
from pathlib import Path

import pytest
import yaml

from egy_ticket_serving.contracts.dataset import Script, Split
from egy_ticket_serving.contracts.policy import RoutingLabel
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.classifier import (
    ClassifierConfig, Settings, build_classifier, candidate_settings, choose_settings, out_of_fold_predictions, train_folds,
)
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from evaluation import run_classifier
from evaluation.classifier_gap import closest_similarity
from evaluation.run_classifier import billing_recall, meets_success_rule


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "classifier-v1.yaml"
SMALL = ClassifierConfig(
    version="1.0.0", class_weight="balanced", max_iter=1000, random_state=42, folds=4, fold_seeds=[1, 2],
    families={
        "char": {"analyzer": "char_wb", "ngram_ranges": [[2, 3]], "C": [0.1, 10.0]},
        "word": {"analyzer": "word", "ngram_ranges": [[1, 1]], "C": [1.0]},
    },
)


def config():
    return ClassifierConfig.model_validate(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def tickets(split=Split.TRAIN):
    """Twenty-four small train tickets with a clear clue per route, plus repeated scenarios to test grouping."""
    base = eligible_records(load_records(ROOT / "data" / "development-v1.draft.json"), Split.TRAIN)[0]
    clues = {"BILLING": "الخصم من الحساب", "DELIVERY": "المندوب والشحنة", "PRODUCT": "مقاس ولون المنتج"}
    return [
        base.model_copy(update={
            "scenario_id": f"scenario_{number // 2}", "surface_id": f"surface_{number}", "split": split,
            "text": f"{clues[route]} {number}", "routing": RoutingLabel(route),
        })
        for number in range(24) for route in [list(clues)[number // 2 % 3]]
    ]


def test_grid_has_one_character_and_one_word_family_with_class_weights():
    settings = config()
    assert settings.class_weight == "balanced"
    assert {name: family.analyzer for name, family in settings.families.items()} == {"char": "char_wb", "word": "word"}
    grid = candidate_settings(settings, "char") + candidate_settings(settings, "word")
    assert len(grid) == len(set(grid))


def test_a_scenario_never_appears_on_both_sides_of_a_fold():
    records = tickets()
    for fit, held_out in train_folds(records, SMALL):
        assert not {records[i].scenario_id for i in fit} & {records[i].scenario_id for i in held_out}
    assert len(list(train_folds(records, SMALL))) == SMALL.folds * len(SMALL.fold_seeds)


def test_every_ticket_is_predicted_once_per_repeat_by_a_model_that_did_not_see_it():
    records = tickets()
    repeats = out_of_fold_predictions(records, "routing", Settings("char", (2, 3), 1.0), SMALL)
    assert [len(predicted) for predicted in repeats] == [len(records)] * len(SMALL.fold_seeds)
    assert all(label in {"BILLING", "DELIVERY", "PRODUCT"} for predicted in repeats for label in predicted)


def test_choosing_settings_refuses_anything_but_train():
    with pytest.raises(ValueError, match="train records only"):
        choose_settings(tickets()[:12] + tickets(Split.VALIDATION)[12:], "routing", SMALL)


def test_the_best_average_wins_and_the_first_listed_setting_breaks_a_tie():
    scores = choose_settings(tickets(), "routing", SMALL)
    assert set(scores) == {"char", "word"}
    for family, result in scores.items():
        best = max(row["macro_f1"] for row in result["grid"])
        assert result["best"] == next(row["settings"] for row in result["grid"] if row["macro_f1"] == best)


def test_character_features_share_word_pieces_across_spellings():
    model = build_classifier(Settings("char", (2, 3), 1.0), SMALL)
    vectorizer = model.named_steps["features"].fit(["الشحنة متأخرة"])
    assert vectorizer.transform(["الشحنه"]).nnz > 0
    assert build_classifier(Settings("word", (1, 1), 1.0), SMALL).named_steps["classifier"].class_weight == "balanced"


def prediction(number, gold, predicted):
    return Prediction(
        scenario_id=f"s{number}", surface_id=f"u{number}", script=Script.MSA, task="routing", predicted_label=predicted,
        gold_label=gold, needs_review=False, predicted_needs_review=False, review_reason="")


def test_billing_recall_matches_the_shared_metric_code_and_is_undefined_without_billing():
    rows = [prediction(1, "BILLING", "BILLING"), prediction(2, "BILLING", "OTHER"), prediction(3, "OTHER", "BILLING")]
    assert billing_recall(rows) == quality_metrics(rows)["per_class"]["BILLING"]["recall"] == 0.5
    assert billing_recall(rows[2:]) is None


def interval(low, high):
    return {"point": (low + high) / 2, "ci95": [low, high]}


@pytest.mark.parametrize("urgency, high, routing, expected", [
    (interval(0.01, 0.2), interval(-0.1, 0.2), interval(0.01, 0.2), {"urgency": True, "routing": True}),
    (interval(0.00, 0.2), interval(0.1, 0.2), interval(-0.1, 0.2), {"urgency": False, "routing": False}),
    (interval(0.01, 0.2), interval(-0.3, -0.1), interval(0.01, 0.2), {"urgency": False, "routing": True}),
])
def test_success_needs_the_whole_interval_above_zero_and_no_clear_loss_of_high(urgency, high, routing, expected):
    assert meets_success_rule({
        "urgency_macro_f1": urgency, "high_recall": high, "routing_macro_f1": routing}) == expected


def test_validation_can_be_scored_only_once(tmp_path):
    existing = tmp_path / "report.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        run_classifier.main([
            "score", "--data", "data/development-v3.json", "--config", str(CONFIG), "--selection", "missing.json",
            "--predictions", str(tmp_path / "new.jsonl"), "--output", str(existing)])
    assert refused.value.code == 2
    assert not (tmp_path / "new.jsonl").exists()


def test_the_rule_and_grid_written_in_the_evidence_file_match_the_config():
    evidence = (ROOT / "docs" / "evidence.md").read_text(encoding="utf-8")
    settings = config()
    for family in ("char", "word"):
        shape = settings.families[family]
        ranges = ", ".join(f"{low}–{high}" for low, high in shape.ngram_ranges)
        assert f"`{shape.analyzer}` n-grams {ranges}; C {', '.join(f'{value:g}' for value in shape.C)}" in evidence
    assert f"{settings.folds} folds, repeated with seeds {', '.join(map(str, settings.fold_seeds))}" in evidence


def test_closest_ticket_similarity_ignores_the_ticket_itself():
    records = tickets()[:4]
    same = records[1].model_copy(update={"scenario_id": "scenario_copy", "text": records[0].text})
    assert closest_similarity([records[0]], [records[0]]) == [0.0]
    assert closest_similarity([records[0]], [records[0], same]) == [1.0]


def test_published_scores_recount_from_the_saved_predictions_and_follow_the_rule():
    public = ROOT / "artifacts" / "public"
    report = json.loads((public / "classifier-comparison-v1.json").read_text(encoding="utf-8"))
    selection = json.loads((public / "classifier-selection-v1.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (public / "classifier-validation-v1.jsonl").read_text(encoding="utf-8").splitlines()]
    gold = {record.scenario_id: record for record in load_records(ROOT / "data" / "development-v3.json")
            if record.split is Split.VALIDATION}
    published = report["systems"]["classifier"]
    for task in ("routing", "urgency"):
        answers = {row["scenario_id"]: row["predicted_label"] for row in rows if row["task"] == task}
        assert answers.keys() == gold.keys()
        assert published["correct"][task] == sum(answers[key] == getattr(gold[key], task).value for key in gold)
        watched = "BILLING" if task == "routing" else "HIGH"
        expected = [answers[key] == watched for key in gold if getattr(gold[key], task).value == watched]
        assert published["billing_recall" if task == "routing" else "high_recall"]["point"] == sum(expected) / len(expected)
    assert report["success"] == meets_success_rule(report["differences"]["classifier - keyword_233"])
    assert report["chosen_settings"] == selection["chosen_settings"]
    assert (selection["n_train_tickets"], selection["n_train_scenarios"]) == (233, 233)
