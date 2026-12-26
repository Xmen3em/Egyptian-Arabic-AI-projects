"""The human-review rule: which tickets it flags, and how its cut-offs were chosen."""

import json
from math import log
from pathlib import Path

import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.review_rule import ReviewRule, probabilities
from evaluation import review_rule as command
from evaluation.review_rule import FoldTicket, choose_cutoffs, keyword_model


ROOT = Path(__file__).resolve().parents[1]
KEYWORDS = {"label_order": ["LOW", "NORMAL", "HIGH"], "keywords": {"LOW": ["لون"], "NORMAL": ["متأخر"], "HIGH": ["مرتين"]}}
RULE = ReviewRule({"minimum_top_probability": 0.6, "minimum_gap": 0.3, "keyword_list": KEYWORDS}, {})


def scores(low, normal, high):
    return {"LOW": log(low), "NORMAL": log(normal), "HIGH": log(high)}


@pytest.mark.parametrize("text, given, expected", [
    ("سؤال عادي", scores(0.90, 0.05, 0.05), []),
    ("سؤال عادي", scores(0.05, 0.05, 0.90), ["predicted_high"]),
    ("سؤال عادي", scores(0.55, 0.23, 0.22), ["low_probability"]),
    ("سؤال عادي", scores(0.62, 0.36, 0.02), ["small_gap"]),
    ("اتخصم مرتين", scores(0.90, 0.05, 0.05), ["keyword_high"]),
    ("اتخصم مرتين", scores(0.05, 0.05, 0.90), ["predicted_high"]),
    ("اتخصم مرتين", scores(0.45, 0.35, 0.20), ["low_probability", "small_gap", "keyword_high"]),
])
def test_each_condition_flags_on_its_own_and_none_means_no_review(text, given, expected):
    assert RULE.triggers(text, given) == expected


def test_a_value_exactly_at_the_cutoff_is_not_flagged():
    rule = ReviewRule({"minimum_top_probability": 0.5, "minimum_gap": 0.25, "keyword_list": KEYWORDS}, {})
    assert rule.triggers("سؤال", {"LOW": log(2), "NORMAL": log(1), "HIGH": log(1)}) == []


def test_probabilities_add_to_one_and_survive_large_scores():
    assert sum(probabilities({"LOW": 900.0, "NORMAL": 899.0, "HIGH": -900.0}).values()) == pytest.approx(1)


def test_served_keyword_list_equals_the_offline_baseline():
    from egy_ticket_serving.evaluation.baselines import KeywordBaseline
    train = eligible_records(load_records(ROOT / "data/development-v3.json"), Split.TRAIN)
    baseline = KeywordBaseline()
    baseline.fit(train)
    rule = ReviewRule({"minimum_top_probability": 0, "minimum_gap": 0, "keyword_list": keyword_model(train)}, {})
    odd = [record.model_copy(update={"text": text}) for record, text in zip(train, ["؟!", "MARETEIN etkhasam", "الفلوس  اتسحبت\nمرتين"])]
    for records in (train, odd):
        assert [rule.keyword_label(record.text) for record in records] == baseline.predict_labels(records, "urgency")


def ticket(high, *, predicted=False, keyword=False, top=0.9, gap=0.8):
    return FoldTicket(is_high=high, predicted_high=predicted, keyword_high=keyword, top_probability=top, gap=gap)


def test_cutoffs_reach_the_target_with_the_fewest_flags():
    repeats = [[
        *[ticket(True, predicted=True)] * 8, ticket(True, top=0.50, gap=0.70), ticket(True, top=0.42, gap=0.70),
        *[ticket(False, top=0.45, gap=0.70)] * 5, *[ticket(False)] * 20,
    ]]
    chosen = choose_cutoffs(repeats, target=0.9)
    assert (chosen["high_covered"], chosen["flagged"]) == (9, 9)
    assert 0.42 < chosen["minimum_top_probability"] <= 0.45
    assert choose_cutoffs(repeats, target=1.0)["high_covered"] == 10


def test_no_cutoff_is_used_when_the_other_conditions_already_reach_the_target():
    chosen = choose_cutoffs([[*[ticket(True, predicted=True)] * 9, ticket(True), *[ticket(False)] * 5]], target=0.9)
    assert (chosen["minimum_top_probability"], chosen["minimum_gap"], chosen["flagged"]) == (0, 0, 9)


def test_cutoffs_are_chosen_from_train_records_only():
    validation = eligible_records(load_records(ROOT / "data/development-v3.json"), Split.VALIDATION)[:5]
    with pytest.raises(ValueError, match="train records only"):
        command.fold_tickets(validation)


def test_validation_can_be_reported_only_once(tmp_path):
    existing = tmp_path / "report.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        command.main(["report", "--output", str(existing), "--flags", str(tmp_path / "flags.jsonl")])
    assert refused.value.code == 2
    assert not (tmp_path / "flags.jsonl").exists()


def test_target_and_grid_in_the_evidence_file_match_the_code():
    evidence = (ROOT / "docs/evidence.md").read_text(encoding="utf-8")
    assert command.TARGET == 0.9
    assert "at least 90% of HIGH tickets" in evidence
    assert f"steps of {command.STEP:g}" in evidence


def test_published_validation_report_recounts_from_the_per_ticket_flags():
    public = ROOT / "artifacts/public"
    report = json.loads((public / "review-rule-validation-v1.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (public / "review-rule-validation-v1.jsonl").read_text(encoding="utf-8").splitlines()]
    gold = {record.scenario_id: record for record in load_records(ROOT / "data/development-v3.json") if record.split is Split.VALIDATION}
    flagged = {row["scenario_id"] for row in rows if row["needs_review"]}
    high = {key for key, record in gold.items() if record.urgency.value == "HIGH"}
    policy = {key for key, record in gold.items() if record.needs_review}
    for name, group in (("high_caught_or_flagged", high), ("all_tickets_flagged", set(gold)), ("policy_review_tickets_flagged", policy)):
        assert (report[name]["count"], report[name]["of"]) == (len(flagged & group), len(group))
    assert report["target_met"] == (len(flagged & high) / len(high) >= 0.9)
    assert report["frozen_sha256"]["rule"] == json.loads((ROOT / "configs/review-rule-v1-manifest.json").read_text())["rule_sha256"]
