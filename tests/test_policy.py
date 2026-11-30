from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from egy_ticket_serving.contracts.policy import (
    PolicyCase,
    RoutingLabel,
    UrgencyLabel,
    load_policy_cases,
    validate_policy_cases,
)


CASES_PATH = Path(__file__).resolve().parents[1] / "data" / "policy_cases.json"


def test_thirty_diverse_draft_policy_cases():
    cases = load_policy_cases(CASES_PATH)
    assert len(cases) == 30
    assert len({case.case_id for case in cases}) == 30
    assert all(case.review_status == "draft" for case in cases)
    counts = Counter(case.routing for case in cases)
    assert all(counts[route] >= 5 for route in RoutingLabel)
    assert {case.urgency for case in cases} == set(UrgencyLabel)
    difficult = {"negation", "ambiguous", "counterexample", "quoted_request"}
    assert sum(bool(difficult.intersection(case.coverage)) for case in cases) >= 6
    assert validate_policy_cases(cases) == []


def test_duplicate_charge_follows_written_policy():
    case = next(case for case in load_policy_cases(CASES_PATH) if case.case_id == "billing_01")
    assert case.text == "الفلوس اتخصمت مرتين والـ order لسه مش ظاهر"
    assert case.routing is RoutingLabel.BILLING
    assert case.urgency is UrgencyLabel.HIGH
    assert case.needs_review is False


def test_negation_and_quoted_intent_are_not_return_requests():
    cases = {case.case_id: case for case in load_policy_cases(CASES_PATH)}
    for case_id in ("delivery_04", "product_04"):
        assert cases[case_id].routing is not RoutingLabel.RETURNS
        assert cases[case_id].urgency is not UrgencyLabel.HIGH


def test_policy_case_rejects_unknown_label():
    with pytest.raises(ValidationError):
        PolicyCase(
            case_id="invalid",
            text="نص للاختبار",
            routing="UNKNOWN",
            urgency="HIGH",
            needs_review=False,
            review_reason="",
            rationale="invalid fixture",
            review_status="draft",
        )


def test_duplicate_case_id_is_rejected():
    cases = load_policy_cases(CASES_PATH)
    duplicate = cases[1].model_copy(update={"case_id": cases[0].case_id})
    errors = validate_policy_cases([cases[0], duplicate])
    assert any("duplicate case_id" in error for error in errors)
