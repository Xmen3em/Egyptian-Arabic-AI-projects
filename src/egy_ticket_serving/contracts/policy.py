"""Typed labels and validation for human-reviewed policy acceptance cases."""

from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RoutingLabel(StrEnum):
    BILLING = "BILLING"
    DELIVERY = "DELIVERY"
    RETURNS = "RETURNS"
    PRODUCT = "PRODUCT"
    OTHER = "OTHER"


class ReviewReason(StrEnum):
    NONE = ""
    MULTIPLE_INTENTS = "multiple_intents"
    INSUFFICIENT_INFORMATION = "insufficient_information"
    OUTSIDE_POLICY = "outside_policy"
    SAFETY_HAZARD = "safety_hazard"


class UrgencyLabel(StrEnum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    REJECTED = "rejected"


class PolicyCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(pattern=r"^[a-z][a-z0-9_]+$")
    text: str
    routing: RoutingLabel
    urgency: UrgencyLabel
    needs_review: bool
    review_reason: ReviewReason
    rationale: str
    counterexample_of: str | None = None
    coverage: list[str] = Field(default_factory=list)
    review_status: ReviewStatus
    reviewer_id: str | None = None

    @field_validator("text", "rationale")
    @classmethod
    def require_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value

    @field_validator("review_reason", mode="after")
    @classmethod
    def validate_review_reason(cls, value: ReviewReason, info) -> ReviewReason:
        needs_review = info.data.get("needs_review")
        if needs_review and value is ReviewReason.NONE:
            raise ValueError("needs_review=true requires a reason")
        if not needs_review and value is not ReviewReason.NONE:
            raise ValueError("needs_review=false requires an empty reason")
        return value

    def model_post_init(self, __context) -> None:
        if self.review_status is ReviewStatus.REVIEWED and not self.reviewer_id:
            raise ValueError("reviewed cases require reviewer_id")


def load_policy_cases(path: Path) -> list[PolicyCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("policy cases must be a JSON array")
    return [PolicyCase.model_validate(case) for case in raw]


def validate_policy_cases(cases: Sequence[PolicyCase]) -> list[str]:
    errors: list[str] = []
    counts = Counter(case.case_id for case in cases)
    errors.extend(f"duplicate case_id: {case_id}" for case_id, n in counts.items() if n > 1)
    if len(cases) < 30:
        errors.append(f"expected at least 30 cases, found {len(cases)}")
    routes = Counter(case.routing for case in cases)
    errors.extend(
        f"route {route.value} has {routes[route]} cases; at least 5 required"
        for route in RoutingLabel
        if routes[route] < 5
    )
    return errors
