"""Packaged prompt identity, message construction, and strict output parsing."""

from collections.abc import Sequence
from hashlib import sha256
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel


PARSER_VERSION = "review-reason-v2"
ROUTING_SYSTEM = """You classify a customer ticket for an Egyptian e-commerce support team.
Return only one JSON object with exactly these keys: route, needs_review, review_reason.
route must be one of BILLING, DELIVERY, RETURNS, PRODUCT, OTHER.
Use needs_review=true when the message is ambiguous, has conflicting intents, lacks essential information, is outside policy, or describes a safety hazard. Otherwise false.
review_reason must be the empty JSON string "" when needs_review is false, and exactly one of multiple_intents, insufficient_information, outside_policy, safety_hazard otherwise.
Example output: {"route":"BILLING","needs_review":false,"review_reason":""}
Do not infer facts not stated by the customer. Do not add explanations or Markdown."""
URGENCY_SYSTEM = """You assign urgency to a customer ticket for an Egyptian e-commerce support team.
Return only one JSON object with exactly these keys: urgency, needs_review, review_reason.
urgency must be LOW, NORMAL, or HIGH.
HIGH applies to duplicate or unrecognized charges, payment taken but order not recorded, or immediate product safety hazard. NORMAL applies to service failures such as late delivery or wrong/damaged items. LOW applies to routine questions and feedback.
Use needs_review=true for ambiguity, multiple intents, insufficient information, outside policy, or safety hazard. Otherwise false.
review_reason must be the empty JSON string "" when needs_review is false, and exactly one of multiple_intents, insufficient_information, outside_policy, safety_hazard otherwise.
Example output: {"urgency":"NORMAL","needs_review":false,"review_reason":""}
Anger alone does not increase urgency. Do not add explanations or Markdown."""
# Version 2 turns the urgency table of docs/support-policy.md into an ordered checklist. The output rules are version 1's.
URGENCY_SYSTEM_V2 = """You assign urgency to a customer ticket for an Egyptian e-commerce support team.
Return only one JSON object with exactly these keys: urgency, needs_review, review_reason.
urgency must be LOW, NORMAL, or HIGH. Check these rules in order and stop at the first one that applies:
1. HIGH: the customer reports a duplicate charge, a charge they do not recognize, payment taken with no order recorded, or an immediate product safety hazard.
2. NORMAL: the customer reports a late or missing delivery, a wrong or damaged product, or another service failure, or wants a return or exchange.
3. LOW: anything else, such as a product, availability or specification question, ordinary tracking, general feedback, or an out-of-scope request.
A polite tone does not lower urgency and anger does not raise it.
Use needs_review=true for ambiguity, multiple intents, insufficient information, outside policy, or safety hazard. Otherwise false.
review_reason must be the empty JSON string "" when needs_review is false, and exactly one of multiple_intents, insufficient_information, outside_policy, safety_hazard otherwise.
Example output: {"urgency":"NORMAL","needs_review":false,"review_reason":""}
Do not add explanations or Markdown."""
SYSTEM_PROMPTS = {
    "1.0.0": {"routing": ROUTING_SYSTEM, "urgency": URGENCY_SYSTEM},
    "2.0.0": {"routing": ROUTING_SYSTEM, "urgency": URGENCY_SYSTEM_V2},
}
DEFAULT_PROMPT_VERSION = "1.0.0"
ROUTING_SYSTEM_SHA256 = sha256(ROUTING_SYSTEM.encode("utf-8")).hexdigest()
URGENCY_SYSTEM_SHA256 = sha256(URGENCY_SYSTEM.encode("utf-8")).hexdigest()


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    needs_review: bool
    review_reason: ReviewReason

    @model_validator(mode="after")
    def validate_review_consistency(self):
        if self.needs_review == (self.review_reason is ReviewReason.NONE):
            raise ValueError("review flag and reason are inconsistent")
        return self


class RoutingOutput(ReviewDecision):
    route: RoutingLabel


class UrgencyOutput(ReviewDecision):
    urgency: UrgencyLabel


def _strict_json(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("response is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("response JSON must be an object")
    return value


def parse_routing(text: str) -> dict:
    return RoutingOutput.model_validate(_strict_json(text)).model_dump(mode="json")


def parse_urgency(text: str) -> dict:
    return UrgencyOutput.model_validate(_strict_json(text)).model_dump(mode="json")


def system_for_task(task: Literal["routing", "urgency"], version: str = DEFAULT_PROMPT_VERSION) -> str:
    return SYSTEM_PROMPTS[version][task]


def system_sha256(task: Literal["routing", "urgency"]) -> str:
    return ROUTING_SYSTEM_SHA256 if task == "routing" else URGENCY_SYSTEM_SHA256


def _example(record, task: str) -> str:
    output = {
        "route" if task == "routing" else "urgency": (record.routing if task == "routing" else record.urgency).value,
        "needs_review": record.needs_review,
        "review_reason": record.review_reason.value,
    }
    return f"Example ticket: {record.text}\nExample output: {json.dumps(output, ensure_ascii=False)}"


def demonstration_block(demonstrations: Sequence, task: str) -> str:
    """The exact few-shot text placed before the ticket (empty for zero-shot)."""
    return "\n\n".join(_example(example, task) for example in demonstrations)


def build_prompt_messages(
    record, task, demonstrations: Sequence, use_demonstrations: bool, version: str = DEFAULT_PROMPT_VERSION
) -> list[dict[str, str]]:
    examples = demonstration_block(demonstrations, task) if use_demonstrations else ""
    user = f"{examples}\n\nClassify this ticket:\n{record.text}" if examples else record.text
    return [{"role": "system", "content": system_for_task(task, version)}, {"role": "user", "content": user}]


def render_prompt(tokenizer, task: str, text: str, demonstrations=()) -> str:
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("pinned tokenizer has no chat template")
    from types import SimpleNamespace
    messages = build_prompt_messages(SimpleNamespace(text=text), task, demonstrations, bool(demonstrations))
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
