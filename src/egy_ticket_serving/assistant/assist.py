"""From one ticket and one order to everything the support agent sees.

Code decides every fact here: the dates, and which store policies can still apply.
See docs/adr/0001-code-decides-which-store-policies-can-apply.md.
"""

from datetime import date

from pydantic import BaseModel

from egy_ticket_serving.assistant.arabic import day_and_month, days_ago
from egy_ticket_serving.assistant.store import (
    Order, PolicySource, StorePolicy, StoreReplies, TemplateText, load_store_policies, load_store_replies,
)
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.frozen_classifier import MANIFEST, FrozenClassifier, load_frozen_classifier


class TimeLimit(BaseModel):
    days: int
    days_used: int
    last_day: date


class CitedPolicy(BaseModel):
    id: str
    text: str
    english: str
    source: PolicySource
    time_limit: TimeLimit


class Assistance(BaseModel):
    team: RoutingLabel
    urgency: UrgencyLabel
    cited_policies: list[CitedPolicy]
    summary: str
    reply: str
    missing_information: list[str]


class StoreAssistant:
    def __init__(self, classifier: FrozenClassifier, policies: dict[str, StorePolicy], replies: StoreReplies):
        self._classifier = classifier
        # Looked up here, so a reply that names an unknown policy stops the start and not a later ticket.
        self._with_policy = [(template, policies[template.policy]) for template in replies.with_policy]
        self._without_policy = replies.without_policy

    def assist(self, ticket: str, order: Order, today: date) -> Assistance:
        team = RoutingLabel(self._classifier.predict(ticket, "routing"))
        template, cited, facts = self._choose(team, order, today)
        return Assistance(
            team=team, urgency=UrgencyLabel(self._classifier.predict(ticket, "urgency")), cited_policies=cited,
            summary=template.summary.format(**facts), reply=template.reply.format(**facts),
            missing_information=list(template.missing_information))

    def _choose(self, team: RoutingLabel, order: Order, today: date) -> tuple[TemplateText, list[CitedPolicy], dict[str, str]]:
        for template, policy in self._with_policy:
            if template.team is team and policy.can_apply(order, today):
                cited = _cite(policy, order, today)
                return template, [cited], _facts(cited.time_limit, order)
        return self._without_policy, [], {}


def _cite(policy: StorePolicy, order: Order, today: date) -> CitedPolicy:
    limit = TimeLimit(
        days=policy.days_after_delivery, days_used=(today - order.delivered_on).days, last_day=policy.last_day(order))
    return CitedPolicy(id=policy.id, text=policy.text, english=policy.english, source=policy.source, time_limit=limit)


def _facts(limit: TimeLimit, order: Order) -> dict[str, str]:
    return {
        "item": f"المنتج ({order.items[0].name})" if len(order.items) == 1 else "المنتج",
        "delivered": days_ago(limit.days_used),
        "limit": str(limit.days),
        "last_day": day_and_month(limit.last_day),
    }


def load_store_assistant() -> StoreAssistant:
    return StoreAssistant(load_frozen_classifier(MANIFEST), load_store_policies(), load_store_replies())
