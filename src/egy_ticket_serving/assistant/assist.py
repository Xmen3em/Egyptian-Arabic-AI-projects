"""From one ticket and one order to everything the support agent sees.

Code decides every fact here: the dates, and which store policies can still apply.
See docs/adr/0001-code-decides-which-store-policies-can-apply.md.
"""

from datetime import date

from pydantic import BaseModel

from egy_ticket_serving.assistant.arabic import day_and_month, days_ago
from egy_ticket_serving.assistant.store import (
    MeasuredLimit, Order, PossiblePolicy, StorePolicies, StoreReplies, TemplateText, load_store_policies, load_store_replies,
)
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.frozen_classifier import MANIFEST, FrozenClassifier, load_frozen_classifier


class Assistance(BaseModel):
    team: RoutingLabel
    urgency: UrgencyLabel
    possible_policies: list[PossiblePolicy]
    cited_policies: list[PossiblePolicy]
    summary: str
    reply: str
    missing_information: list[str]


class StoreAssistant:
    def __init__(self, classifier: FrozenClassifier, policies: StorePolicies, replies: StoreReplies):
        # Checked here, so a reply that names an unknown policy stops the start and not a later ticket.
        unknown = {template.policy for template in replies.with_policy} - policies.by_id.keys()
        if unknown:
            raise ValueError(f"template replies name unknown store policies: {sorted(unknown)}")
        self._classifier = classifier
        self._policies = policies
        self._replies = replies

    def assist(self, ticket: str, order: Order, today: date) -> Assistance:
        team = RoutingLabel(self._classifier.predict(ticket, "routing"))
        possible = self._policies.possible(order, today)
        template, cited, facts = self._choose(team, order, possible)
        return Assistance(
            team=team, urgency=UrgencyLabel(self._classifier.predict(ticket, "urgency")),
            possible_policies=possible, cited_policies=cited,
            summary=template.summary.format(**facts), reply=template.reply.format(**facts),
            missing_information=list(template.missing_information))

    def _choose(
            self, team: RoutingLabel, order: Order, possible: list[PossiblePolicy],
    ) -> tuple[TemplateText, list[PossiblePolicy], dict[str, str]]:
        by_id = {policy.id: policy for policy in possible}
        for template in self._replies.with_policy:
            if template.team is team and template.policy in by_id:
                cited = by_id[template.policy]
                return template, [cited], _facts(cited.time_limits[0], order)
        return self._replies.without_policy, [], {}


def _facts(limit: MeasuredLimit, order: Order) -> dict[str, str]:
    return {
        "item": f"المنتج ({order.items[0].name})" if len(order.items) == 1 else "المنتج",
        "delivered": days_ago(limit.days_used),
        "limit": str(limit.days),
        "last_day": day_and_month(limit.last_day),
    }


def load_store_assistant() -> StoreAssistant:
    return StoreAssistant(load_frozen_classifier(MANIFEST), load_store_policies(), load_store_replies())
