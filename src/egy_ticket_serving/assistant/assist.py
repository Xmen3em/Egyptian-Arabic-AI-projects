"""From one ticket and one order to everything the support agent sees.

Code decides every fact here: the dates, and which store policies can still apply.
See docs/adr/0001-code-decides-which-store-policies-can-apply.md.
"""

from datetime import date
from types import SimpleNamespace

from pydantic import BaseModel

from egy_ticket_serving.assistant.arabic import day_and_month, day_month_and_year, days_ago, days_in_words
from egy_ticket_serving.assistant.store import (
    Order, PolicyReply, PossiblePolicy, StorePolicies, StoreReplies, TemplateText, TimeLimit, load_store_policies,
    load_store_replies,
)
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.frozen_classifier import MANIFEST, FrozenClassifier, load_frozen_classifier


STATES = {"preparing": "بيتجهز", "on_the_way": "في الطريق"}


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
        unknown = {policy for template in replies.with_policy for policy in template.policies} - policies.by_id.keys()
        if unknown:
            raise ValueError(f"template replies name unknown store policies: {sorted(unknown)}")
        self._classifier = classifier
        self._policies = policies
        self._replies = replies

    def assist(self, ticket: str, order: Order | None, today: date) -> Assistance:
        team = RoutingLabel(self._classifier.predict(ticket, "routing"))
        urgency = UrgencyLabel(self._classifier.predict(ticket, "urgency"))
        possible = {policy.id: policy for policy in self._policies.possible(order, today)}
        template = self._choose(team, urgency, order, possible.keys())
        facts = _facts(order, self._policies.time_limits, today) if order else {}
        reply = [self._replies.greeting, template.reply.format(**facts)]
        missing = list(template.missing_information)
        cited = template.policies if isinstance(template, PolicyReply) else ()
        if cited and template.about_item and len(order.items) > 1:
            reply.append(self._replies.also_which_item.reply)
            missing.append(self._replies.also_which_item.missing_information)
        return Assistance(
            team=team, urgency=urgency, possible_policies=list(possible.values()),
            cited_policies=[possible[policy] for policy in cited], summary=template.summary.format(**facts),
            reply="\n".join(reply), missing_information=missing)

    def _choose(self, team: RoutingLabel, urgency: UrgencyLabel, order: Order | None, possible: set[str]) -> TemplateText:
        """Pick a template from the team, the urgency and the order. The ticket's own words are not read here."""
        urgent = urgency is UrgencyLabel.HIGH
        # Outside billing, the labelling policy uses HIGH only for danger.
        if urgent and team is not RoutingLabel.BILLING:
            return self._replies.without_policy
        if order is None:
            return self._replies.without_order
        # In billing, HIGH is a charge that was taken twice or that the customer does not know.
        double_payment = urgent or order.paid_twice
        for template in self._replies.with_policy:
            if (
                team in template.teams
                and possible >= set(template.policies)
                and (not template.states or order.state in template.states)
                and (not template.payments or order.payment in template.payments)
                and (double_payment or not template.double_payment)
            ):
                # A promise that is true for one item only must not be made for "the item".
                if all(self._policies.covers_every_item(policy, order) for policy in template.policies):
                    return template
                return self._replies.which_item
        return self._replies.without_policy


def _facts(order: Order, time_limits: dict[str, TimeLimit], today: date) -> dict[str, object]:
    """What a template can use in {braces}.

    A step that has not happened and the last day of a limit that has not started are left out, so a template
    that asks for one fails in the tests and never prints a wrong date.
    """
    facts: dict[str, object] = {"item": f"المنتج ({order.items[0].name})" if len(order.items) == 1 else "المنتج"}
    if order.state in STATES:
        facts["state"] = STATES[order.state]
    for step, day in (("delivered", order.delivered_on), ("returned", order.returned_on), ("refunded", order.refunded_on)):
        if day:
            facts[step] = SimpleNamespace(ago=days_ago((today - day).days), day=day_and_month(day))
    for name, limit in time_limits.items():
        measured = limit.measure(order, today)
        facts[name] = SimpleNamespace(days=days_in_words(limit.days))
        if measured:
            facts[name] = SimpleNamespace(
                days=days_in_words(measured.days), last_day=day_and_month(measured.last_day),
                last_day_and_year=day_month_and_year(measured.last_day))
    return facts


def load_store_assistant() -> StoreAssistant:
    return StoreAssistant(load_frozen_classifier(MANIFEST), load_store_policies(), load_store_replies())
