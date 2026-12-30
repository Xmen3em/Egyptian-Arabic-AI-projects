"""From one ticket and one order to everything the support agent sees.

Code decides every fact here: the dates, and which store policies can still apply.
See docs/adr/0001-code-decides-which-store-policies-can-apply.md.
"""

from datetime import date
from types import SimpleNamespace

from pydantic import BaseModel

from egy_ticket_serving.assistant.arabic import day_and_month, day_month_and_year, days_ago, days_in_words
from egy_ticket_serving.assistant.danger import DangerWords, load_danger_words
from egy_ticket_serving.assistant.store import (
    BilingualText, Order, PolicyReply, PossiblePolicy, StorePolicies, StoreReplies, TemplateText, TimeLimit,
    WarningKind, WarningReason, load_store_policies, load_store_replies,
)
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.frozen_classifier import MANIFEST, FrozenClassifier, load_frozen_classifier
from egy_ticket_serving.review_rule import ReviewRule, load_review_rule


STATES = {"preparing": "بيتجهز", "on_the_way": "في الطريق"}


class TicketWarning(BaseModel):
    kind: WarningKind
    title: str
    english: str
    reasons: list[BilingualText]


class Assistance(BaseModel):
    team: RoutingLabel
    urgency: UrgencyLabel
    warnings: list[TicketWarning]
    what_to_do_now: list[BilingualText]  # filled only with the safety reply
    possible_policies: list[PossiblePolicy]
    cited_policies: list[PossiblePolicy]
    summary: str
    reply: str
    missing_information: list[str]


class StoreAssistant:
    def __init__(
        self, classifier: FrozenClassifier, review_rule: ReviewRule, danger_words: DangerWords, policies: StorePolicies,
        replies: StoreReplies,
    ):
        # Checked here, so a reply that names an unknown policy stops the start and not a later ticket.
        named = {policy for template in (replies.safety, *replies.with_policy) for policy in template.policies}
        unknown = named - policies.by_id.keys()
        if unknown:
            raise ValueError(f"template replies name unknown store policies: {sorted(unknown)}")
        self._classifier = classifier
        self._review_rule = review_rule
        self._danger_words = danger_words
        self._policies = policies
        self._replies = replies

    def assist(self, ticket: str, order: Order | None, today: date, *, danger_reported: bool = False) -> Assistance:
        """Everything the support agent sees. danger_reported means that this person says there is danger."""
        team = RoutingLabel(self._classifier.predict(ticket, "routing"))
        urgency = UrgencyLabel(self._classifier.predict(ticket, "urgency"))
        warnings = self._warnings(ticket, team, danger_reported)
        possible = {policy.id: policy for policy in self._policies.possible(order, today)}
        if any(warning.kind == "danger" for warning in warnings):
            return self._safety(team, urgency, warnings, possible)
        template = self._choose(team, urgency, order, possible.keys())
        facts = _facts(order, self._policies.time_limits, today) if order else {}
        reply = [self._replies.greeting, template.reply.format(**facts)]
        missing = list(template.missing_information)
        if isinstance(template, PolicyReply) and template.about_item and len(order.items) > 1:
            reply.append(self._replies.also_which_item.reply)
            missing.append(self._replies.also_which_item.missing_information)
        return Assistance(
            team=team, urgency=urgency, warnings=warnings, what_to_do_now=[], possible_policies=list(possible.values()),
            cited_policies=[possible[policy] for policy in template.policies], summary=template.summary.format(**facts),
            reply="\n".join(reply), missing_information=missing)

    def _warnings(self, ticket: str, team: RoutingLabel, danger_reported: bool) -> list[TicketWarning]:
        """What the support agent must notice, the most serious first."""
        triggers = self._review_rule.triggers(ticket, self._classifier.scores(ticket, "urgency"))
        urgent = "predicted_high" in triggers
        words = self._danger_words.find(ticket)
        # Outside billing, the labelling policy uses HIGH only for danger.
        danger: dict[WarningReason, bool] = {
            "danger_words": bool(words), "urgent_outside_billing": urgent and team is not RoutingLabel.BILLING,
            "support_agent": danger_reported}
        named: dict[WarningKind, list[WarningReason]] = {
            "danger": [reason for reason, applies in danger.items() if applies],
            "high_urgency": ["urgent_in_billing"] if urgent and team is RoutingLabel.BILLING else [],
            "uncertain": [trigger for trigger in triggers if trigger != "predicted_high"]}
        texts, filled = self._replies.warnings, {"words": "، ".join(words)}
        return [
            TicketWarning(kind=kind, title=texts.titles[kind].text, english=texts.titles[kind].english, reasons=[
                BilingualText(text=texts.reasons[reason].text.format(**filled), english=texts.reasons[reason].english)
                for reason in reasons])
            for kind, reasons in named.items() if reasons]

    def _safety(
        self, team: RoutingLabel, urgency: UrgencyLabel, warnings: list[TicketWarning], possible: dict[str, PossiblePolicy],
    ) -> Assistance:
        """The fixed text for danger. No order fact and no other request in the ticket can change it."""
        safety = self._replies.safety
        return Assistance(
            team=team, urgency=urgency, warnings=warnings, what_to_do_now=list(safety.what_to_do_now),
            possible_policies=list(possible.values()), cited_policies=[possible[policy] for policy in safety.policies],
            summary=safety.summary, reply=safety.reply, missing_information=list(safety.missing_information))

    def _choose(self, team: RoutingLabel, urgency: UrgencyLabel, order: Order | None, possible: set[str]) -> TemplateText:
        """Pick a template from the team, the urgency and the order. Danger never comes this far."""
        if order is None:
            return self._replies.without_order
        # Only billing tickets can still be HIGH here: a charge that was taken twice or that the customer does not know.
        double_payment = urgency is UrgencyLabel.HIGH or order.paid_twice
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
    return StoreAssistant(
        load_frozen_classifier(MANIFEST), load_review_rule(), load_danger_words(), load_store_policies(), load_store_replies())
