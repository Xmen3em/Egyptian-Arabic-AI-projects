"""From one ticket and one order to everything the support agent sees.

Code decides every fact here: the dates, and which store policies can still apply.
See docs/adr/0001-code-decides-which-store-policies-can-apply.md.
A model writer may write the text. Code checks it first, and shows the template reply when one check fails.
"""

from collections.abc import Sequence, Set
from datetime import date
from types import SimpleNamespace

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from egy_ticket_serving.assistant.arabic import day_and_month, day_month_and_year, days_ago, days_in_words, without_invisible
from egy_ticket_serving.assistant.danger import DangerWords, load_danger_words
from egy_ticket_serving.assistant.draft_checks import Problem, check_draft, longest
from egy_ticket_serving.assistant.store import (
    BilingualText, DraftPart, DraftProblem, Order, OriginKind, PolicyReply, PossiblePolicy, StorePolicies, StoreReplies,
    TemplateText, TimeLimit, WarningKind, WarningReason, load_store_policies, load_store_replies,
)
from egy_ticket_serving.assistant.writer import (
    Draft, OrderFacts, Writer, WriterInput, WriterNotAvailable, ask_writer, read_draft,
)
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel
from egy_ticket_serving.frozen_classifier import MANIFEST, FrozenClassifier, load_frozen_classifier
from egy_ticket_serving.review_rule import ReviewRule, load_review_rule


STATES = {"preparing": "بيتجهز", "on_the_way": "في الطريق"}
SAFE = "SAFE"  # picking this store policy means that there is danger


class TicketWarning(BaseModel):
    kind: WarningKind
    title: str
    english: str
    reasons: list[BilingualText]


class Corrections(BaseModel):
    """What the support agent changed for one ticket. Without any of them, the app decides alone."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    team: RoutingLabel | None = None
    policy: str | None = None
    danger: bool = False  # they say that there is danger
    danger_shown: bool = False  # a danger warning was already on the page for this ticket
    no_danger: bool = False  # they read the ticket and say that there is none. Nothing else switches the safety reply off.

    @model_validator(mode="after")
    def validate_danger(self):
        if self.no_danger and (self.danger or self.policy == SAFE):
            raise ValueError(f"no_danger cannot come together with danger or with the policy {SAFE}")
        return self


class PolicyNotPossible(ValueError):
    """The support agent picked a store policy that cannot apply to this order."""


class DraftReason(BilingualText):
    """Why the draft of a model writer is not used, in words, and as a name that a report can count."""

    check: DraftProblem
    part: DraftPart | None = None


class Origin(BilingualText):
    """Who wrote the text on the page."""

    kind: OriginKind
    reasons: list[DraftReason]  # filled only when a draft was refused


class Assistance(BaseModel):
    team: RoutingLabel
    sorted_team: RoutingLabel | None = None  # what the sorting said, only when the support agent chose another team
    urgency: UrgencyLabel
    warnings: list[TicketWarning]
    what_to_do_now: list[BilingualText]  # filled only with the safety reply
    possible_policies: list[PossiblePolicy]
    picked_policy: str | None = None  # only when the support agent picked one
    cited_policies: list[PossiblePolicy]
    summary: str
    reply: str
    missing_information: list[str]
    origin: Origin | None = None  # only when a model writer is connected


class StoreAssistant:
    def __init__(
        self, classifier: FrozenClassifier, review_rule: ReviewRule, danger_words: DangerWords, policies: StorePolicies,
        replies: StoreReplies,
    ):
        # Checked here, so a reply that names an unknown policy stops the start and not a later ticket.
        written = (replies.safety, *replies.with_policy, *(reply for group in replies.when_picked.values() for reply in group))
        named = {policy for template in written for policy in template.policies} | replies.when_picked.keys()
        unknown = named - policies.by_id.keys()
        if unknown:
            raise ValueError(f"template replies name unknown store policies: {sorted(unknown)}")
        self._classifier = classifier
        self._review_rule = review_rule
        self._danger_words = danger_words
        self._policies = policies
        self._replies = replies

    def assist(
        self, ticket: str, order: Order | None, today: date, corrections: Corrections = Corrections(),
        writer: Writer | None = None,
    ) -> Assistance:
        """Everything the support agent sees, after what this person corrected.

        Without a model writer, only the templates write.
        """
        ticket = without_invisible(ticket)
        possible = {policy.id: policy for policy in self._policies.possible(order, today)}
        picked = corrections.policy
        if picked is not None and picked not in possible:
            raise PolicyNotPossible(f"the store policy {picked} is not possible here. Possible: {', '.join(possible)}")
        sorted_team = RoutingLabel(self._classifier.predict(ticket, "routing"))
        team = corrections.team or sorted_team
        urgency = UrgencyLabel(self._classifier.predict(ticket, "urgency"))
        warnings = self._warnings(ticket, sorted_team, corrections)
        found = {
            "team": team, "sorted_team": None if team is sorted_team else sorted_team, "urgency": urgency,
            "warnings": warnings, "possible_policies": list(possible.values())}

        # Danger is decided first, so a ticket with a danger warning never goes to a model writer.
        if any(warning.kind == "danger" for warning in warnings):
            safety = self._safety(found, possible)
            return self._written_by("safety", safety) if writer else safety
        template = self._template(found, order, today, possible, picked)
        if writer is None:
            return template

        draft, problems = self._draft(writer, WriterInput(
            ticket=ticket, team=team, urgency=urgency, today=today, order=order,
            facts=OrderFacts.of(order, list(possible.values()), today) if order else None,
            possible_policies=possible.values(), picked_policy=picked,
            not_for_every_item=[policy for policy in possible if order and not self._policies.covers_every_item(policy, order)]))
        if draft and SAFE in draft.policy_ids:
            if not corrections.no_danger:
                found["warnings"] = self._warnings(ticket, sorted_team, corrections, writer_saw_danger=True)
                return self._written_by("safety", self._safety(found, possible))
            problems = [Problem(check="writer_saw_danger"), *problems]  # the support agent read the ticket, so they decide
        if draft is None or problems:
            return self._written_by("template", template, problems)
        return self._written_by("writer", template.model_copy(update={
            "summary": draft.summary, "reply": draft.reply, "missing_information": list(draft.missing_information),
            "cited_policies": [possible[policy] for policy in dict.fromkeys(draft.policy_ids)]}))

    def _draft(self, writer: Writer, given: WriterInput) -> tuple[Draft | None, list[Problem]]:
        """What the writer sent back, or None when there is nothing to read, and every problem that the checks found."""
        try:
            raw = ask_writer(writer, given)
        except WriterNotAvailable:
            return None, [Problem(check="writer_not_available")]
        except TimeoutError:
            return None, [Problem(check="writer_too_slow")]
        try:
            draft = read_draft(raw)
        except ValidationError:
            return None, [Problem(check="format")]
        return draft, check_draft(draft, given, self._policies.by_id.keys())

    def _written_by(self, kind: OriginKind, answer: Assistance, problems: Sequence[Problem] = ()) -> Assistance:
        """Add who wrote the text, and why a draft was refused."""
        texts, most = self._replies.drafts, get_settings().assistant.max_named_words

        def explained(problem: Problem) -> DraftReason:
            words = "، ".join(problem.words if len(problem.words) <= most else (*problem.words[:most], texts.and_more))
            reason, part = texts.reasons[problem.check], texts.parts.get(problem.part)
            limit = longest(problem.part) if problem.part else None
            return DraftReason(
                check=problem.check, part=problem.part,
                text=reason.text.format(words=words, limit=limit, part=part and part.text),
                english=reason.english.format(limit=limit, part=part and part.english))

        origin = texts.origins[kind]
        return answer.model_copy(update={"origin": Origin(
            kind=kind, text=origin.text, english=origin.english, reasons=[explained(problem) for problem in problems])})

    def _template(
        self, found: dict[str, object], order: Order | None, today: date, possible: dict[str, PossiblePolicy], picked: str | None,
    ) -> Assistance:
        """The draft that needs no language model: fixed text and order facts."""
        template = self._choose(found["team"], found["urgency"], order, possible.keys(), picked)
        facts = _facts(order, self._policies.time_limits, today) if order else {}
        reply = [self._replies.greeting, template.reply.format(**facts)]
        missing = list(template.missing_information)
        if isinstance(template, PolicyReply) and template.about_item and len(order.items) > 1:
            reply.append(self._replies.also_which_item.reply)
            missing.append(self._replies.also_which_item.missing_information)
        return Assistance(
            **found, what_to_do_now=[], picked_policy=picked, cited_policies=[possible[policy] for policy in template.policies],
            summary=template.summary.format(**facts), reply="\n".join(reply), missing_information=missing)

    def _warnings(
        self, ticket: str, sorted_team: RoutingLabel, corrections: Corrections, *, writer_saw_danger: bool = False,
    ) -> list[TicketWarning]:
        """What the support agent must notice, the most serious first."""
        team = corrections.team or sorted_team
        triggers = self._review_rule.triggers(ticket, self._classifier.scores(ticket, "urgency"))
        urgent = "predicted_high" in triggers
        words = self._danger_words.find(ticket)
        # Outside billing, the labelling policy uses HIGH only for danger. A corrected team can add this reason
        # and never remove it, so both teams count.
        outside_billing = urgent and {sorted_team, team} != {RoutingLabel.BILLING}
        applies: dict[WarningReason, bool] = {
            "danger_words": bool(words), "urgent_outside_billing": outside_billing,
            "support_agent": corrections.danger or corrections.policy == SAFE, "writer": writer_saw_danger}
        danger: list[WarningReason] = [reason for reason, applied in applies.items() if applied]
        if corrections.danger_shown and not danger:
            danger = ["shown_before"]
        removed = corrections.no_danger
        # The same urgency is not a sign of danger and of a payment problem at one time.
        urgent_in_billing = urgent and team is RoutingLabel.BILLING and (removed or not outside_billing)
        named: dict[WarningKind, list[WarningReason]] = {
            "danger": [] if removed else danger,
            "high_urgency": ["urgent_in_billing"] if urgent_in_billing else [],
            "danger_removed": danger if removed else [],
            "uncertain": [trigger for trigger in triggers if trigger != "predicted_high"]}
        texts, filled = self._replies.warnings, {"words": "، ".join(words)}
        return [
            TicketWarning(kind=kind, title=texts.titles[kind].text, english=texts.titles[kind].english, reasons=[
                BilingualText(text=texts.reasons[reason].text.format(**filled), english=texts.reasons[reason].english)
                for reason in reasons])
            for kind, reasons in named.items() if reasons]

    def _safety(self, found: dict[str, object], possible: dict[str, PossiblePolicy]) -> Assistance:
        """The fixed text for danger. No order fact, no picked policy and no other request in the ticket can change it."""
        safety = self._replies.safety
        return Assistance(
            **found, what_to_do_now=list(safety.what_to_do_now), cited_policies=[possible[policy] for policy in safety.policies],
            summary=safety.summary, reply=safety.reply, missing_information=list(safety.missing_information))

    def _choose(
        self, team: RoutingLabel, urgency: UrgencyLabel, order: Order | None, possible: Set[str], picked: str | None,
    ) -> TemplateText:
        """Pick a template from the order and from the picked policy, or from the team if nobody picked one.

        A ticket with an active danger warning never comes this far.
        """
        if picked is not None:
            templates = [
                *self._replies.when_picked.get(picked, ()),
                *(template for template in self._replies.with_policy if picked in template.policies)]
        elif order is None:
            return self._replies.without_order
        else:
            templates = [template for template in self._replies.with_policy if team in template.teams]
        # Only the policy of a double payment needs this, so picking it says the same as an urgent billing ticket.
        double_payment = picked is not None or urgency is UrgencyLabel.HIGH or order.paid_twice
        for template in templates:
            if (
                possible >= set(template.policies)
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
