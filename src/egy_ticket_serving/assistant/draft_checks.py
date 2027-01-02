"""Check the draft of a model writer before a person sees it. One problem is enough to refuse the whole draft.

What these checks cannot find: a promise without a number or a day ("we will replace it at once"), and a true number
or date that is used for something else. A person reads every reply for that.
"""

from collections.abc import Sequence, Set
from datetime import date
from fractions import Fraction
import unicodedata

from pydantic import BaseModel, ConfigDict

from egy_ticket_serving.assistant.figures import Figure, find_figures
from egy_ticket_serving.assistant.store import DraftPart, DraftProblem, PossiblePolicy
from egy_ticket_serving.assistant.writer import Draft, WriterInput
from egy_ticket_serving.config import get_settings


class Problem(BaseModel):
    """Why a draft is not used."""

    model_config = ConfigDict(frozen=True)

    check: DraftProblem
    part: DraftPart | None = None
    words: tuple[str, ...] = ()  # the policies, or the numbers and days as the writer wrote them


def check_draft(draft: Draft, given: WriterInput, store_policies: Set[str]) -> list[Problem]:
    """Every problem of a draft. store_policies holds the IDs of all policies that the store has."""
    cited = [policy for policy in given.possible_policies if policy.id in draft.policy_ids]
    # Only the summary and the questions may repeat what the customer wrote. They are for the support agent.
    of_the_reply, with_the_ticket = Sources(given, cited), Sources(given, cited, ticket=given.ticket)
    return [
        *_policy_problems(draft, given, store_policies),
        *_text_problems("reply", (draft.reply,), of_the_reply),
        *_text_problems("summary", (draft.summary,), with_the_ticket),
        *_text_problems("missing_information", draft.missing_information, with_the_ticket)]


def _policy_problems(draft: Draft, given: WriterInput, store_policies: Set[str]) -> list[Problem]:
    problems = []
    impossible = dict.fromkeys(cited for cited in draft.policy_ids if cited not in {policy.id for policy in given.possible_policies})
    if known := tuple(policy for policy in impossible if policy in store_policies):
        problems.append(Problem(check="policy_not_possible", words=known))
    # An invented ID can hold any text, so it is not repeated on the page.
    if len(known) < len(impossible):
        problems.append(Problem(check="unknown_policy"))
    # It holds for some items of the order only, and code cannot see which item the reply promises it for.
    if partly := tuple(policy for policy in given.not_for_every_item if policy in draft.policy_ids):
        problems.append(Problem(check="policy_not_for_every_item", words=partly))
    picked = given.picked_policy
    # When the items of an order have different policies, a draft may ask which one is meant and cite nothing yet.
    asks_first = not draft.policy_ids and draft.missing_information and given.not_for_every_item
    if picked is not None and picked not in draft.policy_ids and not asks_first:
        problems.append(Problem(check="picked_policy_not_cited", words=(picked,)))
    return problems


def _text_problems(part: DraftPart, texts: Sequence[str], sources: "Sources") -> list[Problem]:
    if not all(texts):
        return [Problem(check="empty", part=part)]
    text = "\n".join(texts)
    if not text:  # nothing is missing
        return []
    if len(text) > longest(part):
        return [Problem(check="too_long", part=part)]  # the rest of it is not read
    problems = []
    if unproved := dict.fromkeys(figure.written for figure in find_figures(text, sources.today) if not sources.have(figure)):
        problems.append(Problem(check="no_source", part=part, words=tuple(unproved)))
    if not _is_mostly_arabic(text):
        problems.append(Problem(check="not_arabic", part=part))
    return problems


def longest(part: DraftPart) -> int:
    limits = get_settings().assistant
    return limits.max_reply_characters if part == "reply" else limits.max_summary_characters


def _is_mostly_arabic(text: str) -> bool:
    """Latin letters are fine for the name of a product. Any other script is not, because nobody here can check it."""
    scripts = [unicodedata.name(letter, "?").split()[0] for letter in unicodedata.normalize("NFKC", text) if letter.isalpha()]
    return (
        bool(scripts) and set(scripts) <= {"ARABIC", "LATIN"}
        and scripts.count("ARABIC") / len(scripts) >= get_settings().assistant.min_arabic_share)


class Sources:
    """What the figures of a draft may come from: the cited policies, the order, and what code worked out from it."""

    def __init__(self, given: WriterInput, cited: Sequence[PossiblePolicy], *, ticket: str = ""):
        self.today = given.today
        self._limits: set[int] = set()
        self._last_days: set[date] = set()
        self._steps: set[date] = set()
        self._numbers: set[Fraction] = set()
        self._amounts: set[Fraction] = set()
        texts = [policy.text for policy in cited]
        if (order := given.order) is not None:
            names = {limit.name for policy in cited for limit in policy.time_limits}
            limits = [limit for limit in given.facts.time_limits if limit.name in names]
            self._limits = {limit.days for limit in limits if limit.days}
            self._last_days = {limit.last_day for limit in limits} | {order.agreed_on} - {None}
            self._steps = {step.day for step in given.facts.steps}
            self._numbers = {Fraction(len(order.items))} if len(order.items) > 1 else set()
            self._amounts = {Fraction(amount) for amount in (order.total_egp, *(item.price_egp for item in order.items))}
            texts += [order.number, *(name for item in order.items for name in (item.name, item.english))]
        self._texts = [figure for text in texts for figure in find_figures(text, self.today)]
        self._ticket = find_figures(ticket, self.today)

    def have(self, figure: Figure) -> bool:
        return self._store_says(figure) or self._customer_said(figure)

    def _store_says(self, figure: Figure) -> bool:
        if figure.kind == "day":
            # "On Tuesday" can be a promise, so what already happened on a Tuesday does not prove it.
            days = {day for day in self._last_days if day >= self.today} if figure.coming else self._last_days | self._steps
            return any(figure.value.fits(day, self.today) for day in days)
        if figure.kind == "period" and (figure.ago or figure.passed):
            if any(_is_within((self.today - day).days, figure) for day in self._steps):
                return True
            if figure.ago:
                return False  # a time limit says nothing about what happened two days ago
        if figure.kind == "period" and any(_is_within(days, figure) for days in self._limits):
            return True
        if figure.kind in {"amount", "number"} and figure.value in self._amounts:
            return True
        return figure.kind == "number" and figure.value in self._numbers or any(_is_same(figure, said) for said in self._texts)

    def _customer_said(self, figure: Figure) -> bool:
        for said in self._ticket:
            if _is_same(figure, said):
                return True
            # "5000" in the ticket can be "5000 pounds" in the summary, and the other way round.
            if figure.count is not None and figure.count == said.count and "number" in {figure.kind, said.kind}:
                return True
        return False


def _is_within(days: int, period: Figure) -> bool:
    shortest, longest_ = period.value
    return shortest <= days <= longest_


def _is_same(figure: Figure, said: Figure) -> bool:
    if figure.kind != said.kind:
        return False
    if figure.kind == "period":
        return figure.value[0] <= said.value[1] and said.value[0] <= figure.value[1]
    return figure.value == said.value and figure.count == said.count and (
        figure.kind != "other" or figure.count is not None or figure.written == said.written)
