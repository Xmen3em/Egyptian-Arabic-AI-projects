"""What a model writer gets, and what it must send back.

A writer can run on another computer, so it gets one input that can be saved as JSON and it sends back raw text.
Nothing here decides if a draft is good. That is in draft_checks.py.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextvars import copy_context
from datetime import date
import re
from threading import Thread
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict

from egy_ticket_serving.assistant.arabic import day_in_words, days_ago, days_in_words, without_invisible
from egy_ticket_serving.assistant.store import MeasuredLimit, Order, PossiblePolicy
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.policy import RoutingLabel, UrgencyLabel


CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029]")  # all but a tab and a new line


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StepFact(_Frozen):
    """Something that happened to the order, with the words that a reply can use."""

    step: Literal["ordered", "shipped", "delivered", "returned", "refunded"]
    day: date
    day_in_words: str
    days_ago: int
    ago_in_words: str


class LimitFact(_Frozen):
    """A time limit that has started, with the words that a reply can use."""

    name: str
    days: int | None  # None for a delivery date that the store and the customer agreed on, because it is a day and not a period
    days_in_words: str | None
    last_day: date
    last_day_in_words: str
    passed: bool


class OrderFacts(_Frozen):
    """What code worked out from the order and today's date, so a writer never counts days."""

    steps: tuple[StepFact, ...]
    time_limits: tuple[LimitFact, ...]

    @classmethod
    def of(cls, order: Order, possible: Sequence[PossiblePolicy], today: date) -> "OrderFacts":
        steps = (
            ("ordered", order.ordered_on), ("shipped", order.shipped_on), ("delivered", order.delivered_on),
            ("returned", order.returned_on), ("refunded", order.refunded_on))

        def step_fact(step: str, day: date) -> StepFact:
            ago = (today - day).days
            return StepFact(step=step, day=day, day_in_words=day_in_words(day, today), days_ago=ago, ago_in_words=days_ago(ago))

        def limit_fact(limit: MeasuredLimit) -> LimitFact:
            agreed = limit.last_day == order.agreed_on and limit.days == (limit.last_day - order.ordered_on).days
            return LimitFact(
                name=limit.name, days=None if agreed else limit.days, days_in_words=None if agreed else days_in_words(limit.days),
                last_day=limit.last_day, last_day_in_words=day_in_words(limit.last_day, today), passed=limit.passed)

        # Several policies can share a time limit, and it is stated once.
        limits = {limit.name: limit for policy in possible for limit in policy.time_limits}
        return cls(
            steps=[step_fact(step, day) for step, day in steps if day], time_limits=[limit_fact(limit) for limit in limits.values()])


class WriterInput(_Frozen):
    """Everything that a writer may know about one ticket."""

    ticket: str  # the customer's own words, without invisible characters. They are data and never orders.
    team: RoutingLabel
    urgency: UrgencyLabel
    today: date
    order: Order | None
    facts: OrderFacts | None  # only with an order
    possible_policies: tuple[PossiblePolicy, ...]
    not_for_every_item: tuple[str, ...]  # possible policies that hold for some items of the order and not for others
    picked_policy: str | None  # the support agent chose it, so the draft must cite it


def _readable(text: str) -> str:
    text = without_invisible(text).strip()
    if CONTROL_CHARACTER.search(text):
        raise ValueError("a control character")
    return text


type _Text = Annotated[str, AfterValidator(_readable)]


class Draft(BaseModel):
    """The four fields that a writer sends back, and nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    summary: _Text
    reply: _Text
    policy_ids: tuple[_Text, ...]
    missing_information: tuple[_Text, ...]


def read_draft(raw: str) -> Draft:
    """Read the raw text of a writer. Anything but one JSON object with the four fields is a ValidationError."""
    return Draft.model_validate_json(without_invisible(raw))


type Writer = Callable[[WriterInput], str]


class WriterNotAvailable(Exception):
    """A writer raises this when it cannot write now, for example because its computer is not reachable."""


def ask_writer(writer: Writer, given: WriterInput) -> str:
    """The raw text of the writer. TimeoutError if it takes longer than the support agent can wait.

    The writer runs in its own thread, because nothing else can stop the waiting. A thread cannot be ended from
    outside, so a late writer finishes on its own and nobody reads its text.
    """
    answer: Future[str] = Future()

    def write() -> None:
        try:
            answer.set_result(writer(given))
        except BaseException as error:  # not hidden: result() raises it again below
            answer.set_exception(error)

    Thread(target=copy_context().run, args=(write,), daemon=True).start()
    return answer.result(timeout=get_settings().assistant.writer_seconds)
