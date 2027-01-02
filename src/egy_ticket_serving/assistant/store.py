"""The invented store: its orders, its store policies, its template replies, its warnings and its notes about a draft."""

from datetime import date, timedelta
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator
import yaml

from egy_ticket_serving.contracts.policy import RoutingLabel
from egy_ticket_serving.frozen_classifier import ROOT


ORDERS = ROOT / "data" / "store-orders-v1.yaml"
POLICIES = ROOT / "configs" / "store-policies-v1.yaml"
REPLIES = ROOT / "configs" / "store-replies-v1.yaml"


ItemType = Literal["clothing", "appliance", "phone_accessory", "custom_made"]
Payment = Literal["card", "cash_on_delivery"]
OrderState = Literal["preparing", "on_the_way", "delivered", "returned", "refunded"]


class _Frozen(BaseModel):
    # A name, phone number or address in an order file is an unknown field, so it is refused.
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrderItem(_Frozen):
    name: str = Field(min_length=1)
    english: str = Field(min_length=1)
    type: ItemType
    price_egp: int = Field(gt=0)


class Order(_Frozen):
    number: str
    items: tuple[OrderItem, ...] = Field(min_length=1)
    payment: Payment
    ordered_on: date
    agreed_on: date | None  # the delivery date that the store and the customer agreed on
    shipped_on: date | None
    delivered_on: date | None
    returned_on: date | None  # the day the item came back to the store
    refunded_on: date | None
    paid_twice: bool  # the store sees two card payments for this order

    @computed_field
    @property
    def state(self) -> OrderState:
        if self.refunded_on:
            return "refunded"
        if self.returned_on:
            return "returned"
        if self.delivered_on:
            return "delivered"
        return "on_the_way" if self.shipped_on else "preparing"

    @computed_field
    @property
    def total_egp(self) -> int:
        return sum(item.price_egp for item in self.items)


class InventedOrder(_Frozen):
    """An order whose dates are counted back from today, so the page never goes out of date."""

    number: str = Field(pattern=r"^\d{4}$")
    items: tuple[OrderItem, ...] = Field(min_length=1)
    payment: Payment
    ordered_days_ago: int = Field(ge=0)
    agreed_days_after_order: int | None = Field(default=None, ge=0)
    shipped_days_ago: int | None = Field(default=None, ge=0)
    delivered_days_ago: int | None = Field(default=None, ge=0)
    returned_days_ago: int | None = Field(default=None, ge=0)
    refunded_days_ago: int | None = Field(default=None, ge=0)
    paid_twice: bool = False

    @model_validator(mode="after")
    def validate_steps(self):
        steps = [self.ordered_days_ago, self.shipped_days_ago, self.delivered_days_ago, self.returned_days_ago]
        happened = [days for days in steps if days is not None]
        if steps[:len(happened)] != happened:
            raise ValueError(f"order {self.number} skips a step")
        # A refund can follow any step, because a cancelled order is refunded without a return.
        if self.refunded_days_ago is not None:
            happened.append(self.refunded_days_ago)
        if happened != sorted(happened, reverse=True):
            raise ValueError(f"order {self.number} has its steps in the wrong order")
        if self.paid_twice and self.payment != "card":
            raise ValueError(f"order {self.number} shows two card payments and was not paid by card")
        return self

    def on(self, today: date) -> Order:
        def day(days_ago: int | None) -> date | None:
            return None if days_ago is None else today - timedelta(days=days_ago)

        ordered_on = today - timedelta(days=self.ordered_days_ago)
        agreed = self.agreed_days_after_order
        return Order(
            number=self.number, items=self.items, payment=self.payment, ordered_on=ordered_on,
            agreed_on=None if agreed is None else ordered_on + timedelta(days=agreed),
            shipped_on=day(self.shipped_days_ago), delivered_on=day(self.delivered_days_ago),
            returned_on=day(self.returned_days_ago), refunded_on=day(self.refunded_days_ago), paid_twice=self.paid_twice)


class MeasuredLimit(_Frozen):
    """A time limit, counted for one order on one day."""

    name: str
    english: str
    days: int
    days_used: int
    last_day: date
    passed: bool


class TimeLimit(_Frozen):
    name: str = Field(min_length=1)
    english: str = Field(min_length=1)
    days: int = Field(gt=0)
    after: Literal["ordered", "delivered", "returned"]

    def measure(self, order: Order, today: date) -> MeasuredLimit | None:
        """Count the days, or return None if the limit has not started.

        The first day is day 0, and the last day counts in full.
        """
        start = {"ordered": order.ordered_on, "delivered": order.delivered_on, "returned": order.returned_on}[self.after]
        if start is None:
            return None
        last_day, day = start + timedelta(days=self.days), today
        if self.after == "ordered":
            # This is the time for delivery: an agreed date comes first, and the counting stops when the order arrives.
            last_day, day = order.agreed_on or last_day, order.delivered_on or today
        return MeasuredLimit(
            name=self.name, english=self.english, days=(last_day - start).days, days_used=(day - start).days,
            last_day=last_day, passed=day > last_day)


class PolicySource(_Frozen):
    kind: Literal["law", "store"]
    reference: str = Field(min_length=1)


class Conditions(_Frozen):
    """What an order must be like for a policy to apply. An empty list means that it does not matter."""

    states: tuple[OrderState, ...] = ()
    payments: tuple[Payment, ...] = ()
    item_types: tuple[ItemType, ...] = ()
    inside: tuple[str, ...] = ()
    passed: tuple[str, ...] = ()


class _PolicyText(_Frozen):
    id: str = Field(pattern=r"^[A-Z]+(-[A-Z0-9]+)*$")
    text: str = Field(min_length=1)
    english: str = Field(min_length=1)
    source: PolicySource


class StorePolicy(_PolicyText):
    conditions: Conditions = Conditions()


class PossiblePolicy(_PolicyText):
    """A store policy that can apply to one order, with its time limits that have started."""

    time_limits: tuple[MeasuredLimit, ...]


class StorePolicies(_Frozen):
    time_limits: dict[str, TimeLimit]
    policies: tuple[StorePolicy, ...]

    @model_validator(mode="after")
    def validate_policies(self):
        ids = [policy.id for policy in self.policies]
        repeated = sorted({policy_id for policy_id in ids if ids.count(policy_id) > 1})
        if repeated:
            raise ValueError(f"several store policies have the same ID: {repeated}")
        inside = {name for policy in self.policies for name in policy.conditions.inside}
        passed = {name for policy in self.policies for name in policy.conditions.passed}
        # Without both sides, a reply could not explain that the time has passed.
        wrong = sorted((inside ^ passed) | (inside ^ self.time_limits.keys()))
        if wrong:
            raise ValueError(f"these time limits are unknown or have no policy for one side: {wrong}")
        return self

    @property
    def by_id(self) -> dict[str, StorePolicy]:
        return {policy.id: policy for policy in self.policies}

    def covers_every_item(self, policy_id: str, order: Order) -> bool:
        needed = self.by_id[policy_id].conditions.item_types
        return not needed or {item.type for item in order.items} <= set(needed)

    def possible(self, order: Order | None, today: date) -> list[PossiblePolicy]:
        """Keep the policies that can still apply, as far as the order can tell.

        Without an order, only the policies that ask nothing of an order are left. A condition on the item type
        holds when one item has it, so a policy can be possible and still not cover every item.
        """
        if order is None:
            return [
                PossiblePolicy(id=policy.id, text=policy.text, english=policy.english, source=policy.source, time_limits=())
                for policy in self.policies if policy.conditions == Conditions()]
        measured = {name: limit.measure(order, today) for name, limit in self.time_limits.items()}
        passed = {name for name, limit in measured.items() if limit and limit.passed}
        types = {item.type for item in order.items}
        possible = []
        for policy in self.policies:
            needs = policy.conditions
            if (
                (not needs.states or order.state in needs.states)
                and (not needs.payments or order.payment in needs.payments)
                and (not needs.item_types or types & set(needs.item_types))
                and not passed & set(needs.inside)
                and passed >= set(needs.passed)
            ):
                limits = [measured[name] for name in (*needs.inside, *needs.passed)]
                possible.append(PossiblePolicy(
                    id=policy.id, text=policy.text, english=policy.english, source=policy.source,
                    time_limits=[limit for limit in limits if limit]))
        return possible


class TemplateText(_Frozen):
    summary: str = Field(min_length=1)
    reply: str = Field(min_length=1)
    missing_information: tuple[str, ...]
    policies: tuple[str, ...] = ()


class PolicyReply(TemplateText):
    """A template for some orders. An empty list means that it does not matter."""

    policies: tuple[str, ...] = Field(min_length=1)
    states: tuple[OrderState, ...] = ()
    payments: tuple[Payment, ...] = ()
    double_payment: bool = False  # only when the money may have been taken twice
    about_item: bool = False  # with several items, the reply also asks which one


class TeamReply(PolicyReply):
    """A template that the team of the ticket can choose."""

    teams: tuple[RoutingLabel, ...] = Field(min_length=1)


class BilingualText(_Frozen):
    text: str = Field(min_length=1)
    english: str = Field(min_length=1)


class SafetyReply(TemplateText):
    """The store's fixed text for danger, with what the support agent must do now."""

    policies: tuple[str, ...] = Field(min_length=1)
    what_to_do_now: tuple[BilingualText, ...] = Field(min_length=1)


WarningKind = Literal["danger", "high_urgency", "danger_removed", "uncertain"]
# The last three are triggers of the review rule. Its fourth, predicted_high, is urgent_outside_billing or urgent_in_billing.
WarningReason = Literal[
    "danger_words", "urgent_outside_billing", "support_agent", "writer", "shown_before", "urgent_in_billing", "low_probability",
    "small_gap", "keyword_high"]


def _refuse_missing(*lists: tuple[object, dict]) -> None:
    if missing := [name for names, texts in lists for name in get_args(names) if name not in texts]:
        raise ValueError(f"these have no text: {missing}")


class WarningTexts(_Frozen):
    titles: dict[WarningKind, BilingualText]
    reasons: dict[WarningReason, BilingualText]

    @model_validator(mode="after")
    def validate_complete(self):
        _refuse_missing((WarningKind, self.titles), (WarningReason, self.reasons))
        return self


OriginKind = Literal["writer", "template", "safety"]
DraftPart = Literal["reply", "summary", "missing_information"]
DraftProblem = Literal[
    "writer_not_available", "writer_too_slow", "writer_saw_danger", "format", "unknown_policy", "policy_not_possible",
    "policy_not_for_every_item", "picked_policy_not_cited", "empty", "too_long", "no_source", "not_arabic"]


class DraftTexts(_Frozen):
    """Where the shown text came from, and why the draft of a model writer is not used."""

    origins: dict[OriginKind, BilingualText]
    parts: dict[DraftPart, BilingualText]
    and_more: str = Field(min_length=1)
    reasons: dict[DraftProblem, BilingualText]

    @model_validator(mode="after")
    def validate_complete(self):
        _refuse_missing((OriginKind, self.origins), (DraftPart, self.parts), (DraftProblem, self.reasons))
        return self


class ExtraQuestion(_Frozen):
    reply: str = Field(min_length=1)
    missing_information: str = Field(min_length=1)


class StoreReplies(_Frozen):
    greeting: str = Field(min_length=1)
    safety: SafetyReply
    with_policy: tuple[TeamReply, ...]
    when_picked: dict[str, tuple[PolicyReply, ...]]  # by the store policy that the support agent picked
    also_which_item: ExtraQuestion
    which_item: TemplateText
    without_order: TemplateText
    without_policy: TemplateText
    warnings: WarningTexts
    drafts: DraftTexts


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_invented_orders(path: Path = ORDERS) -> tuple[InventedOrder, ...]:
    return tuple(InventedOrder.model_validate(raw) for raw in _read(path)["orders"])


def load_store_policies(path: Path = POLICIES) -> StorePolicies:
    return StorePolicies.model_validate(_read(path))


def load_store_replies(path: Path = REPLIES) -> StoreReplies:
    return StoreReplies.model_validate(_read(path))
