"""The invented store: its orders, its store policies and its template replies."""

from datetime import date, timedelta
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator
import yaml

from egy_ticket_serving.contracts.policy import RoutingLabel
from egy_ticket_serving.frozen_classifier import ROOT


ORDERS = ROOT / "data" / "store-orders-v1.yaml"
POLICIES = ROOT / "configs" / "store-policies-v1.yaml"
REPLIES = ROOT / "configs" / "store-replies-v1.yaml"


class _Frozen(BaseModel):
    # A name, phone number or address in an order file is an unknown field, so it is refused.
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrderItem(_Frozen):
    name: str = Field(min_length=1)
    english: str = Field(min_length=1)
    price_egp: int = Field(gt=0)


class Order(_Frozen):
    number: str
    items: tuple[OrderItem, ...] = Field(min_length=1)
    payment: Literal["card", "cash_on_delivery"]
    ordered_on: date
    delivered_on: date | None

    @computed_field
    @property
    def total_egp(self) -> int:
        return sum(item.price_egp for item in self.items)


class InventedOrder(_Frozen):
    """An order whose dates are counted back from today, so the page never goes out of date."""

    number: str = Field(pattern=r"^\d{4}$")
    items: tuple[OrderItem, ...] = Field(min_length=1)
    payment: Literal["card", "cash_on_delivery"]
    ordered_days_ago: int = Field(ge=0)
    delivered_days_ago: int | None = Field(ge=0)

    @model_validator(mode="after")
    def validate_dates(self):
        if self.delivered_days_ago is not None and self.delivered_days_ago > self.ordered_days_ago:
            raise ValueError(f"order {self.number} is delivered before it is made")
        return self

    def on(self, today: date) -> Order:
        delivered_on = None if self.delivered_days_ago is None else today - timedelta(days=self.delivered_days_ago)
        return Order(
            number=self.number, items=self.items, payment=self.payment,
            ordered_on=today - timedelta(days=self.ordered_days_ago), delivered_on=delivered_on)


class PolicySource(_Frozen):
    kind: Literal["law", "store"]
    reference: str = Field(min_length=1)


class StorePolicy(_Frozen):
    id: str = Field(pattern=r"^[A-Z]+(-[A-Z0-9]+)*$")
    text: str = Field(min_length=1)
    english: str = Field(min_length=1)
    source: PolicySource
    days_after_delivery: int = Field(ge=0)

    def last_day(self, order: Order) -> date | None:
        """The day of delivery is day 0, and the last day counts in full."""
        return order.delivered_on and order.delivered_on + timedelta(days=self.days_after_delivery)

    def can_apply(self, order: Order, today: date) -> bool:
        last_day = self.last_day(order)
        return last_day is not None and today <= last_day


class TemplateText(_Frozen):
    summary: str = Field(min_length=1)
    reply: str = Field(min_length=1)
    missing_information: tuple[str, ...]


class PolicyReply(TemplateText):
    team: RoutingLabel
    policy: str


class StoreReplies(_Frozen):
    with_policy: tuple[PolicyReply, ...]
    without_policy: TemplateText


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_invented_orders(path: Path = ORDERS) -> tuple[InventedOrder, ...]:
    return tuple(InventedOrder.model_validate(raw) for raw in _read(path)["orders"])


def load_store_policies(path: Path = POLICIES) -> dict[str, StorePolicy]:
    policies = [StorePolicy.model_validate(raw) for raw in _read(path)["policies"]]
    return {policy.id: policy for policy in policies}


def load_store_replies(path: Path = REPLIES) -> StoreReplies:
    return StoreReplies.model_validate(_read(path))
