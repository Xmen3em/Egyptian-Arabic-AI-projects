"""Turn what a model writer gets into the messages of a chat model. The words are in configs/store-writer-prompts-v1.yaml.

The rules are requests to the model. What must hold is checked in draft_checks.py.
"""

from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
from string import Template
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from egy_ticket_serving.assistant.arabic import day_in_words
from egy_ticket_serving.assistant.store import ItemType, OrderState, Payment
from egy_ticket_serving.assistant.writer import Draft, StepFact, WriterInput
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.frozen_classifier import ROOT


PROMPTS = ROOT / "configs" / "store-writer-prompts-v1.yaml"

PromptName = Literal["rules", "examples"]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExampleDraft(_Frozen):
    summary: str = Field(min_length=1)
    reply: str = Field(min_length=1)
    policy_ids: tuple[str, ...]
    missing_information: tuple[str, ...]


class Example(_Frozen):
    situation: str = Field(min_length=1)
    message: str = Field(min_length=1)
    draft: ExampleDraft


class PromptWords(_Frozen):
    """How the order and its facts are told. Code fills in the parts in {braces}."""

    policy: str
    not_for_every_item: str
    picked: str
    no_order: str
    today: str
    number: str
    state: str
    states: dict[OrderState, str]
    payment: str
    payments: dict[Payment, str]
    not_paid_yet: str
    paid_twice: str
    items: str
    item: str
    item_types: dict[ItemType, str]
    steps: str
    step: str
    step_names: dict[str, str]
    limits: str
    limit: str
    running: str
    passed: str

    @model_validator(mode="after")
    def validate_complete(self):
        steps = get_args(StepFact.model_fields["step"].annotation)
        for names, texts in (
            (get_args(OrderState), self.states), (get_args(Payment), self.payments), (get_args(ItemType), self.item_types),
            (steps, self.step_names),
        ):
            if texts.keys() != set(names):
                raise ValueError(f"these need one text each: {sorted(names)}")
        return self


class WriterPrompts(_Frozen):
    version: str
    rules: str
    examples_title: str
    example: str
    examples: tuple[Example, ...]
    message: str
    words: PromptWords

    def build(self, given: WriterInput, name: PromptName) -> list[dict[str, str]]:
        """The messages for one ticket: the rules first, and the customer's text last."""
        if name not in get_args(PromptName):
            raise ValueError(f"unknown prompt: {name}")
        # A customer who writes the closing mark must not get out of it.
        ticket = given.ticket.replace("<", "‹").replace(">", "›")
        message = Template(self.message).substitute(
            policies=self._policies_part(given), order=self.order_part(given), team=given.team.value,
            urgency=given.urgency.value, ticket=ticket)
        return [{"role": "system", "content": self._rules_part(name)}, {"role": "user", "content": message}]

    def _rules_part(self, name: PromptName) -> str:
        limits = get_settings().assistant
        parts = [Template(self.rules).substitute(
            max_reply_characters=limits.max_reply_characters, max_summary_characters=limits.max_summary_characters)]
        if name == "examples":
            parts += [self.examples_title, *(
                Template(self.example).substitute(
                    situation=example.situation, message=example.message,
                    answer=json.dumps(example.draft.model_dump(mode="json"), ensure_ascii=False))
                for example in self.examples)]
        return "\n\n".join(parts)

    def _policies_part(self, given: WriterInput) -> str:
        words = self.words
        lines = [
            words.policy.format(
                id=policy.id, text=policy.text, mark=words.not_for_every_item if policy.id in given.not_for_every_item else "")
            for policy in given.possible_policies]
        if given.picked_policy:
            lines.append(words.picked.format(policy=given.picked_policy))
        return "\n".join(lines)

    def order_part(self, given: WriterInput) -> str:
        """The order and its facts in words. The periods are left out, because the policies already say them."""
        words, order = self.words, given.order
        if order is None:
            return words.no_order
        payment = [words.payments[order.payment]]
        if order.payment == "cash_on_delivery" and order.delivered_on is None:
            payment.append(words.not_paid_yet)
        lines = [
            words.today.format(today=day_in_words(given.today, given.today)),
            words.number.format(number=order.number),
            words.state.format(state=words.states[order.state]),
            words.payment.format(payment="، ".join(payment)),
            *([words.paid_twice] if order.paid_twice else []),
            words.items,
            *(words.item.format(name=item.name, type=words.item_types[item.type], price=item.price_egp) for item in order.items),
            words.steps,
            *(words.step.format(step=words.step_names[step.step], day=step.day_in_words, ago=step.ago_in_words)
              for step in given.facts.steps)]
        if given.facts.time_limits:
            lines += [words.limits, *(
                words.limit.format(
                    name=limit.name, last_day=limit.last_day_in_words, status=words.passed if limit.passed else words.running)
                for limit in given.facts.time_limits)]
        return "\n".join(lines)


def draft_schema(given: WriterInput) -> dict:
    """The JSON schema of a draft for this ticket, for a tool that forces the format. A model cannot invent a policy with it."""
    schema = Draft.model_json_schema()
    schema["properties"]["policy_ids"]["items"]["enum"] = [policy.id for policy in given.possible_policies]
    return schema


def messages_sha256(messages: Sequence[dict[str, str]]) -> str:
    return sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def load_writer_prompts(path: Path = PROMPTS) -> WriterPrompts:
    return WriterPrompts.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
