"""Admission budget and stop-reason reporting in evaluation/check_batch_parity.py."""

from egy_ticket_serving.config import get_settings, override_settings
from evaluation.check_batch_parity import resolve_budget, stop_reason_counts


def test_budget_defaults_to_the_configured_max_batch_tokens():
    assert resolve_budget(None) == get_settings().serving.max_batch_tokens
    with override_settings(serving={"max_batch_tokens": 999}):
        assert resolve_budget(None) == 999


def test_explicit_budget_wins():
    assert resolve_budget(6336) == 6336


def test_stop_reasons_are_counted_so_a_cap_stop_is_visible():
    outputs = {"a": {"stop_reason": "eos"}, "b": {"stop_reason": "eos"}, "c": {"stop_reason": "max_new_tokens"},
               "d": {"stop_reason": None}}
    assert stop_reason_counts(outputs) == {"None": 1, "eos": 2, "max_new_tokens": 1}
