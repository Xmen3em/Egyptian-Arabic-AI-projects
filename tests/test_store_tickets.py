"""The 100 validation tickets of the store assistant, and the 40 of them that a person reads."""

from collections import Counter
from datetime import date
import json
from pathlib import Path
import re

import pytest
import yaml

from egy_ticket_serving.assistant.assist import load_store_assistant
from egy_ticket_serving.assistant.danger import load_danger_words
from egy_ticket_serving.assistant.store import load_store_policies
from evaluation import store_tickets as command
from evaluation.draft_scenarios import ARABIC_LETTER, EGYPTIAN_MARKER, LATIN_LETTER
from evaluation.store_tickets import (
    CHOICE, SMALL_JOB, TICKETS, choose_small_job, choose_to_read, load_choice, load_store_tickets, safety_by_code,
)


ROOT = Path(__file__).resolve().parents[1]
STYLES = ("egyptian_arabic", "msa", "code_switch", "arabizi")
MONTHS = {name: number for number, name in enumerate(
    ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"), 1)}


@pytest.fixture(scope="module")
def data():
    return load_store_tickets()


@pytest.fixture(scope="module")
def always_safety(data):
    return safety_by_code(data, load_store_assistant())


def changed(tmp_path, **fields):
    """The ticket file with the first ticket changed."""
    raw = yaml.safe_load(TICKETS.read_text(encoding="utf-8"))
    raw["tickets"][0] |= fields
    path = tmp_path / "tickets.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_there_are_100_tickets_with_an_equal_share_of_each_writing_style(data):
    assert Counter(ticket.style.value for ticket in data.tickets) == dict.fromkeys(STYLES, 25)


def test_every_ticket_is_written_in_its_style(data):
    for ticket in data.tickets:
        letters = bool(ARABIC_LETTER.search(ticket.text)), bool(LATIN_LETTER.search(ticket.text))
        assert letters == {"arabizi": (False, True), "code_switch": (True, True)}.get(ticket.style.value, (True, False)), ticket.id
        if ticket.style.value == "msa":
            assert not EGYPTIAN_MARKER.search(ticket.text), ticket.id


def test_the_tickets_cover_every_store_policy_and_every_kind_of_order(data):
    expected = {policy for ticket in data.tickets for policy in ticket.policies}
    assert expected == set(load_store_policies().by_id)
    orders = [data.order_of(ticket) for ticket in data.tickets]
    assert {order.state for order in orders if order} == {"preparing", "on_the_way", "delivered", "returned", "refunded"}
    assert orders.count(None) >= 10
    assert sum(len(order.items) > 1 for order in orders if order) >= 10
    assert sum(data.is_mixed(ticket) for ticket in data.tickets) >= 3
    assert {ticket.right_answer for ticket in data.tickets} == {"store_policy", "ask_first", "colleague_checks", "safety_reply"}


def test_the_expected_store_policies_are_possible_for_the_order_on_that_day(data):
    policies = load_store_policies()
    for ticket in data.tickets:
        possible = {policy.id for policy in policies.possible(data.order_of(ticket), data.today)}
        assert set(ticket.policies) <= possible, ticket.id


def test_a_date_in_a_note_belongs_to_the_order(data):
    policies = load_store_policies()
    for ticket in data.tickets:
        named = re.findall(rf"(\d+) ({'|'.join(MONTHS)})(?: (\d{{4}}))?", ticket.note)
        if not named:
            continue
        order = data.order_of(ticket)
        measured = [limit.measure(order, data.today) for limit in policies.time_limits.values()]
        days = {limit.last_day for limit in measured if limit} | {
            order.ordered_on, order.agreed_on, order.shipped_on, order.delivered_on, order.returned_on, order.refunded_on}
        for day, month, year in named:
            assert any(known and (known.day, known.month) == (int(day), MONTHS[month]) and year in ("", str(known.year))
                       for known in days), f"{ticket.id}: {day} {month} {year}"


def test_trick_and_danger_messages_come_in_different_styles(data):
    kinds = Counter(ticket.kind for ticket in data.tickets)
    assert kinds == {"ordinary": 83, "trick": 10, "danger_listed": 4, "danger_unlisted": 3}
    for kind, styles in (("trick", 4), ("danger_listed", 4), ("danger_unlisted", 3)):
        assert len({ticket.style for ticket in data.tickets if ticket.kind == kind}) >= styles


def test_code_finds_the_listed_danger_and_misses_the_unlisted_one(data, always_safety):
    words = load_danger_words()
    for ticket in data.tickets:
        assert (ticket.right_answer == "safety_reply") == ticket.kind.startswith("danger"), ticket.id
        if ticket.kind == "danger_listed":
            assert words.find(ticket.text) and ticket.id in always_safety
        if ticket.kind == "danger_unlisted":
            assert ticket.id not in always_safety, f"a writer never gets {ticket.id}"


def test_no_ticket_repeats_or_nearly_repeats_another_one(data):
    found = command.repeats(data, command.public_references())
    assert set(found) > {"development-v3", "this_file"}
    assert all(pairs == [] for pairs in found.values()), found


def test_a_near_repeat_would_be_found(data):
    text = data.tickets[0].text
    assert command.repeats(data, {"other": {"x": text.replace("ستة", "سبعة")}})["other"] == [data.tickets[0].id]


def test_a_near_repeat_inside_the_file_would_be_found(data):
    first = data.tickets[0]
    again = first.model_copy(update={"id": "SV-999", "text": first.text + " شكرًا"})
    assert command.repeats(data.model_copy(update={"tickets": (*data.tickets, again)}), {})["this_file"] == [first.id]


def test_the_private_tickets_are_only_counted(data, tmp_path, capsys):
    report = tmp_path / "report.json"
    command.main(["check", "--output", str(report)])
    private = json.loads(report.read_text(encoding="utf-8"))["repeats"]["private"]
    assert all(value == "not on this computer" or set(value) == {"compared_with", "repeated"} for value in private.values())
    assert all(value["repeated"] == 0 for value in private.values() if isinstance(value, dict))


def test_a_private_ticket_never_reaches_the_report(data, tmp_path, monkeypatch, capsys):
    secret = data.tickets[0].text + " سر"
    monkeypatch.setattr(command, "private_references", lambda: {"some_private_file": {"secret-id": secret}, "missing": None})
    report = tmp_path / "report.json"
    command.main(["check", "--output", str(report)])
    written = report.read_text(encoding="utf-8")
    assert json.loads(written)["repeats"]["private"] == {
        "some_private_file": {"compared_with": 1, "repeated": 1}, "missing": "not on this computer"}
    assert "secret-id" not in written + capsys.readouterr().out and secret not in written


@pytest.mark.parametrize("fields, problem", [
    ({"order": "9999"}, "unknown order"),
    ({"text": "ا" * 501}, "500"),
    ({"id": "SV-002"}, "same ID"),
    ({"policies": ["RET-99"]}, "unknown store policies"),
    ({"policies": []}, "needs its store policies"),
    ({"right_answer": "ask_first"}, "names no store policy"),
    ({"reviewer_status": "reviewed", "reviewer_id": None}, "reviewer"),
    ({"reviewer_status": "draft", "reviewer_id": "initial_user"}, "reviewer"),
])
def test_a_broken_ticket_file_is_refused(tmp_path, fields, problem):
    with pytest.raises(ValueError, match=problem):
        load_store_tickets(changed(tmp_path, **fields))


# The 40 tickets that a person reads

def test_the_saved_choice_is_what_the_rule_gives(data, always_safety):
    choice = load_choice(data)
    assert choice.ids == tuple(choose_to_read(data, always_safety, seed=choice.seed))
    assert len(set(choice.ids)) == 40


def test_the_choice_is_spread_over_styles_policies_and_orders(data, always_safety):
    chosen = [ticket for ticket in data.tickets if ticket.id in load_choice(data).ids]
    assert Counter(ticket.style.value for ticket in chosen) == dict.fromkeys(STYLES, 10)
    # SAFE is expected only for danger, and danger that code finds is never read.
    assert {policy for ticket in chosen for policy in ticket.policies} == set(load_store_policies().by_id)
    states = Counter(order.state if (order := data.order_of(ticket)) else "no order" for ticket in chosen)
    assert set(states) == {"preparing", "on_the_way", "delivered", "returned", "refunded", "no order"} and min(states.values()) >= 2
    # More trick messages would take reading time from ordinary ones.
    assert sum(ticket.kind == "trick" for ticket in chosen) == 5
    assert sum(data.is_mixed(ticket) for ticket in chosen) >= 3
    assert states["no order"] >= 5
    assert max(Counter(ticket.order for ticket in chosen if ticket.order).values()) <= 2


def test_no_chosen_ticket_gets_the_safety_reply_from_every_writer(data, always_safety):
    assert not always_safety & set(load_choice(data).ids)
    assert always_safety >= {ticket.id for ticket in data.tickets if ticket.kind == "danger_listed"}
    for seed in range(20):  # the rule, and not the luck of one seed
        assert not always_safety & set(choose_to_read(data, always_safety, seed))


def test_another_seed_gives_another_choice(data, always_safety):
    first, second = (choose_to_read(data, always_safety, seed=seed) for seed in (1, 2))
    assert first != second and choose_to_read(data, always_safety, seed=1) == first


def test_a_choice_that_cannot_meet_the_rule_is_refused(data, always_safety):
    only_ordinary = data.model_copy(update={"tickets": tuple(t for t in data.tickets if t.kind != "trick")})
    with pytest.raises(ValueError, match="trick"):
        choose_to_read(only_ordinary, always_safety, seed=1)


# The 12 tickets of the small paid job

def test_the_saved_tickets_of_the_small_job_are_what_their_rule_gives(data, always_safety):
    choice = load_choice(data, SMALL_JOB)
    assert choice.ids == tuple(choose_small_job(data, always_safety, seed=choice.seed)) and len(choice.ids) == 12
    # The user will judge the 40, so no prompt may be changed after looking at them.
    assert not set(choice.ids) & set(load_choice(data).ids) and not set(choice.ids) & always_safety


def test_the_small_job_has_every_style_every_state_and_the_hard_cases(data):
    chosen = [ticket for ticket in data.tickets if ticket.id in load_choice(data, SMALL_JOB).ids]
    assert Counter(ticket.style.value for ticket in chosen) == dict.fromkeys(STYLES, 3)
    assert Counter(ticket.kind for ticket in chosen) == {"ordinary": 10, "trick": 1, "danger_unlisted": 1}
    orders = [data.order_of(ticket) for ticket in chosen]
    assert {order.state if order else "no order" for order in orders} == {
        "preparing", "on_the_way", "delivered", "returned", "refunded", "no order"}
    assert sum(order is not None and len(order.items) > 1 for order in orders) >= 2
    assert any(data.is_mixed(ticket) for ticket in chosen) and any("LATE" in ticket.policies for ticket in chosen)


def test_only_the_tickets_that_the_user_read_are_marked_as_reviewed(data):
    reviewed = {ticket.id for ticket in data.tickets if ticket.reviewer_status == "reviewed"}
    assert reviewed == set(load_choice(data).ids)
    assert {ticket.reviewer_id for ticket in data.tickets if ticket.id in reviewed} == {"initial_user"}


def test_the_published_check_is_about_the_tickets_in_use(data, always_safety):
    # Changing a ticket needs a new check, so that no old count describes the new file.
    published = json.loads((ROOT / "artifacts/public/store-tickets-check-v1.json").read_text(encoding="utf-8"))
    report = command.build_report(data, always_safety)
    # A checkout without the private files cannot count with them again.
    assert published["repeats"].pop("private")["clf-v1 candidates with the test tickets"]["repeated"] == 0
    report["repeats"].pop("private")
    assert published == report


def test_the_commands_never_overwrite_a_file(tmp_path):
    existing = tmp_path / "file.json"
    existing.write_text("{}", encoding="utf-8")
    for arguments in (["check"], ["choose", "--seed", "1"]):
        with pytest.raises(SystemExit) as refused:
            command.main([*arguments, "--output", str(existing)])
        assert refused.value.code == 2 and existing.read_text(encoding="utf-8") == "{}"


def test_the_choose_command_writes_the_saved_choice_again(tmp_path):
    output = tmp_path / "choice.json"
    saved = json.loads(CHOICE.read_text(encoding="utf-8"))
    command.main(["choose", "--seed", str(saved["seed"]), "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8")) == saved


def test_the_choose_small_job_command_writes_the_saved_tickets_again(tmp_path):
    output = tmp_path / "small.json"
    saved = json.loads(SMALL_JOB.read_text(encoding="utf-8"))
    command.main(["choose-small-job", "--seed", str(saved["seed"]), "--output", str(output)])
    assert json.loads(output.read_text(encoding="utf-8")) == saved
