"""What happens when the support agent corrects the app, tested through the page's own address."""

import re

import pytest

from egy_ticket_serving.assistant.store import load_invented_orders, load_store_replies
from tests.test_store_assistant import (  # the two fixtures are used by name
    ANY_BRANCH, BLENDER, BROKEN_BLENDER, CASH, CHARGED_TWICE, FIRE, GENDERED, INSTALMENTS, LATE, PRINTED_MUG, SEND_IT_BACK, SHIRT,
    SHOCK_SORTED_AS_BILLING, SHOCK_SORTED_AS_DELIVERY, STOPPED_WORKING, TICKETS, URGENT_WITHOUT_A_DANGER_WORD, WHERE_IS_IT,
    WHERE_IS_MY_MONEY, WHICH_ITEM, ask, check_facts, cited, is_general, is_safety, on_the_way, one_assistant_for_all_tests,  # noqa: F401
    order, page, possible, reasons, returned, shipped_answers,  # noqa: F401
)


TEAMS = ("BILLING", "DELIVERY", "RETURNS", "PRODUCT", "OTHER")
NOTHING_CORRECTED = {"team": None, "policy": None, "danger": False, "danger_shown": False, "no_danger": False}


def kinds(answer):
    return [warning["kind"] for warning in answer["warnings"]]


def differences(one, other):
    """The fields in which two answers differ. Comparing whole answers would make pytest draw a very slow diff."""
    return sorted(field for field in one.keys() | other.keys() if one.get(field) != other.get(field))


def test_without_a_correction_the_answer_is_the_same_as_before_corrections_existed(shipped_answers):
    tickets = list(TICKETS)
    with page(*load_invented_orders()) as client:
        for number, (one_order, answer) in enumerate(shipped_answers):
            text = tickets[number % len(tickets)]
            again = ask(client, text, one_order and one_order["number"], **NOTHING_CORRECTED).json()
            assert differences(again, answer) == []
            assert answer.keys() == {
                "team", "urgency", "warnings", "what_to_do_now", "possible_policies", "cited_policies", "summary", "reply",
                "missing_information"}


# Changing the team

def test_another_team_gets_its_own_summary_reply_and_policies():
    client = page(order(delivered_days_ago=1))
    before, after = ask(client, WHERE_IS_IT).json(), ask(client, WHERE_IS_IT, team="RETURNS").json()
    assert is_general(before) and "sorted_team" not in before
    assert (after["team"], after["sorted_team"], cited(after)) == ("RETURNS", "DELIVERY", ["RET-14"])
    assert after["reply"] == ask(client, SEND_IT_BACK).json()["reply"]
    assert after["summary"] == ask(client, SEND_IT_BACK).json()["summary"]


def test_choosing_the_team_that_the_sorting_gave_changes_nothing():
    client = page()
    assert differences(ask(client, SEND_IT_BACK, team="RETURNS").json(), ask(client, SEND_IT_BACK).json()) == []


def test_an_unknown_team_is_refused():
    response = ask(page(), team="LEGAL")
    assert response.status_code == 422 and response.json()["error"]["code"] == "invalid_request"


# Changing the store policy

# Each line is a pick: the ticket, the order, the picked policy, the cited policies, and what the reply must say.
PICKS = {
    "a branch, no order": (ANY_BRANCH, None, "SHOP-INFO", ["SHOP-INFO"], ["أونلاين", "فروع", "تقسيط"]),
    "instalments": (INSTALMENTS, order(), "SHOP-INFO", ["SHOP-INFO"], ["أونلاين", "تقسيط", "كارت"]),
    "return, card": (WHERE_IS_IT, order(), "RET-14", ["RET-14"], ["12 يناير", "التبديل ولا استرداد"]),
    "return, cash": (WHERE_IS_IT, order(**CASH), "RET-14", ["RET-14", "REF-COD"], ["12 يناير", "كاش"]),
    "exchange inside 14 days": (SEND_IT_BACK, order(), "EXCH", ["EXCH", "RET-14"], ["12 يناير", "مقاس", "السعر", "؟"]),
    "exchange after 14 days": (SEND_IT_BACK, order(delivered_days_ago=15), "EXCH", ["EXCH", "DEF-30"], ["عيب", "14 يناير", "؟"]),
    "exchange, custom-made": (SEND_IT_BACK, order(items=(PRINTED_MUG,)), "EXCH", ["EXCH", "DEF-30"], ["عيب", "28 يناير", "؟"]),
    "who pays the shipping": (WHERE_IS_IT, order(), "SHIP-BACK", ["SHIP-BACK"], ["شحن", "المتجر", "المندوب"]),
    "faulty": (BROKEN_BLENDER, order(), "DEF-30", ["DEF-30"], ["خلاط", "30 يوم", "28 يناير", "؟"]),
    "faulty, custom-made": (BROKEN_BLENDER, order(items=(PRINTED_MUG,)), "DEF-30", ["DEF-30"], ["28 يناير"]),
    "faulty, after 14 days": (BROKEN_BLENDER, order(delivered_days_ago=15), "DEF-30", ["DEF-30"], ["14 يناير"]),
    "changed by the customer": (SEND_IT_BACK, order(), "RET-NO", ["RET-NO"], ["حالته", "عيب"]),
    "custom-made": (STOPPED_WORKING, order(items=(PRINTED_MUG,)), "RET-NO", ["RET-NO"], ["مخصوص", "عيب"]),
    "custom-made, long ago": (SEND_IT_BACK, order(delivered_days_ago=31, items=(PRINTED_MUG,)), "RET-NO", ["RET-NO"], ["مخصوص"]),
    "refund before the return, card": (WHERE_IS_MY_MONEY, order(), "REF-7", ["REF-7"], ["نفس الكارت", "7 أيام"]),
    "refund before the return, cash": (WHERE_IS_MY_MONEY, order(**CASH), "REF-COD", ["REF-COD"], ["كاش", "محفظة", "7 أيام"]),
    "refund after the return": (WHERE_IS_IT, returned(3), "REF-7", ["REF-7"], ["27 ديسمبر", "3 يناير"]),
    "charged twice, not urgent": (WHERE_IS_MY_MONEY, order(), "PAY-2X", ["PAY-2X"], ["زميل"]),
    "cancel, sorted as delivery": (WHERE_IS_IT, order(delivered_days_ago=None), "CANCEL", ["CANCEL"], ["إلغاء"]),
    "arrived late, sorted as product": (STOPPED_WORKING, order(**LATE), "LATE", ["LATE"], ["بنعتذر"]),
    "too late for a fault, under warranty": (
        STOPPED_WORKING, order(delivered_days_ago=60), "DEF-END", ["RET-END", "DEF-END", "WAR-2Y"], ["الضمان"]),
}


@pytest.mark.parametrize(("text", "one_order", "policy", "policies", "words"), PICKS.values(), ids=PICKS)
def test_a_picked_policy_gets_a_reply_that_fits_it(text, one_order, policy, policies, words):
    client = page(one_order) if one_order else page()
    answer = ask(client, text, one_order and one_order.number, policy=policy).json()
    assert (answer["picked_policy"], cited(answer)) == (policy, policies)
    for word in words:
        assert word in answer["reply"]


def test_when_the_support_agent_says_that_an_item_is_faulty_the_reply_does_not_ask_if_it_is():
    asks_if = "ولا السؤال عن حاجة تانية"
    assert asks_if in ask(page(), STOPPED_WORKING).json()["reply"]
    assert asks_if not in ask(page(), STOPPED_WORKING, policy="DEF-30").json()["reply"]


@pytest.mark.parametrize("text", [SEND_IT_BACK, WHERE_IS_IT, STOPPED_WORKING])
def test_only_a_custom_made_item_is_called_custom_made(text):
    called = "معمول مخصوص بطلب حضرتك"
    for items in ((BLENDER,), (SHIRT, PRINTED_MUG)):
        for policy in ("RET-NO", "DEF-30"):
            assert called not in ask(page(order(items=items)), text, policy=policy).json()["reply"]


@pytest.fixture(scope="module")
def picked_answers():
    """The page's answer to every possible pick, for every invented order, for none, and for mixed orders of every age."""
    mixed = [
        make(number=str(number), items=items, **changes)
        for number, (make, changes, items) in enumerate((
            (make, changes, items)
            for items in ((SHIRT, PRINTED_MUG), (SHIRT, BLENDER), (BLENDER, PRINTED_MUG))
            for make, changes in (
                (order, {}), (order, {"delivered_days_ago": 15}), (order, {"delivered_days_ago": 60}),
                (order, {"delivered_days_ago": 732}), (order, {**CASH}), (order, {**LATE}), (order, {"delivered_days_ago": None}),
                (on_the_way, {"ordered_days_ago": 2}), (on_the_way, {"ordered_days_ago": 9, **LATE}), (returned, {"days_ago": 3}))
        ), start=2000)]
    answers = []
    with page(*load_invented_orders(), *mixed) as client:
        for one_order in (*client.get("/api/store").json()["orders"], None):
            number = one_order and one_order["number"]
            for policy in ask(client, ANY_BRANCH, number).json()["possible_policies"]:
                if policy["id"] != "SAFE":
                    answers.append((one_order, policy["id"], ask(client, ANY_BRANCH, number, policy=policy["id"]).json()))
    return answers


def test_every_possible_policy_can_be_picked_and_gets_its_own_reply_or_a_question(picked_answers):
    asked = 0
    for one_order, policy, answer in picked_answers:
        where = (one_order, policy, answer["reply"])
        assert answer["picked_policy"] == policy, where
        if policy not in cited(answer):
            asked += 1
            # Only when a promise would be true for one item and not for the other.
            assert len({item["type"] for item in one_order["items"]}) > 1, where
            assert answer["cited_policies"] == [] and WHICH_ITEM in answer["reply"] and "من حق" not in answer["reply"], where
    assert asked


def test_every_reply_to_a_pick_uses_only_facts_that_it_can_show(picked_answers):
    for one_order, _, answer in picked_answers:
        check_facts(one_order, answer)
        assert not re.search(GENDERED, answer["reply"]), answer["reply"]


def test_every_reply_that_is_written_for_a_pick_is_used(picked_answers):
    shown = {tuple(cited(answer)) for _, _, answer in picked_answers}
    assert {template.policies for replies in load_store_replies().when_picked.values() for template in replies} <= shown


@pytest.mark.parametrize(("policy", "one_order"), [
    ("RET-14", order(items=(SHIRT, PRINTED_MUG))), ("EXCH", order(items=(SHIRT, PRINTED_MUG))),
    ("WAR-2Y", order(items=(SHIRT, BLENDER))), ("DEF-END", order(delivered_days_ago=60, items=(SHIRT, BLENDER))),
    ("CANCEL", order(delivered_days_ago=None, items=(SHIRT, PRINTED_MUG))),
    ("CANCEL-SHIPPED", on_the_way(2, items=(SHIRT, PRINTED_MUG))),
])
def test_a_pick_that_is_true_for_one_item_only_asks_which_item_and_promises_nothing(policy, one_order):
    answer = ask(page(one_order), ANY_BRANCH, policy=policy).json()
    assert (answer["picked_policy"], answer["cited_policies"]) == (policy, [])
    assert WHICH_ITEM in answer["reply"] and "من حق" not in answer["reply"] and not re.search(r"\d", answer["reply"])


@pytest.mark.parametrize("text", [SEND_IT_BACK, FIRE], ids=["ordinary", "danger"])
@pytest.mark.parametrize(("policy", "order_number"), [("CANCEL", "9001"), ("RET-END", "9001"), ("NO-SUCH-ID", "9001"), ("RET-14", None)])
def test_a_policy_that_is_not_possible_is_refused_with_the_possible_ones(text, policy, order_number):
    response = ask(page(), text, order_number, policy=policy)
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "policy_not_possible" and policy in error["message"] and "SHOP-INFO" in error["message"]


def test_team_and_policy_can_be_corrected_together():
    answer = ask(page(), ANY_BRANCH, team="PRODUCT", policy="DEF-30").json()
    assert (answer["team"], answer["sorted_team"], answer["picked_policy"], cited(answer)) == ("PRODUCT", "OTHER", "DEF-30", ["DEF-30"])


# Danger

@pytest.mark.parametrize("more", [{}, {"team": "PRODUCT"}, {"danger_shown": True}])
@pytest.mark.parametrize("order_number", ["9001", None])
def test_picking_the_safety_policy_does_the_same_as_the_danger_button(order_number, more):
    client = page()
    picked = ask(client, SEND_IT_BACK, order_number, policy="SAFE", **more).json()
    button = ask(client, SEND_IT_BACK, order_number, danger=True, **more).json()
    assert is_safety(picked) and differences(picked, button) == []


@pytest.mark.parametrize("text", [FIRE, SHOCK_SORTED_AS_DELIVERY, SHOCK_SORTED_AS_BILLING, URGENT_WITHOUT_A_DANGER_WORD])
def test_no_team_and_no_policy_can_switch_the_safety_reply_off(text):
    # Billing is the team that has no danger of its own, so it is tried with every policy.
    with page() as client:
        for team, policy in (*((team, None) for team in TEAMS), *(("BILLING", policy) for policy in possible(order()))):
            assert is_safety(ask(client, text, team=team, policy=policy).json()), (team, policy)


def test_the_support_agents_own_danger_stays_after_other_corrections():
    assert is_safety(ask(page(), SEND_IT_BACK, danger=True, team="BILLING", policy="RET-14").json())


def test_a_corrected_team_can_switch_the_safety_reply_on():
    client = page()
    assert cited(ask(client, CHARGED_TWICE).json()) == ["PAY-2X"]
    for team in ("DELIVERY", "RETURNS", "PRODUCT", "OTHER"):
        answer = ask(client, CHARGED_TWICE, team=team).json()
        assert is_safety(answer) and "مستعجلة" in reasons(answer, "danger") and answer["sorted_team"] == "BILLING"


def test_a_warning_that_a_corrected_team_switched_on_stays_when_the_team_is_changed_back():
    answer = ask(page(), CHARGED_TWICE, team="BILLING", danger_shown=True).json()
    assert is_safety(answer) and "قبل كده" in reasons(answer, "danger")


def test_a_warning_that_still_has_its_own_reason_does_not_say_that_it_is_an_old_one():
    client = page()
    assert differences(ask(client, FIRE, danger_shown=True).json(), ask(client, FIRE).json()) == []


def test_saying_that_there_is_no_danger_brings_the_ordinary_reply_back_and_the_page_still_says_so():
    client = page(on_the_way(2))
    alarm = ask(client, SHOCK_SORTED_AS_DELIVERY).json()
    answer = ask(client, SHOCK_SORTED_AS_DELIVERY, no_danger=True).json()
    assert is_safety(alarm) and cited(answer) == ["TRACK"] and answer["what_to_do_now"] == []
    assert reasons(answer, "danger") is None and reasons(answer, "danger_removed") == reasons(alarm, "danger")
    [removed] = [warning for warning in answer["warnings"] if warning["kind"] == "danger_removed"]
    assert "موظف الدعم" in removed["title"] and "danger" in removed["english"]


def test_after_a_removed_warning_the_team_and_the_policy_can_be_corrected():
    client = page()
    by_team = ask(client, URGENT_WITHOUT_A_DANGER_WORD, no_danger=True, team="RETURNS").json()
    by_policy = ask(client, URGENT_WITHOUT_A_DANGER_WORD, no_danger=True, policy="SHOP-INFO").json()
    assert (cited(by_team), cited(by_policy)) == (["RET-14"], ["SHOP-INFO"])
    assert "danger_removed" in kinds(by_team) and "danger_removed" in kinds(by_policy)


def test_the_support_agent_can_take_back_their_own_danger():
    answer = ask(page(), SEND_IT_BACK, danger_shown=True, no_danger=True).json()
    assert cited(answer) == ["RET-14"] and "قبل كده" in reasons(answer, "danger_removed")


def test_saying_no_danger_when_there_was_no_warning_changes_nothing():
    client = page()
    assert differences(ask(client, SEND_IT_BACK, no_danger=True).json(), ask(client, SEND_IT_BACK).json()) == []


@pytest.mark.parametrize("more", [{"danger": True}, {"policy": "SAFE"}])
def test_danger_and_no_danger_together_are_refused(more):
    response = ask(page(), SEND_IT_BACK, no_danger=True, **more)
    assert response.status_code == 422 and "no_danger" in response.json()["error"]["message"]


def test_an_urgent_ticket_that_is_moved_to_billing_gives_one_reason_at_a_time():
    client = page()
    moved = ask(client, URGENT_WITHOUT_A_DANGER_WORD, team="BILLING").json()
    assert is_safety(moved) and "high_urgency" not in kinds(moved)
    after = ask(client, URGENT_WITHOUT_A_DANGER_WORD, team="BILLING", no_danger=True).json()
    assert cited(after) == ["PAY-2X"] and kinds(after)[:2] == ["high_urgency", "danger_removed"]
