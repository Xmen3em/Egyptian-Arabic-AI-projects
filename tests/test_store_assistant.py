"""The store assistant, tested as the support agent uses it: through the page's own address."""

from datetime import date

from fastapi.testclient import TestClient
import pytest
import yaml

from egy_ticket_serving.assistant import page_server
from egy_ticket_serving.assistant.page_server import create_page_app
from egy_ticket_serving.assistant.store import POLICIES, InventedOrder, load_invented_orders, load_store_policies
from egy_ticket_serving.config import get_settings


TODAY = date(2026, 12, 30)
BROKEN_BLENDER = "الخلاط وصلني امبارح ومكسور من تحت، عايز أبدله"
INSTALMENTS = "ممكن أدفع بالتقسيط على 6 شهور؟"
BLENDER = {"name": "خلاط", "english": "Blender", "type": "appliance", "price_egp": 1250}
SHIRT = {"name": "تيشيرت", "english": "T-shirt", "type": "clothing", "price_egp": 300}
PRINTED_MUG = {"name": "مج مطبوع", "english": "Printed mug", "type": "custom_made", "price_egp": 150}


def order(number="9001", delivered_days_ago=1, items=(BLENDER,), payment="card", ordered_days_ago=None, **steps):
    """An order that arrived three days after it was sent, unless the test says otherwise."""
    before = (delivered_days_ago or 0) + 3
    if delivered_days_ago is not None:
        steps.setdefault("shipped_days_ago", before)
    return InventedOrder(
        number=number, items=items, payment=payment, delivered_days_ago=delivered_days_ago,
        ordered_days_ago=before + 1 if ordered_days_ago is None else ordered_days_ago, **steps)


def on_the_way(ordered_days_ago, **changes):
    return order(delivered_days_ago=None, ordered_days_ago=ordered_days_ago, shipped_days_ago=ordered_days_ago, **changes)


def returned(days_ago, **changes):
    return order(delivered_days_ago=days_ago + 2, returned_days_ago=days_ago, **changes)


def page(*orders):
    return TestClient(create_page_app(orders or (order(),), today=lambda: TODAY), base_url="http://127.0.0.1")


def ask(client, text=BROKEN_BLENDER, order_number="9001"):
    return client.post("/api/assist", json={"text": text, "order_number": order_number})


def possible(one_order):
    """The store policies that can apply to this order, by ID."""
    return {policy["id"]: policy for policy in ask(page(one_order)).json()["possible_policies"]}


def test_return_inside_the_time_limit_gets_the_policy_the_last_day_and_a_reply():
    answer = ask(page(order(delivered_days_ago=1))).json()
    assert (answer["team"], answer["urgency"]) == ("RETURNS", "NORMAL")
    [policy] = answer["cited_policies"]
    assert policy["id"] == "RET-14"
    [limit] = policy["time_limits"]
    assert (limit["days"], limit["days_used"], limit["last_day"], limit["passed"]) == (14, 1, "2027-01-12", False)
    assert "خلاط" in answer["summary"] and "امبارح" in answer["summary"]
    for fact in ("خلاط", "14 يوم", "12 يناير", "حضرتك"):
        assert fact in answer["reply"]
    assert answer["missing_information"]


@pytest.mark.parametrize(("delivered_days_ago", "cited"), [(0, ["RET-14"]), (14, ["RET-14"]), (15, []), (None, [])])
def test_day_14_still_counts_and_an_order_on_the_way_has_no_return_limit(delivered_days_ago, cited):
    answer = ask(page(order(delivered_days_ago=delivered_days_ago))).json()
    assert [policy["id"] for policy in answer["cited_policies"]] == cited


@pytest.mark.parametrize(("text", "delivered_days_ago"), [(INSTALMENTS, 1), (BROKEN_BLENDER, 15)])
def test_without_a_policy_the_reply_promises_nothing(text, delivered_days_ago):
    answer = ask(page(order(delivered_days_ago=delivered_days_ago)), text).json()
    assert answer["cited_policies"] == []
    assert "زميل" in answer["reply"]
    assert not any(character.isdigit() for character in answer["reply"])


@pytest.mark.parametrize(("days", "words"), [
    (0, "النهارده"), (1, "امبارح"), (2, "من يومين"), (3, "من 3 أيام"), (10, "من 10 أيام"), (11, "من 11 يوم"),
])
def test_summary_says_the_days_as_people_say_them(days, words):
    assert words in ask(page(order(delivered_days_ago=days))).json()["summary"]


def test_reply_names_no_single_item_when_the_order_has_several():
    answer = ask(page(order(items=(BLENDER, SHIRT)))).json()
    assert "خلاط" not in answer["reply"]
    assert "تيشيرت" not in answer["reply"]


@pytest.mark.parametrize("text", ["", "   ", "bad\x00ticket", "س" * (get_settings().serving.max_input_characters + 1)])
def test_unusable_tickets_are_refused(text):
    response = ask(page(), text)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_unknown_order_is_refused():
    response = ask(page(), order_number="1234")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "unknown_order"


def test_page_gets_the_orders_with_dates_and_no_customer_details():
    store = page(order(delivered_days_ago=1, items=(BLENDER, SHIRT)), order("9002", delivered_days_ago=None)).get("/api/store").json()
    assert store["max_ticket_characters"] == get_settings().serving.max_input_characters
    assert store["orders"][0] == {
        "number": "9001", "items": [BLENDER, SHIRT], "total_egp": 1550, "payment": "card", "state": "delivered",
        "ordered_on": "2026-12-25", "agreed_on": None, "shipped_on": "2026-12-26", "delivered_on": "2026-12-29",
        "returned_on": None, "refunded_on": None,
    }
    assert store["orders"][1]["delivered_on"] is None


# Each line is a time limit: the order on its last day, the order one day later, and the policy for each side.
TIME_LIMITS = {
    "changed mind": (order(delivered_days_ago=14), order(delivered_days_ago=15), "RET-14", "RET-END"),
    "faulty item": (order(delivered_days_ago=30), order(delivered_days_ago=31), "DEF-30", "DEF-END"),
    "warranty": (order(delivered_days_ago=731), order(delivered_days_ago=732), "WAR-2Y", "WAR-END"),
    "refund to the card": (returned(7), returned(8), "REF-7", "REF-LATE"),
    "refund of cash": (
        returned(7, payment="cash_on_delivery"), returned(8, payment="cash_on_delivery"), "REF-COD", "REF-LATE"),
    "agreed delivery date": (
        on_the_way(5, agreed_days_after_order=5), on_the_way(6, agreed_days_after_order=5), "TRACK", "LATE"),
    "no agreed delivery date": (on_the_way(30), on_the_way(31), "TRACK", "LATE"),
    "cancelling a late order": (
        order(delivered_days_ago=14, agreed_days_after_order=3), order(delivered_days_ago=15, agreed_days_after_order=3),
        "LATE", "LATE-END"),
}


@pytest.mark.parametrize(("last_day", "day_after", "inside", "passed"), TIME_LIMITS.values(), ids=TIME_LIMITS)
def test_the_last_day_counts_in_full_and_the_day_after_has_its_own_policy(last_day, day_after, inside, passed):
    assert inside in possible(last_day) and passed not in possible(last_day)
    assert passed in possible(day_after) and inside not in possible(day_after)


def test_a_passed_time_limit_is_stated_with_its_last_day():
    assert possible(order(delivered_days_ago=15))["RET-END"]["time_limits"] == [{
        "name": "الإرجاع من غير سبب", "english": "Return without a reason",
        "days": 14, "days_used": 15, "last_day": "2026-12-29", "passed": True,
    }]


def test_a_late_order_counts_30_days_from_the_order_when_no_date_was_agreed():
    [limit] = possible(on_the_way(31))["LATE"]["time_limits"]
    assert (limit["days"], limit["last_day"], limit["passed"]) == (30, "2026-12-29", True)
    [limit] = possible(on_the_way(9, agreed_days_after_order=4))["LATE"]["time_limits"]
    assert (limit["days"], limit["last_day"], limit["passed"]) == (4, "2026-12-25", True)


def test_a_late_order_can_be_cancelled_until_it_arrives_however_long_that_takes():
    assert "LATE" in possible(on_the_way(100)) and "LATE-END" not in possible(on_the_way(100))


def test_an_order_that_arrived_on_its_agreed_day_was_never_late():
    on_time = possible(order(delivered_days_ago=1, agreed_days_after_order=4))
    assert not {"LATE", "LATE-END", "TRACK"} & on_time.keys()


def test_nothing_that_counts_from_delivery_applies_before_the_order_arrives():
    assert not {"RET-14", "RET-END", "RET-NO", "DEF-30", "DEF-END", "WAR-2Y", "WAR-END"} & possible(on_the_way(2)).keys()


def test_cancelling_is_free_only_until_the_order_is_sent():
    waiting, sent = possible(order(delivered_days_ago=None)), possible(on_the_way(4))
    assert "CANCEL" in waiting and "CANCEL-SHIPPED" not in waiting
    assert "CANCEL-SHIPPED" in sent and "CANCEL" not in sent


def test_a_custom_made_item_has_no_return_without_a_reason_but_can_still_be_faulty():
    custom = possible(order(items=(PRINTED_MUG,)))
    assert {"RET-NO", "DEF-30"} <= custom.keys() and "RET-14" not in custom
    assert {"RET-NO", "RET-14"} <= possible(order(items=(PRINTED_MUG, SHIRT))).keys()


def test_only_home_appliances_have_the_long_warranty():
    assert "WAR-2Y" in possible(order(items=(SHIRT, BLENDER)))
    assert not {"WAR-2Y", "WAR-END"} & possible(order(delivered_days_ago=800, items=(SHIRT,))).keys()


def test_how_to_exchange_and_ship_back_is_offered_only_while_an_exchange_can_be_accepted():
    how = {"EXCH", "SHIP-BACK"}
    assert how <= possible(order(delivered_days_ago=30)).keys()
    assert not how & possible(order(delivered_days_ago=31)).keys()


def test_the_payment_method_decides_how_money_comes_back():
    card, cash = possible(order()), possible(order(payment="cash_on_delivery"))
    assert {"REF-7", "PAY-2X"} <= card.keys() and "REF-COD" not in card
    assert "REF-COD" in cash and not {"REF-7", "PAY-2X"} & cash.keys()


def test_a_refund_that_was_sent_is_not_called_late():
    refunded = possible(returned(20, refunded_days_ago=15))
    assert "REF-SENT" in refunded and "REF-LATE" not in refunded


def test_danger_and_the_facts_of_the_shop_are_possible_for_every_order():
    for one_order in (order(), on_the_way(2), returned(3)):
        assert {"SAFE", "SHOP-INFO"} <= possible(one_order).keys()


def test_a_cited_policy_is_one_of_the_possible_ones():
    answer = ask(page()).json()
    assert answer["cited_policies"][0] in answer["possible_policies"]


def test_the_invented_orders_show_every_store_policy():
    client = page(*load_invented_orders())
    numbers = [one_order["number"] for one_order in client.get("/api/store").json()["orders"]]
    shown = {policy["id"] for number in numbers for policy in ask(client, order_number=number).json()["possible_policies"]}
    assert shown == set(load_store_policies().by_id)


def test_every_store_policy_names_its_article_or_says_it_is_the_stores_choice():
    for policy in load_store_policies().policies:
        assert policy.source.reference.startswith("Law 181/2018, article") == (policy.source.kind == "law"), policy.id


@pytest.mark.parametrize(("change", "message"), [
    (lambda store: store["policies"].append(store["policies"][0]), "RET-14"),
    (lambda store: store["policies"].pop(1), "return"),
    (lambda store: store["policies"][0]["conditions"].update(inside=["holiday"]), "holiday"),
], ids=["same ID twice", "time limit with one side", "unknown time limit"])
def test_a_policy_file_with_a_mistake_is_refused(tmp_path, change, message):
    store = yaml.safe_load(POLICIES.read_text(encoding="utf-8"))
    change(store)
    path = tmp_path / "policies.yaml"
    path.write_text(yaml.safe_dump(store, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_store_policies(path)


@pytest.mark.parametrize("steps", [
    {"shipped_days_ago": 3}, {"shipped_days_ago": 2, "delivered_days_ago": 2, "refunded_days_ago": 3},
    {"delivered_days_ago": 1}, {"shipped_days_ago": 2, "returned_days_ago": 1},
], ids=["sent before it was made", "refunded before delivery", "delivered but never sent", "returned but never delivered"])
def test_an_order_with_impossible_steps_is_refused(steps):
    with pytest.raises(ValueError, match="order 9001"):
        InventedOrder(number="9001", items=(BLENDER,), payment="card", ordered_days_ago=2, **steps)


def test_page_is_right_to_left_and_runs_only_its_own_files():
    client = page()
    html = client.get("/")
    assert '<html dir="rtl" lang="ar-EG">' in html.text
    policy = html.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "script-src 'self'" in policy and "unsafe-inline" not in policy
    for path, kind in (("/page.css", "text/css"), ("/page.js", "javascript")):
        assert path in html.text
        assert kind in client.get(path).headers["content-type"]


def test_requests_for_another_host_name_are_refused():
    client = page()
    assert client.get("/api/store", headers={"host": "shop.example"}).status_code == 400
    assert client.get("/api/store", headers={"host": "localhost:8010"}).status_code == 200


def test_page_listens_only_on_this_computer(monkeypatch):
    options = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **given: options.update(given))
    page_server.main(["--port", "8123"])
    assert options == {"host": "127.0.0.1", "port": 8123}
