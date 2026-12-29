"""The store assistant, tested as the support agent uses it: through the page's own address."""

from datetime import date, timedelta

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.assistant import page_server
from egy_ticket_serving.assistant.page_server import create_page_app
from egy_ticket_serving.assistant.store import InventedOrder, load_invented_orders
from egy_ticket_serving.config import get_settings


TODAY = date(2026, 12, 30)
BROKEN_BLENDER = "الخلاط وصلني امبارح ومكسور من تحت، عايز أبدله"
INSTALMENTS = "ممكن أدفع بالتقسيط على 6 شهور؟"
BLENDER = {"name": "خلاط", "english": "Blender", "price_egp": 1250}
SHIRT = {"name": "تيشيرت", "english": "T-shirt", "price_egp": 300}


def order(number="9001", delivered_days_ago=1, items=(BLENDER,)):
    return InventedOrder(
        number=number, items=items, payment="card",
        ordered_days_ago=(delivered_days_ago or 0) + 4, delivered_days_ago=delivered_days_ago)


def page(*orders):
    return TestClient(create_page_app(orders or (order(),), today=lambda: TODAY), base_url="http://127.0.0.1")


def ask(client, text=BROKEN_BLENDER, order_number="9001"):
    return client.post("/api/assist", json={"text": text, "order_number": order_number})


def test_return_inside_the_time_limit_gets_the_policy_the_last_day_and_a_reply():
    answer = ask(page(order(delivered_days_ago=1))).json()
    assert (answer["team"], answer["urgency"]) == ("RETURNS", "NORMAL")
    [policy] = answer["cited_policies"]
    assert policy["id"] == "RET-14"
    assert policy["time_limit"] == {"days": 14, "days_used": 1, "last_day": "2027-01-12"}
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
        "number": "9001", "items": [BLENDER, SHIRT], "total_egp": 1550, "payment": "card",
        "ordered_on": "2026-12-25", "delivered_on": "2026-12-29",
    }
    assert store["orders"][1]["delivered_on"] is None


def test_shipped_orders_show_both_sides_of_the_time_limit():
    delivered = {record.on(TODAY).delivered_on for record in load_invented_orders()}
    assert {TODAY - timedelta(days=14), TODAY - timedelta(days=15), None} <= delivered


def test_order_cannot_arrive_before_it_was_made():
    with pytest.raises(ValueError, match="delivered before"):
        InventedOrder(number="9001", items=(BLENDER,), payment="card", ordered_days_ago=2, delivered_days_ago=3)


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
