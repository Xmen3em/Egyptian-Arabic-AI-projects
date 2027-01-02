"""The store assistant, tested as the support agent uses it: through the page's own address."""

from datetime import date
import re

from fastapi.testclient import TestClient
import pytest
import yaml

from egy_ticket_serving.assistant import page_server
from egy_ticket_serving.assistant.page_server import create_page_app
from egy_ticket_serving.assistant.danger import DANGER_WORDS, load_danger_words
from egy_ticket_serving.assistant.store import (
    POLICIES, InventedOrder, load_invented_orders, load_store_policies, load_store_replies,
)
from egy_ticket_serving.config import get_settings


TODAY = date(2026, 12, 30)
BROKEN_BLENDER = "الخلاط وصلني امبارح ومكسور من تحت، عايز أبدله"
INSTALMENTS = "ممكن أدفع بالتقسيط على 6 شهور؟"
# One ticket for each team, as clf-v1 sorts it. Only the last three are urgent.
WHERE_IS_IT = "الأوردر هيوصل امتى؟"
SEND_IT_BACK = "عايز أرجع المنتج"
WHERE_IS_MY_MONEY = "امتى المبلغ هيرجعلي؟"
STOPPED_WORKING = "المكواة بطلت تشتغل بعد شهرين"
ANY_BRANCH = "عندكم فرع في إسكندرية؟"
CHARGED_TWICE = "اتخصم مني المبلغ مرتين"
FIRE = "الخلاط ولع وطلع منه نار ودخان"
SHOCK_SORTED_AS_DELIVERY = "الشاحن طلع منه شرار واتكهربت"
TICKETS = {
    WHERE_IS_IT: ("DELIVERY", "LOW"), SEND_IT_BACK: ("RETURNS", "NORMAL"), WHERE_IS_MY_MONEY: ("BILLING", "LOW"),
    STOPPED_WORKING: ("PRODUCT", "LOW"), ANY_BRANCH: ("OTHER", "LOW"), CHARGED_TWICE: ("BILLING", "HIGH"),
    FIRE: ("PRODUCT", "HIGH"), SHOCK_SORTED_AS_DELIVERY: ("DELIVERY", "HIGH"),
}
BLENDER = {"name": "خلاط", "english": "Blender", "type": "appliance", "price_egp": 1250}
SHIRT = {"name": "تيشيرت", "english": "T-shirt", "type": "clothing", "price_egp": 300}
PRINTED_MUG = {"name": "مج مطبوع", "english": "Printed mug", "type": "custom_made", "price_egp": 150}


# Loading the pinned classifier takes most of the time of a test. The assistant keeps nothing between tickets,
# so all tests can use the same one.
ASSISTANT = page_server.load_store_assistant()


@pytest.fixture(autouse=True, scope="module")
def one_assistant_for_all_tests():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(page_server, "load_store_assistant", lambda: ASSISTANT)
        yield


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


def page(*orders, writer=None):
    return TestClient(
        create_page_app(orders or (order(),), today=lambda: TODAY, writer=writer), base_url="http://127.0.0.1")


def ask(client, text=BROKEN_BLENDER, order_number="9001", **more):
    return client.post("/api/assist", json={"text": text, "order_number": order_number, **more})


def possible(one_order):
    """The store policies that can apply to this order, by ID."""
    return {policy["id"]: policy for policy in ask(page(one_order)).json()["possible_policies"]}


def cited(answer):
    return [policy["id"] for policy in answer["cited_policies"]]


def is_general(answer):
    """The reply that a colleague will check: no policy, no number and nothing to ask."""
    return (
        not answer["cited_policies"] and not answer["missing_information"] and "زميل" in answer["reply"]
        and not re.search(r"\d", answer["reply"]))


def is_safety(answer):
    """The store's fixed text for danger, with what the support agent must do now."""
    return (
        cited(answer) == ["SAFE"] and answer["reply"] == load_store_replies().safety.reply
        and not answer["missing_information"] and bool(answer["what_to_do_now"]))


def reasons(answer, kind):
    """The reasons that one warning names, or None if the page doesn't show this warning."""
    found = [warning["reasons"] for warning in answer["warnings"] if warning["kind"] == kind]
    return " ".join(reason["text"] for reason in found[0]) if found else None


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


@pytest.mark.parametrize(("text", "sorting"), TICKETS.items())
def test_the_sample_tickets_are_sorted_as_these_tests_expect(text, sorting):
    answer = ask(page(), text).json()
    assert (answer["team"], answer["urgency"]) == sorting


CASH = {"payment": "cash_on_delivery"}
LATE = {"agreed_days_after_order": 3}
# Each line is what the support agent picks: the ticket, the order, the cited policies, and what the reply must say.
SITUATIONS = {
    "tracking, not sent": (
        WHERE_IS_IT, order(delivered_days_ago=None, agreed_days_after_order=4), ["TRACK"], ["بيتجهز", "30 ديسمبر"]),
    "tracking, on the way": (WHERE_IS_IT, on_the_way(2, **LATE), ["TRACK"], ["في الطريق", "31 ديسمبر"]),
    "tracking, no agreed date": (WHERE_IS_IT, on_the_way(2), ["TRACK"], ["27 يناير"]),
    "late, card": (WHERE_IS_IT, on_the_way(9, **LATE), ["LATE"], ["بنعتذر", "24 ديسمبر", "إلغاء", "المبلغ"]),
    "late, not sent": (SEND_IT_BACK, order(delivered_days_ago=None, ordered_days_ago=9, **LATE), ["LATE"], ["بنعتذر"]),
    "late, cash": (WHERE_IS_IT, on_the_way(9, **LATE, **CASH), ["LATE"], ["بنعتذر", "24 ديسمبر", "إلغاء"]),
    "arrived late": (WHERE_IS_IT, order(delivered_days_ago=1, **LATE), ["LATE"], ["بنعتذر", "12 يناير"]),
    "arrived late, long ago": (WHERE_IS_IT, order(delivered_days_ago=15, **LATE), ["LATE-END"], ["بنعتذر", "29 ديسمبر"]),
    "cancel before sending, card": (SEND_IT_BACK, order(delivered_days_ago=None), ["CANCEL"], ["إلغاء", "نفس الكارت"]),
    "cancel before sending, cash": (SEND_IT_BACK, order(delivered_days_ago=None, **CASH), ["CANCEL"], ["إلغاء"]),
    "cancel after sending": (SEND_IT_BACK, on_the_way(2), ["CANCEL-SHIPPED"], ["رفض", "14 يوم"]),
    "return, card": (SEND_IT_BACK, order(delivered_days_ago=14), ["RET-14"], ["خلاط", "14 يوم", "30 ديسمبر"]),
    "return, cash": (
        SEND_IT_BACK, order(delivered_days_ago=1, **CASH), ["RET-14", "REF-COD"], ["14 يوم", "12 يناير", "كاش", "محفظة"]),
    "return after 14 days": (
        SEND_IT_BACK, order(delivered_days_ago=15), ["RET-END", "DEF-30"], ["14 يوم", "29 ديسمبر", "عيب", "14 يناير", "؟"]),
    "return after 30 days": (
        SEND_IT_BACK, order(delivered_days_ago=31, items=(SHIRT,)), ["RET-END", "DEF-END"], ["30 يوم", "29 ديسمبر"]),
    "return under warranty": (
        SEND_IT_BACK, order(delivered_days_ago=31), ["RET-END", "DEF-END", "WAR-2Y"], ["30 يوم", "29 نوفمبر 2028"]),
    "return after the warranty": (
        SEND_IT_BACK, order(delivered_days_ago=732), ["RET-END", "DEF-END", "WAR-END"], ["29 ديسمبر 2026"]),
    "custom-made": (SEND_IT_BACK, order(items=(PRINTED_MUG,)), ["RET-NO", "DEF-30"], ["مخصوص", "عيب", "28 يناير", "؟"]),
    "custom-made, arrived late": (SEND_IT_BACK, order(items=(PRINTED_MUG,), **LATE), ["LATE"], ["بنعتذر", "12 يناير"]),
    "refund to the card": (WHERE_IS_MY_MONEY, returned(3), ["REF-7"], ["27 ديسمبر", "نفس الكارت", "3 يناير"]),
    "refund in cash": (SEND_IT_BACK, returned(3, **CASH), ["REF-COD"], ["كاش", "محفظة", "3 يناير"]),
    "late refund": (WHERE_IS_MY_MONEY, returned(8), ["REF-LATE"], ["بنعتذر", "22 ديسمبر", "زميل"]),
    "refund sent": (WHERE_IS_MY_MONEY, returned(8, refunded_days_ago=5), ["REF-SENT"], ["25 ديسمبر", "زميل"]),
    "maybe faulty": (STOPPED_WORKING, order(delivered_days_ago=30), ["DEF-30"], ["عيب", "30 يوم", "30 ديسمبر", "؟"]),
    "maybe faulty, under warranty": (STOPPED_WORKING, order(delivered_days_ago=60), ["WAR-2Y"], ["31 أكتوبر 2028", "؟"]),
    "maybe faulty, after the warranty": (
        STOPPED_WORKING, order(delivered_days_ago=732), ["WAR-END"], ["29 ديسمبر 2026", "؟"]),
    "maybe faulty, no warranty": (
        STOPPED_WORKING, order(delivered_days_ago=31, items=(SHIRT,)), ["DEF-END"], ["29 ديسمبر", "؟"]),
}


@pytest.mark.parametrize(("text", "one_order", "policies", "words"), SITUATIONS.values(), ids=SITUATIONS)
def test_every_situation_has_a_reply_from_its_own_policies(text, one_order, policies, words):
    answer = ask(page(one_order), text).json()
    assert cited(answer) == policies
    for word in words:
        assert word in answer["reply"]


@pytest.mark.parametrize(("text", "one_order"), [
    (INSTALMENTS, order()), (ANY_BRANCH, order()), (WHERE_IS_IT, order()), (STOPPED_WORKING, on_the_way(2)),
    (SEND_IT_BACK, on_the_way(2, items=(PRINTED_MUG,))), (ANY_BRANCH, returned(3)),
], ids=["instalments", "a branch", "delivery of an order that arrived in time", "a product that is not there yet",
        "cancelling a custom-made item", "a branch, after a return"])
def test_without_a_policy_the_reply_promises_nothing(text, one_order):
    assert is_general(ask(page(one_order), text).json())


SHOCK_SORTED_AS_BILLING = "مراتي اتكهربت من الغلاية"
# Danger as people write it. Sorting alone would miss the ones with low or normal urgency.
DANGER = {
    FIRE: "نار", SHOCK_SORTED_AS_DELIVERY: "شرار", SHOCK_SORTED_AS_BILLING: "اتكهربت",
    "الجهاز ولع نار": "ولع", "ريحة شياط طالعة من المروحة": "شياط",
    "الشاحن سخن جدا وطلع دخان وخايف يولع": "دخان", "الغلاية طلعت شرر وكهربتني، خطر جدًا": "شرر",
    "المكواة ولعت وعايز أرجعها وآخد فلوسي": "ولعت",
    "البطارية بتاعت الباور بانك منفوخة": "منفوخة", "الفيشة ساحت في الحيطة": "ساحت", "الشاحن فرقع في وشي": "فرقع",
    "إيدي اتجرحت من طرف الخلاط": "اتجرحت", "ناااار طالعة من السلك": "ناااار", "السلك اتعرّى وبيشرّر": "اتعرّى",
    "تصاعد الدخان من المكواة": "الدخان", "تعرضتُ لصعقة كهربائية من السخان": "لصعقة",
    "حدث انفجار في بطارية الهاتف": "انفجار", "لاحظتُ دخانًا يخرج من الجهاز": "دخانًا", "اشتعل الشاحن وهو في المقبس": "اشتعل",
    "الدفاية دي خطر على العيال": "خطر", "حسيت بلسعة كهربا من الخلاط": "بلسعة",
    "في نـــار في السلك": "نـــار", "طلع د\u200cخان من الجهاز": "دخان", "اللمبة مش بتولع وطلع منها دخان": "دخان",
    "There is SMOKE coming out of the blender": "SMOKE", "The charger is melting": "melting",
    "my son got an electric shock from the kettle": "shock",
    "el shahen tele3 meno do5an": "do5an", "el ghalaya kahrabetny": "kahrabetny", "el makwa walla3et": "walla3et",
    "el battery enfagaret": "enfagaret", "el sekina garahet eedy": "garahet", "في ريحة غاز في المطبخ من الجهاز": "غاز",
}


@pytest.mark.parametrize(("text", "word"), DANGER.items())
def test_a_danger_word_gets_the_safety_reply_whatever_the_sorting_says(text, word):
    answer = ask(page(), text).json()
    assert is_safety(answer)
    assert word in reasons(answer, "danger")


def test_the_reason_names_only_the_danger_words_each_once():
    answer = ask(page(), "الشاحن <img src=x>دخان،نار...دخان والسلك اتعرّى!").json()
    assert reasons(answer, "danger").startswith("كلام عن خطر في الرسالة: دخان، نار، والسلك، اتعرّى.")


def test_danger_is_caught_where_the_sorting_misses_it():
    sorting = {text: ask(page(), text).json() for text in (SHOCK_SORTED_AS_BILLING, "الجهاز ولع نار")}
    assert [(answer["team"], answer["urgency"]) for answer in sorting.values()] == [("BILLING", "LOW"), ("PRODUCT", "LOW")]


@pytest.mark.parametrize("text", [
    "التيشيرت لونه ناري جميل", "الكهربا قاطعة عندنا والمندوب مش عارف يوصل", "عندكم غلاية كهربائية؟",
    "اللمبة مش بتولع من أول يوم", "أسعاركم نار والله", "حرقتوا دمي بالتأخير ده", "لون القميص ساح على باقي الهدوم",
    "عايز جراب anti shock للموبايل", "الأوردر هيوصل قبل رمضان ولا لأ؟ والعنوان صح؟", "عايز أرجع المنتج، ورمضان كريم",
    "دفعت 200 دينار", "شكرًا يا أستاذي، عايز أرجع المنتج", "عندكم مصابيح؟", "الدفاية دي بتشتغل غاز ولا كهربا؟", "عندكم غلاية لسعة 2 لتر؟",
    "خطر على بالي سؤال: عندكم فرع في إسكندرية؟", "3andoko ghalaya kahraba?",
])
def test_everyday_words_that_look_like_danger_get_an_ordinary_reply(text):
    answer = ask(page(), text).json()
    assert not is_safety(answer) and reasons(answer, "danger") is None and answer["what_to_do_now"] == []


@pytest.mark.parametrize("text", [FIRE, SHOCK_SORTED_AS_DELIVERY, SHOCK_SORTED_AS_BILLING])
@pytest.mark.parametrize("one_order", [
    order(), on_the_way(2), on_the_way(9, agreed_days_after_order=3), order(delivered_days_ago=60), returned(3),
    order(paid_twice=True), order(items=(BLENDER, SHIRT, PRINTED_MUG)), None,
], ids=["delivered", "on the way", "late", "under warranty", "returned", "paid twice", "several items", "no order"])
def test_the_safety_reply_is_the_same_for_every_order_and_without_one(text, one_order):
    client = page(one_order) if one_order else page()
    assert is_safety(ask(client, text, one_order and one_order.number).json())


def test_the_safety_reply_talks_only_about_safety():
    reply = ask(page(), "المكواة ولعت وعايز أرجعها وآخد فلوسي").json()["reply"]
    for needed in ("فورًا", "استخدام", "الكهربا", "لو ده آمن", "زميل", "حضرتك"):
        assert needed in reply
    for other in ("رجاع", "استرجاع", "استرداد", "استبدال", "المبلغ", "فلوس", "عيب", "ضمان", "رقم الأوردر"):
        assert other not in reply


def test_the_safety_reply_and_its_policy_give_the_same_emergency_numbers():
    answer = ask(page(), FIRE).json()
    [safe] = answer["cited_policies"]
    for text in (answer["reply"], safe["text"], safe["english"]):
        assert set(re.findall(r"\d+", text)) == {"180", "123"}  # fire, then ambulance
    assert re.search("المطافي 180.*الإسعاف 123", answer["reply"])


# clf-v1 sorts this one as product and high urgency, and it holds none of the danger words.
URGENT_WITHOUT_A_DANGER_WORD = "السخان الكهربا وقع على العيال وهو شغال"


def test_high_urgency_outside_billing_is_enough_for_the_safety_reply():
    answer = ask(page(), URGENT_WITHOUT_A_DANGER_WORD).json()
    assert (answer["urgency"], answer["team"] != "BILLING") == ("HIGH", True)
    assert is_safety(answer) and "مستعجلة" in reasons(answer, "danger")


@pytest.mark.parametrize("text", [SEND_IT_BACK, CHARGED_TWICE, ANY_BRANCH])
@pytest.mark.parametrize("order_number", ["9001", None])
def test_the_support_agent_can_say_that_there_is_danger(text, order_number):
    client = page()
    assert not is_safety(ask(client, text, order_number).json())
    answer = ask(client, text, order_number, danger=True).json()
    assert is_safety(answer) and "موظف الدعم" in reasons(answer, "danger")


def test_high_urgency_in_billing_keeps_its_reply_and_gets_a_strong_warning():
    answer = ask(page(), CHARGED_TWICE).json()
    assert cited(answer) == ["PAY-2X"] and reasons(answer, "danger") is None
    assert "الحسابات" in reasons(answer, "high_urgency")


def test_an_urgent_billing_ticket_with_danger_shows_both_warnings():
    answer = ask(page(), CHARGED_TWICE + "، والشاحن طلع منه دخان").json()
    assert (answer["team"], answer["urgency"]) == ("BILLING", "HIGH") and is_safety(answer)
    assert [warning["kind"] for warning in answer["warnings"]][:2] == ["danger", "high_urgency"]


# Each reason comes from one trigger of the review rule: a low probability, a small gap and a word from urgent tickets.
NOT_SURE, CLOSE, URGENT_WORD = "مش واثق", "قريبين", "رسايل مستعجلة"


@pytest.mark.parametrize(("text", "named"), [
    (STOPPED_WORKING, {NOT_SURE, CLOSE}), ("القميص متوفر بلون أزرق؟", {CLOSE}), ("عندكم سلم ستانلس؟", {URGENT_WORD}),
])
def test_uncertain_sorting_gets_a_note_that_names_its_own_reasons(text, named):
    answer = ask(page(), text).json()
    note = reasons(answer, "uncertain")
    assert {words for words in (NOT_SURE, CLOSE, URGENT_WORD) if words in note} == named
    assert not is_safety(answer) and len(answer["warnings"]) == 1


def test_a_ticket_that_is_sorted_with_confidence_has_no_warning():
    assert ask(page(), BROKEN_BLENDER).json()["warnings"] == []


def test_every_warning_has_a_title_and_a_reason_in_arabic_and_in_english(shipped_answers):
    kinds = set()
    for _, answer in shipped_answers:
        for warning in answer["warnings"]:
            kinds.add(warning["kind"])
            for text in (warning, *warning["reasons"]):
                assert re.search(r"[\u0621-\u064a]", text.get("text", text.get("title"))) and text["english"].isascii()
            assert warning["reasons"]
    assert kinds == {"danger", "high_urgency", "uncertain"}


@pytest.mark.parametrize(("change", "message"), [
    (lambda words: words["danger"]["fire"].append("نار"), "نار"),
    (lambda words: words["danger"]["fire"].append("* + دخان"), "letters"),
    (lambda words: words["danger"]["fire"].append('"*نار*"'), "letters"),
    (lambda words: words["everyday"].append("مش، نار"), "letters"),
    (lambda words: words["danger"].update(smoke=[]), "smoke"),
], ids=["same word twice", "a star alone", "quote marks in a word", "a comma in a phrase", "a kind without words"])
def test_a_danger_word_file_with_a_mistake_is_refused(tmp_path, change, message):
    words = yaml.safe_load(DANGER_WORDS.read_text(encoding="utf-8"))
    change(words)
    path = tmp_path / "words.yaml"
    path.write_text(yaml.safe_dump(words, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_danger_words(path)


@pytest.mark.parametrize("text", [WHERE_IS_IT, SEND_IT_BACK, WHERE_IS_MY_MONEY, STOPPED_WORKING, ANY_BRANCH, CHARGED_TWICE])
def test_without_an_order_the_reply_asks_for_its_number_and_states_no_fact(text):
    answer = ask(page(), text, order_number=None).json()
    assert "رقم الأوردر" in answer["reply"] and answer["missing_information"] == ["رقم الأوردر"]
    assert not re.search(r"\d", answer["reply"] + answer["summary"])
    assert "خلاط" not in answer["reply"] + answer["summary"]
    assert answer["cited_policies"] == []
    assert {policy["id"] for policy in answer["possible_policies"]} == {"SHOP-INFO", "SAFE"}


def test_the_order_can_be_left_out_of_the_request():
    response = page().post("/api/assist", json={"text": SEND_IT_BACK})
    assert response.status_code == 200 and "رقم الأوردر" in response.json()["reply"]


WHICH_ITEM = "أنهي منتج"


@pytest.mark.parametrize(("text", "delivered_days_ago", "policies"), [
    (SEND_IT_BACK, 1, ["RET-14"]), (SEND_IT_BACK, 15, ["RET-END", "DEF-30"]), (STOPPED_WORKING, 1, ["DEF-30"]),
    (SEND_IT_BACK, None, ["CANCEL"]),
])
def test_with_several_items_the_reply_also_asks_which_one(text, delivered_days_ago, policies):
    several = order(delivered_days_ago=delivered_days_ago, items=(BLENDER, SHIRT))
    answer = ask(page(several), text).json()
    assert cited(answer) == policies
    assert WHICH_ITEM in answer["reply"] and WHICH_ITEM in " ".join(answer["missing_information"])
    single = ask(page(order(delivered_days_ago=delivered_days_ago)), text).json()
    assert WHICH_ITEM not in single["reply"] + " ".join(single["missing_information"])


@pytest.mark.parametrize(("text", "one_order"), [
    (SEND_IT_BACK, order(items=(SHIRT, PRINTED_MUG))),
    (SEND_IT_BACK, order(delivered_days_ago=None, items=(SHIRT, PRINTED_MUG))),
    (SEND_IT_BACK, on_the_way(2, items=(SHIRT, PRINTED_MUG))),
    (SEND_IT_BACK, order(delivered_days_ago=60, items=(SHIRT, BLENDER))),
    (STOPPED_WORKING, order(delivered_days_ago=60, items=(SHIRT, BLENDER))),
], ids=["return", "cancel", "cancel after sending", "return with one item under warranty", "one item under warranty"])
def test_when_a_policy_covers_only_some_items_the_reply_asks_first_and_promises_nothing(text, one_order):
    answer = ask(page(one_order), text).json()
    assert answer["cited_policies"] == []
    assert WHICH_ITEM in answer["reply"] and WHICH_ITEM in " ".join(answer["missing_information"])
    assert "من حق" not in answer["reply"] and not re.search(r"\d", answer["reply"])


@pytest.mark.parametrize(("text", "one_order"), [
    (WHERE_IS_IT, on_the_way(2, items=(SHIRT, PRINTED_MUG))), (WHERE_IS_IT, on_the_way(9, items=(SHIRT, BLENDER), **LATE)),
    (WHERE_IS_MY_MONEY, returned(3, items=(SHIRT, BLENDER))), (CHARGED_TWICE, order(items=(SHIRT, BLENDER))),
], ids=["tracking", "late", "refund", "double payment"])
def test_a_reply_about_the_whole_order_does_not_ask_which_item(text, one_order):
    answer = ask(page(one_order), text).json()
    assert answer["cited_policies"] and WHICH_ITEM not in answer["reply"]


@pytest.mark.parametrize(("text", "one_order"), [
    (CHARGED_TWICE, order()), (WHERE_IS_MY_MONEY, order(paid_twice=True)), (CHARGED_TWICE, returned(3)),
    (WHERE_IS_MY_MONEY, returned(3, paid_twice=True)),
], ids=["the ticket is urgent", "the order shows two payments", "urgent after a return", "two payments after a return"])
def test_a_possible_double_payment_is_checked_by_a_person_before_any_promise(text, one_order):
    answer = ask(page(one_order), text).json()
    assert cited(answer) == ["PAY-2X"]
    assert "زميل" in answer["reply"] and not re.search(r"\d", answer["reply"])


def test_an_order_paid_in_cash_cannot_show_two_card_payments():
    with pytest.raises(ValueError, match="order 9001"):
        order(paid_twice=True, **CASH)


@pytest.mark.parametrize("one_order", [on_the_way(9, **LATE, **CASH), order(delivered_days_ago=None, **CASH)], ids=["late", "cancel"])
def test_nothing_is_said_about_a_refund_when_the_customer_has_not_paid_yet(one_order):
    answer = ask(page(one_order), SEND_IT_BACK).json()
    assert "المبلغ" not in answer["reply"] and "كارت" not in answer["reply"]


@pytest.mark.parametrize(("days", "words"), [
    (0, "النهارده"), (1, "امبارح"), (2, "من يومين"), (3, "من 3 أيام"), (10, "من 10 أيام"), (11, "من 11 يوم"),
])
def test_summary_says_the_days_as_people_say_them(days, words):
    assert words in ask(page(order(delivered_days_ago=days))).json()["summary"]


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
        "returned_on": None, "refunded_on": None, "paid_twice": False,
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


@pytest.fixture(scope="module")
def shipped_answers():
    """What the page shows for every invented order, and for none, with one ticket for each team."""
    # Outside a with block, every request opens its own event loop, which takes a local port on Windows for minutes.
    with page(*load_invented_orders()) as client:
        orders = {one_order["number"]: one_order for one_order in client.get("/api/store").json()["orders"]}
        return [
            (one_order, ask(client, text, one_order and one_order["number"]).json())
            for one_order in (*orders.values(), None) for text in TICKETS]


def test_the_invented_orders_show_every_store_policy(shipped_answers):
    shown = {policy["id"] for _, answer in shipped_answers for policy in answer["possible_policies"]}
    assert shown == set(load_store_policies().by_id)


def test_the_invented_orders_show_every_template_reply(shipped_answers):
    shown = {tuple(cited(answer)) for _, answer in shipped_answers}
    assert shown == {template.policies for template in load_store_replies().with_policy} | {("SAFE",), ()}


def test_the_invented_orders_cover_every_state_way_of_paying_and_number_of_items():
    orders = [one_order.on(TODAY) for one_order in load_invented_orders()]
    assert len({one_order.number for one_order in orders}) == len(orders) >= 40
    for state in ("preparing", "on_the_way", "delivered", "returned", "refunded"):
        here = [one_order for one_order in orders if one_order.state == state]
        assert {one_order.payment for one_order in here} == {"card", "cash_on_delivery"}, state
        assert {len(one_order.items) > 1 for one_order in here} == {False, True}, state
    assert any(one_order.paid_twice for one_order in orders)


def check_facts(one_order, answer):
    """The reply is complete, and every number in it comes from a cited policy or the order."""
    where = (one_order and one_order["number"], answer["team"], answer["reply"])
    texts = [answer["summary"], answer["reply"], *answer["missing_information"]]
    assert not any("{" in text or "}" in text for text in texts), where
    assert "حضرتك" in answer["reply"], where
    assert set(cited(answer)) <= {policy["id"] for policy in answer["possible_policies"]}, where
    assert bool(answer["cited_policies"]) or not re.search(r"\d", answer["reply"]), where
    if one_order and len(one_order["items"]) > 1:
        assert not any(item["name"] in text for item in one_order["items"] for text in texts), where
    limits = [limit for policy in answer["cited_policies"] for limit in policy["time_limits"]]
    dates = [limit["last_day"] for limit in limits]
    dates += [one_order[step] for step in ("delivered_on", "returned_on", "refunded_on") if one_order and one_order[step]]
    known = {limit["days"] for limit in limits} | {int(part) for day in dates for part in day.split("-")}
    # The policy text itself holds the 14 days that start only when the order arrives.
    known |= {int(number) for policy in answer["cited_policies"] for number in re.findall(r"\d+", policy["text"])}
    assert {int(number) for number in re.findall(r"\d+", answer["reply"])} <= known, where


def test_every_reply_of_the_shipped_store_is_complete_and_uses_only_facts_that_it_can_show(shipped_answers):
    for one_order, answer in shipped_answers:
        check_facts(one_order, answer)


# Verbs and endings that show whether the customer is a man or a woman, and words for "you" other than حضرتك.
GENDERED = r"\b(?:إنت|انت|إنتي|انتي|عايز|عايزة|محتاج|محتاجة|تقدر|تقدري|تحب|تحبي|ابعت|ابعتي|ابعتلنا|بلغنا|بلغينا|كلمنا|ليك|ليكي|عليك|عليكي|معاك|معاكي|وصلك|من حقك)\b"


def test_no_reply_guesses_if_the_customer_is_a_man_or_a_woman(shipped_answers):
    for _, answer in shipped_answers:
        assert not re.search(GENDERED, answer["reply"]), answer["reply"]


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


@pytest.mark.parametrize("detail", ["customer_name", "phone", "address"])
def test_an_order_with_customer_details_is_refused(detail):
    with pytest.raises(ValueError, match=detail):
        order(**{detail: "تجربة"})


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
