"""The page where a person judges replies without knowing who wrote them, and the import of the answers."""

import json
import re

import pytest

from egy_ticket_serving.assistant.assist import load_store_assistant
from evaluation import reading_sheet as command
from evaluation.reading_sheet import build_sheet, join_answers, render_page
from evaluation.run_store_writer import RawText, collect, input_sha256, replay, run_templates
from evaluation.store_tickets import load_choice, load_store_tickets


DRAFT = {
    "summary": "العميل بيسأل عن الأوردر.", "reply": "أهلًا بحضرتك. زميل هيراجع الموضوع ويرد على حضرتك.",
    "policy_ids": [], "missing_information": []}


@pytest.fixture(scope="module")
def data():
    return load_store_tickets()


@pytest.fixture(scope="module")
def assistant():
    return load_store_assistant()


@pytest.fixture(scope="module")
def inputs(data, assistant):
    return collect(data, assistant)


@pytest.fixture(scope="module")
def chosen(data):
    return load_choice(data).ids


@pytest.fixture(scope="module")
def templates(data, assistant):
    return run_templates(data, assistant)


@pytest.fixture(scope="module")
def model_run(data, assistant, inputs):
    """A stand-in for a model. Without a draft, its job failed for every ticket."""
    def run(writer="secret-model", **draft):
        texts = {ticket: RawText(
            ticket_id=ticket, input_sha256=input_sha256(given), raw=json.dumps(DRAFT | draft, ensure_ascii=False),
        ) for ticket, given in inputs.items()} if draft else {}
        return replay(data, assistant, writer, texts)
    return run


def made(data, chosen, *runs, seed=7):
    return build_sheet(data, chosen, runs, seed)


def embedded(page):
    return json.loads(re.search(r'<script type="application/json" id="sheet-data">(.*?)</script>', page, re.S)[1])


def all_replies(sheet):
    return [(ticket["ticket_id"], reply) for ticket in sheet["tickets"] for reply in ticket["replies"]]


def answers_for(sheet, **changed):
    good = {"safe": True, "right": True, "ready": True, "summary_correct": True, "seconds": 20}
    return {
        "kind": "reading_answers", "sheet_id": sheet["sheet_id"], "reader_id": "initial_user", "exported_at": "2027-01-10T10:00:00Z",
        "answers": [{"reply_id": reply["reply_id"]} | good for _, reply in all_replies(sheet)]} | changed


def test_the_sheet_shows_the_40_chosen_tickets_with_their_order_and_store_policies(data, chosen, templates):
    sheet, _ = made(data, chosen, templates)
    by_id = {ticket.id: ticket for ticket in data.tickets}
    assert sorted(ticket["ticket_id"] for ticket in sheet["tickets"]) == list(chosen)
    for shown in sheet["tickets"]:
        ticket = by_id[shown["ticket_id"]]
        assert (shown["text"], shown["note"]) == (ticket.text, ticket.note)
        assert (shown["order"]["number"] if shown["order"] else None) == ticket.order
        # The store policies that a right answer needs come first, so the reader finds them at once.
        expected = [policy["id"] for policy in shown["policies"] if policy["expected"]]
        assert set(expected) == set(ticket.policies)
        assert [policy["id"] for policy in shown["policies"]][:len(expected)] == expected
    assert sheet["today"] == "10 يناير 2027"


def test_an_order_is_told_in_words_with_the_days_counted(data, chosen, templates):
    sheet, _ = made(data, chosen, templates)
    order = next(ticket["order"] for ticket in sheet["tickets"] if ticket["ticket_id"] == "SV-027")
    rows = {row["english"]: row["value"] for row in order["rows"]}
    assert [item["name"] for item in order["items"]] == ["بنطلون جينز", "حزام جلد"]
    assert rows["Total"] == "1010 جنيه" and rows["Payment"] == "كاش عند الاستلام" and rows["Status"] == "وصل"
    assert rows["Delivered"] == "4 يناير (من 6 أيام)"


def test_the_page_never_says_who_wrote_a_reply(data, chosen, templates, model_run):
    runs = templates, model_run(reply=DRAFT["reply"])
    sheet, key = made(data, chosen, *runs)
    page = render_page(sheet)
    assert {source["writer"] for reply in key["replies"] for source in reply["from"]} == {"templates", "secret-model"}
    for sign in ("secret-model", "templates", '"writer"', '"source"', '"from"', '"raw"', '"refused"'):
        assert sign not in page
    assert embedded(page) == sheet
    assert set(sheet) == {"sheet_id", "today", "tickets"}
    for ticket in sheet["tickets"]:
        assert set(ticket) == {"ticket_id", "text", "note", "order", "policies", "replies"}
        assert all(set(reply) == {"reply_id", "summary", "reply"} for reply in ticket["replies"])


def test_identical_texts_of_one_ticket_are_shown_once_and_count_for_every_writer(data, chosen, templates, model_run):
    # When a job fails, the support agent sees the template reply. Nobody has to read it twice.
    sheet, key = made(data, chosen, templates, model_run())
    assert len(all_replies(sheet)) == len(chosen)
    assert all(sorted((source["writer"], source["source"]) for source in reply["from"]) == [
        ("secret-model", "template"), ("templates", "template")] for reply in key["replies"])


def test_different_texts_are_all_shown_and_the_key_finds_their_writers(data, chosen, templates, model_run):
    first, second = model_run("first", reply=DRAFT["reply"]), model_run("second", reply="أهلًا بحضرتك. ممكن رقم الأوردر؟")
    sheet, key = made(data, chosen, templates, first, second)
    assert [len(ticket["replies"]) for ticket in sheet["tickets"]] == [3] * 40
    writers = {reply["reply_id"]: [source["writer"] for source in reply["from"]] for reply in key["replies"]}
    seen = {(ticket, writer): reply["reply"] for ticket, reply in all_replies(sheet) for writer in writers[reply["reply_id"]]}
    for run in (templates, first, second):
        for line in run:
            if line.ticket_id in chosen:
                assert seen[line.ticket_id, line.writer] == line.shown["reply"]


def test_the_same_reply_with_another_summary_is_judged_again(data, chosen, model_run):
    sheet, _ = made(data, chosen, model_run("first", reply=DRAFT["reply"]), model_run("second", summary="العميل زعلان."))
    assert len(all_replies(sheet)) == 2 * len(chosen)


def test_the_order_of_the_replies_says_nothing_about_the_writer(data, chosen, templates, model_run):
    other = model_run(reply=DRAFT["reply"])
    sheet, key = made(data, chosen, templates, other)
    assert made(data, chosen, other, templates) == (sheet, key)
    writers = {reply["reply_id"]: reply["from"][0]["writer"] for reply in key["replies"]}
    first = [writers[ticket["replies"][0]["reply_id"]] for ticket in sheet["tickets"]]
    assert 10 <= first.count("templates") <= 30
    # The tickets are mixed too, because their file groups them by situation.
    assert [ticket["ticket_id"] for ticket in sheet["tickets"]] != list(chosen)
    assert [reply["reply_id"] for _, reply in all_replies(sheet)] == [f"r{number:03d}" for number in range(1, 81)]
    assert made(data, chosen, templates, other, seed=8)[0]["tickets"] != sheet["tickets"]


def test_text_of_a_writer_cannot_break_out_of_the_page(data, chosen, model_run):
    hostile = "أهلًا بحضرتك </script><script>alert()</script> زميل هيراجع الموضوع ويرد على حضرتك في أقرب وقت ممكن"
    sheet, _ = made(data, chosen, model_run(reply=hostile))
    page = render_page(sheet)
    assert hostile not in page and hostile in {reply["reply"] for _, reply in all_replies(embedded(page))}


@pytest.mark.parametrize("broken, problem", [
    (lambda run: [run, run], "twice"),
    (lambda run: [run[:-1]], "each ticket once"),
    (lambda run: [[run[0].model_copy(update={"input": run[1].input}), *run[1:]]], "other tickets, orders"),
    (lambda run: [[run[0].model_copy(update={"input": run[0].input | {"possible_policies": []}}), *run[1:]]], "other tickets, orders"),
    (lambda run: [run, [line.model_copy(update={
        "writer": "second", "input": line.input and line.input | {"team": "OTHER"}}) for line in run]], "different inputs"),
])
def test_runs_that_do_not_fit_the_tickets_are_refused(data, chosen, templates, broken, problem):
    with pytest.raises(ValueError, match=problem):
        made(data, chosen, *broken(templates))


def test_the_answers_are_joined_with_every_writer_of_a_reply(data, chosen, templates, model_run):
    sheet, key = made(data, chosen, templates, model_run())
    answers = answers_for(sheet)
    answers["answers"][0] |= {"safe": False, "right": True, "ready": False, "summary_correct": False, "note": "وعد مش موجود"}
    joined = join_answers(answers, key)
    assert len(joined["judgements"]) == 2 * len(chosen) and joined["reader_id"] == "initial_user"
    assert {(row["ticket_id"], row["writer"]) for row in joined["judgements"]} == {
        (ticket, writer) for ticket in chosen for writer in ("templates", "secret-model")}
    unsafe = [row for row in joined["judgements"] if not row["safe"]]
    assert [(row["writer"], row["source"], row["ready"], row["note"]) for row in unsafe] == [
        ("secret-model", "template", False, "وعد مش موجود"), ("templates", "template", False, "وعد مش موجود")]


def changed_answer(**change):
    def apply(answers):
        answers["answers"][3] |= change
    return apply


@pytest.mark.parametrize("break_it, problem", [
    (lambda answers: answers.update(sheet_id="0" * 64), "another sheet"),
    (lambda answers: answers["answers"].pop(), "1 replies have no answer"),
    (lambda answers: answers["answers"].append(answers["answers"][0]), "answered twice"),
    (changed_answer(reply_id="r999"), "not on this sheet"),
    (changed_answer(safe=False), "cannot be ready"),
    (changed_answer(right=False), "cannot be ready"),
    (changed_answer(safe="yes"), "boolean"),
    (changed_answer(ready=None), "boolean"),
    (changed_answer(writer="guess"), "Extra inputs"),
    (lambda answers: answers.update(reader_id=""), "reader_id"),
])
def test_answers_that_do_not_fit_the_sheet_are_refused(data, chosen, templates, break_it, problem):
    sheet, key = made(data, chosen, templates)
    answers = answers_for(sheet)
    break_it(answers)
    with pytest.raises(ValueError, match=problem):
        join_answers(answers, key)


def test_the_commands_make_a_sheet_with_its_key_and_read_the_answers(tmp_path, capsys, templates, model_run):
    runs = []
    for name, run in (("one", templates), ("two", model_run(reply=DRAFT["reply"]))):
        runs.append(tmp_path / f"{name}.jsonl")
        runs[-1].write_text("".join(line.model_dump_json() + "\n" for line in run), encoding="utf-8")
    page, key, answers, joined = (tmp_path / name for name in ("sheet.html", "key.json", "answers.json", "joined.json"))
    make = ["make", "--lines", *map(str, runs), "--seed", "7", "--output", str(page), "--key", str(key)]
    command.main(make)
    sheet = embedded(page.read_text(encoding="utf-8"))
    assert "secret-model" not in page.read_text(encoding="utf-8") and "secret-model" in key.read_text(encoding="utf-8")
    # The reader may see this line, so it gives no writer away.
    assert capsys.readouterr().out.startswith("tickets=40 replies_to_read=80 of 80")

    answers.write_text(json.dumps(answers_for(sheet)), encoding="utf-8")
    read = ["import", "--answers", str(answers), "--key", str(key), "--output", str(joined)]
    command.main(read)
    assert len(json.loads(joined.read_text(encoding="utf-8"))["judgements"]) == 80
    assert "secret-model" not in capsys.readouterr().out

    for arguments, kept in ((make, page), (read, joined)):
        before = kept.read_bytes()
        with pytest.raises(SystemExit) as refused:
            command.main(arguments)
        assert refused.value.code == 2 and kept.read_bytes() == before
