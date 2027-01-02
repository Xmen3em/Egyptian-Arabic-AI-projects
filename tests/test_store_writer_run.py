"""The runner that sends the 100 validation tickets to a writer, here or through a job on another computer."""

import json
from pathlib import Path

import pytest

from egy_ticket_serving.assistant.assist import load_store_assistant
from evaluation import run_store_writer as command
from evaluation.run_store_writer import build_report, load_lines
from evaluation.store_tickets import load_store_tickets, safety_by_code


ROOT = Path(__file__).resolve().parents[1]
GOOD = {
    "summary": "العميل بيسأل عن الأوردر.", "reply": "أهلًا بحضرتك. زميل هيراجع الموضوع ويرد على حضرتك.",
    "policy_ids": [], "missing_information": []}


def draft(**changed):
    return json.dumps(GOOD | changed, ensure_ascii=False)


@pytest.fixture(scope="module")
def data():
    return load_store_tickets()


@pytest.fixture(scope="module")
def assistant():
    return load_store_assistant()


@pytest.fixture(scope="module")
def always_safety(data, assistant):
    return safety_by_code(data, assistant)


@pytest.fixture(scope="module")
def collected(tmp_path_factory):
    path = tmp_path_factory.mktemp("collect") / "inputs.jsonl"
    command.main(["collect", "--output", str(path)])
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def returned(collected, **changed):
    """What a job sends back: a good draft for every ticket, except for the changed ones."""
    rows = []
    for given in collected:
        row = {"ticket_id": given["ticket_id"], "input_sha256": given["input_sha256"], "raw": draft()}
        change = changed.get(given["ticket_id"].replace("-", "_"), {})
        if change is not None:
            rows.append({key: value for key, value in (row | change).items() if value is not None})
    return rows


def replay(tmp_path, rows, writer="stand-in"):
    raw, lines, report = tmp_path / "raw.jsonl", tmp_path / "lines.jsonl", tmp_path / "report.json"
    raw.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    command.main(["replay", "--writer", writer, "--raw", str(raw), "--output", str(lines), "--report", str(report)])
    return {line.ticket_id: line for line in load_lines(lines)}, json.loads(report.read_text(encoding="utf-8"))


def test_the_templates_answer_all_100_tickets_as_the_page_does(tmp_path, data, assistant, always_safety):
    output, report = tmp_path / "lines.jsonl", tmp_path / "report.json"
    command.main(["templates", "--output", str(output), "--report", str(report)])
    lines = load_lines(output)
    assert [line.ticket_id for line in lines] == [ticket.id for ticket in data.tickets]
    for line, ticket in zip(lines, data.tickets):
        seen = assistant.assist(ticket.text, data.order_of(ticket), data.today).model_dump(mode="json", exclude_none=True)
        assert line.shown == {name: value for name, value in seen.items() if name != "possible_policies"}
        assert line.source == ("safety" if ticket.id in always_safety else "template")
        assert line.raw is None and not line.refused and line.job_error is None
    counted = json.loads(report.read_text(encoding="utf-8"))
    assert counted["shown"] == {"writer": 0, "template": 100 - len(always_safety), "safety": len(always_safety)}
    assert counted["drafts"] is None


def test_the_collected_inputs_are_what_a_writer_gets(data, collected, always_safety):
    asked = [ticket for ticket in data.tickets if ticket.id not in always_safety]
    assert [given["ticket_id"] for given in collected] == [ticket.id for ticket in asked]
    for given, ticket in zip(collected, asked):
        order = given["input"]["order"]
        assert given["input"]["ticket"] == ticket.text and given["input"]["today"] == data.today.isoformat()
        assert (order["number"] if order else None) == ticket.order
        assert given["input"]["picked_policy"] is None  # nobody corrects anything in a test


def test_a_good_draft_is_shown_and_its_line_keeps_what_the_writer_got_and_wrote(tmp_path, collected):
    lines, report = replay(tmp_path, returned(collected))
    line = lines["SV-001"]
    assert line.source == "writer" and line.raw == draft() and line.shown["reply"] == GOOD["reply"]
    assert line.input == collected[0]["input"] and line.writer == "stand-in"
    assert report["drafts"] == {
        "asked": len(collected), "job_failed": 0, "passed": len(collected), "refused": 0, "saw_danger": 0, "cut_off": 0}


def test_bad_drafts_and_failed_jobs_stay_in_the_counts_and_apart_from_each_other(tmp_path, data, collected, always_safety):
    lines, report = replay(tmp_path, returned(
        collected,
        SV_001={"raw": draft(reply="الأوردر هيوصل لحضرتك خلال 5 أيام.")},  # no source for the 5 days
        SV_002={"raw": "I am sorry, I cannot help with that."},
        SV_003={"raw": ""},
        SV_004={"raw": '{"summary": "العميل', "cut_off": True},
        SV_006={"raw": None, "error": "out of memory"},
        SV_007=None,  # the job sent nothing back for it
        SV_100={"raw": draft(policy_ids=["SAFE"])},
    ))
    assert [(reason.check, reason.part) for reason in lines["SV-001"].refused] == [("no_source", "reply")]
    assert all([reason.check for reason in lines[ticket].refused] == ["format"] for ticket in ("SV-002", "SV-003", "SV-004"))
    assert lines["SV-004"].cut_off and not lines["SV-003"].cut_off
    assert lines["SV-006"].job_error == "out of memory" and lines["SV-007"].job_error == "the job sent nothing back"
    assert all(lines[ticket].raw is None and not lines[ticket].refused for ticket in ("SV-006", "SV-007"))
    assert lines["SV-003"].raw == "" and lines["SV-003"].job_error is None
    assert all(lines[f"SV-00{number}"].source == "template" for number in (1, 2, 3, 4, 6, 7))
    assert lines["SV-100"].source == "safety"

    drafts = report["drafts"]
    assert drafts == {
        "asked": len(collected), "job_failed": 2, "passed": len(collected) - 7, "refused": 4, "saw_danger": 1, "cut_off": 1}
    assert report["refused_by_reason"] == {"format": 3, "no_source in reply": 1}
    assert report["shown"] == {"writer": drafts["passed"], "template": 6, "safety": len(always_safety) + 1}
    assert report["danger"]["danger_listed"] == {"tickets": 4, "safety_reply_by_code": 4, "safety_reply_by_writer": 0}
    assert report["danger"]["danger_unlisted"] == {"tickets": 3, "safety_reply_by_code": 0, "safety_reply_by_writer": 1}
    assert report["danger"]["no_danger"]["tickets"] == 93


def test_the_report_says_who_wrote_the_tickets_and_how_many_nobody_read(tmp_path, data, collected):
    _, report = replay(tmp_path, returned(collected))
    read = sum(ticket.reviewer_status == "reviewed" for ticket in data.tickets)
    assert report["tickets"] == {"total": 100, "written_by": "a language model", "read_by_a_person": read, "unread_drafts": 100 - read}
    assert report["kind"] == "validation_not_frozen_test"


def test_the_report_can_be_made_again_from_the_lines(tmp_path, data, collected):
    lines, report = replay(tmp_path, returned(collected, SV_002={"raw": "?"}, SV_006=None))
    assert build_report(data, list(lines.values())) == report


@pytest.mark.parametrize("change, problem", [
    ({"input_sha256": "0" * 64}, "another input"),
    ({"ticket_id": "SV-999"}, "never collected"),
    ({"ticket_id": "SV-094"}, "never collected"),  # danger, so no writer gets it
    ({"error": "and a text"}, "either"),
    ({"raw": None}, "either"),
])
def test_raw_texts_that_do_not_belong_to_these_inputs_are_refused(tmp_path, collected, change, problem):
    with pytest.raises(ValueError, match=problem):
        replay(tmp_path, returned(collected, SV_001=change))
    assert not (tmp_path / "lines.jsonl").exists() and not (tmp_path / "report.json").exists()


def test_two_raw_texts_for_one_ticket_are_refused(tmp_path, collected):
    rows = returned(collected)
    with pytest.raises(ValueError, match="twice"):
        replay(tmp_path, [*rows, rows[0]])


def test_more_fields_of_a_job_are_ignored_so_it_can_save_its_measurements(tmp_path, collected):
    lines, _ = replay(tmp_path, returned(collected, SV_001={"seconds": 2.5, "tokens": 120}))
    assert lines["SV-001"].source == "writer"


@pytest.mark.parametrize("name", ["templates", "", "Qwen 4B"])
def test_a_writer_needs_a_simple_name_of_its_own(tmp_path, collected, name):
    with pytest.raises(SystemExit) as refused:
        replay(tmp_path, returned(collected), writer=name)
    assert refused.value.code == 2


@pytest.mark.parametrize("existing", ["lines.jsonl", "report.json"])
def test_an_existing_file_is_never_overwritten(tmp_path, existing):
    (tmp_path / existing).write_text("old", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        command.main(["templates", "--output", str(tmp_path / "lines.jsonl"), "--report", str(tmp_path / "report.json")])
    assert refused.value.code == 2 and (tmp_path / existing).read_text(encoding="utf-8") == "old"
    assert len(list(tmp_path.iterdir())) == 1


def test_the_published_template_results_can_be_made_again(data, assistant):
    lines = load_lines(ROOT / "artifacts/public/store-writer-templates-v1.jsonl")
    published = json.loads((ROOT / "artifacts/public/store-writer-templates-v1.json").read_text(encoding="utf-8"))
    report = build_report(data, lines)
    # The hashes say which files the run used. They may change later, and the counts may not.
    assert published.pop("sha256").keys() == report.pop("sha256").keys()
    assert published == report
    assert published["tickets"]["unread_drafts"] == 60
