"""External tickets: written by other people, labelled blind, private, and locked against scoring."""

import json
from pathlib import Path
import re

import pytest

from egy_ticket_serving.contracts.dataset import Split, content_hash
from egy_ticket_serving.datasets.manifest import dump_records, load_records
from evaluation import labelling_sheet
from evaluation.import_external import load_external, main, personal_data


ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data" / "development-v3.json"
MESSAGES = {
    "writer_a": ["الكرسي اللي وصلني رجله بتتهز ومحتاج حد يرد عليا", "3ayez as2al 3an ma3ad fat7 el far3 el gedid"],
    "writer_b": ["بكام توصيل ستارة لحد المنصورة لو سمحتم؟"],
}


def source(tmp_path, messages=MESSAGES):
    directory = tmp_path / "source"
    directory.mkdir()
    for writer, lines in messages.items():
        (directory / f"{writer}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return directory


def imported(tmp_path, messages=MESSAGES):
    output = tmp_path / "external.json"
    main(["--source-dir", str(source(tmp_path, messages)), "--output", str(output)])
    return output


def test_import_keeps_text_and_writer_but_has_no_labels(tmp_path, capsys):
    tickets = load_external(imported(tmp_path))
    assert {ticket.text: ticket.writer for ticket in tickets} == {
        text: writer for writer, texts in MESSAGES.items() for text in texts}
    assert [ticket.ticket_id for ticket in tickets] == ["external_001", "external_002", "external_003"]
    assert [ticket.content_sha256 for ticket in tickets] == sorted(content_hash(ticket.text) for ticket in tickets)
    assert {ticket.split for ticket in tickets} == {Split.EXTERNAL}
    assert not {"routing", "urgency", "review_reason"} & set(tickets[0].model_dump())
    printed = capsys.readouterr().out
    assert "tickets=3" in printed and "writer_a=2" in printed
    assert not any(text in printed for texts in MESSAGES.values() for text in texts)


@pytest.mark.parametrize("text, kind", [
    ("كلموني على 01012345678 بسرعة", "phone number"),
    ("رقمي ٠١٢ ٣٤٥٦ ٧٨٩٠ كلموني", "phone number"),
    ("my number is +20 11 2345 6789 please", "phone number"),
    ("ابعتولي على someone@example.com", "email address"),
    ("الكارت رقمه 4111 1111 1111 1111 اتسحب منه", "card or ID number"),
])
def test_personal_data_is_found_in_arabic_and_latin_digits(text, kind):
    assert personal_data(text) == [kind]


def test_ordinary_amounts_and_dates_are_not_personal_data():
    for text in ("اتخصم مني 1500 جنيه يوم 12/5/2026", "الأوردر رقم 88213 اتأخر ١٠ أيام", "دفعت 250 و 300"):
        assert personal_data(text) == []


@pytest.mark.parametrize("messages, message", [
    ({"writer_a": ["كلموني على 01012345678 بسرعة"]}, "writer_a.txt line 1: phone number"),
    ({"writer_a": ["سؤال واحد بس"], "writer_b": ["سؤال  واحد بس"]}, "writer_b.txt line 1: same message as writer_a.txt line 1"),
    ({"writer_a": ["س" * 501]}, "writer_a.txt line 1: longer than 500 characters"),
])
def test_problems_name_the_line_not_the_text_and_write_nothing(tmp_path, capsys, messages, message):
    with pytest.raises(SystemExit) as refused:
        imported(tmp_path, messages)
    printed = capsys.readouterr().out
    assert refused.value.code == 1
    assert message in printed
    assert not any(text in printed for texts in messages.values() for text in texts)
    assert not (tmp_path / "external.json").exists()


def test_a_message_copied_from_the_project_is_refused(tmp_path, capsys):
    copied = load_records(V3)[0].text
    with pytest.raises(SystemExit):
        imported(tmp_path, {"writer_a": [copied]})
    assert "writer_a.txt line 1: same message as a project ticket" in capsys.readouterr().out


def test_import_refuses_to_overwrite(tmp_path):
    output = imported(tmp_path)
    before = output.read_bytes()
    with pytest.raises(SystemExit) as refused:
        main(["--source-dir", str(tmp_path / "source"), "--output", str(output)])
    assert refused.value.code == 2
    assert output.read_bytes() == before


def test_external_sheet_is_blind_and_hides_the_writer(tmp_path):
    page = tmp_path / "sheet.html"
    labelling_sheet.main(["--split", "external", "--candidates", str(imported(tmp_path)), "--output", str(page)])
    html = page.read_text(encoding="utf-8")
    sheet = json.loads(re.search(r'id="sheet-data">(.*?)</script>', html, re.S)[1])
    assert (sheet["basis"], sheet["split"], len(sheet["tickets"])) == ("blind", "external", 3)
    assert all(set(ticket) == {"content_sha256", "text"} for ticket in sheet["tickets"])
    assert "writer_" not in html and "external_00" not in html


def test_external_sheet_refuses_model_proposals(tmp_path):
    with pytest.raises(SystemExit) as refused:
        labelling_sheet.main([
            "--split", "external", "--candidates", str(imported(tmp_path)), "--agent-labels", "labels.json",
            "--output", str(tmp_path / "sheet.html")])
    assert refused.value.code == 2


@pytest.mark.parametrize("final_test", [False, True])
def test_scoring_code_cannot_load_external_tickets_with_any_flag(tmp_path, final_test):
    records = load_records(V3)
    records[-1] = records[-1].model_copy(update={"split": Split.EXTERNAL})
    path = tmp_path / "labelled-external.json"
    path.write_text(dump_records(records), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="1 external ticket.*locked"):
        load_records(path, final_test=final_test)


def test_external_files_are_ignored_by_git_and_the_guide_shows_no_project_ticket():
    assert "data/external-*" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    guide = (ROOT / "docs" / "external-writers-guide.md").read_text(encoding="utf-8")
    assert not [record.scenario_id for record in load_records(V3) if record.text in guide]


def test_guide_asks_in_both_languages_whether_messages_may_be_published():
    arabic, english = (ROOT / "docs" / "external-writers-guide.md").read_text(encoding="utf-8").split("\n---\n")
    assert "ننشر رسايلك" in arabic and "☐ أيوه" in arabic and "☐ لأ" in arabic
    assert "publish your messages" in english and "☐ Yes" in english and "☐ No" in english


def test_guide_asks_for_twelve_urgent_messages_in_both_languages():
    arabic, english = (ROOT / "docs" / "external-writers-guide.md").read_text(encoding="utf-8").split("\n---\n")
    assert "١٢ رسالة على الأقل عن مشكلة مستعجلة" in arabic
    assert "at least 12 messages about an urgent problem" in english


def test_a_consent_file_beside_the_messages_is_not_imported_as_tickets(tmp_path):
    directory = source(tmp_path)
    (directory / "consent.csv").write_text("writer,publish\nwriter_a,yes\nwriter_b,no\n", encoding="utf-8")
    output = tmp_path / "external.json"
    main(["--source-dir", str(directory), "--output", str(output)])
    assert len(load_external(output)) == 3
