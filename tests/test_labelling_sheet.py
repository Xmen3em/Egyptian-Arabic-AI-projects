"""Blind labelling page: the human sees ticket text and policy choices, never the drafted labels."""

import json
import re

import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from evaluation.draft_scenarios import read_source, write_candidates
from evaluation.labelling_sheet import build_sheet, main, render_page


HEADER = "route|urgency|reason|topic|tags|script|text|note"
ROWS = [
    "PRODUCT|LOW||specification||egyptian_arabic|الخلاط ده كام وات؟|Draft justification one.",
    "BILLING|HIGH||duplicate_charge||egyptian_arabic|اتخصم مني تمن المروحة مرتين|Draft justification two.",
    "DELIVERY|NORMAL||late_delivery||egyptian_arabic|الطرد متأخر بقاله أسبوع|Draft justification three.",
    "PRODUCT|HIGH|safety_hazard|safety_hazard||egyptian_arabic|المكواة بتطلع شرر|Draft justification four.",
]


def drafts(tmp_path, *rows, split=Split.VALIDATION):
    path = tmp_path / f"{split}.psv"
    path.write_text("\n".join([HEADER, *rows]) + "\n", encoding="utf-8")
    return read_source(path, split)


def embedded_sheet(page):
    return json.loads(re.search(r'<script type="application/json" id="sheet-data">(.*?)</script>', page, re.S)[1])


def test_page_carries_ticket_text_but_nothing_from_the_draft(tmp_path):
    records = drafts(tmp_path, *ROWS)
    page = render_page(build_sheet(records, Split.VALIDATION))
    tickets = embedded_sheet(page)["tickets"]
    assert {ticket["text"] for ticket in tickets} == {record.text for record in records}
    assert all(set(ticket) == {"content_sha256", "text"} for ticket in tickets)
    for record in records:
        assert record.scenario_id not in page
        assert record.notes not in page


def test_ticket_order_does_not_follow_the_source_file_which_groups_similar_labels(tmp_path):
    forward = build_sheet(drafts(tmp_path, *ROWS), Split.VALIDATION)["tickets"]
    backward = build_sheet(drafts(tmp_path, *reversed(ROWS)), Split.VALIDATION)["tickets"]
    assert forward == backward


def test_every_policy_label_can_be_chosen_with_an_explanation(tmp_path):
    choices = build_sheet(drafts(tmp_path, *ROWS), Split.VALIDATION)["choices"]
    for field, labels in (("routing", RoutingLabel), ("urgency", UrgencyLabel), ("review_reason", ReviewReason)):
        assert {choice["value"] for choice in choices[field]} == {label.value for label in labels}
        assert all(choice["help"] for choice in choices[field])


def test_ticket_text_cannot_break_out_of_the_page(tmp_path):
    hostile = "الطلب </script><script>alert(1)</script> متأخر"
    page = render_page(build_sheet(
        drafts(tmp_path, f"DELIVERY|NORMAL||late_delivery||code_switch|{hostile}|Note."), Split.VALIDATION))
    assert hostile not in page
    assert embedded_sheet(page)["tickets"][0]["text"] == hostile


def test_command_writes_one_split_and_refuses_to_overwrite(tmp_path, capsys):
    candidates, output = tmp_path / "candidates.json", tmp_path / "sheet.html"
    train_row = "DELIVERY|LOW||tracking||egyptian_arabic|عايز أعرف الشحنة فين|Note."
    write_candidates(
        drafts(tmp_path, *ROWS) + drafts(tmp_path, train_row, split=Split.TRAIN), candidates)
    arguments = ["--candidates", str(candidates), "--split", "validation", "--output", str(output)]

    main(arguments)
    written = output.read_text(encoding="utf-8")
    assert len(embedded_sheet(written)["tickets"]) == len(ROWS)
    assert "tickets=4 split=validation" in capsys.readouterr().out

    with pytest.raises(SystemExit) as refused:
        main(arguments)
    assert refused.value.code == 2
    assert output.read_text(encoding="utf-8") == written


def test_test_split_is_not_offered_because_its_four_variants_share_one_label(tmp_path):
    with pytest.raises(SystemExit) as refused:
        main(["--split", "test", "--output", str(tmp_path / "sheet.html")])
    assert refused.value.code == 2
    assert not (tmp_path / "sheet.html").exists()
