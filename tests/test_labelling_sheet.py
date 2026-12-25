"""Blind labelling page: the human sees ticket text and policy choices, never the drafted labels."""

import json
import re

import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
from evaluation.draft_scenarios import read_source, write_candidates
from evaluation.labelling_sheet import build_approval_sheet, build_sheet, load_agent_labels, main, render_page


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


def agent_labels(records, **changes):
    """One model label per record, equal to its draft unless changes names the record's scenario."""
    return {
        record.content_sha256: {
            "routing": record.routing.value, "urgency": record.urgency.value,
            "review_reason": record.review_reason.value, "note": "",
            **changes.get(record.scenario_id, {}),
        }
        for record in records
    }


def write_agent_labels(path, labels, **overrides):
    rows = [{"content_sha256": key, **label} for key, label in labels.items()]
    path.write_text(json.dumps(
        {"split": "validation", "label_source": "model", "model": "test-model", "labels": rows} | overrides,
        ensure_ascii=False), encoding="utf-8")
    return path


def test_approval_sheet_shows_both_proposals_with_disagreements_then_high_first(tmp_path):
    records = drafts(tmp_path, *ROWS)
    question, charge, late, hazard = records
    labels = agent_labels(records, **{question.scenario_id: {"urgency": "NORMAL", "note": "Torn."}})
    tickets = build_approval_sheet(records, Split.VALIDATION, labels)["tickets"]

    assert [ticket["differs"] for ticket in tickets] == [["urgency"], [], [], []]
    assert tickets[0]["text"] == question.text
    assert tickets[0]["draft"] == {"routing": "PRODUCT", "urgency": "LOW", "review_reason": "", "note": question.notes}
    assert tickets[0]["agent"] == {"routing": "PRODUCT", "urgency": "NORMAL", "review_reason": "", "note": "Torn."}
    assert {ticket["text"] for ticket in tickets[1:3]} == {charge.text, hazard.text}
    assert tickets[3]["text"] == late.text


def test_approval_sheet_is_never_presented_as_blind(tmp_path):
    records = drafts(tmp_path, *ROWS)
    assert build_sheet(records, Split.VALIDATION)["basis"] == "blind"
    assert build_approval_sheet(records, Split.VALIDATION, agent_labels(records))["basis"] == "model_proposals_shown"


@pytest.mark.parametrize("problem", ["missing", "unknown"])
def test_approval_sheet_needs_exactly_one_agent_label_per_ticket(tmp_path, problem):
    records = drafts(tmp_path, *ROWS)
    labels = agent_labels(records)
    label = labels.pop(records[0].content_sha256)
    if problem == "unknown":
        labels["f" * 64] = label
    with pytest.raises(ValueError, match="agent labels do not match"):
        build_approval_sheet(records, Split.VALIDATION, labels)


def test_agent_labels_must_say_they_come_from_a_model(tmp_path):
    labels = agent_labels(drafts(tmp_path, *ROWS))
    assert load_agent_labels(write_agent_labels(tmp_path / "ok.json", labels), Split.VALIDATION) == labels
    with pytest.raises(ValueError):
        load_agent_labels(write_agent_labels(tmp_path / "human.json", labels, label_source="human"), Split.VALIDATION)
    with pytest.raises(ValueError):
        load_agent_labels(write_agent_labels(tmp_path / "split.json", labels, split="train"), Split.VALIDATION)


def test_command_with_agent_labels_reports_disagreements(tmp_path, capsys):
    records = drafts(tmp_path, *ROWS)
    candidates, output = tmp_path / "candidates.json", tmp_path / "approve.html"
    write_candidates(records, candidates)
    path = write_agent_labels(
        tmp_path / "agent.json", agent_labels(records, **{records[1].scenario_id: {"routing": "OTHER", "urgency": "LOW"}}))
    main(["--candidates", str(candidates), "--split", "validation", "--agent-labels", str(path), "--output", str(output)])
    assert embedded_sheet(output.read_text(encoding="utf-8"))["basis"] == "model_proposals_shown"
    assert "differ=1 routing=1 urgency=1 review_reason=0" in capsys.readouterr().out
