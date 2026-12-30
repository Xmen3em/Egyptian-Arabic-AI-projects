"""The command that counts which tickets get the safety reply."""

import json
from pathlib import Path

import pytest

from egy_ticket_serving.datasets.manifest import load_records
from evaluation import check_safety_reply as command


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    path = tmp_path_factory.mktemp("safety") / "report.json"
    command.main(["--output", str(path)])
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("split", ["train", "validation"])
def test_every_ticket_is_counted_once_and_danger_comes_from_the_reviewed_label(report, split):
    tickets = {record.scenario_id: record for record in load_records(ROOT / "data/development-v3.json") if record.split == split}
    danger = {key for key, record in tickets.items() if record.review_reason == "safety_hazard"}
    counted = report[split]
    assert (counted["danger"]["tickets"], counted["other"]["tickets"]) == (len(danger), len(tickets) - len(danger))
    assert set(counted["danger"]["missed"]) <= danger and not set(counted["other"]["false_alarms"]) & danger
    assert len(counted["danger"]["missed"]) == len(danger) - counted["danger"]["safety_reply_with_the_list"]
    assert len(counted["other"]["false_alarms"]) == counted["other"]["safety_reply_with_the_list"]
    assert sum(counted["warnings"].values()) == len(tickets)


def test_the_list_can_only_add_safety_replies(report):
    for split in ("train", "validation"):
        for group in ("danger", "other"):
            assert report[split][group]["safety_reply_by_sorting_alone"] <= report[split][group]["safety_reply_with_the_list"]


def test_an_existing_report_is_never_overwritten(tmp_path):
    existing = tmp_path / "report.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        command.main(["--output", str(existing)])
    assert refused.value.code == 2 and existing.read_text(encoding="utf-8") == "{}"


def test_the_published_report_is_about_the_list_in_use(report):
    # Changing a danger word needs a new report, so that no old number describes the new list.
    published = json.loads((ROOT / "artifacts/public/store-safety-validation-v2.json").read_text(encoding="utf-8"))
    assert published == report | {"list_changed_after_validation": True}
