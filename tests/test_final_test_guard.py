"""Test tickets stay locked: gold loaders refuse them unless --final-test is given."""

import json
from pathlib import Path
import sys

import pytest

from egy_ticket_serving.contracts.dataset import CandidateRecord, Split
from egy_ticket_serving.datasets.manifest import dump_records, load_records
from evaluation import run_baselines, run_prompt_baselines, validate_dataset
from evaluation.draft_scenarios import read_source, write_candidates


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "development-v1.draft.json"


@pytest.fixture
def file_with_a_test_ticket(tmp_path):
    records = load_records(V1)
    records[-1] = records[-1].model_copy(update={"split": Split.TEST})
    path = tmp_path / "with-test.json"
    path.write_text(dump_records(records), encoding="utf-8", newline="\n")
    return path


def test_loader_refuses_test_tickets_without_showing_them(file_with_a_test_ticket):
    text = json.loads(file_with_a_test_ticket.read_text(encoding="utf-8"))[-1]["text"]
    with pytest.raises(ValueError, match="1 test ticket.*--final-test") as refused:
        load_records(file_with_a_test_ticket)
    assert text not in str(refused.value)


def test_loader_opens_test_tickets_only_when_asked(file_with_a_test_ticket):
    records = load_records(file_with_a_test_ticket, final_test=True)
    assert sum(record.split is Split.TEST for record in records) == 1


def test_human_review_can_still_load_test_candidates(tmp_path):
    source, output = tmp_path / "test.psv", tmp_path / "candidates.json"
    source.write_text(
        "route|urgency|reason|topic|tags|egyptian_arabic|msa|code_switch|arabizi|note\n"
        "PRODUCT|LOW||specification||الخلاط ده كام وات؟|كم تبلغ قدرة الخلاط؟|الـ blender ده كام watt؟|el khalat da kam watt?|Note.\n",
        encoding="utf-8")
    write_candidates(read_source(source, Split.TEST), output)
    assert len(load_records(output, CandidateRecord)) == 4


@pytest.mark.parametrize("runner", [run_baselines, run_prompt_baselines])
@pytest.mark.parametrize("flag, message", [
    ([], "--final-test"),
    (["--final-test"], "must not contain frozen-test records"),
])
def test_scoring_commands_refuse_test_tickets_and_write_nothing(
    runner, flag, message, file_with_a_test_ticket, tmp_path, monkeypatch
):
    output, predictions = tmp_path / "report.json", tmp_path / "predictions.jsonl"
    config = "baselines-v1.yaml" if runner is run_baselines else "prompts-v1.yaml"
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "runner", "--data", str(file_with_a_test_ticket), "--config", f"configs/{config}",
        "--manifest", "artifacts/public/development-manifest-v1.json",
        "--output", str(output), "--predictions", str(predictions), *flag])
    with pytest.raises(ValueError, match=message):
        runner.main()
    assert not output.exists() and not predictions.exists()


def test_validator_needs_the_flag_too(file_with_a_test_ticket, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["validate", str(file_with_a_test_ticket), "--incomplete"])
    with pytest.raises(ValueError, match="--final-test"):
        validate_dataset.main()
    monkeypatch.setattr(sys, "argv", ["validate", str(file_with_a_test_ticket), "--incomplete", "--final-test"])
    validate_dataset.main()
    assert "test=1" in capsys.readouterr().out
