from pathlib import Path

import pytest
import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from evaluation.run_prompt_baselines import build_prompt_messages, load_prompt_config, select_demonstrations, validate_prompt_identity
from evaluation.smoke import ROUTING_SYSTEM, URGENCY_SYSTEM


ROOT = Path(__file__).resolve().parents[1]


def records():
    return load_records(ROOT / "data" / "development-v1.draft.json")


def test_prompt_config_freezes_exactly_two_candidates_and_train_allowlist():
    config = load_prompt_config(ROOT / "configs" / "prompts-v1.yaml")
    assert [candidate.name for candidate in config.candidates] == ["zero_shot", "few_shot"]
    assert config.do_sample is False
    assert config.eos_token_id == [151645, 151643]
    assert config.demonstration_ids == [f"dev_train_{index:03d}" for index in range(1, 5)]
    assert len(config.routing_system_sha256) == 64 and len(config.urgency_system_sha256) == 64


def test_zero_and_few_shot_preserve_p0_system_prompt():
    config = load_prompt_config(ROOT / "configs" / "prompts-v1.yaml")
    record = eligible_records(records(), Split.VALIDATION)[0]
    demonstrations = select_demonstrations(records(), config.demonstration_ids)
    zero = build_prompt_messages(record, "routing", demonstrations, use_demonstrations=False)
    few = build_prompt_messages(record, "routing", demonstrations, use_demonstrations=True)
    assert zero[0] == {"role": "system", "content": ROUTING_SYSTEM}
    assert few[0] == zero[0]
    assert zero[1]["content"] == record.text
    assert record.text in few[1]["content"]
    assert demonstrations[0].text in few[1]["content"]
    assert zero[1]["content"] not in few[1]["content"][:-len(record.text)]
    urgency = build_prompt_messages(record, "urgency", demonstrations, use_demonstrations=False)
    assert urgency[0] == {"role": "system", "content": URGENCY_SYSTEM}


def test_demonstrations_are_stable_reviewed_train_only():
    config = load_prompt_config(ROOT / "configs" / "prompts-v1.yaml")
    selected = select_demonstrations(records(), config.demonstration_ids)
    assert [record.scenario_id for record in selected] == config.demonstration_ids
    assert all(record.split is Split.TRAIN and record.reviewer_status == "reviewed" for record in selected)
    with pytest.raises(ValueError, match="train"):
        select_demonstrations(records(), ["dev_validation_001", "dev_train_002", "dev_train_003", "dev_train_004"])
    with pytest.raises(ValueError, match="reviewed"):
        changed = [record.model_copy(update={"reviewer_status": "draft", "reviewer_id": None}) if record.scenario_id == "dev_train_001" else record for record in records()]
        select_demonstrations(changed, config.demonstration_ids)
def test_changed_system_prompt_identity_is_rejected(tmp_path):
    config_path = ROOT / "configs" / "prompts-v1.yaml"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["routing_system_sha256"] = "0" * 64
    changed_path = tmp_path / "changed-prompts.yaml"
    changed_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="routing_system_sha256"):
        validate_prompt_identity(load_prompt_config(changed_path))
