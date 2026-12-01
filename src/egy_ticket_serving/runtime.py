"""Explicit runtime loading and packaged prompt/demonstration identity."""

from hashlib import sha256
import json
from pathlib import Path
import re

import yaml

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import RuntimeConfig
from egy_ticket_serving.contracts.manifest import DatasetManifest
from egy_ticket_serving.datasets.manifest import load_records, validate_development
from egy_ticket_serving.prompts import build_prompt_messages


def read_yaml(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"required configuration not found: {path}") from None
    value = yaml.safe_load(text)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return value


def load_runtime_config(path: Path) -> RuntimeConfig:
    return RuntimeConfig.model_validate(read_yaml(path))


def preflight_model(config: dict, manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != config.get("model_id"):
        raise ValueError("model_id does not match pinned manifest")
    revision = config.get("revision")
    if manifest.get("revision") != revision or not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision does not match complete pinned manifest")
    for field in ("dtype", "device", "do_sample", "eos_token_id"):
        if manifest.get(field) != config.get(field):
            raise ValueError(f"{field} does not match pinned manifest")
    if manifest.get("trust_remote_code") is not False:
        raise ValueError("remote model code must remain disabled")
    required = {"config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"}
    if not required.issubset(manifest.get("file_sha256", {})):
        raise ValueError("manifest is missing required model/tokenizer hashes")
    pinned = get_settings().model
    if config.get("do_sample") is not False or list(config.get("eos_token_id") or ()) != list(pinned.eos_token_ids):
        raise ValueError("smoke requires pinned greedy decoding and both Qwen EOS IDs")
    if config.get("dtype") != pinned.dtype or config.get("device") != pinned.device:
        raise ValueError("smoke requires FP32 CPU")
    return manifest


def verify_pinned_files(manifest: dict, config) -> dict[str, str]:
    from huggingface_hub import snapshot_download
    snapshot_path = snapshot_download(
        config.model_id, revision=config.revision, local_files_only=True,
        allow_patterns=list(manifest["file_sha256"]),
    )
    actual = {}
    for filename, expected_hash in manifest["file_sha256"].items():
        path = Path(snapshot_path) / filename
        actual[filename] = sha256(path.read_bytes()).hexdigest()
        if actual[filename] != expected_hash:
            raise ValueError(f"{filename} does not match pinned model manifest")
    return actual


def load_demonstrations(data_path: Path, config_dir: Path, manifest_path: Path):
    manifest = DatasetManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    records = load_records(data_path)
    errors = validate_development(
        records, manifest, data_path, config_dir / "development-splits-v1.json", config_dir / "sources-v1.yaml",
    )
    if errors:
        raise ValueError("reviewed demonstrations fail dataset manifest: " + "; ".join(errors))
    prompt_config = read_yaml(config_dir / "prompts-v1.yaml")
    expected_ids = [f"dev_train_{index:03d}" for index in range(1, 5)]
    if prompt_config["demonstration_ids"] != expected_ids:
        raise ValueError("few-shot demonstrations must be the four pinned reviewed train IDs")
    by_id = {record.scenario_id: record for record in records}
    selected = [by_id[scenario_id] for scenario_id in expected_ids]
    if any(record.split.value != "train" or record.reviewer_status.value != "reviewed" for record in selected):
        raise ValueError("few-shot demonstrations must be reviewed train records")
    return selected


def measure_prompt_lengths(tokenizer, data_path: Path) -> dict:
    from types import SimpleNamespace
    records = load_records(data_path)
    by_id = {record.scenario_id: record for record in records}
    demonstrations = [by_id[f"dev_train_{index:03d}"] for index in range(1, 5)]
    record = records[0]
    maximum_characters = get_settings().serving.max_input_characters
    maximum = SimpleNamespace(text="x" * maximum_characters)
    result = {"maximum_ticket_characters": maximum_characters, "representative_scenario_id": record.scenario_id}
    for name, sample, use_examples in (("few_shot", maximum, True), ("zero_shot", maximum, False), ("representative_few_shot", record, True)):
        result[name] = {}
        for task in ("routing", "urgency"):
            messages = build_prompt_messages(sample, task, demonstrations, use_examples)
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            result[name][task] = len(tokenizer(rendered, add_special_tokens=False)["input_ids"])
    return result
