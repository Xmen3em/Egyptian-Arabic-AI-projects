import getpass
import json
from pathlib import Path

import pytest
import yaml

from evaluation.environment import collect_environment, load_model_candidate
from types import SimpleNamespace

from evaluation.resolve_model import resolve_model_manifest
from huggingface_hub.errors import RemoteEntryNotFoundError


class FakeInfo:
    sha = "a" * 40


def fake_download(repo_id, filename, revision, repo_type="model", local_files_only=False):
    if filename == "chat_template.jinja":
        raise FileNotFoundError(filename)
    content = json.dumps({"filename": filename, "revision": revision}).encode()
    return {"content": content}


def test_manifest_resolves_full_revision_and_hashes(monkeypatch):
    monkeypatch.setattr("evaluation.resolve_model.HfApi.model_info", lambda self, repo_id, revision, files_metadata=False: FakeInfo())
    monkeypatch.setattr("evaluation.resolve_model._download_bytes", fake_download)
    manifest = resolve_model_manifest("Qwen/Qwen2.5-0.5B-Instruct")
    assert manifest["revision"] == "a" * 40
    assert manifest["revision"] != "main"
    assert manifest["trust_remote_code"] is False
    assert set(manifest["file_sha256"]) == {
        "config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json"
    }
    assert all(len(value) == 64 for value in manifest["file_sha256"].values())


def test_optional_template_may_be_embedded_in_tokenizer_config(monkeypatch):
    monkeypatch.setattr("evaluation.resolve_model.HfApi.model_info", lambda self, repo_id, revision, files_metadata=False: FakeInfo())

    def missing_template(repo_id, filename, revision, repo_type="model", local_files_only=False):
        if filename == "chat_template.jinja":
            raise RemoteEntryNotFoundError(
                "template not present", response=SimpleNamespace(headers={}, request=None)
            )
        return fake_download(repo_id, filename, revision)

    monkeypatch.setattr("evaluation.resolve_model._download_bytes", missing_template)
    manifest = resolve_model_manifest("Qwen/Qwen2.5-0.5B-Instruct")
    assert "chat_template.jinja" not in manifest["file_sha256"]


def test_missing_required_tokenizer_metadata_fails(monkeypatch):
    monkeypatch.setattr("evaluation.resolve_model.HfApi.model_info", lambda self, repo_id, revision, files_metadata=False: FakeInfo())
    def missing_tokenizer(repo_id, filename, revision, repo_type="model", local_files_only=False):
        if filename == "tokenizer_config.json":
            raise FileNotFoundError(filename)
        return fake_download(repo_id, filename, revision)

    monkeypatch.setattr("evaluation.resolve_model._download_bytes", missing_tokenizer)
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        resolve_model_manifest("Qwen/Qwen2.5-0.5B-Instruct")


def test_environment_does_not_expose_credentials_or_user_paths(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "must-never-appear")
    environment = collect_environment()
    serialized = json.dumps(environment)
    assert "HF_TOKEN" not in serialized
    assert "must-never-appear" not in serialized
    assert getpass.getuser() not in serialized
    assert str(Path.home()) not in serialized
    assert environment["device"] == "cpu"
    assert environment["dtype"] == "float32"


def test_candidate_requires_pinned_greedy_cpu_settings(tmp_path):
    valid = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "main",
        "dtype": "float32",
        "device": "cpu",
        "do_sample": False,
        "eos_token_id": [151645, 151643],
        "max_input_characters": 500,
        "max_new_tokens": 64,
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(valid), encoding="utf-8")
    assert load_model_candidate(path)["do_sample"] is False
    for update in ({"do_sample": True}, {"eos_token_id": [151643]}, {"device": "cuda"}, {"dtype": "bfloat16"}):
        path.write_text(yaml.safe_dump(valid | update), encoding="utf-8")
        with pytest.raises(ValueError):
            load_model_candidate(path)
