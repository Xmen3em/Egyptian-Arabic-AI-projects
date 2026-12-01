from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from egy_ticket_serving.prompts import build_prompt_messages
from egy_ticket_serving.server.app import create_app

from egy_ticket_serving.contracts.api import AdmissionError, TriageRequest
from egy_ticket_serving.runtime import load_runtime_config, measure_prompt_lengths
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_worker import WorkerModel, WorkerTokenizer, request


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_is_the_source_of_caps_and_candidate():
    config = load_runtime_config(ROOT / "configs/runtime-v1.yaml")
    assert (config.max_prompt_tokens, config.max_output_tokens, config.max_input_characters) == (768, 24, 500)
    assert config.prompt_candidate == "zero_shot"
    assert config.constrained_decoding is True


def test_request_schema_defers_input_and_output_caps_to_runtime():
    request = TriageRequest(text="x" * 501, task="routing", max_output_tokens=65)
    assert len(request.text) == 501
    assert request.max_output_tokens == 65


def test_runtime_rejects_output_budget_and_characters_before_tokenization():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), max_input_characters=10, max_output_tokens=64)
    stream.tokenizer = pytest.fail
    with pytest.raises(AdmissionError, match="10 characters") as exc:
        stream.submit(request(text="eleven chars"))
    assert exc.value.code == "invalid_request"
    stream.close()


def test_prompt_builder_defers_character_validation_to_runtime():
    messages = build_prompt_messages(SimpleNamespace(text="x" * 501), "routing", (), False)
    assert messages[-1]["content"] == "x" * 501


def test_runtime_rejects_output_budget_before_worker_execution():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), max_output_tokens=4)
    with pytest.raises(AdmissionError, match="exceeds 4") as exc:
        stream.submit(request(max_output_tokens=65))
    assert exc.value.code == "invalid_request"
    stream.close()


def test_measures_real_maximum_few_shot_rendered_length():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen2.5-0.5B-Instruct", revision="7ae557604adf67be50417f59c2c2f167def9a775",
        local_files_only=True, trust_remote_code=False,
    )
    lengths = measure_prompt_lengths(tokenizer, ROOT / "data/development-v1.draft.json")
    assert lengths["maximum_ticket_characters"] == 500
    assert lengths["few_shot"]["routing"] <= 768
    assert lengths["few_shot"]["urgency"] <= 768
    assert lengths["few_shot"]["routing"] > lengths["zero_shot"]["routing"]


def test_completion_and_versions_identify_prompt_parser_policy_and_environment():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer())
    with TestClient(create_app(stream, ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml")) as client:
        versions = client.get("/v1/versions").json()
        assert versions["prompt_candidate"] == "zero_shot"
        assert versions["max_prompt_tokens"] == 768 and versions["max_output_tokens"] == 24
        for field in ("routing_system_sha256", "urgency_system_sha256", "parser_version", "policy_version", "attn_implementation", "torch_num_threads", "torch_version", "transformers_version"):
            assert versions[field]
        response = client.post("/v1/triage:stream", json={"request_id": "identity", "text": "ticket", "task": "routing", "max_output_tokens": 4})
    completed = [line for line in response.text.splitlines() if line.startswith("data: ")][-1]
    import json
    event = json.loads(completed[6:])
    assert event["prompt_candidate"] == "zero_shot"
    assert event["prompt_sha256"] == versions["routing_system_sha256"]
    assert event["parser_version"] == "review-reason-v2" and event["policy_version"] == "1.0.0"


def test_runtime_loads_exact_pinned_reviewed_train_demonstrations():
    from egy_ticket_serving.runtime import load_demonstrations
    selected = load_demonstrations(
        ROOT / "data/development-v1.draft.json", ROOT / "configs",
        ROOT / "artifacts/public/development-manifest-v1.json",
    )
    assert [record.scenario_id for record in selected] == [f"dev_train_{i:03d}" for i in range(1, 5)]
    assert all(record.split.value == "train" and record.reviewer_status.value == "reviewed" for record in selected)


def test_package_runtime_does_not_import_evaluation():
    import subprocess
    import sys
    code = "import sys; sys.path.insert(0, 'src'); import egy_ticket_serving.runtime, egy_ticket_serving.prompts, egy_ticket_serving.server.worker, egy_ticket_serving.server.app; assert 'evaluation' not in sys.modules"
    subprocess.run([sys.executable, "-I", "-c", code], cwd=ROOT, check=True)
