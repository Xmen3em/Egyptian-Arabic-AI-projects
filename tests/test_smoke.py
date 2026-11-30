import json
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from evaluation.smoke import (
    SmokeCase,
    preflight_smoke,
    parse_routing,
    parse_urgency,
    render_prompt,
    run_smoke,
)


PROMPTS = Path(__file__).resolve().parents[1] / "evaluation" / "smoke_prompts.json"


class StubTokenizer:
    chat_template = "stub-template"

    def __init__(self, decoded=None):
        self.messages = None
        self.decoded = decoded or {10: "ignored", 11: "", 12: '{"route":"BILLING","needs_review":false,"review_reason":""}'}

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.messages = messages
        assert tokenize is False
        assert add_generation_prompt is True
        return "rendered-chat-prompt"

    def __call__(self, text, return_tensors, add_special_tokens=False, truncation=False):
        assert text == "rendered-chat-prompt"
        assert return_tensors == "pt"
        assert add_special_tokens is False
        assert truncation is False
        return {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]])}

    def decode(self, token_ids, skip_special_tokens=True):
        return "".join(self.decoded.get(int(token_id), "") for token_id in token_ids)


class StubModel:
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.kwargs = []

    def generate(self, **kwargs):
        self.kwargs.append(kwargs)
        output = self.outputs.__next__()
        if isinstance(output, BaseException):
            raise output
        return output


def cases():
    return [SmokeCase(id="smoke_routing_01", task="routing", text="ticket")]


def config():
    return {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "a" * 40,
        "seed": 42,
        "dtype": "float32",
        "device": "cpu",
        "do_sample": False,
        "eos_token_id": [151645, 151643],
        "max_new_tokens": 64,
        "max_input_characters": 500,
        "max_prompt_tokens": 256,
        "environment_sha256": "e" * 64,
        "model_manifest_sha256": "m" * 64,
        "smoke_prompts_sha256": "p" * 64,
        "smoke_config_sha256": "c" * 64,
    }


def test_changed_model_revision_fails_preflight(tmp_path):
    manifest = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "b" * 40,
        "dtype": "float32", "device": "cpu", "do_sample": False,
        "eos_token_id": [151645, 151643], "trust_remote_code": False,
        "file_sha256": {name: "a" * 64 for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")},
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        preflight_smoke(config(), manifest_path)
    manifest["revision"] = config()["revision"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert preflight_smoke(config(), manifest_path)["revision"] == config()["revision"]


def test_non_sha_revision_fails_preflight(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "z" * 40,
        "dtype": "float32", "device": "cpu", "do_sample": False,
        "eos_token_id": [151645, 151643], "trust_remote_code": False,
        "file_sha256": {name: "a" * 64 for name in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors")},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="revision"):
        preflight_smoke(config() | {"revision": "z" * 40}, manifest_path)


def test_missing_template_fails_before_generation():
    tokenizer = StubTokenizer()
    tokenizer.chat_template = None
    with pytest.raises(ValueError, match="chat template"):
        render_prompt(tokenizer, "routing", "ticket")


def test_twenty_smoke_cases_have_explicit_tasks():
    rows = json.loads(PROMPTS.read_text(encoding="utf-8"))
    smoke_cases = [SmokeCase.model_validate(row) for row in rows]
    assert len(smoke_cases) == 20
    assert len({case.id for case in smoke_cases}) == 20
    assert {case.task for case in smoke_cases} == {"routing", "urgency"}


def test_strict_json_parsers():
    assert parse_routing('{"route":"BILLING","needs_review":false,"review_reason":""}') == {
        "route": "BILLING", "needs_review": False, "review_reason": ""
    }
    assert parse_urgency('{"urgency":"HIGH","needs_review":false,"review_reason":""}')["urgency"] == "HIGH"
    for text in (
        'BILLING',
        '{"route":"BILLING","needs_review":false,"review_reason":"","extra":1}',
        '{"route":"UNKNOWN","needs_review":false,"review_reason":""}',
        '{"route":"BILLING","needs_review":false}',
    ):
        with pytest.raises((ValueError, ValidationError)):
            parse_routing(text)
    with pytest.raises((ValueError, ValidationError)):
        parse_urgency('{"urgency":"URGENT","needs_review":false,"review_reason":""}')


def test_prompt_uses_distinct_task_policy_and_ticket():
    tokenizer = StubTokenizer()
    prompt = render_prompt(tokenizer, "routing", "ticket")
    assert prompt == "rendered-chat-prompt"
    assert tokenizer.messages[1] == {"role": "user", "content": "ticket"}
    assert "BILLING" in tokenizer.messages[0]["content"]
    assert "urgency" not in tokenizer.messages[0]["content"]
    render_prompt(tokenizer, "urgency", "ticket")
    assert "HIGH" in tokenizer.messages[0]["content"]
    assert "route" not in tokenizer.messages[0]["content"]


def test_smoke_forces_greedy_eos_and_records_actual_tokens():
    model = StubModel([torch.tensor([[1, 2, 12, 11]])])
    tokenizer = StubTokenizer()
    [record] = run_smoke(model, tokenizer, cases(), config())
    assert model.kwargs[0]["do_sample"] is False
    assert model.kwargs[0]["temperature"] is None
    assert model.kwargs[0]["top_p"] is None
    assert model.kwargs[0]["top_k"] is None
    assert model.kwargs[0]["repetition_penalty"] == 1.0
    assert model.kwargs[0]["eos_token_id"] == [151645, 151643]
    assert model.kwargs[0]["max_new_tokens"] == 64
    assert record["new_tokens"] == 2
    assert record["parsed"]["route"] == "BILLING"
    assert record["model_revision"] == "a" * 40
    assert record["seed"] == 42
    assert record["error"] is None


def test_output_rejects_uncontrolled_review_reason_and_inconsistent_flag():
    with pytest.raises((ValueError, ValidationError)):
        parse_routing('{"route":"BILLING","needs_review":false,"review_reason":"order history"}')
    with pytest.raises((ValueError, ValidationError)):
        parse_urgency('{"urgency":"HIGH","needs_review":true,"review_reason":""}')
    assert parse_urgency('{"urgency":"HIGH","needs_review":true,"review_reason":"safety_hazard"}')["needs_review"] is True


def test_completed_records_flush_before_cancellation(tmp_path):
    output = tmp_path / "partial.jsonl"
    model = StubModel([torch.tensor([[1, 2, 12, 11]]), KeyboardInterrupt()])
    two_cases = [SmokeCase(id="smoke_01", task="routing", text="one"), SmokeCase(id="smoke_02", task="routing", text="two")]
    with pytest.raises(KeyboardInterrupt):
        run_smoke(model, StubTokenizer(), two_cases, config(), output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["id"] == "smoke_01"
    assert rows[0]["parser_version"] == "review-reason-v2"
    assert "environment_sha256" in rows[0]


def test_eos_on_first_step_is_an_invalid_empty_response_not_a_crash():
    model = StubModel([torch.tensor([[1, 2, 11]])])
    [record] = run_smoke(model, StubTokenizer(), cases(), config())
    assert record["new_tokens"] == 1
    assert record["raw_text"] == ""
    assert record["parsed"] is None
    assert "json" in record["error"].lower()


def test_output_cap_is_forwarded_and_actual_length_is_not_cap():
    model = StubModel([torch.tensor([[1, 2, 10, 10]])])
    [record] = run_smoke(model, StubTokenizer(), cases(), config() | {"max_new_tokens": 2})
    assert model.kwargs[0]["max_new_tokens"] == 2
    assert record["new_tokens"] == 2


def test_generation_error_is_recorded_per_prompt():
    model = StubModel([RuntimeError("model failed")])
    [record] = run_smoke(model, StubTokenizer(), cases(), config())
    assert record["new_tokens"] is None
    assert record["parsed"] is None
    assert record["error"] == "RuntimeError: model failed"
    assert record["latency_seconds"] >= 0
