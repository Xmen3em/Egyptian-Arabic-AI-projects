import json
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.server.app import create_app, load_runtime_worker
import egy_ticket_serving.server.app as app_module
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.worker import GenerationWorker
from evaluation.check_generation_parity import GenerationParityConfig

from tests.test_worker import BlockingWorkerModel, WorkerModel, WorkerTokenizer, request, worker


PAYLOAD = {
    "request_id": "http_one", "text": "synthetic ticket", "task": "routing",
    "adapter_id": "base", "max_output_tokens": 4, "policy_version": "1.0.0",
}


def read_sse(response):
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = block.splitlines()
        events.append({
            "event": lines[0].removeprefix("event: "),
            "data": json.loads(lines[1].removeprefix("data: ")),
        })
    return events


@pytest.mark.parametrize(("field", "value"), [
    ("text", "   "), ("text", "bad\x00ticket"), ("text", "x" * 501),
    ("task", "both"), ("task", None), ("adapter_id", "unknown"),
    ("adapter_id", "routing"), ("policy_version", "2.0.0"),
    ("max_output_tokens", 0), ("max_output_tokens", 65),
])
def test_invalid_requests_are_rejected_before_model_execution(field, value):
    stream = worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        response = client.post("/v1/triage:stream", json=PAYLOAD | {field: value})
        assert response.status_code == 422
    assert stream.model.calls == []


def test_health_readiness_versions_and_sse_contract():
    stream = worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        # Bare worker (no RuntimeConfig): reads WorkerDefaults, so it reports 1 row.
        assert client.get("/readyz").json() == {
            "ready": True, "max_batch_size": 1, "active_requests": 0, "queue_depth": 0,
            "max_batch_tokens": stream.max_batch_tokens, "configured_active_slots": 1,
        }
        versions = client.get("/v1/versions").json()
        assert versions["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = read_sse(response)
        assert [event["event"] for event in events] == ["accepted", "prefill_started", "token", "completed"]
        assert events[-1]["data"]["valid_json"] is True


def test_readiness_reports_the_shipped_production_batch_values():
    # Built the way production builds it: a RuntimeConfig from configs/runtime-v1.yaml.
    runtime = load_runtime_config(Path("configs/runtime-v1.yaml"))
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime)
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        payload = client.get("/readyz").json()
    stream.close()
    assert payload["max_batch_size"] == 8
    assert payload["max_batch_tokens"] == 2048
    assert payload["configured_active_slots"] == 1


def test_runtime_loader_verifies_weights_with_validated_config(monkeypatch):
    verified_config = None

    def verify_files(manifest, config):
        nonlocal verified_config
        verified_config = config
        assert config.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
        assert config.revision == "7ae557604adf67be50417f59c2c2f167def9a775"

    class LoadedModel:
        def eval(self):
            return self

        def to(self, device):
            assert device == "cpu"
            return self

    monkeypatch.setattr(app_module, "verify_pinned_files", verify_files)
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: LoadedModel())
    stream = load_runtime_worker(Path("configs/runtime-v1.yaml"))
    assert verified_config is not None
    assert verified_config.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert stream.max_prompt_tokens == 768


def test_omitted_http_request_id_is_consistent_across_every_event():
    stream = worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        response = client.post("/v1/triage:stream", json=PAYLOAD | {"request_id": None})
    assert response.status_code == 200
    events = read_sse(response)
    request_id = events[0]["data"]["request_id"]
    assert request_id
    assert all(event["data"]["request_id"] == request_id for event in events)


def test_cancel_endpoint_cancels_known_request_and_rejects_unknown():
    stream = worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        assert client.post("/v1/requests/missing:cancel").status_code == 404
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 200
        cancelled = client.post("/v1/requests/http_one:cancel")
        assert cancelled.status_code == 404


def test_duplicate_request_returns_409_before_forward():
    stream = worker(BlockingWorkerModel())
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        stream.submit(request("http_one"))
        stream.model.started.wait(timeout=5)
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 409
        assert len(stream.model.calls) == 0
        stream.model.release.set()


def test_full_queue_returns_429_before_forward():
    stream = worker(BlockingWorkerModel(), capacity=1)
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        stream.submit(request("pending_one"))
        assert stream.model.started.wait(timeout=5)
        stream.submit(request("pending_two"))
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "queue_full"
    assert stream.model.calls == []


def test_over_prompt_token_budget_is_rejected_before_forward():
    class LongTokenizer(WorkerTokenizer):
        def __call__(self, prompt, return_tensors, add_special_tokens, truncation):
            import torch
            return {"input_ids": torch.ones((1, 769), dtype=torch.long), "attention_mask": torch.ones((1, 769), dtype=torch.long)}

    stream = worker()
    stream.tokenizer = LongTokenizer()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "prompt_too_long"
    assert stream.model.calls == []
