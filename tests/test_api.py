import json

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.server.app import create_app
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
    app = create_app(stream)
    with TestClient(app) as client:
        response = client.post("/v1/triage:stream", json=PAYLOAD | {field: value})
        assert response.status_code == 422
    assert stream.model.calls == []


def test_health_readiness_versions_and_sse_contract():
    stream = worker()
    app = create_app(stream)
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"ready": True, "active_slots": 1}
        versions = client.get("/v1/versions").json()
        assert versions["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = read_sse(response)
        assert [event["event"] for event in events] == ["accepted", "prefill_started", "token", "completed"]
        assert events[-1]["data"]["valid_json"] is True


def test_cancel_endpoint_cancels_known_request_and_rejects_unknown():
    stream = worker()
    app = create_app(stream)
    with TestClient(app) as client:
        assert client.post("/v1/requests/missing:cancel").status_code == 404
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 200
        cancelled = client.post("/v1/requests/http_one:cancel")
        assert cancelled.status_code == 404


def test_duplicate_request_returns_409_before_forward():
    stream = worker(BlockingWorkerModel())
    app = create_app(stream)
    with TestClient(app) as client:
        stream.submit(request("http_one"))
        stream.model.started.wait(timeout=5)
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 409
        assert len(stream.model.calls) == 0
        stream.model.release.set()


def test_full_queue_returns_429_before_forward():
    stream = worker(BlockingWorkerModel(), capacity=1)
    app = create_app(stream)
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
            return {"input_ids": torch.ones((1, 257), dtype=torch.long), "attention_mask": torch.ones((1, 257), dtype=torch.long)}

    stream = worker()
    stream.tokenizer = LongTokenizer()
    app = create_app(stream)
    with TestClient(app) as client:
        response = client.post("/v1/triage:stream", json=PAYLOAD)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "prompt_too_long"
    assert stream.model.calls == []
