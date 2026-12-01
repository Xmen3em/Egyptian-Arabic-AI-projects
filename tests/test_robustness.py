import json
import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from egy_ticket_serving.contracts.api import AdmissionError, StreamEvent
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.app import BoundedRequestBody, create_app
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_worker import BlockingWorkerModel, WorkerModel, WorkerTokenizer, request


def robust_worker(model=None, **updates):
    settings = {
        "queue_capacity": 1, "event_queue_capacity": 1,
        "event_queue_timeout_seconds": 0.05, "deadline_seconds": 60.0,
        "heartbeat_seconds": 0.01,
    } | updates
    return GenerationWorker(model or WorkerModel(), WorkerTokenizer(), **settings)


def test_http_stream_passes_pending_heartbeat_comments_through():
    stream = robust_worker(BlockingWorkerModel())
    with TestClient(create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))) as client:
        stream.submit(request("active"))
        iterator = stream.events("active")
        assert next(iterator).event == "accepted"
        assert next(iterator).event == "prefill_started"
        with client.stream("POST", "/v1/triage:stream", json={
            "request_id": "heartbeat", "text": "ticket", "task": "routing", "max_output_tokens": 4,
        }) as response:
            chunks = []
            for chunk in response.iter_text():
                chunks.append(chunk)
                if ": heartbeat" in "".join(chunks):
                    break
            assert ": heartbeat\n\n" in "".join(chunks)
        stream.cancel("heartbeat")
        stream.model.release.set()
    stream.close()



def test_pending_cancellation_frees_capacity_for_replacement():
    stream = robust_worker(BlockingWorkerModel(), queue_capacity=1)
    stream.submit(request("active"))
    iterator = stream.events("active")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=2)
    stream.submit(request("pending"))
    stream.cancel("pending")
    stream.submit(request("replacement"))
    assert stream.queue_depth == 1
    stream.model.release.set()
    assert list(stream.events("replacement"))[-1].event == "completed"
    stream.close()
    assert stream._pending.unfinished_tasks == 0


def test_shutdown_wakes_worker_behind_full_pending_queue():
    stream = robust_worker(BlockingWorkerModel(), queue_capacity=1)
    stream.submit(request("active"))
    iterator = stream.events("active")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=2)
    stream.submit(request("pending"))
    assert stream.queue_depth == 1
    threading.Timer(0.1, stream.model.release.set).start()
    stream.close()
    assert not stream._thread.is_alive()
    assert stream._requests["pending"].response.event == "cancelled"


def test_terminal_direct_reader_is_reclaimed_and_id_can_be_reused():
    stream = robust_worker()
    stream.submit(request("direct"))
    assert list(stream.events("direct"))[-1].event == "completed"
    assert stream._requests["direct"].cleaned_at is not None
    stream.submit(request("direct"))
    assert list(stream.events("direct"))[-1].event == "completed"
    assert len(stream._requests) == 1
    stream.close()


def test_reused_pending_id_cannot_cancel_or_settle_its_replacement():
    stream = robust_worker(BlockingWorkerModel(), queue_capacity=2)
    stream.submit(request("active"))
    iterator = stream.events("active")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    stream.submit(request("same"))
    stream.cancel("same")
    assert list(stream.events("same"))[-1].event == "cancelled"
    stream.submit(request("same"))
    stream.model.release.set()
    assert list(stream.events("same"))[-1].event == "completed"
    stream.close()
    assert stream._pending.unfinished_tasks == 0


def test_runtime_is_authoritative_without_duplicate_positional_cap():
    runtime = load_runtime_config(Path("configs/runtime-v1.yaml")).model_copy(update={
        "max_output_tokens": 4, "constrained_decoding": False,
    })
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime=runtime)
    assert stream.max_output_tokens == 4
    with pytest.raises(AdmissionError, match="exceeds 4"):
        stream.submit(request(max_output_tokens=5))
    stream.close()


def test_constrained_startup_requires_canonical_candidate_plus_eos_budget():
    from egy_ticket_serving.config import get_settings
    MODEL_ID, MODEL_REVISION = get_settings().model.model_id, get_settings().model.revision
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True, trust_remote_code=False)
    runtime = load_runtime_config(Path("configs/runtime-v1.yaml")).model_copy(update={"max_output_tokens": 19})
    with pytest.raises(ValueError, match="20"):
        GenerationWorker(WorkerModel(), tokenizer, runtime=runtime)
    runtime = runtime.model_copy(update={"max_output_tokens": 20})
    stream = GenerationWorker(WorkerModel(), tokenizer, runtime=runtime)
    with pytest.raises(AdmissionError, match="20"):
        stream.submit(request(max_output_tokens=19))
    stream.close()


@pytest.mark.anyio
async def test_oversize_chunk_is_rejected_before_body_accumulation():
    called = False
    async def endpoint(scope, receive, send):
        nonlocal called
        called = True
    middleware = BoundedRequestBody(endpoint)
    sent = []
    async def send(message):
        sent.append(message)
    async def receive():
        return {"type": "http.request", "body": b"x" * 16384, "more_body": False}
    await middleware({
        "type": "http", "method": "POST", "headers": [],
    }, receive, send)
    assert not called
    assert sent[0]["status"] == 413


def test_unknown_admission_code_has_http_500_fallback():
    error = AdmissionError("future_failure", "unknown future failure")
    assert error.status_code == 500
    assert AdmissionError("queue_full", "full").status_code == 429
    assert AdmissionError("invalid_request", "bad").status_code == 422


def test_start_failure_leaves_no_request_queue_or_token_reservation():
    stream = robust_worker()
    def fail_start():
        raise AdmissionError("worker_stopped", "controlled start failure")
    stream.start = fail_start
    with pytest.raises(AdmissionError):
        stream.submit(request("rollback"))
    assert stream._requests == {}
    assert stream._pending.empty()
    assert stream.reserved_batch_tokens == 0


def test_slow_reader_cancels_and_preserves_terminal_error_without_blocking():
    stream = robust_worker()
    stream.submit(request("slow"))
    state = stream._requests["slow"]
    assert state.settled.wait(timeout=2)
    assert state.response.event == "error"
    assert state.response.error_code == "client_too_slow"
    events = list(stream.events("slow"))
    assert [event.event for event in events] == ["accepted", "error"]
    assert state.terminal
    stream.close()


def test_closing_full_event_queue_wakes_reader_and_never_blocks_producer():
    stream = robust_worker(BlockingWorkerModel())
    stream.submit(request("full"))
    state = stream._requests["full"]
    stream.events("full")
    assert state.data_events == 1
    errors = []
    def produce_prefill():
        try:
            stream._offer(state, StreamEvent(event="prefill_started", request_id="full"))
        except Exception as exc:
            errors.append(exc)
    producer = threading.Thread(target=produce_prefill)
    producer.start()
    stream.close_stream("full")
    producer.join(timeout=1)
    assert not producer.is_alive()
    assert errors == []
    stream.model.release.set()
    assert state.settled.wait(timeout=2)
    assert state.response.event == "cancelled"
    stream.close()


def test_pending_stream_emits_only_heartbeats_until_prefill():
    stream = robust_worker(BlockingWorkerModel(), heartbeat_seconds=0.01)
    stream.submit(request("active"))
    iterator = stream.events("active")
    assert next(iterator).event == "accepted"
    stream.submit(request("queued"))
    queued = stream.events("queued")
    assert next(queued).event == "accepted"
    assert next(queued) == ": heartbeat\n\n"
    assert next(queued) == ": heartbeat\n\n"
    stream.cancel("queued")
    terminal = [event for event in queued if not isinstance(event, str)]
    assert terminal[-1].event == "cancelled"
    stream.model.release.set()
    stream.close()


def test_queued_request_expires_before_model_forward():
    stream = robust_worker(BlockingWorkerModel(), deadline_seconds=0.05)
    stream.submit(request("active"))
    iterator = stream.events("active")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    stream.submit(request("late"))
    assert [event.event for event in stream.events("late") if not isinstance(event, str)][-1] == "error"
    assert stream._requests["late"].response.error_code == "deadline_exceeded"
    stream.model.release.set()
    stream.close()


def test_cancellation_immediately_before_prefill_avoids_model_forward():
    stream = robust_worker(BlockingWorkerModel())
    stream.submit(request("before_prefill"))
    stream.cancel("before_prefill")
    events = [event for event in stream.events("before_prefill") if not isinstance(event, str)]
    assert events[-1].event == "cancelled"
    assert stream.model.calls == []
    stream.close()


def test_cancellation_during_blocked_prefill_avoids_further_forwards():
    stream = robust_worker(BlockingWorkerModel())
    stream.submit(request("cancel_prefill"))
    iterator = stream.events("cancel_prefill")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=2)
    stream.cancel("cancel_prefill")
    stream.model.release.set()
    assert next(iterator).event == "cancelled"
    assert len(stream.model.calls) == 1
    stream.close()


def test_between_forward_deadline_returns_error_not_valid_completion():
    stream = robust_worker(BlockingWorkerModel(), deadline_seconds=0.05)
    stream.submit(request("between"))
    iterator = stream.events("between")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=2)
    time.sleep(0.1)
    stream.model.release.set()
    terminal = [event for event in iterator if not isinstance(event, str)][-1]
    assert terminal.event == "error"
    assert terminal.error_code == "deadline_exceeded"
    assert terminal.valid_json is None
    stream.close()


def test_deadline_wins_over_late_completion():
    stream = robust_worker(BlockingWorkerModel(), deadline_seconds=0.05)
    stream.submit(request("deadline_first"))
    iterator = stream.events("deadline_first")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=2)
    time.sleep(0.1)
    stream.model.release.set()
    events = [event for event in iterator if not isinstance(event, str)]
    assert events[-1].event == "error"
    assert events[-1].error_code == "deadline_exceeded"
    stream.close()


def test_cancel_endpoint_has_uniform_unknown_request_envelope():
    stream = robust_worker()
    with TestClient(create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))) as client:
        response = client.post("/v1/requests/not-found:cancel")
        assert response.status_code == 404
        assert response.json() == {"error": {"code": "unknown_request", "message": "unknown or terminal request"}}
    stream.close()


def test_missing_prompt_config_names_the_explicit_path():
    stream = robust_worker()
    with pytest.raises(FileNotFoundError, match="missing-prompts.yaml"):
        create_app(stream, Path("configs/runtime-v1.yaml"), Path("missing-prompts.yaml"))
    stream.close()


def test_terminal_log_has_required_fields_and_no_ticket_text(caplog):
    stream = robust_worker()
    with caplog.at_level(logging.INFO, logger="egy_ticket_serving.server.worker"):
        stream.submit(request("log_case", text="sensitive synthetic ticket"))
        assert list(stream.events("log_case"))[-1].event == "completed"
    record = next(record for record in caplog.records if record.message == "request_terminal")
    fields = record.request_fields
    assert fields["request_id"] == "log_case"
    assert fields["task"] == "routing"
    assert fields["stop_reason"] == "eos"
    for name in ("prompt_candidate", "queue_seconds", "prefill_seconds", "decode_seconds", "generated_tokens", "stop_reason", "error_code"):
        assert name in fields
    assert "sensitive synthetic ticket" not in caplog.text
    stream.close()


def test_explicit_config_paths_are_required_and_missing_paths_name_the_file():
    stream = robust_worker()
    with pytest.raises(TypeError):
        create_app(stream)
    with pytest.raises(FileNotFoundError, match="missing-runtime.yaml"):
        create_app(stream, Path("missing-runtime.yaml"), Path("missing-prompts.yaml"))
    stream.close()


def test_body_limit_is_8192_bytes_before_json_validation():
    stream = robust_worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        accepted = client.post("/v1/triage:stream", content=b" " * 8192)
        rejected = client.post("/v1/triage:stream", content=b" " * 8193)
        assert accepted.status_code == 422
        assert rejected.status_code == 413
        assert rejected.json()["error"]["code"] == "payload_too_large"
    stream.close()


@pytest.mark.anyio
async def test_chunked_body_limit_rejects_before_endpoint_validation():
    stream = robust_worker()
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    messages = [
        {"type": "http.request", "body": b"x" * 4096, "more_body": True},
        {"type": "http.request", "body": b"x" * 4096, "more_body": True},
        {"type": "http.request", "body": b"x", "more_body": False},
    ]
    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}
    sent = []
    async def send(message):
        sent.append(message)
    await app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/triage:stream", "raw_path": b"/v1/triage:stream",
        "query_string": b"", "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
    }, receive, send)
    response = json.loads(b"".join(message.get("body", b"") for message in sent))
    assert sent[0]["status"] == 413
    assert response["error"]["code"] == "payload_too_large"
    stream.close()
