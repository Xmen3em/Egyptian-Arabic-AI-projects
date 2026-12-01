import asyncio
from pathlib import Path

import anyio
import pytest

from egy_ticket_serving.server.app import create_app
from tests.test_worker import BlockingWorkerModel, request, worker


@pytest.mark.anyio
async def test_disconnect_requests_cancellation_before_next_token():
    stream = worker(BlockingWorkerModel())
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/triage:stream",
        "raw_path": b"/v1/triage:stream", "query_string": b"",
        "headers": [(b"host", b"test"), (b"content-type", b"application/json")],
        "client": ("test", 123), "server": ("test", 80),
    }
    import json
    body = json.dumps({
        "request_id": "disconnect", "text": "synthetic ticket", "task": "routing",
        "adapter_id": "base", "max_output_tokens": 4, "policy_version": "1.0.0",
    }).encode()
    sent_request = False
    disconnected = asyncio.Event()

    async def receive():
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnected.wait()
        return {"type": "http.disconnect"}

    sent = []
    first_prefill = asyncio.Event()

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and b"event: prefill_started" in message.get("body", b""):
            first_prefill.set()

    task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(first_prefill.wait(), timeout=5)
    await anyio.to_thread.run_sync(stream.model.started.wait, 5)
    assert stream.model.started.is_set()
    disconnected.set()
    await asyncio.wait_for(task, timeout=5)
    assert stream._requests["disconnect"].cancelled.is_set(), sent
    stream.model.release.set()
    stream.close()


@pytest.mark.anyio
async def test_immediate_disconnect_cancels_before_forward():
    stream = worker(BlockingWorkerModel())
    app = create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    body = b'{"request_id":"early","text":"synthetic ticket","task":"routing","adapter_id":"base","max_output_tokens":4,"policy_version":"1.0.0"}'
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    await app({
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": "/v1/triage:stream",
        "raw_path": b"/v1/triage:stream", "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }, receive, send)
    assert stream._requests["early"].cancelled.is_set()
    assert stream.model.calls == []
    stream.close()
