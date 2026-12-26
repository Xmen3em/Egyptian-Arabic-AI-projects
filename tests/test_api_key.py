"""Every endpoint except the health checks needs the API key, and the server will not start without one."""

from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.server import app as app_module
from egy_ticket_serving.server.api_key import API_KEY_HEADER, API_KEY_VARIABLE
from egy_ticket_serving.server.app import create_app, load_runtime_worker, main

from tests.test_api import read_sse


RUNTIME = Path(__file__).resolve().parents[1] / "configs" / "runtime-v2.yaml"
KEY = "test-key-" + "0123456789abcdef" * 2
TICKET = {"text": "synthetic ticket", "task": "urgency"}
WRONG_KEYS = {
    "empty": b"", "first part of the key": KEY[:-1].encode(), "key with more after it": KEY.encode() + b"0",
    "other letter case": KEY.upper().encode(), "not ASCII": "مفتاح".encode(),
}


@pytest.fixture
def client():
    with TestClient(create_app(load_runtime_worker(RUNTIME), RUNTIME, api_key=KEY)) as test_client:
        yield test_client


def every_endpoint(client):
    """Each method and path the app serves, so an endpoint added later is covered without a new test."""
    return {(method, re.sub(r"{\w+}", "one", route.path)) for route in client.app.routes for method in route.methods}


@pytest.mark.parametrize("headers", [{}, *({API_KEY_HEADER: key} for key in WRONG_KEYS.values())], ids=["missing", *WRONG_KEYS])
def test_only_the_health_checks_answer_without_the_right_key(client, headers):
    endpoints = every_endpoint(client)
    assert {("POST", "/v1/triage:stream"), ("POST", "/v1/requests/one:cancel"), ("GET", "/v1/versions"), ("GET", "/openapi.json")} <= endpoints
    answered = {(method, path) for method, path in endpoints if client.request(method, path, headers=headers).status_code != 401}
    assert answered == {("GET", "/healthz"), ("GET", "/readyz")}


def test_refusal_uses_the_error_envelope_and_does_not_reveal_the_key(client):
    response = client.post("/v1/triage:stream", json=TICKET, headers={API_KEY_HEADER: "wrong"})
    assert response.json()["error"]["code"] == "invalid_api_key"
    assert API_KEY_HEADER in response.headers["www-authenticate"]
    assert KEY not in response.text + str(response.headers)


def test_right_key_reaches_every_endpoint(client):
    headers = {API_KEY_HEADER: KEY}
    assert read_sse(client.post("/v1/triage:stream", json=TICKET, headers=headers))[-1]["event"] == "completed"
    assert client.get("/v1/versions", headers=headers).json()["label_model"] == "clf-v1"
    assert client.post("/v1/requests/none:cancel", headers=headers).json()["error"]["code"] == "unknown_request"


def test_caller_without_the_key_is_refused_before_the_body_is_read(client):
    oversized = b"x" * 100_000
    assert client.post("/v1/triage:stream", content=oversized).status_code == 401
    assert client.post("/v1/triage:stream", content=oversized, headers={API_KEY_HEADER: KEY}).status_code == 413


def test_unknown_paths_and_near_misses_of_the_health_checks_need_the_key(client):
    for path in ("/nothing-here", "/healthz/", "/readyz/more", "/v1/../healthz/x"):
        assert client.get(path, follow_redirects=False).status_code == 401, path


def test_trailing_slash_is_not_redirected(client):
    # Behind Caddy the server sees plain HTTP, so a redirect would send the client, and its key, to an http:// address.
    response = client.get("/v1/versions/", headers={API_KEY_HEADER: KEY}, follow_redirects=False)
    assert (response.status_code, response.headers.get("location")) == (404, None)


@pytest.mark.parametrize("value", [None, "", "short", KEY + " ", "two words " + KEY, "مفتاح" * 10])
def test_server_does_not_start_without_a_usable_key(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(API_KEY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(API_KEY_VARIABLE, value)
    monkeypatch.setattr(app_module, "load_runtime_worker", lambda *args, **kwargs: pytest.fail("the model must not be loaded"))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("the server must not start"))
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert API_KEY_VARIABLE in str(stopped.value)
    assert not value or value not in str(stopped.value)


def test_server_that_starts_asks_for_the_key_from_the_environment(monkeypatch):
    statuses = []

    def serve(app, **options):
        with TestClient(app) as client:
            statuses.extend(client.get("/v1/versions", headers=headers).status_code for headers in ({}, {API_KEY_HEADER: KEY}))

    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    monkeypatch.setattr("uvicorn.run", serve)
    main([])
    assert statuses == [401, 200]
