"""The server labels tickets with frozen clf-v1, and can be switched back to the version 1 prompt."""

import json
from pathlib import Path
import subprocess
import sys

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server import app as app_module
from egy_ticket_serving.server.api_key import API_KEY_VARIABLE
from egy_ticket_serving.server.app import create_app, load_runtime_worker, main
from egy_ticket_serving.server.classifier_worker import ClassifierWorker

from tests.test_api import PAYLOAD, read_sse


ROOT = Path(__file__).resolve().parents[1]
CLASSIFIER_RUNTIME, PROMPT_RUNTIME = ROOT / "configs" / "runtime-v2.yaml", ROOT / "configs" / "runtime-v1.yaml"
PREDICTIONS = ROOT / "artifacts" / "public" / "classifier-validation-v1.jsonl"


@pytest.fixture
def client():
    worker = load_runtime_worker(CLASSIFIER_RUNTIME)
    with TestClient(create_app(worker, CLASSIFIER_RUNTIME)) as test_client:
        yield test_client


def ask(client, text, task, **changes):
    response = client.post("/v1/triage:stream", json={"text": text, "task": task} | changes)
    assert response.status_code == 200, response.text
    return read_sse(response)


def test_server_returns_the_offline_clf_v1_label_for_every_validation_ticket(client):
    offline = {(row["task"], row["scenario_id"]): row["predicted_label"]
               for row in map(json.loads, PREDICTIONS.read_text(encoding="utf-8").splitlines())}
    served = {}
    for record in eligible_records(load_records(ROOT / "data" / "development-v3.json"), Split.VALIDATION):
        for task, key in (("routing", "route"), ("urgency", "urgency")):
            served[task, record.scenario_id] = ask(client, record.text, task)[-1]["data"]["parsed"][key]
    assert len(served) == 298
    assert served == offline


def test_answer_says_which_model_labelled_it_and_whether_a_person_should_check(client):
    events = ask(client, "synthetic ticket", "routing", request_id="one")
    assert [event["event"] for event in events] == ["accepted", "completed"]
    answer = events[-1]["data"]
    assert answer["label_model"] == "clf-v1"
    assert answer["parsed"].keys() == {"route", "needs_review", "review_reason", "review_triggers"}
    assert isinstance(answer["parsed"]["needs_review"], bool)
    assert answer["parsed"]["review_reason"] is None
    assert json.loads(answer["raw_text"]) == answer["parsed"]
    assert "prompt_sha256" not in answer and "token_id" not in answer


def test_needs_review_is_always_true_or_false_and_the_same_for_both_tasks(client):
    values = set()
    for record in eligible_records(load_records(ROOT / "data" / "development-v3.json"), Split.TRAIN):
        routing, urgency = (ask(client, record.text, task)[-1]["data"]["parsed"] for task in ("routing", "urgency"))
        assert type(routing["needs_review"]) is bool
        assert routing["needs_review"] == bool(routing["review_triggers"])
        assert (routing["needs_review"], routing["review_triggers"]) == (urgency["needs_review"], urgency["review_triggers"])
        if urgency["urgency"] == "HIGH":
            assert "predicted_high" in urgency["review_triggers"]
        values.add(routing["needs_review"])
    assert values == {True, False}


def test_server_gives_the_published_review_decision_for_every_validation_ticket(client):
    path = ROOT / "artifacts/public/review-rule-validation-v1.jsonl"
    published = {row["scenario_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    validation = eligible_records(load_records(ROOT / "data" / "development-v3.json"), Split.VALIDATION)
    assert published.keys() == {record.scenario_id for record in validation}
    for record in validation:
        answer = ask(client, record.text, "routing")[-1]["data"]["parsed"]
        assert answer["needs_review"] is published[record.scenario_id]["needs_review"]
        assert answer["review_triggers"] == published[record.scenario_id]["review_triggers"]


def test_versions_and_readiness_identify_the_frozen_model(client):
    versions, manifest = client.get("/v1/versions").json(), json.loads((ROOT / "configs/clf-v1-manifest.json").read_text())
    assert versions["label_model"] == "clf-v1"
    assert versions["classifier"]["model_sha256"] == manifest["model_sha256"]
    assert versions["classifier"]["source"] == {"tag": "clf-v1", "commit": "a6b9901dbf1cd6dec5412097a222067b71d170ff"}
    rule = json.loads((ROOT / "configs/review-rule-v1-manifest.json").read_text())
    assert versions["human_review"]["name"] == "review-rule-v1"
    assert versions["human_review"]["rule_sha256"] == rule["rule_sha256"]
    assert client.get("/readyz").json()["ready"] is True


@pytest.mark.parametrize(("field", "value"), [
    ("text", "   "), ("text", "bad\x00ticket"), ("text", "x" * 501), ("task", "both"),
    ("adapter_id", "routing"), ("policy_version", "2.0.0"), ("max_output_tokens", 0), ("max_output_tokens", 65),
])
def test_invalid_requests_are_refused_as_before(client, field, value):
    assert client.post("/v1/triage:stream", json=PAYLOAD | {field: value}).status_code == 422


def test_request_ids_can_be_reused_after_an_answer_but_not_while_open():
    worker = load_runtime_worker(CLASSIFIER_RUNTIME)
    worker.start()
    request = app_module.TriageRequest(request_id="same", text="synthetic ticket", task="routing")
    assert worker.submit(request) == "same"
    with pytest.raises(app_module.AdmissionError, match="duplicate"):
        worker.submit(request)
    assert [event.event for event in worker.events("same")] == ["accepted", "completed"]
    assert worker.cancel("same") is False
    worker.close_stream("same")
    assert worker.submit(request) == "same"
    worker.close()
    with pytest.raises(app_module.AdmissionError, match="shutting down"):
        worker.submit(request)


def test_open_answers_are_bounded():
    worker = load_runtime_worker(CLASSIFIER_RUNTIME)
    worker.start()
    for number in range(worker.queue_capacity):
        worker.submit(app_module.TriageRequest(request_id=f"r{number}", text="synthetic ticket", task="routing"))
    with pytest.raises(app_module.AdmissionError) as refused:
        worker.submit(app_module.TriageRequest(request_id="extra", text="synthetic ticket", task="routing"))
    assert refused.value.code == "queue_full"
    worker.close()


def test_classifier_is_the_server_default_and_the_prompt_is_one_setting_away():
    assert load_runtime_config(CLASSIFIER_RUNTIME).label_model == "clf-v1"
    assert load_runtime_config(PROMPT_RUNTIME).label_model == "prompt-v1"
    assert app_module.SERVER_RUNTIME == CLASSIFIER_RUNTIME


def test_switch_to_the_prompt_loads_the_generation_worker(monkeypatch):
    built = []
    monkeypatch.setattr(app_module, "_load_prompt_worker", lambda *args, **kwargs: built.append(args[0].label_model) or "prompt worker")
    assert load_runtime_worker(CLASSIFIER_RUNTIME, runtime_overrides={"label_model": "prompt-v1"}) == "prompt worker"
    assert built == ["prompt-v1"]
    assert isinstance(load_runtime_worker(CLASSIFIER_RUNTIME), ClassifierWorker)


@pytest.mark.parametrize("damage, message", [
    (lambda path: path.unlink(), "classifier model file not found"),
    (lambda path: path.write_text("{}", encoding="utf-8"), "does not match its pinned SHA-256"),
])
def test_startup_stops_with_a_clear_message_when_the_model_file_is_missing_or_changed(tmp_path, monkeypatch, damage, message):
    model = tmp_path / "model.json"
    model.write_bytes((ROOT / "artifacts/public/clf-v1-model.json").read_bytes())
    manifest = json.loads((ROOT / "configs/clf-v1-manifest.json").read_text()) | {"model_file": str(model)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    damage(model)
    monkeypatch.setattr(app_module, "CLASSIFIER_MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setenv(API_KEY_VARIABLE, "0" * 32)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("the server must not start"))
    with pytest.raises(SystemExit) as stopped:
        main(["--port", "0"])
    assert message in str(stopped.value)


@pytest.mark.parametrize("damage, message", [
    (lambda path: path.unlink(), "review rule file not found"),
    (lambda path: path.write_text("{}", encoding="utf-8"), "review rule file does not match its pinned SHA-256"),
])
def test_startup_stops_when_the_review_rule_is_missing_or_changed(tmp_path, monkeypatch, damage, message):
    rule = tmp_path / "rule.json"
    rule.write_bytes((ROOT / "artifacts/public/review-rule-v1.json").read_bytes())
    manifest = json.loads((ROOT / "configs/review-rule-v1-manifest.json").read_text()) | {"rule_file": str(rule)}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    damage(rule)
    monkeypatch.setattr(app_module, "REVIEW_RULE_MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setenv(API_KEY_VARIABLE, "0" * 32)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: pytest.fail("the server must not start"))
    with pytest.raises(SystemExit) as stopped:
        main(["--port", "0"])
    assert message in str(stopped.value)


def test_classifier_server_never_imports_the_language_model_stack():
    code = (
        "import sys; from egy_ticket_serving.server.app import SERVER_RUNTIME, create_app, load_runtime_worker; "
        "create_app(load_runtime_worker(SERVER_RUNTIME), SERVER_RUNTIME); "
        "print(sorted({'torch', 'transformers', 'sklearn', 'numpy'} & set(sys.modules)))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"
