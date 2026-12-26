"""The clf-v1 container: what goes into it, how it listens, and how a running copy is checked."""

import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.server import app as app_module
from egy_ticket_serving.server.app import create_app, load_runtime_worker, main
from evaluation.check_deployment import RUN_OPTIONS, check_answers, validation_records


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "configs" / "runtime-v2.yaml"


def locked_versions(name):
    return dict(re.findall(r"^([a-z0-9._-]+)==(\S+)", (ROOT / name).read_text(encoding="utf-8"), flags=re.M))


@pytest.fixture
def client():
    with TestClient(create_app(load_runtime_worker(RUNTIME), RUNTIME)) as test_client:
        yield test_client


@pytest.mark.parametrize(("arguments", "host"), [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")])
def test_server_listens_only_on_this_computer_unless_told_otherwise(monkeypatch, arguments, host):
    listening = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: listening.update(options))
    main(arguments)
    assert listening["host"] == host


def test_readiness_fails_once_the_classifier_worker_has_stopped(client):
    assert client.get("/readyz").status_code == 200
    client.app.state.worker.close()
    response = client.get("/readyz")
    assert (response.status_code, response.json()["ready"]) == (503, False)


def test_container_installs_the_same_package_versions_the_tests_ran_with():
    server, tested = locked_versions("requirements-server.lock"), locked_versions("requirements-dev.lock")
    assert {"fastapi", "uvicorn", "pydantic", "pyyaml"} <= server.keys()
    assert server == {name: tested.get(name) for name in server}


def test_build_context_is_an_allow_list_with_the_pinned_files_and_no_ticket_data():
    rules = [line for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    assert rules[0] == "*"
    allowed = {rule[1:] for rule in rules if rule.startswith("!")}
    pinned = {json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))[key]
              for name, key in (("clf-v1-manifest.json", "model_file"), ("review-rule-v1-manifest.json", "rule_file"))}
    assert allowed == {"requirements-server.lock", "src", "configs"} | pinned


def test_deployment_check_accepts_a_server_that_repeats_every_published_answer(client):
    report = check_answers(client, validation_records())
    assert (report["requests"], report["matching"], report["mismatches"]) == (298, 298, [])
    assert report["model_sha256_matches"] is report["rule_sha256_matches"] is True


def test_deployment_check_names_each_wrong_answer_without_its_text(client, monkeypatch):
    monkeypatch.setattr(client.app.state.worker.classifier, "predict", lambda text, task: "OTHER" if task == "routing" else "LOW")
    records = validation_records()[:5]
    report = check_answers(client, records)
    assert report["requests"] == 10
    assert report["matching"] + len(report["mismatches"]) == 10
    assert report["mismatches"]
    assert {mismatch["scenario_id"] for mismatch in report["mismatches"]} <= {record.scenario_id for record in records}
    assert not any(record.text in json.dumps(report, ensure_ascii=False) for record in records)


def test_guide_starts_the_container_with_the_options_that_were_checked():
    guide = (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")
    for option in RUN_OPTIONS:
        assert option in guide


def test_guide_links_resolve():
    for link in re.findall(r"\[[^]]+\]\(([^)]+)\)", (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")):
        if "://" not in link and not link.startswith("#"):
            assert (ROOT / "docs" / link.split("#")[0]).exists(), link
