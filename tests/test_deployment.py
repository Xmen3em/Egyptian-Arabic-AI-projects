"""The clf-v1 container: what goes into it, how it listens, and how a running copy is checked."""

import json
from pathlib import Path
import re

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from egy_ticket_serving.server.api_key import API_KEY_HEADER, API_KEY_VARIABLE
from egy_ticket_serving.server.app import create_app, load_runtime_worker, main
from evaluation import check_deployment
from evaluation.check_deployment import RUN_OPTIONS, check_answers, check_refusals, validation_records


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "configs" / "runtime-v2.yaml"
KEY = "test-key-" + "0123456789abcdef" * 2


def compose_services():
    return yaml.safe_load((ROOT / "deploy" / "oracle" / "compose.yaml").read_text(encoding="utf-8"))["services"]


def locked_versions(name):
    return dict(re.findall(r"^([a-z0-9._-]+)==(\S+)", (ROOT / name).read_text(encoding="utf-8"), flags=re.M))


@pytest.fixture
def client():
    with TestClient(create_app(load_runtime_worker(RUNTIME), RUNTIME, api_key=KEY), headers={API_KEY_HEADER: KEY}) as test_client:
        yield test_client


@pytest.mark.parametrize(("arguments", "host"), [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")])
def test_server_listens_only_on_this_computer_unless_told_otherwise(monkeypatch, arguments, host):
    listening = {}
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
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


def test_deployment_check_sees_that_strangers_are_refused(client):
    with TestClient(client.app) as stranger:
        report = check_refusals(stranger)
    assert report["refused"] is True
    assert set(report["without_key"].values()) == set(report["wrong_key"].values()) == {401}


def test_deployment_check_notices_a_server_that_asks_for_no_key():
    with TestClient(create_app(load_runtime_worker(RUNTIME), RUNTIME)) as unprotected:
        assert check_refusals(unprotected)["refused"] is False


def test_deployment_check_never_sends_the_key_to_a_server_that_lets_strangers_in(monkeypatch):
    sent = []

    def unprotected_server(request):
        sent.append(request.headers.get(API_KEY_HEADER))
        return httpx.Response(200, json={"ready": True})

    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    connect = httpx.Client
    monkeypatch.setattr(check_deployment.httpx, "Client", lambda **options: connect(**options, transport=httpx.MockTransport(unprotected_server)))
    with pytest.raises(SystemExit, match="without the right key"):
        check_deployment.check_url("https://example.test")
    assert sent and KEY not in sent


def test_only_caddy_is_reachable_from_outside_and_only_on_the_web_ports():
    services = compose_services()
    assert {name: service["ports"] for name, service in services.items() if "ports" in service} == {"caddy": ["80:80", "443:443"]}
    assert not any("network_mode" in service for service in services.values())
    assert services["app"]["networks"] == ["inside"]


def test_compose_runs_the_server_with_the_options_that_were_checked():
    app = compose_services()["app"]
    stated = [
        *["--read-only"] * app["read_only"], f"--memory={app['mem_limit']}",
        *(f"--cap-drop={name}" for name in app["cap_drop"]), *(f"--security-opt={name}" for name in app["security_opt"]),
        *(f"--log-opt={name}={value}" for name, value in app["logging"]["options"].items()),
    ]
    assert sorted(stated) == sorted(RUN_OPTIONS)


def test_deployment_uses_the_names_the_server_uses():
    # Caddy writes request headers to its error log, so its filter has to name the real header.
    caddyfile = (ROOT / "deploy" / "oracle" / "Caddyfile").read_text(encoding="utf-8")
    assert f"request>headers>{API_KEY_HEADER.title()} delete" in caddyfile
    assert API_KEY_VARIABLE in compose_services()["app"]["environment"]
    guide = (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")
    assert API_KEY_VARIABLE in guide and API_KEY_HEADER in guide


def test_guide_links_resolve():
    for link in re.findall(r"\[[^]]+\]\(([^)]+)\)", (ROOT / "docs" / "deploy-oracle.md").read_text(encoding="utf-8")):
        if "://" not in link and not link.startswith("#"):
            assert (ROOT / "docs" / link.split("#")[0]).exists(), link
