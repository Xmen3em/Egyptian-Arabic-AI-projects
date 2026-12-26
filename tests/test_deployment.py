"""The clf-v1 container: what goes into it, how it listens, and how a running copy is checked."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Thread

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from egy_ticket_serving.server.api_key import API_KEY_HEADER, API_KEY_VARIABLE
from egy_ticket_serving.server.app import create_app, load_runtime_worker, main
from evaluation import check_deployment
from evaluation.check_deployment import check_answers, check_refusals, validation_records


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "configs" / "runtime-v2.yaml"
KEY = "test-key-" + "0123456789abcdef" * 2
GUIDES = ("deploy-oracle.md", "deploy-render.md")


def compose_services():
    return yaml.safe_load((ROOT / "deploy" / "oracle" / "compose.yaml").read_text(encoding="utf-8"))["services"]


def locked_versions(name):
    return dict(re.findall(r"^([a-z0-9._-]+)==(\S+)", (ROOT / name).read_text(encoding="utf-8"), flags=re.M))


@pytest.fixture
def client():
    with TestClient(create_app(load_runtime_worker(RUNTIME), RUNTIME, api_key=KEY), headers={API_KEY_HEADER: KEY}) as test_client:
        yield test_client


def listening(monkeypatch, arguments):
    options = {}
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    monkeypatch.setattr("uvicorn.run", lambda app, **given: options.update(given))
    main(arguments)
    return options


@pytest.mark.parametrize(("arguments", "host"), [([], "127.0.0.1"), (["--host", "0.0.0.0"], "0.0.0.0")])
def test_server_listens_only_on_this_computer_unless_told_otherwise(monkeypatch, arguments, host):
    assert listening(monkeypatch, arguments)["host"] == host


@pytest.mark.parametrize(("variable", "arguments", "port"), [
    ("", [], 8000), ("10000", [], 10000), ("10000", ["--port", "9000"], 9000),
])
def test_server_listens_on_the_port_its_host_asks_for(monkeypatch, variable, arguments, port):
    monkeypatch.setenv("PORT", variable)
    assert listening(monkeypatch, arguments)["port"] == port


@pytest.mark.parametrize(("status", "exit_code"), [(200, 0), (503, 1)])
def test_container_health_check_asks_the_port_the_server_listens_on(status, exit_code):
    class Ready(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status if self.path == "/readyz" else 404)
            self.end_headers()

        def log_message(self, *arguments):
            pass

    command = json.loads(re.search(r"^HEALTHCHECK .*?CMD (\[.*?\])$", (ROOT / "Dockerfile").read_text(encoding="utf-8"), flags=re.M | re.S)[1])
    with HTTPServer(("127.0.0.1", 0), Ready) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        checked = subprocess.run([sys.executable, *command[1:]], env=os.environ | {"PORT": str(server.server_port)}, timeout=20)
        server.shutdown()
    assert checked.returncode == exit_code


def test_image_build_never_reads_the_key():
    # Render hands every setting, the key included, to the build. A Dockerfile that names it could store it in the image.
    assert API_KEY_VARIABLE not in (ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_render_blueprint_is_one_free_service_that_asks_for_the_key():
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    assert blueprint.keys() == {"services"}
    [service] = blueprint["services"]
    assert (service["type"], service["runtime"], service["plan"]) == ("web", "docker", "free")
    assert service["healthCheckPath"] == "/readyz"
    assert service["envVars"] == [{"key": API_KEY_VARIABLE, "sync": False}]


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


def test_deployment_check_waits_for_a_sleeping_server_and_is_not_fooled_by_a_loading_page(monkeypatch):
    asleep = [httpx.ReadTimeout("still starting"), httpx.Response(200, html="<p>Starting</p>"), httpx.Response(200, json={"ready": True})]

    def waking_server(request):
        answer = asleep.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    connect = httpx.Client
    monkeypatch.setattr(check_deployment.httpx, "Client", lambda **options: connect(**options, transport=httpx.MockTransport(waking_server)))
    monkeypatch.setattr(check_deployment.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(check_deployment, "check_server", lambda base_url, key: {"checked": base_url})
    assert check_deployment.check_url("https://example.test")["checked"] == "https://example.test"
    assert asleep == []


def test_deployment_check_gives_up_on_a_server_that_never_wakes(monkeypatch):
    monkeypatch.setenv(API_KEY_VARIABLE, KEY)
    connect = httpx.Client
    monkeypatch.setattr(check_deployment.httpx, "Client", lambda **options: connect(**options, transport=httpx.MockTransport(lambda request: httpx.Response(502))))
    monkeypatch.setattr(check_deployment, "START_TIMEOUT_SECONDS", 0)
    with pytest.raises(SystemExit, match="does not say the server is ready"):
        check_deployment.check_url("https://example.test")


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
    assert sorted(stated) == sorted(check_deployment.HOSTS["oracle"].options)


def test_deployment_uses_the_names_the_server_uses():
    # Caddy writes request headers to its error log, so its filter has to name the real header.
    caddyfile = (ROOT / "deploy" / "oracle" / "Caddyfile").read_text(encoding="utf-8")
    assert f"request>headers>{API_KEY_HEADER.title()} delete" in caddyfile
    assert API_KEY_VARIABLE in compose_services()["app"]["environment"]


@pytest.mark.parametrize("name", GUIDES)
def test_guide_uses_the_names_the_server_uses_and_its_links_resolve(name):
    guide = (ROOT / "docs" / name).read_text(encoding="utf-8")
    assert API_KEY_VARIABLE in guide and API_KEY_HEADER in guide
    for link in re.findall(r"\[[^]]+\]\(([^)]+)\)", guide):
        if "://" not in link and not link.startswith("#"):
            assert (ROOT / "docs" / link.split("#")[0]).exists(), link
