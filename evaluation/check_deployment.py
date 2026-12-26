"""Check that a deployed clf-v1 server gives exactly the published answers.

--base-url checks a server that is already running, for example one behind an SSH tunnel. --image
starts a container with the guide's options, checks it, records how it behaves, and removes it.
This compares answers with published ones. It does not score the model again.
"""

import argparse
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import json
from pathlib import Path
import platform
import subprocess
import time
from uuid import uuid4

import httpx

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.frozen_classifier import ROOT
from egy_ticket_serving.server.classifier_worker import ANSWER_KEY
from evaluation.run_http_benchmark import free_port


# docs/deploy-oracle.md starts the container with these same options.
RUN_OPTIONS = (
    "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--memory=512m",
    "--log-opt=max-size=10m", "--log-opt=max-file=3",
)
CONTAINER_PORT = 8000
START_TIMEOUT_SECONDS = 120


def validation_records() -> list:
    return eligible_records(load_records(ROOT / "data/development-v3.json"), Split.VALIDATION)


def _json_lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / "artifacts/public" / name).read_text(encoding="utf-8").splitlines()]


def published_answers() -> dict[tuple[str, str], dict]:
    """The full answer the server must give for each task and validation ticket."""
    reviews = {row["scenario_id"]: row for row in _json_lines("review-rule-validation-v1.jsonl")}
    return {
        (row["task"], row["scenario_id"]): {
            ANSWER_KEY[row["task"]]: row["predicted_label"],
            "needs_review": reviews[row["scenario_id"]]["needs_review"], "review_reason": None,
            "review_triggers": reviews[row["scenario_id"]]["review_triggers"],
        }
        for row in _json_lines("classifier-validation-v1.jsonl")
    }


def ask(client: httpx.Client, text: str, task: str) -> dict:
    """The parsed answer, or what went wrong instead."""
    try:
        response = client.post("/v1/triage:stream", json={"text": text, "task": task})
    except httpx.HTTPError as error:
        return {"failed": type(error).__name__}
    data = [line.removeprefix("data: ") for line in response.text.splitlines() if line.startswith("data: ")]
    if response.status_code != 200 or not data:
        return {"failed": f"HTTP {response.status_code}"}
    last = json.loads(data[-1])
    return last.get("parsed") or {"failed": last.get("error_code") or "no answer"}


def check_answers(client: httpx.Client, records: Sequence) -> dict:
    published, mismatches = published_answers(), []
    versions = client.get("/v1/versions").json()
    for record in records:
        for task in ANSWER_KEY:
            expected, answered = published[task, record.scenario_id], ask(client, record.text, task)
            if answered != expected:
                mismatches.append({"scenario_id": record.scenario_id, "task": task, "expected": expected, "answered": answered})
    pinned = {name: json.loads((ROOT / "configs" / f"{name}-manifest.json").read_text(encoding="utf-8")) for name in ("clf-v1", "review-rule-v1")}
    requests = len(records) * len(ANSWER_KEY)
    return {
        "requests": requests, "matching": requests - len(mismatches), "mismatches": mismatches,
        "label_model": versions["label_model"], "config_hash": versions["config_hash"],
        "model_sha256_matches": versions.get("classifier", {}).get("model_sha256") == pinned["clf-v1"]["model_sha256"],
        "rule_sha256_matches": versions["human_review"].get("rule_sha256") == pinned["review-rule-v1"]["rule_sha256"],
    }


def docker(*arguments: str) -> str:
    return subprocess.run(["docker", *arguments], check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()


@contextmanager
def container(image: str, architecture: str, port: int) -> Iterator[str]:
    name = f"egy-ticket-check-{uuid4().hex[:8]}"
    docker("run", "--detach", "--name", name, "--platform", f"linux/{architecture}",
           "--publish", f"127.0.0.1:{port}:{CONTAINER_PORT}", *RUN_OPTIONS, image)
    try:
        yield name
    finally:
        docker("rm", "--force", name)


def wait_until(ready: Callable[[], bool], what: str, name: str) -> None:
    """Wait for the container, and stop with its log when it exits or takes too long."""
    deadline = time.perf_counter() + START_TIMEOUT_SECONDS
    while not ready():
        if time.perf_counter() > deadline or docker("inspect", "--format", "{{.State.Running}}", name) != "true":
            log = subprocess.run(["docker", "logs", "--tail", "20", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8").stdout
            raise SystemExit(f"the container never became {what}. Its log ends with:\n{log}")
        time.sleep(0.05)


def is_ready(client: httpx.Client) -> bool:
    try:
        return client.get("/readyz").status_code == 200
    except httpx.HTTPError:
        return False


def check_image(image: str) -> dict:
    details = json.loads(docker("image", "inspect", image))[0]
    machine = docker("version", "--format", "{{.Server.Arch}}")
    port, started = free_port(), time.perf_counter()
    with container(image, details["Architecture"], port) as name, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
        wait_until(lambda: is_ready(client), "ready", name)
        ready_seconds = time.perf_counter() - started
        wait_until(lambda: docker("inspect", "--format", "{{.State.Health.Status}}", name) == "healthy", "healthy", name)
        answers = check_answers(client, validation_records())
        memory = json.loads(docker("stats", "--no-stream", "--format", "json", name))["MemUsage"]
        stopping = time.perf_counter()
        docker("stop", name)
        stop_seconds = time.perf_counter() - stopping
        exit_code = int(docker("inspect", "--format", "{{.State.ExitCode}}", name))
    return {
        "image": {"name": image, "id": details["Id"], "platform": f"{details['Os']}/{details['Architecture']}",
                  "docker_inspect_size_mb": round(details["Size"] / 1e6, 1), "user": details["Config"]["User"]},
        "container": {
            "options": list(RUN_OPTIONS), "docker_health": "healthy", "memory": memory, "exit_code_after_stop": exit_code,
            "emulated_processor": machine != details["Architecture"],
            "seconds_from_run_to_ready": round(ready_seconds, 2), "seconds_to_stop": round(stop_seconds, 2),
        },
        "answers": answers,
    }


def check_url(base_url: str) -> dict:
    with httpx.Client(base_url=base_url, timeout=30) as client:
        if not is_ready(client):
            raise SystemExit(f"{base_url}/readyz does not say the server is ready")
        return {"answers": check_answers(client, validation_records())}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--image", help="Local Docker image to start, check and remove.")
    target.add_argument("--base-url", help="Address of a server that is already running.")
    parser.add_argument("--output", type=Path, required=True, help="New report; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    report = {
        "kind": "deployment_check_not_model_evaluation", "checked_from": f"{platform.system()} {platform.machine()}",
        "tickets": "149 reviewed validation tickets, both tasks",
        **(check_image(args.image) if args.image else check_url(args.base_url)),
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    answers = report["answers"]
    print(json.dumps({"image": report.get("image"), "container": report.get("container")}, indent=1))
    print(f"answers equal to the published ones: {answers['matching']}/{answers['requests']}")
    if answers["mismatches"] or not (answers["model_sha256_matches"] and answers["rule_sha256_matches"]):
        raise SystemExit("this server does not match the published clf-v1")


if __name__ == "__main__":
    main()
