"""The 20 smoke prompts through the production serving path; not a benchmark or a quality test.

Each prompt is one ``POST /v1/triage:stream`` request to the real app, built from
``configs/runtime-v1.yaml`` with no overrides. ``evaluation.smoke`` calls Transformers
``generate`` instead and never touches the server.

Requests are sent one at a time, so each row decodes alone even though the worker can batch.

``smoke_prompts.json`` carries no labels. A prompt is scored only when its exact text is a
reviewed case in one of ``LABEL_FILES``; the rest are counted as unlabelled.
"""

import argparse
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path
import time

from fastapi.testclient import TestClient

from egy_ticket_serving.contracts.policy import PolicyCase, ReviewStatus, load_policy_cases
from egy_ticket_serving.server.app import create_app, load_runtime_worker
from evaluation.check_streaming import parse_sse, validate_stream_events
from evaluation.environment import collect_environment
from evaluation.smoke import SmokeCase


KIND = "serving_smoke_not_benchmark"
RUNTIME_CONFIG = Path("configs/runtime-v1.yaml")
PROMPTS_CONFIG = Path("configs/prompts-v1.yaml")
MODEL_MANIFEST = Path("configs/model-manifest.json")
SMOKE_PROMPTS = Path("evaluation/smoke_prompts.json")
LABEL_FILES = (Path("data/policy_cases.json"), Path("data/smoke-labels-v1.json"))
LABEL_KEY = {"routing": "route", "urgency": "urgency"}


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def refuse_existing(*paths: Path) -> None:
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists; published evidence is append-only, use a new -vN name")


def write_new_json(path: Path, report: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


def load_labels() -> list[PolicyCase]:
    return [case for path in LABEL_FILES for case in load_policy_cases(path)]


def label_sources() -> list[dict]:
    return [{"path": path.as_posix(), "sha256": file_sha256(path)} for path in LABEL_FILES]


def load_cases() -> list[SmokeCase]:
    return [SmokeCase.model_validate(row) for row in json.loads(SMOKE_PROMPTS.read_text(encoding="utf-8"))]


def serve(client: TestClient, case: SmokeCase) -> dict:
    """Send one request; a rejected, failed or invalid response becomes a recorded error."""
    record = {
        "id": case.id, "task": case.task, "text": case.text, "raw_text": None, "parsed": None, "error": None,
        "stop_reason": None, "prompt_tokens": None, "generated_tokens": None,
        "prompt_candidate": None, "prompt_sha256": None, "parser_version": None, "policy_version": None,
    }
    started = time.perf_counter()
    try:
        response = client.post("/v1/triage:stream", json={"request_id": case.id, "task": case.task, "text": case.text})
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
        events = parse_sse(response.text)
        validate_stream_events(events)
        terminal = events[-1]["data"]
        record.update({key: terminal.get(key) for key in (
            "raw_text", "parsed", "stop_reason", "generated_tokens",
            "prompt_candidate", "prompt_sha256", "parser_version", "policy_version",
        )})
        record["prompt_tokens"] = next(
            (event["data"]["prompt_tokens"] for event in events if event["event"] == "prefill_started"), None,
        )
        if terminal["event"] != "completed":
            record["error"] = f"{terminal['event']}: {terminal.get('error_code')}: {terminal.get('message')}"
        elif not terminal["valid_json"]:
            record["error"] = "invalid_json"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["latency_seconds"] = round(time.perf_counter() - started, 4)
    return record


def _expected(case: PolicyCase, task: str) -> str:
    return (case.routing if task == "routing" else case.urgency).value


def _predicted(record: dict) -> str | None:
    return record["parsed"][LABEL_KEY[record["task"]]] if record["parsed"] else None


def summarize(records: Sequence[dict], policy: Sequence[PolicyCase]) -> dict:
    """Counts over every record: failures stay in the denominators."""
    reviewed = {case.text: case for case in policy if case.review_status is ReviewStatus.REVIEWED}
    [canonical] = [case for case in reviewed.values() if "canonical" in case.coverage]
    accuracy, canonical_result, outcomes = {}, {}, []
    for task in LABEL_KEY:
        rows = [record for record in records if record["task"] == task]
        labelled = [record for record in rows if record["text"] in reviewed]
        scored = [
            {"id": record["id"], "task": task, "expected": _expected(reviewed[record["text"]], task),
             "predicted": _predicted(record)}
            for record in labelled
        ]
        for outcome in scored:
            outcome["correct"] = outcome["predicted"] == outcome["expected"]
        outcomes.extend(scored)
        accuracy[task] = {
            "correct": sum(outcome["correct"] for outcome in scored),
            "labelled": len(labelled),
            "unlabelled": len(rows) - len(labelled),
        }
        answer = next((record for record in rows if record["text"] == canonical.text), None)
        canonical_result[task] = {
            "id": answer["id"] if answer else None,
            "expected": _expected(canonical, task), "expected_needs_review": canonical.needs_review,
            "predicted": answer["parsed"] if answer else None,
            "correct": answer is not None and _predicted(answer) == _expected(canonical, task),
        }
    valid = sum(record["parsed"] is not None for record in records)
    invalid = sum(record["error"] == "invalid_json" for record in records)
    return {
        "records": len(records), "valid_json": valid, "invalid_json": invalid,
        "request_errors": len(records) - valid - invalid,
        "canonical_example": {
            "case_id": canonical.case_id, "text": canonical.text, **canonical_result,
            "correct": all(result["correct"] for result in canonical_result.values()),
        },
        "accuracy": accuracy, "outcomes": outcomes,
    }


def run(output_path: Path, summary_path: Path) -> dict:
    refuse_existing(output_path, summary_path)
    cases = load_cases()
    labels = load_labels()
    hashes = {
        "model_manifest_sha256": file_sha256(MODEL_MANIFEST),
        "runtime_config_sha256": file_sha256(RUNTIME_CONFIG),
        "smoke_prompts_sha256": file_sha256(SMOKE_PROMPTS),
    }
    worker = load_runtime_worker(RUNTIME_CONFIG, PROMPTS_CONFIG)
    records = []
    with TestClient(create_app(worker, RUNTIME_CONFIG, PROMPTS_CONFIG)) as client:
        service = {"versions": client.get("/v1/versions").json(), "readiness": client.get("/readyz").json()}
        identity = {
            "kind": KIND, "model_revision": service["versions"]["model_revision"],
            "constrained_decoding": service["versions"]["constrained_decoding"],
            "config_hash": service["versions"]["config_hash"], **hashes,
        }
        with output_path.open("x", encoding="utf-8", newline="\n") as output:
            for case in cases:
                records.append(serve(client, case) | identity)
                output.write(json.dumps(records[-1], ensure_ascii=False) + "\n")
                output.flush()
    summary = {
        "kind": KIND, **summarize(records, labels),
        "label_sources": label_sources(),
        "records_file": {"name": output_path.name, "sha256": file_sha256(output_path)},
        "requests_in_flight": 1,
        "hashes": hashes, "service": service,
        "model_file_sha256": json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))["file_sha256"],
        "environment": collect_environment(RUNTIME_CONFIG, PROMPTS_CONFIG),
        "notes": [
            "Constrained decoding only permits canonical decision JSON, so valid_json measures the constraint, not the model.",
            "Synthetic author-written prompts; not a held-out set, a benchmark, or evidence of task adequacy.",
        ],
    }
    write_new_json(summary_path, summary)
    return summary


def print_scores(summary: dict) -> None:
    print(f"smoke_cases={summary['records']} valid_json={summary['valid_json']} "
          f"invalid_json={summary['invalid_json']} request_errors={summary['request_errors']}")
    print(f"canonical_correct={summary['canonical_example']['correct']}")
    for task, counts in summary["accuracy"].items():
        print(f"{task}_correct={counts['correct']}/{counts['labelled']} unlabelled={counts['unlabelled']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, type=Path, help="new JSONL path, one record per prompt")
    parser.add_argument("--summary", required=True, type=Path, help="new summary JSON path")
    args = parser.parse_args()
    print_scores(run(args.output, args.summary))
    print(f"written: {args.output} {args.summary}")


if __name__ == "__main__":
    main()
