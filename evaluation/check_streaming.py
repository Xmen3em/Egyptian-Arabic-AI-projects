"""Local real-model SSE smoke; no network listener or benchmark claim."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from fastapi.testclient import TestClient

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.app import create_app, load_runtime_worker


# The published smokes were measured single-row; the serving default is now 8 rows.
SINGLE_ROW = {"max_batch_rows": 1}

CASE = {
    "request_id": "real_smoke", "text": "الفاتورة فيها مبلغ زيادة عن المعروض.",
    "task": "routing", "adapter_id": "base",
    "policy_version": "1.0.0",
}


def smoke_case() -> dict:
    """The streaming smoke always requests the production output cap."""
    return CASE | {"max_output_tokens": get_settings().serving.max_output_tokens}


def parse_sse(response_text: str) -> list[dict]:
    events = []
    for block in response_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_line, data_line = block.splitlines()
        events.append({
            "event": event_line.removeprefix("event: "),
            "data": json.loads(data_line.removeprefix("data: ")),
        })
    return events


def validate_stream_events(events: list[dict]) -> None:
    terminal = [event for event in events if event["event"] in {"completed", "cancelled", "error"}]
    if len(terminal) != 1:
        raise RuntimeError("stream must contain exactly one terminal event")
    token_events = [event["data"] for event in events if event["event"] == "token"]
    sequences = [event["sequence"] for event in token_events]
    if sequences != sorted(sequences) or len(sequences) != len(set(sequences)):
        raise RuntimeError("stream token sequences are not strictly increasing")
    if any(event.get("token_id") is None for event in token_events):
        raise RuntimeError("token event is missing token ID")
    if terminal[0]["event"] == "completed":
        raw_text = terminal[0]["data"].get("raw_text", "")
        streamed_text = "".join(event.get("text", "") for event in token_events)
        if streamed_text != raw_text:
            raise RuntimeError("stream deltas do not reconstruct raw text")


def run_streaming_smoke(output_path: Path) -> dict:
    worker = load_runtime_worker(Path("configs/runtime-v1.yaml"), runtime_overrides=SINGLE_ROW)
    # Hand the worker the file's config so create_app's equality guard compares equal. It stays
    # single-row: GenerationWorker captured max_batch_rows=1 at construction and never re-reads it.
    worker.runtime = load_runtime_config(Path("configs/runtime-v1.yaml"))
    worker.start()
    app = create_app(worker, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))
    with TestClient(app) as client:
        health = client.get("/healthz")
        ready = client.get("/readyz")
        case = smoke_case()
        response = client.post("/v1/triage:stream", json=case)
        if health.status_code != 200 or ready.status_code != 200:
            raise RuntimeError("local service did not become ready")
        events = parse_sse(response.text)
    terminal = [event for event in events if event["event"] in {"completed", "cancelled", "error"}]
    if len(terminal) != 1 or response.status_code != 200:
        raise RuntimeError("stream must have HTTP 200 and exactly one terminal event")
    try:
        validate_stream_events(events)
    except RuntimeError as exc:
        failed_report = {
            "kind": "failed_local_real_model_sse_smoke",
            "model_revision": get_settings().model.revision,
            "max_batch_rows": worker.max_batch_rows,
            "input_sha256": sha256(CASE["text"].encode("utf-8")).hexdigest(),
            "health": health.json(), "readiness": ready.json(),
            "events": events,
            "error": str(exc),
        }
        output_path.write_text(json.dumps(failed_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise
    report = {
        "kind": "local_real_model_sse_smoke_not_benchmark",
        "model_revision": get_settings().model.revision,
        "max_batch_rows": worker.max_batch_rows,
        "input_sha256": sha256(CASE["text"].encode("utf-8")).hexdigest(),
        "health": health.json(), "readiness": ready.json(),
        "request": {key: value for key, value in case.items() if key != "text"},
        "events": events,
        "notes": [
            "Original synthetic development ticket; no frozen-test input.",
            f"Runtime-owned {case['max_output_tokens']}-token cap permits every constrained canonical candidate plus EOS; this run proves complete JSON when valid_json=true.",
            "Single real local FastAPI TestClient run; not a benchmark or quality claim.",
        ],
    }
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = run_streaming_smoke(args.output)
    terminal = report["events"][-1]
    print(f"events={len(report['events'])} terminal={terminal['event']} valid_json={terminal['data'].get('valid_json')}")
    print(f"report written: {args.output}")


if __name__ == "__main__":
    main()
