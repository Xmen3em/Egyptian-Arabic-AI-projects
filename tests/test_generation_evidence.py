import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[1]


def document(name):
    return (ROOT / "docs" / name).read_text(encoding="utf-8")


def test_evidence_links_resolve_to_existing_local_artifacts():
    for filename in ("evidence.md", "generation-results.md", "baseline-results.md", "commands.md"):
        for link in re.findall(r"\[[^]]+\]\(([^)]+)\)", document(filename)):
            if "://" in link or link.startswith("#"):
                continue
            assert (ROOT / "docs" / link.split("#")[0]).exists(), (filename, link)


def test_real_model_parity_documentation_matches_preserved_artifact():
    report = json.loads((ROOT / "artifacts/public/generation-parity-v3.json").read_text(encoding="utf-8"))
    results = document("generation-results.md")
    assert len(report["records"]) == 4
    assert all(record["sequence_parity"] for record in report["records"])
    assert all(record["logits_within_tolerance"] for record in report["records"])
    assert "4 / 4 exact token-sequence matches" in results
    assert "0.00006198883056640625" in results
    assert (ROOT / "artifacts/public/generation-parity-v1-timing-invalid.json").exists()
    assert "invalid" in document("generation-results.md")


def test_streaming_evidence_has_real_model_events_and_queue_cancellation_contract():
    report = json.loads((ROOT / "artifacts/public/streaming-real-smoke-v1.json").read_text(encoding="utf-8"))
    events = report["events"]
    assert report["kind"] == "local_real_model_sse_smoke_not_benchmark"
    assert "text" not in report["request"]
    assert [event["event"] for event in events[:2]] == ["accepted", "prefill_started"]
    assert sum(event["event"] == "token" for event in events) == 8
    terminal = [event for event in events if event["event"] in {"completed", "cancelled", "error"}]
    assert len(terminal) == 1
    assert terminal[0]["data"]["valid_json"] is False
    runtime = yaml.safe_load((ROOT / "configs/runtime-v1.yaml").read_text(encoding="utf-8"))
    assert runtime["active_slots"] == 1
    assert runtime["max_prompt_tokens"] == 256
    assert runtime["prompt_logging"] is False
    evidence = document("evidence.md")
    assert "P2-05" in evidence
    assert "single-worker" in evidence
    assert "cancel" in evidence
    assert "queue" in evidence
    assert (ROOT / "evaluation/check_streaming.py").exists()


def test_p1_weak_quality_findings_and_p3_scope_remain_visible():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "task adequacy is not established" in readme
    assert "single-reviewer" in readme
    evidence = document("evidence.md")
    assert "HIGH recall 0/4" in evidence
    assert "P3-02 Token-step scheduling | Planned" in evidence
    assert "P3-03 Explicit cache merge | Planned" in evidence
    assert "continuous batching" not in document("generation-results.md").lower().replace("static/continuous batching", "")


def test_setup_documents_server_dependencies_and_actual_commands():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "fastapi==0.165.0" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "uvicorn==0.55.0" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "httpx==0.28.1" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "P2" in readme
    assert "generation-results.md" in readme
    assert "evaluation.check_generation_parity" in document("commands.md")
    assert "evaluation.check_streaming" in document("commands.md")
