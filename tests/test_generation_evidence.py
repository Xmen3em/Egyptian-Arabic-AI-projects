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
    report = json.loads((ROOT / "artifacts/public/generation-parity-v4.json").read_text(encoding="utf-8"))
    results = document("generation-results.md")
    records = report["records"]
    assert len(records) == 6
    assert all(record["sequence_parity"] for record in records)
    assert all(record["logits_within_tolerance"] for record in records)
    eos_record = next(record for record in records if record["id"] == "parity_eos_probe")
    padded_record = next(record for record in records if record["id"] == "parity_billing_left_pad")
    assert eos_record["generate_stop_reason"] == "eos"
    assert padded_record["left_pad_tokens"] == 3
    assert padded_record["padded_isolated_parity"] is True
    assert "6 / 6 exact token-sequence and stop-reason matches" in results
    assert "0.00006198883056640625" in results
    for record in records:
        assert str(round(record["full_context_timing"]["total_decode_seconds"], 4)) in results
        assert str(round(record["cached_timing"]["total_decode_seconds"], 4)) in results
    assert (ROOT / "artifacts/public/generation-parity-v1-timing-invalid.json").exists()
    assert "invalid" in results


def test_streaming_evidence_has_real_model_events_and_queue_cancellation_contract():
    report = json.loads((ROOT / "artifacts/public/streaming-real-smoke-v1.json").read_text(encoding="utf-8"))
    events = report["events"]
    assert report["kind"] == "local_real_model_sse_smoke_not_benchmark"
    assert "text" not in report["request"]
    assert [event["event"] for event in events[:2]] == ["accepted", "prefill_started"]
    assert sum(event["event"] == "token" for event in events) == 8
    token_data = [event["data"] for event in events if event["event"] == "token"]
    assert [event["sequence"] for event in token_data] == list(range(8))
    terminal = [event for event in events if event["event"] in {"completed", "cancelled", "error"}]
    assert len(terminal) == 1
    assert terminal[0]["data"]["valid_json"] is False
    assert "".join(event["text"] for event in token_data) == terminal[0]["data"]["raw_text"]
    from egy_ticket_serving.runtime import load_runtime_config
    runtime = load_runtime_config(ROOT / "configs/runtime-v1.yaml")
    assert runtime.active_slots == 1
    assert runtime.max_prompt_tokens == 768
    assert runtime.prompt_logging is False
    evidence = document("evidence.md")
    assert "P2-05" in evidence
    assert "single-worker" in evidence
    assert "cancel" in evidence
    assert "queue" in evidence
    assert (ROOT / "evaluation/check_streaming.py").exists()


def test_streaming_event_validator_rejects_duplicate_sequence_positions():
    from evaluation.check_streaming import validate_stream_events

    events = [
        {"event": "token", "data": {"sequence": 0, "token_id": 10, "text": "a"}},
        {"event": "token", "data": {"sequence": 0, "token_id": 10, "text": "b"}},
        {"event": "completed", "data": {"raw_text": "ab", "valid_json": False}},
    ]
    try:
        validate_stream_events(events)
    except RuntimeError as exc:
        assert "strictly increasing" in str(exc)
    else:
        raise AssertionError("duplicate sequence positions must fail")


def test_p1_weak_quality_findings_and_p3_scope_remain_visible():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "task adequacy is not established" in readme
    assert "single-reviewer" in readme
    evidence = document("evidence.md")
    assert "HIGH recall 0/4" in evidence
    # Static batching ships; continuous-batching items must not read as done.
    assert "P3-03 Explicit cache merge | In progress — no prefill joins a running decode" in evidence
    assert "P3-05 Interleaving/fairness | Planned" in evidence
    assert "continuous batching" not in document("generation-results.md").lower().replace("static/continuous batching", "")


def test_cache_mechanics_evidence_preserves_measured_ratios_and_mutation_failure():
    timing = json.loads((ROOT / "artifacts/public/cache-timing-v1.json").read_text(encoding="utf-8"))
    assert timing["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert timing["config_sha256"] and timing["environment_sha256"]
    assert timing["environment"]["packages"]["transformers"] == "5.24.1"
    assert timing["decode_config"]["do_sample"] is False
    assert timing["decode_config"]["eos_token_ids"] == [151645, 151643]
    assert timing["repetitions"] == 5
    assert timing["warmups_per_path"] == 1
    assert all(pair["logits_within_tolerance"] for pair in timing["pairs"])
    assert all(pair["full_context"]["token_ids"] == pair["cached"]["token_ids"] for pair in timing["pairs"])
    assert all(pair["compared_logit_steps"] > 0 for pair in timing["pairs"])
    results = document("cache-mechanics.md")
    for summary in timing["by_length"].values():
        assert summary["pairs"] == 5
        for key in (
            "median_full_seconds", "median_cached_seconds", "median_paired_wall_ratio",
            "min_speedup", "max_speedup",
        ):
            assert f"{summary[key]:.3f}" in results
    mutation = json.loads((ROOT / "artifacts/public/cache-position-mutation-v1.json").read_text(encoding="utf-8"))
    assert mutation["position_invariant_holds"] is False
    assert mutation["padded_isolated_parity"] is False
    assert mutation["padded"]["token_ids"] != mutation["isolated"]["token_ids"]
    assert "[16, 11, 16]" in results and "[16, 11, 15]" in results
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "1.386x" in readme and "3.246x" in readme
    assert "cache-mechanics.md" in readme


def test_setup_documents_server_dependencies_and_actual_commands():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "fastapi==0.165.0" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "uvicorn==0.55.0" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "httpx==0.28.1" in (ROOT / "requirements-dev.in").read_text(encoding="utf-8")
    assert "P2" in readme
    assert "generation-results.md" in readme
    assert "evaluation.check_generation_parity" in document("commands.md")
    assert "evaluation.check_streaming" in document("commands.md")
