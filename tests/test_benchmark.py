import json
from pathlib import Path

import pytest

from evaluation.run_benchmark import aggregate, configurations, identity, percentile, repetition_order, synthetic_ticket


def test_exact_grid_alternates_pair_order_with_concurrency_one_first():
    config = {"prompt_lengths": [32, 128, 256], "output_budgets": [8, 32, 64], "concurrency": [1, 2, 4, 8], "repetitions": 5}
    cells = configurations(config)
    assert len(cells) == 36
    assert {cell["concurrency"] for cell in cells[:9]} == {1}
    assert cells[-1]["concurrency"] == 8
    pairs = [(cell["prompt_length"], cell["output_budget"]) for cell in cells]
    assert pairs[9:18] == list(reversed(pairs[:9]))
    assert pairs[18:27] == pairs[:9]
    assert pairs[27:] == pairs[9:18]
    assert repetition_order(0) == "forward"
    assert repetition_order(1) == "reverse"
    assert repetition_order(2) == "forward"
    assert repetition_order(3) == "reverse"
    assert repetition_order(4) == "forward"


def test_synthetic_ticket_is_token_exact_and_reproducible():
    from transformers import AutoTokenizer
    from egy_ticket_serving.config import get_settings
    MODEL_ID, MODEL_REVISION = get_settings().model.model_id, get_settings().model.revision
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True, trust_remote_code=False)
    for length in (32, 128, 256):
        text = synthetic_ticket(tokenizer, length, 0)
        assert len(tokenizer.encode(text, add_special_tokens=False)) == length
        assert text == synthetic_ticket(tokenizer, length, 0)
        assert text != synthetic_ticket(tokenizer, length, 1)


def test_percentile_and_rates_use_offered_load_elapsed_time():
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == 4.0
    rows = [dict(request_id=f"r{i}", prompt_tokens=20, requested_prompt_tokens=8, generated_tokens=3,
                 queue_seconds=0.0, prefill_seconds=1.0, ttft_seconds=1.0, total_seconds=2.0,
                 stop_reason="eos", repetition=i, concurrency=1, prompt_length=8,
                 output_budget=8, error=None, offered_load_seconds=4.0,
                 process_rss_bytes=100, cold_start_seconds=5.0) for i in range(5)]
    result = aggregate(rows, identity={"model_revision": "a" * 40})
    assert result["configurations"][0]["tokens_per_second"] == 0.75
    assert result["configurations"][0]["requests_per_second"] == 0.25
    assert result["configurations"][0]["cold_start_seconds"] == 5.0
    assert result["configurations"][0]["latency_seconds"]["p50"] == 2.0
    assert "speedup" not in result
    assert result["kind"].endswith("not_speedup_claim")


def test_partial_grid_is_not_accepted_as_a_completed_benchmark():
    with pytest.raises(ValueError, match="incomplete"):
        aggregate([], expected_cells=36)


def test_child_cli_persists_rows_returned_by_the_execution_boundary(monkeypatch, tmp_path):
    from argparse import Namespace
    import evaluation.run_benchmark as benchmark
    row = {"request_id": "r1", "warmup": False}
    monkeypatch.setattr(benchmark, "run_child", lambda args, output: output.write(json.dumps(row) + "\n"))
    args = Namespace(
        config="configs/workloads-v1.yaml", runtime_config="configs/runtime-v1.yaml",
        prompt_config="configs/prompts-v1.yaml", output=str(tmp_path / "raw.jsonl"),
        prompt_length=32, output_budget=8, concurrency=1, repetitions=5,
        pair_order="forward", child=True,
    )
    monkeypatch.setattr(benchmark.sys, "argv", [
        "run_benchmark", "--config", args.config, "--runtime-config", args.runtime_config,
        "--prompt-config", args.prompt_config, "--output", args.output,
        "--prompt-length", "32", "--output-budget", "8", "--concurrency", "1",
        "--pair-order", "forward", "--child",
    ])
    benchmark.main()
    assert json.loads(Path(args.output).read_text(encoding="utf-8")) == row


def test_duplicate_requests_do_not_satisfy_all_required_repetitions():
    rows = [dict(request_id=f"r{i}", prompt_tokens=20, requested_prompt_tokens=8, generated_tokens=3,
                 queue_seconds=0.0, prefill_seconds=1.0, ttft_seconds=1.0, total_seconds=2.0,
                 stop_reason="eos", repetition=i, concurrency=2, prompt_length=8,
                 output_budget=8, error=None, offered_load_seconds=4.0,
                 process_rss_bytes=100, cold_start_seconds=5.0) for i in range(5)]
    with pytest.raises(ValueError, match="incomplete"):
        aggregate(rows)


def test_identity_includes_verified_model_and_tokenizer_hashes(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config_path = config_dir / "workloads-v1.yaml"
    config_path.write_text("prompt_lengths: [32, 128, 256]\n", encoding="utf-8")
    runtime_path = config_dir / "runtime-v1.yaml"
    runtime_path.write_text("""runtime_version: 1.0.0
policy_version: 1.0.0
max_input_characters: 500
max_output_tokens: 24
queue_capacity: 32
active_slots: 1
max_prompt_tokens: 768
prompt_logging: false
initial_runtime_only: true
""", encoding="utf-8")
    prompt_path = config_dir / "prompts-v1.yaml"
    prompt_path.write_text("prompt_candidate: zero_shot\n", encoding="utf-8")
    manifest_path = config_dir / "model-manifest.json"
    manifest_path.write_text(json.dumps({"model_id": "test/model", "revision": "a" * 40, "file_sha256": {
        "model.safetensors": "b" * 64, "tokenizer.json": "c" * 64, "tokenizer_config.json": "d" * 64,
    }}), encoding="utf-8")
    report_identity = identity(config_path, runtime_path, prompt_path)
    assert report_identity["model_manifest_sha256"]
    assert report_identity["model_file_sha256"]["model.safetensors"] == "b" * 64
    assert report_identity["tokenizer_sha256"]["tokenizer.json"] == "c" * 64


def test_in_process_runners_pin_one_row_while_the_serving_default_stays_8(monkeypatch, tmp_path):
    # The published 810-row benchmark and streaming smokes were measured single-row. If the
    # runners lost their pin they would silently inherit the serving default of 8.
    from argparse import Namespace
    import evaluation.check_streaming as streaming
    import evaluation.run_benchmark as benchmark
    import egy_ticket_serving.server.app as app_module
    from egy_ticket_serving.runtime import load_runtime_config

    runtime_path = Path("configs/runtime-v1.yaml")
    plain = load_runtime_config(runtime_path)
    assert plain.max_batch_rows == 8

    class Stop(Exception):
        pass

    captured = {}

    def capturing(name):
        def fake_loader(*args, runtime_overrides=None, **kwargs):
            captured[name] = runtime_overrides
            raise Stop
        return fake_loader

    monkeypatch.setattr(benchmark, "load_runtime_worker", capturing("run_benchmark"))
    monkeypatch.setattr(streaming, "load_runtime_worker", capturing("check_streaming"))
    with pytest.raises(Stop):
        benchmark.run_child(Namespace(runtime_config=runtime_path, prompt_config=Path("configs/prompts-v1.yaml"), output_budget=8), None)
    with pytest.raises(Stop):
        streaming.run_streaming_smoke(tmp_path / "smoke.json")
    assert set(captured) == {"run_benchmark", "check_streaming"}
    for overrides in captured.values():
        pinned = app_module.runtime_config(runtime_path, overrides)
        assert pinned.max_batch_rows == 1
        assert pinned.model_copy(update={"max_batch_rows": plain.max_batch_rows}) == plain  # nothing else changes

    seen = []

    def recording_runtime_config(path, overrides=None):
        seen.append(overrides)
        raise Stop

    monkeypatch.setattr(app_module, "runtime_config", recording_runtime_config)
    with pytest.raises(Stop):
        app_module.load_runtime_worker(runtime_path, runtime_overrides=benchmark.SINGLE_ROW)
    assert seen == [{"max_batch_rows": 1}]
    monkeypatch.undo()

    assert identity(Path("configs/workloads-v1.yaml"), runtime_path, Path("configs/prompts-v1.yaml"))["max_batch_rows"] == 1


def test_streaming_smoke_pinned_worker_passes_create_app_runtime_equality_guard(monkeypatch, tmp_path):
    # The single-row pin must not make the worker's runtime differ from the one create_app
    # loads, or create_app raises before the smoke writes anything. Only the model-loading
    # seam is faked; load_runtime_worker, runtime_config and create_app run for real.
    import evaluation.check_streaming as streaming
    import egy_ticket_serving.server.app as app_module
    from tests.test_worker import WorkerModel, WorkerTokenizer

    class LoadableWorkerModel(WorkerModel):
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(app_module, "verify_pinned_files", lambda manifest, config: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: WorkerTokenizer())
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: LoadableWorkerModel())
    built = []

    class RecordingClient(streaming.TestClient):
        def __init__(self, app, *args, **kwargs):
            built.append(app)
            super().__init__(app, *args, **kwargs)

    monkeypatch.setattr(streaming, "TestClient", RecordingClient)
    report = streaming.run_streaming_smoke(tmp_path / "smoke.json")

    assert len(built) == 1
    app = built[0]
    assert app.state.worker.max_batch_rows == 1
    assert app.state.runtime.max_batch_rows == 8
    assert report["readiness"]["max_batch_size"] == 1
    assert report["max_batch_rows"] == 1


@pytest.mark.parametrize("output_budget", [8, 32, 64])
def test_benchmark_child_raised_output_budget_passes_create_app_runtime_equality_guard(monkeypatch, output_budget):
    # Budgets 32 and 64 raise the worker's output cap above the file's 24; that must not make
    # create_app see a different runtime. Only model loading and the measured requests are faked.
    from argparse import Namespace
    import evaluation.run_benchmark as benchmark
    import egy_ticket_serving.server.app as app_module
    from tests.test_worker import WorkerModel, WorkerTokenizer

    class LoadableWorkerModel(WorkerModel):
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(app_module, "verify_pinned_files", lambda manifest, config: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: WorkerTokenizer())
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: LoadableWorkerModel())
    measured = []
    monkeypatch.setattr(benchmark, "measure_repetition", lambda client, args, worker, output: measured.append((client.app, worker)))

    args = Namespace(runtime_config=Path("configs/runtime-v1.yaml"), prompt_config=Path("configs/prompts-v1.yaml"),
                     output_budget=output_budget, repetitions=1)
    benchmark.run_child(args, None)

    assert len(measured) == 2  # one warmup and one measured repetition
    app, worker = measured[0]
    assert worker.max_output_tokens == max(24, output_budget)
    assert worker.max_batch_rows == 1
    assert app.state.runtime.max_output_tokens == 24


def test_output_budget_64_can_be_measured_without_changing_runtime_source():
    from egy_ticket_serving.runtime import load_runtime_config
    from pathlib import Path
    config = load_runtime_config(Path("configs/runtime-v1.yaml"))
    assert config.max_output_tokens == 24
    assert config.model_copy(update={"max_output_tokens": 64}).max_output_tokens == 64
